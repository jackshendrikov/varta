import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import alembic.util.exc
import polars as pl
import psycopg
import sqlalchemy.exc
from alembic import command
from alembic.config import Config
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from varta.core.config import DbSettings
from varta.core.exceptions import PipelineError, SchemaError
from varta.services.etl.contracts import GOLD_CONTRACT, validate_layer

_DB_ERRORS: Final = (psycopg.Error, sqlalchemy.exc.SQLAlchemyError, alembic.util.exc.CommandError)

_FACT_TENDER_COLUMNS: Final[tuple[str, ...]] = (
    "tender_id",
    "tender_code",
    "year",
    "published_date",
    "regime_date",
    "procurement_method_type",
    "segment",
    "cpv2",
    "cpv4",
    "cpv5",
    "category",
    "buyer_id",
    "buyer_name",
    "procuring_entity_id",
    "procuring_entity_kind",
    "region",
    "supplier_id_hash",
    "supplier_name",
    "tender_value",
    "award_value",
    "contract_amount_net",
    "currency",
    "value_vat_included",
    "n_lots",
    "cause_code",
    "cause_title",
    "threshold_applied",
    "is_above_salient_threshold",
    "is_above_open_tender",
    "disclosure",
    "enriched",
    "score_final",
    "indicators",
)
_DIM_CPV_COLUMNS: Final[tuple[str, ...]] = ("cpv5", "cpv4", "cpv2", "name_uk", "category")
_DIM_REGION_COLUMNS: Final[tuple[str, ...]] = ("region", "name_uk")

_FACT_TENDER_TYPES: Final[tuple[str, ...]] = (
    "varchar",
    "text",
    "int2",
    "timestamptz",
    "date",
    "text",
    "text",
    "text",
    "text",
    "text",
    "text",
    "text",
    "text",
    "text",
    "text",
    "text",
    "text",
    "text",
    "numeric",
    "numeric",
    "numeric",
    "text",
    "bool",
    "int2",
    "text",
    "text",
    "numeric",
    "bool",
    "bool",
    "text",
    "bool",
    "numeric",
    "jsonb",
)
_DIM_CPV_TYPES: Final[tuple[str, ...]] = ("text", "text", "text", "text", "text")
_DIM_REGION_TYPES: Final[tuple[str, ...]] = ("text", "text")

# JSONB-колонка: у Parquet зберігається як серіалізований JSON-текст (Parquet не має типу JSONB)
_JSONB_COLUMNS: Final[frozenset[str]] = frozenset({"indicators"})
# score_final у Parquet - Float64 (контракт має ловити значення поза NUMERIC(6,3) до запису),
# перед COPY переводиться у Decimal з округленням до масштабу колонки
_SCORE_SCALE: Final = Decimal("0.001")

_MART_TENDER_FILE: Final = "mart_tender.parquet"
_DIM_CPV_FILE: Final = "dim_cpv.parquet"
_DIM_REGION_FILE: Final = "dim_region.parquet"


@dataclass(slots=True, frozen=True)
class BulkCopyReport:
    """Підсумок завантаження gold -> Postgres: кількість завантажених рядків по таблицях."""

    fact_tender_rows: int
    dim_cpv_rows: int
    dim_region_rows: int


def build_conninfo(db: DbSettings) -> str:
    """Рядок з'єднання psycopg (не SQLAlchemy `dsn`, той - для іншого драйвера).

    `make_conninfo` - штатний спосіб psycopg 3 екранувати спецсимволи (пробіл, лапка) у значеннях;
    f-string склеювання ламало б розбір на такому паролі.
    """
    return make_conninfo(
        host=db.host, port=str(db.port), dbname=db.db, user=db.user, password=db.password.get_secret_value()
    )


def bulk_copy_gold(conninfo: str, gold_dir: Path, alembic_cfg: Config, *, batch_size: int) -> BulkCopyReport:
    """Завантажує gold-каталог у чисті таблиці Postgres: контракт -> TRUNCATE -> COPY -> індекси -> ANALYZE.

    Контракт перевіряється тут незалежно від виклику `varta etl contracts --layer gold` -
    функція має бути безпечною й для прямого виклику (тести, майбутні виклики поза CLI).
    """
    fact_tender = _validated_frame("mart_tender", gold_dir / _MART_TENDER_FILE)
    dim_cpv = _validated_frame("dim_cpv", gold_dir / _DIM_CPV_FILE)
    dim_region = _validated_frame("dim_region", gold_dir / _DIM_REGION_FILE)

    try:
        with psycopg.connect(conninfo) as conn:
            conn.execute("TRUNCATE fact_tender, dim_cpv, dim_region")
            _copy_dataframe(
                conn, "fact_tender", _FACT_TENDER_COLUMNS, _FACT_TENDER_TYPES, fact_tender, batch_size=batch_size
            )
            _copy_dataframe(conn, "dim_cpv", _DIM_CPV_COLUMNS, _DIM_CPV_TYPES, dim_cpv, batch_size=batch_size)
            _copy_dataframe(
                conn, "dim_region", _DIM_REGION_COLUMNS, _DIM_REGION_TYPES, dim_region, batch_size=batch_size
            )

        # DDL міграції - окреме з'єднання Alembic; upgrade до вже застосованої ревізії є no-op,
        # тому повторний виклик bulk_copy_gold лишається ідемпотентним.
        command.upgrade(alembic_cfg, "0002")

        with psycopg.connect(conninfo, autocommit=True) as conn:
            conn.execute("ANALYZE fact_tender")
            conn.execute("ANALYZE dim_cpv")
            conn.execute("ANALYZE dim_region")
    except _DB_ERRORS as exc:
        # Сирі psycopg/SQLAlchemy/Alembic винятки назовні не йдуть (CLAUDE.md §4) - CLI ловить лише VartaError
        raise PipelineError(f"Завантаження gold у Postgres не вдалося: {_brief(exc)}") from exc

    return BulkCopyReport(
        fact_tender_rows=fact_tender.height, dim_cpv_rows=dim_cpv.height, dim_region_rows=dim_region.height
    )


def _validated_frame(name: str, path: Path) -> pl.DataFrame:
    """Читає одну gold-фікстуру повністю й одразу перевіряє за GOLD_CONTRACT - провал зупиняє до TRUNCATE."""
    frame = pl.scan_parquet(path).collect()
    validate_layer(GOLD_CONTRACT[name], frame)
    return frame


def _copy_dataframe(
    conn: psycopg.Connection[Any],
    table: str,
    columns: tuple[str, ...],
    pg_types: tuple[str, ...],
    frame: pl.DataFrame,
    *,
    batch_size: int,
) -> None:
    """COPY однієї таблиці батчами по `batch_size` рядків у бінарному форматі."""
    column_list = ", ".join(columns)
    with conn.cursor() as cur, cur.copy(f"COPY {table} ({column_list}) FROM STDIN (FORMAT BINARY)") as copy:
        copy.set_types(pg_types)
        for batch in frame.select(list(columns)).iter_slices(n_rows=batch_size):
            for row in batch.iter_rows():
                copy.write_row(_adapt_row(columns, row))


def _adapt_row(columns: tuple[str, ...], row: tuple[Any, ...]) -> tuple[Any, ...]:
    """Готує значення рядка під бінарний COPY: JSONB - `Jsonb`, score_final - `Decimal` фіксованого масштабу."""
    return tuple(_adapt_value(column, value) for column, value in zip(columns, row, strict=True))


def _adapt_value(column: str, value: Any) -> Any:
    """Точкові перетворення під ціль COPY; решта колонок ідуть без змін."""
    if value is None:
        return None
    if column in _JSONB_COLUMNS:
        return Jsonb(_parse_indicators(value))
    if column == "score_final":
        # Float64 -> Decimal з масштабом NUMERIC(6,3); значення поза діапазоном тут уже
        # неможливе - GOLD_CONTRACT (min_value/max_value) зупинив би завантаження раніше
        return Decimal(str(value)).quantize(_SCORE_SCALE)
    return value


def _parse_indicators(value: str) -> dict[str, Any]:
    """Розбирає indicators у JSON-об'єкт; GOLD_CONTRACT перевіряє лише dtype=String, не валідність JSON."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"indicators: значення не є коректним JSON ({_brief(exc)})") from exc
    if not isinstance(parsed, dict):
        raise SchemaError(f"indicators: очікано JSON-об'єкт, отримано {type(parsed).__name__}")
    return parsed


def _brief(exc: Exception) -> str:
    """Перший рядок повідомлення винятку - решта, зазвичай, службові підказки бібліотеки/сервера."""
    return str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
