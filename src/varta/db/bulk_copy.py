import json
import time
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
# score_final у Parquet - Float64 (контракт має ловити значення поза діапазоном [0;1] до запису),
# перед COPY переводиться у Decimal з округленням до масштабу колонки NUMERIC(10,9)
_SCORE_SCALE: Final = Decimal("0.000000001")

_MART_TENDER_FILE: Final = "mart_tender.parquet"
_DIM_CPV_FILE: Final = "dim_cpv.parquet"
_DIM_REGION_FILE: Final = "dim_region.parquet"


@dataclass(slots=True, frozen=True)
class BulkCopyReport:
    """Підсумок завантаження gold -> Postgres: рядки по таблицях, час COPY/індексів/ANALYZE окремо (CORE-8)."""

    fact_tender_rows: int
    dim_cpv_rows: int
    dim_region_rows: int
    fact_tender_copy_duration_s: float
    copy_duration_s: float
    index_duration_s: float
    analyze_duration_s: float
    total_duration_s: float

    @property
    def rows_per_second(self) -> float:
        """COPY-пропускна здатність: рядки fact_tender за секунду ЛИШЕ його власного COPY.

        Не copy_duration_s (той рахує ще й TRUNCATE трьох таблиць і COPY dim_cpv/dim_region) -
        для мільйонів рядків fact_tender ця різниця мала, але робити її неточною тут нема сенсу.
        """
        return self.fact_tender_rows / self.fact_tender_copy_duration_s if self.fact_tender_copy_duration_s > 0 else 0.0

    def as_metrics(self) -> dict[str, Any]:
        """Метрики у форматі reports/metrics/load.json."""
        return {
            "fact_tender_rows": self.fact_tender_rows,
            "dim_cpv_rows": self.dim_cpv_rows,
            "dim_region_rows": self.dim_region_rows,
            "fact_tender_copy_duration_s": self.fact_tender_copy_duration_s,
            "copy_duration_s": self.copy_duration_s,
            "index_duration_s": self.index_duration_s,
            "analyze_duration_s": self.analyze_duration_s,
            "total_duration_s": self.total_duration_s,
            "rows_per_second": self.rows_per_second,
        }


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
    # fact_tender (12,9М рядків) не тримається у пам'яті цілим на час COPY - лише на час перевірки
    # контракту (унікальність tender_id - глобальна властивість, без повного проходу не перевірити),
    # фрейм звільняється одразу після validate_layer. dim_cpv/dim_region - тривіального розміру,
    # тримати їх у пам'яті цілими безпечно.
    mart_path = gold_dir / _MART_TENDER_FILE
    _validate_frame("mart_tender", mart_path)
    dim_cpv = _validated_frame("dim_cpv", gold_dir / _DIM_CPV_FILE)
    dim_region = _validated_frame("dim_region", gold_dir / _DIM_REGION_FILE)

    started = time.perf_counter()
    try:
        with psycopg.connect(conninfo) as conn:
            conn.execute("TRUNCATE fact_tender, dim_cpv, dim_region")
            fact_tender_started = time.perf_counter()
            fact_tender_rows = _copy_parquet_streaming(
                conn, "fact_tender", _FACT_TENDER_COLUMNS, _FACT_TENDER_TYPES, mart_path, batch_size=batch_size
            )
            fact_tender_copy_duration_s = time.perf_counter() - fact_tender_started
            _copy_dataframe(conn, "dim_cpv", _DIM_CPV_COLUMNS, _DIM_CPV_TYPES, dim_cpv, batch_size=batch_size)
            _copy_dataframe(
                conn, "dim_region", _DIM_REGION_COLUMNS, _DIM_REGION_TYPES, dim_region, batch_size=batch_size
            )
        copy_duration_s = time.perf_counter() - started

        # DDL міграції - окреме з'єднання Alembic. upgrade до вже застосованої ревізії - no-op
        # (звідси й ідемпотентність повторного виклику bulk_copy_gold): у штатному порядку
        # (just migrate -> just load) індекси 0002 уже існують до COPY, і index_duration_s тут
        # близький до нуля - реальний час їхньої побудови відбувся раніше, під час just migrate,
        # а не в цьому прогоні. Ненульовим це число стає лише коли bulk_copy_gold - перший виклик
        # на щойно мігрованій до 0001 (без індексів) базі.
        index_started = time.perf_counter()
        command.upgrade(alembic_cfg, "0002")
        index_duration_s = time.perf_counter() - index_started

        analyze_started = time.perf_counter()
        with psycopg.connect(conninfo, autocommit=True) as conn:
            conn.execute("ANALYZE fact_tender")
            conn.execute("ANALYZE dim_cpv")
            conn.execute("ANALYZE dim_region")
        analyze_duration_s = time.perf_counter() - analyze_started
    except _DB_ERRORS as exc:
        # Сирі psycopg/SQLAlchemy/Alembic винятки назовні не йдуть (CLAUDE.md §4) - CLI ловить лише VartaError
        raise PipelineError(f"Завантаження gold у Postgres не вдалося: {_brief(exc)}") from exc

    return BulkCopyReport(
        fact_tender_rows=fact_tender_rows,
        dim_cpv_rows=dim_cpv.height,
        dim_region_rows=dim_region.height,
        fact_tender_copy_duration_s=fact_tender_copy_duration_s,
        copy_duration_s=copy_duration_s,
        index_duration_s=index_duration_s,
        analyze_duration_s=analyze_duration_s,
        total_duration_s=copy_duration_s + index_duration_s + analyze_duration_s,
    )


def _validated_frame(name: str, path: Path) -> pl.DataFrame:
    """Читає одну gold-фікстуру повністю й одразу перевіряє за GOLD_CONTRACT - провал зупиняє до TRUNCATE."""
    frame = pl.scan_parquet(path).collect()
    validate_layer(GOLD_CONTRACT[name], frame)
    return frame


def _validate_frame(name: str, path: Path) -> None:
    """Те саме, що _validated_frame, але не повертає фрейм - викликач не тримає велику таблицю в пам'яті."""
    _validated_frame(name, path)


def _copy_parquet_streaming(
    conn: psycopg.Connection[Any],
    table: str,
    columns: tuple[str, ...],
    pg_types: tuple[str, ...],
    path: Path,
    *,
    batch_size: int,
) -> int:
    """COPY напряму з Parquet батчами зі стрімінгом з диска - для fact_tender (мільйони рядків),

    де тримати весь файл в оперативній пам'яті одночасно з COPY неможливо на обмеженій RAM. Кожен
    зріз читається окремим `.slice().collect()` і звільняється одразу після запису в COPY-потік.
    """
    column_list = ", ".join(columns)
    lazy = pl.scan_parquet(path).select(list(columns))
    total_rows = 0
    with conn.cursor() as cur, cur.copy(f"COPY {table} ({column_list}) FROM STDIN (FORMAT BINARY)") as copy:
        copy.set_types(pg_types)
        offset = 0
        while True:
            batch = lazy.slice(offset, batch_size).collect()
            if batch.height == 0:
                break
            for row in batch.iter_rows():
                copy.write_row(_adapt_row(columns, row))
            total_rows += batch.height
            offset += batch_size
    return total_rows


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
        # Float64 -> Decimal з масштабом NUMERIC(10,9); значення поза діапазоном тут уже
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
