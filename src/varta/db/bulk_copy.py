import json
import time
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
from varta.core.error_text import brief_exception_or_type as _brief
from varta.core.exceptions import PipelineError, SchemaError
from varta.db._copy_schema import DIM_CPV, DIM_REGION, FACT_TENDER, CopyTable
from varta.db._models import BulkCopyReport
from varta.services.etl.contracts import GOLD_CONTRACT, validate_layer
from varta.services.etl.dimensions import dimension_coverage

__all__ = ["BulkCopyReport", "build_conninfo", "bulk_copy_gold"]

_DB_ERRORS: Final = (psycopg.Error, sqlalchemy.exc.SQLAlchemyError, alembic.util.exc.CommandError)

_JSONB_COLUMNS: Final[frozenset[str]] = frozenset({"indicators"})
_SCORE_SCALE: Final = Decimal("0.000000001")


def build_conninfo(db: DbSettings) -> str:
    """Формує рядок з'єднання psycopg з налаштувань бази даних."""
    return make_conninfo(
        host=db.host, port=str(db.port), dbname=db.db, user=db.user, password=db.password.get_secret_value()
    )


def bulk_copy_gold(conninfo: str, gold_dir: Path, alembic_cfg: Config, *, batch_size: int) -> BulkCopyReport:
    """Перевіряє gold-файли та завантажує їх у PostgreSQL через двійковий COPY."""
    # Повна перевірка mart_tender потрібна для глобальної унікальності tender_id; під час COPY читається фрагментами.
    mart_path = gold_dir / FACT_TENDER.file_name
    _validate_frame("mart_tender", mart_path)
    dim_cpv = _validated_frame(DIM_CPV.name, gold_dir / DIM_CPV.file_name)
    dim_region = _validated_frame(DIM_REGION.name, gold_dir / DIM_REGION.file_name)
    dimension_coverage(mart_path, dim_cpv, dim_region)

    started = time.perf_counter()
    try:
        with psycopg.connect(conninfo) as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('varta.product.publication'))")
            publication = conn.execute("SELECT to_regclass('dataset_publication')").fetchone()
            if publication is not None and publication[0] is not None:
                raise SchemaError("Версійна схема потребує load-product; legacy load не підтримує публікації")
            conn.execute("TRUNCATE fact_tender, dim_cpv, dim_region")
            fact_tender_started = time.perf_counter()
            fact_tender_rows = _copy_parquet_streaming(conn, FACT_TENDER, mart_path, batch_size=batch_size)
            fact_tender_copy_duration_s = time.perf_counter() - fact_tender_started
            _copy_dataframe(conn, DIM_CPV, dim_cpv, batch_size=batch_size)
            _copy_dataframe(conn, DIM_REGION, dim_region, batch_size=batch_size)
        copy_duration_s = time.perf_counter() - started

        # Повторне застосування ревізії 0002 не перебудовує наявні індекси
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
    """Читає Parquet-файл і повертає дані після перевірки за контрактом gold."""
    frame = pl.scan_parquet(path).collect()
    validate_layer(GOLD_CONTRACT[name], frame)
    return frame


def _validate_frame(name: str, path: Path) -> None:
    """Перевіряє Parquet-файл без збереження DataFrame."""
    _validated_frame(name, path)


def _copy_parquet_streaming(conn: psycopg.Connection[Any], table: CopyTable, path: Path, *, batch_size: int) -> int:
    """Копіює Parquet-файл фрагментами та повертає кількість записаних рядків."""
    column_list = ", ".join(table.columns)
    lazy = pl.scan_parquet(path).select(list(table.columns))
    total_rows = 0
    with conn.cursor() as cur, cur.copy(f"COPY {table.name} ({column_list}) FROM STDIN (FORMAT BINARY)") as copy:
        copy.set_types(table.pg_types)
        offset = 0
        while True:
            batch = lazy.slice(offset, batch_size).collect()
            if batch.height == 0:
                break
            for row in batch.iter_rows():
                copy.write_row(_adapt_row(table.columns, row))
            total_rows += batch.height
            offset += batch_size
    return total_rows


def _copy_dataframe(conn: psycopg.Connection[Any], table: CopyTable, frame: pl.DataFrame, *, batch_size: int) -> None:
    """Копіює перевірений DataFrame фрагментами через двійковий COPY."""
    column_list = ", ".join(table.columns)
    with conn.cursor() as cur, cur.copy(f"COPY {table.name} ({column_list}) FROM STDIN (FORMAT BINARY)") as copy:
        copy.set_types(table.pg_types)
        for batch in frame.select(list(table.columns)).iter_slices(n_rows=batch_size):
            for row in batch.iter_rows():
                copy.write_row(_adapt_row(table.columns, row))


def _adapt_row(columns: tuple[str, ...], row: tuple[Any, ...]) -> tuple[Any, ...]:
    """Готує значення рядка до двійкового COPY відповідно до порядку колонок."""
    return tuple(_adapt_value(column, value) for column, value in zip(columns, row, strict=True))


def _adapt_value(column: str, value: Any) -> Any:
    """Перетворює indicators і score_final на типи для COPY."""
    if value is None:
        return None
    if column in _JSONB_COLUMNS:
        return Jsonb(_parse_indicators(value))
    if column == "score_final":
        return Decimal(str(value)).quantize(_SCORE_SCALE)
    return value


def _parse_indicators(value: str) -> dict[str, Any]:
    """Розбирає indicators як JSON-об'єкт або викликає SchemaError."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"indicators: значення не є коректним JSON ({_brief(exc)})") from exc
    if not isinstance(parsed, dict):
        raise SchemaError(f"indicators: очікано JSON-об'єкт, отримано {type(parsed).__name__}")
    return parsed
