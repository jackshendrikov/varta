from collections.abc import Iterable, Sequence
from pathlib import Path

import polars as pl

from varta.core.exceptions import SchemaError


def missing_columns(present: Iterable[str], required: Sequence[str]) -> list[str]:
    """Повертає відсутні колонки в порядку required."""
    present_set = set(present)
    return [name for name in required if name not in present_set]


def require_columns(table: pl.DataFrame, columns: Sequence[str], source: str) -> None:
    """Перевіряє наявність обов'язкових колонок у вже завантаженому DataFrame."""
    missing = missing_columns(table.columns, columns)
    if missing:
        raise SchemaError(f"{source}: бракує колонок {', '.join(missing)}")


def check_parquet_schema(path: Path, columns: Sequence[str], source: str) -> None:
    """Перевіряє існування Parquet-файлу й наявність потрібних колонок, не читаючи самі дані."""
    if not path.exists():
        raise SchemaError(f"{source}: файл не знайдено - {path}")
    try:
        present = set(pl.scan_parquet(path).collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc
    missing = missing_columns(present, columns)
    if missing:
        raise SchemaError(f"{source}: бракує колонок {', '.join(missing)}")


def scan_parquet_with_columns(path: Path, columns: Sequence[str], source: str) -> pl.LazyFrame:
    """Перевіряє схему Parquet і повертає LazyFrame з потрібними колонками."""
    check_parquet_schema(path, columns, source)
    return pl.scan_parquet(path).select(columns)
