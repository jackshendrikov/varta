from collections.abc import Sequence
from datetime import date
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis._schema import missing_columns

_UAH: Final = "UAH"
_MIXED: Final = "mixed"
_UNCOVERED: Final = "uncovered"


def _require_columns(frame: pl.DataFrame, columns: Sequence[str], context: str = "coverage") -> None:
    """Перевіряє наявність обов'язкових колонок каркаса."""
    missing = missing_columns(frame.columns, columns)
    if missing:
        raise SchemaError(f"{context}: у каркасі бракує колонок {', '.join(missing)}")


def _label(disclosure: str | None) -> str:
    """Повертає дату поза покриттям довідника - це відмова резолвера, а не відсутній режим."""
    return _UNCOVERED if disclosure is None else disclosure


def _month_key(value: date) -> str:
    """Повертає ключ місяця у форматі YYYY-MM."""
    return f"{value.year:04d}-{value.month:02d}"


def _optional_float(value: Any) -> float | None:
    """Перетворює агрегат Polars на float без втрати null."""
    return None if value is None else float(value)
