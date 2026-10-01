from bisect import bisect_right
from datetime import date
from math import log1p
from typing import Final

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import ThresholdResolver

_UAH: Final = "UAH"
_KOPIYKY_PER_UAH: Final = 100


def log_amount(value_kop: int | None, currency: str | None) -> float | None:
    """Обчислює log1p очікуваної вартості у гривнях."""
    if value_kop is None or currency != _UAH:
        return None
    _check_amount(value_kop)
    return log1p(value_kop / _KOPIYKY_PER_UAH)


def amount_to_threshold_ratio(value_kop: int | None, threshold_kop: int | None, *, applicable: bool) -> float | None:
    """Обчислює відношення суми процедури до застосовного вартісного порога."""
    if value_kop is None:
        return None
    _check_amount(value_kop)
    if not applicable or threshold_kop is None or threshold_kop <= 0:
        return None
    return value_kop / threshold_kop


def threshold_period_id(reference_date: date, resolver: ThresholdResolver) -> int | None:
    """Повертає порядковий номер регуляторного періоду для заданої дати."""
    if resolver.floor_disclosure(reference_date) is None:
        return None
    return bisect_right(resolver.regime_boundaries(), reference_date)


def _check_amount(value_kop: int) -> None:
    """Перевіряє невід'ємність суми в копійках."""
    if value_kop < 0:
        raise SchemaError(f"context: сума в копійках має бути невід'ємною, отримано {value_kop}")
