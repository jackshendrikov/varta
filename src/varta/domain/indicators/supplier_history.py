from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise

from varta.core.exceptions import SchemaError
from varta.domain.enums import DisclosureRegime
from varta.domain.thresholds import TIER0_AMBIGUOUS_WINDOW, ThresholdResolver

_DEFERRED = DisclosureRegime.DEFERRED.value


@dataclass(slots=True, frozen=True)
class SupplierObservation:
    """Атрибути спостереження появи постачальника в системі."""

    tender_id: str
    supplier_id: str
    retrospective_reference_date: date


@dataclass(slots=True, frozen=True)
class SupplierHistoryFeatures:
    """Ознаки спостереженої передісторії постачальника на дату процедури."""

    tender_id: str
    observed_age_days: int | None
    support: int
    left_censored: bool
    no_previous_history: bool


def observed_history(
    observations: Iterable[SupplierObservation], *, left_censor_window: tuple[date, date]
) -> list[SupplierHistoryFeatures]:
    """Обчислює ознаки спостереженої передісторії постачальників для кожного спостереження."""
    _check_window(left_censor_window)
    rows = list(observations)
    seen: dict[str, list[date]] = {}
    for row in rows:
        if not row.supplier_id:
            raise SchemaError("supplier_history: код постачальника обов'язковий - порожній злив би історії різних осіб")
        seen.setdefault(row.supplier_id, []).append(row.retrospective_reference_date)
    for dates in seen.values():
        dates.sort()
    return [_row_features(row, seen, left_censor_window) for row in rows]


def left_censor_window(resolver: ThresholdResolver) -> tuple[date, date]:
    """Визначає межі вікна лівого цензурування на основі періодів відкладеного розкриття."""
    start = TIER0_AMBIGUOUS_WINDOW[0]
    end = start
    for current, following in pairwise((start, *resolver.regime_boundaries())):
        if resolver.floor_disclosure(current) == _DEFERRED:
            end = max(end, following - timedelta(days=1))
    return start, end


def _row_features(
    row: SupplierObservation, seen: Mapping[str, Sequence[date]], window: tuple[date, date]
) -> SupplierHistoryFeatures:
    """Обчислює ознаки передісторії для одного спостереження постачальника."""
    dates = seen[row.supplier_id]
    # Ліва вставка виключає події того самого дня з ретроспективної історії.
    support = bisect_left(dates, row.retrospective_reference_date)
    first_seen = dates[0] if support else None
    return SupplierHistoryFeatures(
        tender_id=row.tender_id,
        observed_age_days=None if first_seen is None else (row.retrospective_reference_date - first_seen).days,
        support=support,
        left_censored=_in_window(first_seen or row.retrospective_reference_date, window),
        no_previous_history=support == 0,
    )


def _in_window(day: date, window: tuple[date, date]) -> bool:
    """Перевіряє входження дати у закритий діапазон вікна цензурування."""
    return window[0] <= day <= window[1]


def _check_window(window: tuple[date, date]) -> None:
    """Перевіряє хронологічну послідовність меж вікна цензурування."""
    if window[0] > window[1]:
        raise SchemaError(f"supplier_history: вікно цензурування {window[0]}..{window[1]} має від'ємну тривалість")
