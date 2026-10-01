from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from statistics import median
from typing import Final

from varta.core.exceptions import SchemaError
from varta.domain.enums import DisclosureRegime

type MonthKey = tuple[str, int, int]
type YearMonth = tuple[int, int]

_DECEMBER: Final = 12
_Q4_MONTHS: Final = frozenset({10, 11, 12})
_DEFERRED: Final = DisclosureRegime.DEFERRED.value
_NO_DATES: Final[tuple[date, ...]] = ()


@dataclass(slots=True, frozen=True)
class TemporalRecord:
    """Зберігає часові та контрагентські атрибути процедури закупівлі."""

    tender_id: str
    buyer_id: str
    supplier_id: str | None
    regime_date: date
    award_date: date | None
    floor_disclosure: str | None
    buyer_region: str | None
    supplier_region: str | None


@dataclass(slots=True, frozen=True)
class TemporalFeatures:
    """Містить обчислені часові ознаки для одного тендера."""

    tender_id: str
    december_weight: float | None
    q4_weight: float | None
    days_to_award: int | None
    supplier_age_days: int | None
    is_cross_region: bool | None


def anomaly_weight(monthly_counts: Sequence[int]) -> float:
    """Обчислює аномальність поточного місяця відносно медіани попередніх періодів."""
    if not monthly_counts:
        raise SchemaError("temporal: аномальність місяця не визначена для порожньої послідовності лічильників")
    baseline = median(monthly_counts)
    current = monthly_counts[-1]
    # Адитивне згладжування знаменника запобігає діленню на нуль за нульової медіани
    return max(0.0, (current - baseline) / (baseline + 1))


def features(
    records: Iterable[TemporalRecord], *, blackout_months: set[YearMonth] | frozenset[YearMonth] | None = None
) -> list[TemporalFeatures]:
    """Генерує часові ознаки для вхідної послідовності процедур закупівлі."""
    rows = list(records)
    blackout = frozenset(blackout_months) if blackout_months else frozenset()

    monthly: dict[MonthKey, list[date]] = {}
    deferred_months: set[MonthKey] = set()
    buyer_first_seen: dict[str, date] = {}
    first_seen: dict[str, date] = {}

    for row in rows:
        if row.buyer_id:
            key: MonthKey = (row.buyer_id, row.regime_date.year, row.regime_date.month)
            if row.floor_disclosure == _DEFERRED:
                deferred_months.add(key)
            else:
                monthly.setdefault(key, []).append(row.regime_date)

            known_buyer = buyer_first_seen.get(row.buyer_id)
            if known_buyer is None or row.regime_date < known_buyer:
                buyer_first_seen[row.buyer_id] = row.regime_date

        # Рядок без award_date у кандидати не входить: датувати першу появу на цій осі нема чим
        if row.supplier_id and row.award_date is not None:
            known_supplier = first_seen.get(row.supplier_id)
            if known_supplier is None or row.award_date < known_supplier:
                first_seen[row.supplier_id] = row.award_date

    for dates in monthly.values():
        dates.sort()
    return [_row_features(row, monthly, deferred_months, blackout, buyer_first_seen, first_seen) for row in rows]


def _row_features(
    row: TemporalRecord,
    monthly: Mapping[MonthKey, Sequence[date]],
    deferred_months: set[MonthKey],
    blackout_months: frozenset[YearMonth],
    buyer_first_seen: Mapping[str, date],
    first_seen: Mapping[str, date],
) -> TemporalFeatures:
    """Формує набір часових ознак для окремого запису."""
    december_weight, q4_weight = _month_weights(row, monthly, deferred_months, blackout_months, buyer_first_seen)
    # Зберігає від'ємне значення days_to_award як індикатор дефекту вхідних даних
    days_to_award = None if row.award_date is None else (row.award_date - row.regime_date).days
    supplier_age_days = (
        (row.award_date - first_seen[row.supplier_id]).days if row.supplier_id and row.award_date is not None else None
    )

    return TemporalFeatures(
        tender_id=row.tender_id,
        december_weight=december_weight,
        q4_weight=q4_weight,
        days_to_award=days_to_award,
        supplier_age_days=supplier_age_days,
        is_cross_region=_cross_region(row.buyer_region, row.supplier_region),
    )


def _month_weights(
    row: TemporalRecord,
    monthly: Mapping[MonthKey, Sequence[date]],
    deferred_months: set[MonthKey],
    blackout_months: frozenset[YearMonth],
    buyer_first_seen: Mapping[str, date],
) -> tuple[float | None, float | None]:
    """Обчислює ваги активності за грудень та четвертий квартал."""
    if not row.buyer_id or row.floor_disclosure == _DEFERRED:
        return None, None

    year, month = row.regime_date.year, row.regime_date.month
    if (year, month) in blackout_months:
        return None, None

    first_seen = buyer_first_seen[row.buyer_id]

    # Використовує вікно 1..M для унеможливлення витоку даних з майбутніх періодів
    counts = [
        count
        for index in range(1, month)
        if (count := _baseline(row.buyer_id, year, index, monthly, deferred_months, blackout_months, first_seen))
        is not None
    ]

    # Враховує події лише до дати поточного рядка включно
    current_month_dates = monthly.get((row.buyer_id, year, month), _NO_DATES)
    counts.append(bisect_right(current_month_dates, row.regime_date))

    weight = anomaly_weight(counts)
    return (weight if month == _DECEMBER else 0.0, weight if month in _Q4_MONTHS else 0.0)


def _baseline(
    buyer_id: str,
    year: int,
    month: int,
    monthly: Mapping[MonthKey, Sequence[date]],
    deferred_months: set[MonthKey],
    blackout_months: frozenset[YearMonth],
    buyer_first_seen: date,
) -> int | None:
    """Повертає базову кількість процедур замовника за вказаний місяць або None."""
    if date(year, month, 1) < buyer_first_seen.replace(day=1):
        return None

    key: MonthKey = (buyer_id, year, month)
    if key in deferred_months or (year, month) in blackout_months:
        return None

    dates = monthly.get(key)
    return len(dates) if dates else 0


def _cross_region(buyer_region: str | None, supplier_region: str | None) -> bool | None:
    """Визначає, чи відрізняються регіони замовника та постачальника."""
    if buyer_region is None or supplier_region is None:
        return None
    return buyer_region != supplier_region
