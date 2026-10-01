from collections.abc import Sequence
from datetime import date
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.indicators.temporal import TemporalRecord
from varta.domain.indicators.temporal import features as temporal_features
from varta.domain.thresholds import ThresholdRow

from ._constants import _DEFERRED, _FLOOR_CATEGORY, _GENERAL_BUYER, _SPAN_MAX_YEAR, _SPAN_MIN_YEAR

__all__ = ["_deferred_calendar_months", "_temporal_features"]

_TEMPORAL_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "tender_id": pl.String,
    "december_weight": pl.Float64,
    "q4_weight": pl.Float64,
    "days_to_award": pl.Float64,
    "supplier_age_days": pl.Float64,
    "is_cross_region": pl.Int8,
}


def _collect_temporal_records(
    silver: pl.DataFrame, floors: dict[date, str | None]
) -> tuple[list[TemporalRecord], int, int]:
    """Формує доменні записи TemporalRecord з валідацією діапазону років дати підписання."""
    records: list[TemporalRecord] = []
    out_of_span = 0
    signed = 0

    for row in silver.iter_rows(named=True):
        day = row["regime_date"]
        if day is None:
            continue

        award_date = row["contract_date_signed"]
        if award_date is not None:
            signed += 1
            # Дати поза каркасом 2022-2025 є невалідними та виключаються з бази розрахунку.
            if not _SPAN_MIN_YEAR <= award_date.year <= _SPAN_MAX_YEAR:
                out_of_span += 1
                award_date = None

        records.append(
            TemporalRecord(
                tender_id=row["id"],
                buyer_id=row["buyer_id"] or "",
                supplier_id=row["supplier_id"],
                regime_date=day,
                award_date=award_date,
                floor_disclosure=floors.get(day),
                buyer_region=row["procuring_entity_region"],
                supplier_region=row["supplier_region"],
            )
        )

    return records, out_of_span, signed


def _build_temporal_frame(features: Sequence[Any]) -> pl.DataFrame:
    """Пакує розраховані доменні індикатори у типізований Polars DataFrame."""
    tender_ids: list[str] = []
    december: list[float | None] = []
    q4: list[float | None] = []
    days_to_award: list[int | None] = []
    supplier_age: list[int | None] = []
    cross_region: list[int | None] = []

    for item in features:
        tender_ids.append(item.tender_id)
        december.append(item.december_weight)
        q4.append(item.q4_weight)
        days_to_award.append(item.days_to_award)
        supplier_age.append(item.supplier_age_days)
        cross_region.append(None if item.is_cross_region is None else int(item.is_cross_region))

    return pl.DataFrame(
        {
            "tender_id": tender_ids,
            "december_weight": december,
            "q4_weight": q4,
            "days_to_award": days_to_award,
            "supplier_age_days": supplier_age,
            "is_cross_region": cross_region,
        },
        schema=_TEMPORAL_SCHEMA,
    )


def _temporal_features(
    silver: pl.DataFrame, floors: dict[date, str | None], blackout_months: set[tuple[int, int]]
) -> tuple[pl.DataFrame, int, int]:
    """Обчислює часові й просторові ознаки за повною історією закупівель."""
    records, out_of_span, signed = _collect_temporal_records(silver, floors)
    features = temporal_features(records, blackout_months=blackout_months)
    del records

    temporal_df = _build_temporal_frame(features)
    del features

    return temporal_df, out_of_span, signed


def _deferred_calendar_months(rows: Sequence[ThresholdRow]) -> set[tuple[int, int]]:
    """Повертає множину пар (рік, місяць) для вікна регуляторного режиму deferred."""
    months: set[tuple[int, int]] = set()
    for row in rows:
        if row.category != _FLOOR_CATEGORY or row.buyer_kind != _GENERAL_BUYER or row.disclosure != _DEFERRED:
            continue
        if row.valid_to is None:
            raise SchemaError("thresholds: рядок disclosure=deferred без valid_to - межу вікна не визначено")
        months |= _months_between(row.valid_from, row.valid_to)
    return months


def _months_between(start: date, end: date) -> set[tuple[int, int]]:
    """Генерує множину пар (рік, місяць) у хронологічному діапазоні включно з кінцями."""
    months: set[tuple[int, int]] = set()
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.add((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months
