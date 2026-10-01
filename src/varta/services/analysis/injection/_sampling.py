from collections import defaultdict
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import RESOLVABLE_CATEGORIES, ThresholdResolver
from varta.services.analysis.injection._carrier import _Stratum
from varta.services.analysis.injection._constants import (
    _BUYER_PREFIX,
    _CARRIER_SCHEMA,
    _INJECTED_CPV2,
    _INJECTED_CPV5,
    _MANDATORY,
    _PERCENT,
    _SUPPLIER_PREFIX,
    _UAH,
    MAX_GAP_DAYS,
    OVERSHOOT_PCT,
)
from varta.services.analysis.injection._math import shifted_amount, split_amount


def _split_strata(
    rng: np.random.Generator, resolver: ThresholdResolver, window: tuple[date, date], n_parts: int, cases: int
) -> tuple[_Stratum, ...]:
    """Генерує стратифіковані за порогами синтетичні серії патерну дроблення у межах часового вікна."""
    ladders: dict[date, dict[str, tuple[int, ...]]] = {}
    limit = (window[1] - window[0]).days
    rows: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    counts: defaultdict[int, int] = defaultdict(int)

    for index in range(cases):
        gaps = tuple(int(rng.integers(1, MAX_GAP_DAYS + 1)) for _ in range(n_parts - 1))
        span = sum(gaps)
        if span > limit:
            raise SchemaError(
                f"injection: вікно режиму {window[0]}..{window[1]} коротше за серію з {n_parts} частин ({span} днів)"
            )
        day = window[0] + timedelta(days=int(rng.integers(0, limit - span + 1)))
        overshoot = int(rng.integers(*OVERSHOOT_PCT))
        category, threshold = _pick_split_threshold(rng, resolver, day, ladders, overshoot=overshoot, n_parts=n_parts)

        counts[threshold] += 1
        stratum = rows[threshold]
        split_parts = split_amount(threshold * overshoot // _PERCENT, n_parts)
        for order, value in enumerate(split_parts):
            stratum.append(_injected_row(index, order, day, category, value))
            if order < len(gaps):
                day += timedelta(days=gaps[order])

    return tuple(
        _Stratum(threshold_kop=threshold, n_cases=counts[threshold], frame=pl.DataFrame(items, schema=_CARRIER_SCHEMA))
        for threshold, items in sorted(rows.items())
    )


def _shift_frame(
    rng: np.random.Generator, resolver: ThresholdResolver, window: tuple[date, date], delta_bp: int, cases: int
) -> pl.DataFrame:
    """Генерує набір синтетичних рядків із сумами, зсунутими на delta_bp під регуляторний поріг."""
    ladders: dict[date, dict[str, tuple[int, ...]]] = {}
    limit = (window[1] - window[0]).days
    rows: list[dict[str, Any]] = []

    for index in range(cases):
        day = window[0] + timedelta(days=int(rng.integers(0, limit + 1)))
        category, threshold = _pick_shift_threshold(rng, resolver, day, ladders, delta_bp=delta_bp)
        rows.append(_injected_row(index, 0, day, category, shifted_amount(threshold, delta_bp)))

    return pl.DataFrame(rows, schema=_CARRIER_SCHEMA)


def _pick_split_threshold(
    rng: np.random.Generator,
    resolver: ThresholdResolver,
    day: date,
    cache: dict[date, dict[str, tuple[int, ...]]],
    *,
    overshoot: int,
    n_parts: int,
) -> tuple[str, int]:
    """Обирає випадкову пару категорії та порога, для якої кожна частина серії підпадає під обов'язкове розкриття."""
    candidates = [
        (category, threshold)
        for category, ladder in _cached_ladders(resolver, day, cache).items()
        for threshold in ladder
        if _is_mandatory(resolver, day, category, (threshold * overshoot // _PERCENT) // n_parts)
    ]
    return _draw(rng, candidates, f"injection: на {day} немає порога, за якого {n_parts} частин лишаються mandatory")


def _pick_shift_threshold(
    rng: np.random.Generator,
    resolver: ThresholdResolver,
    day: date,
    cache: dict[date, dict[str, tuple[int, ...]]],
    *,
    delta_bp: int,
) -> tuple[str, int]:
    """Обирає випадкову пару категорії та порога, для якої зсунута сума підпадає під обов'язкове розкриття."""
    candidates = [
        (category, threshold)
        for category, ladder in _cached_ladders(resolver, day, cache).items()
        for threshold in ladder
        if _is_mandatory(resolver, day, category, shifted_amount(threshold, delta_bp))
    ]
    return _draw(rng, candidates, f"injection: на {day} немає порога, під яким сума лишається mandatory")


def _draw(rng: np.random.Generator, candidates: Sequence[tuple[str, int]], message: str) -> tuple[str, int]:
    """Виконує детерміновану рівномірну вибірку одного елемента із послідовності кандидатів."""
    if not candidates:
        raise SchemaError(message)
    return candidates[int(rng.integers(0, len(candidates)))]


def _is_mandatory(resolver: ThresholdResolver, day: date, category: str, amount_kop: int) -> bool:
    """Перевіряє належність суми до смуги обов'язкового розкриття інформації."""
    return resolver.band_disclosure(day, category, amount_kop) == _MANDATORY


def _cached_ladders(
    resolver: ThresholdResolver, day: date, cache: dict[date, dict[str, tuple[int, ...]]]
) -> dict[str, tuple[int, ...]]:
    """Повертає з кешу або обчислює словник драбин порогів за категоріями для зазначеної дати."""
    ladders = cache.get(day)
    if ladders is None:
        ladders = _category_ladders(resolver, day)
        cache[day] = ladders
    if not ladders:
        raise SchemaError(f"injection: на {day} жодна категорія не має досяжного порога")
    return ladders


def _category_ladders(resolver: ThresholdResolver, day: date) -> dict[str, tuple[int, ...]]:
    """Обчислює доступні ненульові пороги для всіх підтримуваних категорій на вказану дату."""
    ladders: dict[str, tuple[int, ...]] = {}
    salient = (0, *resolver.salient_thresholds(day))
    for category in sorted(RESOLVABLE_CATEGORIES):
        reachable = {
            band.amount_kop
            for amount in salient
            if (band := resolver.resolve(day, category, amount)) is not None and band.amount_kop > 0
        }
        if reachable:
            ladders[category] = tuple(sorted(reachable))
    return ladders


def _injected_row(index: int, order: int, day: date, category: str, value_kop: int) -> dict[str, Any]:
    """Формує словник синтетичного рядка зі схемою silver-шару."""
    return {
        "id": f"inj-{index:06d}-{order:02d}",
        "buyer_id": f"{_BUYER_PREFIX}{index:07d}",
        "supplier_id": f"{_SUPPLIER_PREFIX}{index:07d}",
        "cpv5": _INJECTED_CPV5,
        "cpv2": _INJECTED_CPV2,
        "currency": _UAH,
        "regime_date": day,
        "category": category,
        "tender_value_kop": value_kop,
        "year": day.year,
        "value_source": None,
        "n_lots": None,
        "value_vat_included": None,
        "threshold_ambiguous": False,
    }
