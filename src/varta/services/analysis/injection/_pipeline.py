import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.injection._carrier import _Carrier, _carrier_rows
from varta.services.analysis.injection._constants import (
    _CPV5_LENGTH,
    _ITEM_COLUMNS,
    _ITEMS_SOURCE,
    _PERCENT,
    _PRICE_NOTE,
    _SHIFT_NOTE,
    _SPLITTING_NOTE,
    CARRIER_ROWS,
    CASES_PER_LEVEL,
    MIN_GROUP_ITEMS,
    PRICE_MARKUPS_PCT,
    SEEDS,
    SHIFT_DELTAS_BP,
    SPLIT_PARTS,
    Z_MAD_LIMIT,
)
from varta.services.analysis.injection._math import marked_up_amount, modified_z_score, robust_center, robust_dispersion
from varta.services.analysis.injection._sampling import _shift_frame, _split_strata
from varta.services.analysis.injection._types import (
    InjectionArtifact,
    PatternCurve,
    PriceGroup,
    PricePool,
    RecallPoint,
    ThresholdRecall,
)
from varta.services.analysis.scope import _scan
from varta.services.etl.external import PlaceholderRule


def compute_injection(
    silver_path: Path,
    items_path: Path,
    resolver: ThresholdResolver,
    sql_path: Path,
    placeholders: Sequence[PlaceholderRule],
    *,
    carrier_rows: int = CARRIER_ROWS,
    cases_per_level: int = CASES_PER_LEVEL,
    seeds: Sequence[int] = SEEDS,
) -> InjectionArtifact:
    """Вимірює емпіричну повноту виявлення синтетичних патернів на вибірці silver-шару."""
    pool = _price_pool(items_path)
    frame = _carrier_rows(silver_path, carrier_rows)
    with TemporaryDirectory() as tmp_dir:
        carrier = _Carrier(frame, Path(tmp_dir), resolver, sql_path, placeholders)
        curves = (
            _splitting_curve(carrier, resolver, cases_per_level, seeds),
            _shift_curve(carrier, resolver, cases_per_level, seeds),
            _price_curve(pool, cases_per_level, seeds),
        )
        window = carrier.window
        rows = carrier.rows
    return InjectionArtifact(
        carrier_source=str(silver_path),
        carrier_rows=rows,
        window=window,
        cases_per_level=cases_per_level,
        seeds=tuple(seeds),
        pool=pool,
        curves=curves,
    )


def _splitting_curve(carrier: _Carrier, resolver: ThresholdResolver, cases: int, seeds: Sequence[int]) -> PatternCurve:
    """Формує криву повноти детектора дроблення сум за кількістю частин договору."""
    points = tuple(_splitting_point(carrier, resolver, n_parts, cases, seeds) for n_parts in SPLIT_PARTS)
    return PatternCurve(
        pattern="splitting",
        intensity_unit="кількість частин серії",
        detector="groups_crossing_threshold (compute_splitting)",
        note=_SPLITTING_NOTE,
        points=points,
    )


def _splitting_point(
    carrier: _Carrier, resolver: ThresholdResolver, n_parts: int, cases: int, seeds: Sequence[int]
) -> RecallPoint:
    """Обчислює метрики виявлення дроблення для заданої кількості частин за набором випадкових зерен."""
    detected_by_seed: list[int] = []
    cases_by_threshold: defaultdict[int, int] = defaultdict(int)
    hits_by_threshold: defaultdict[int, int] = defaultdict(int)

    for seed in seeds:
        found = 0
        rng = np.random.default_rng(seed)
        for stratum in _split_strata(rng, resolver, carrier.window, n_parts, cases):
            hits = carrier.splitting_detected(stratum.frame)
            found += hits
            t_kop = stratum.threshold_kop
            cases_by_threshold[t_kop] += stratum.n_cases
            hits_by_threshold[t_kop] += hits
        detected_by_seed.append(found)

    by_threshold = tuple(
        ThresholdRecall(threshold_kop=threshold, n_cases=count, detected=hits_by_threshold[threshold])
        for threshold, count in sorted(cases_by_threshold.items())
    )

    return RecallPoint(
        intensity=float(n_parts), n_cases=cases, detected_by_seed=tuple(detected_by_seed), by_threshold=by_threshold
    )


def _shift_curve(carrier: _Carrier, resolver: ThresholdResolver, cases: int, seeds: Sequence[int]) -> PatternCurve:
    """Формує криву повноти детектора зсуву сум під поріг за сіткою базисних пунктів."""
    points = tuple(
        RecallPoint(
            intensity=delta_bp / _PERCENT,
            n_cases=cases,
            detected_by_seed=tuple(
                carrier.shift_detected(
                    _shift_frame(np.random.default_rng(seed), resolver, carrier.window, delta_bp, cases)
                )
                for seed in seeds
            ),
        )
        for delta_bp in SHIFT_DELTAS_BP
    )
    return PatternCurve(
        pattern="threshold_shift",
        intensity_unit="зсув під поріг, %",
        detector="in_band_1pct_rows (compute_bunching)",
        note=_SHIFT_NOTE,
        points=points,
    )


def _price_curve(pool: PricePool, cases: int, seeds: Sequence[int]) -> PatternCurve:
    """Формує криву повноти виявлення завищення одиничних цін за сіткою відсоткових націнок."""
    points = tuple(
        RecallPoint(
            intensity=float(markup_pct),
            n_cases=cases,
            detected_by_seed=tuple(
                _price_detected(pool.groups, np.random.default_rng(seed), markup_pct, cases) for seed in seeds
            ),
        )
        for markup_pct in PRICE_MARKUPS_PCT
    )
    return PatternCurve(
        pattern="price_markup",
        intensity_unit="завищення ціни, %",
        detector=f"|z_MAD| > {Z_MAD_LIMIT:g} на логарифмі одиничної ціни в межах cpv5",
        note=_PRICE_NOTE,
        points=points,
    )


def _price_pool(items_path: Path) -> PricePool:
    """Формує валідні для ін'єкції групи цін cpv5 із розрахунком їхніх медіан та відхилень."""
    frame = _scan(items_path, _ITEM_COLUMNS, _ITEMS_SOURCE).collect()
    priced = frame.filter(
        pl.col("classification_id").is_not_null()
        & pl.col("unit_value_amount_kop").is_not_null()
        & (pl.col("unit_value_amount_kop") > 0)
        & (pl.col("quantity").cast(pl.Float64, strict=False) > 0)
    ).with_columns(pl.col("classification_id").str.slice(0, _CPV5_LENGTH).alias("cpv5"))

    grouped = priced.group_by("cpv5").agg(pl.col("unit_value_amount_kop").sort().alias("prices")).sort("cpv5")
    groups: list[PriceGroup] = []
    zero_dispersion = 0

    for row in grouped.iter_rows(named=True):
        prices = [int(value) for value in row["prices"]]
        if len(prices) < MIN_GROUP_ITEMS:
            continue
        logs = tuple(math.log(value) for value in prices)
        dispersion = robust_dispersion(logs)
        # Виключає групи з MAD <= 0, оскільки z-score стає невизначеним
        if dispersion <= 0.0:
            zero_dispersion += 1
            continue
        groups.append(
            PriceGroup(
                cpv5=str(row["cpv5"]), log_prices=logs, median_kop=prices[(len(prices) - 1) // 2], dispersion=dispersion
            )
        )

    if not groups:
        raise SchemaError(
            f"{_ITEMS_SOURCE}: жодна група cpv5 не має {MIN_GROUP_ITEMS}+ одиничних цін із ненульовим розкидом"
        )
    return PricePool(
        groups=tuple(groups),
        items_total=frame.height,
        items_with_unit_price=priced.height,
        groups_total=grouped.height,
        groups_zero_dispersion=zero_dispersion,
    )


def _price_detected(groups: Sequence[PriceGroup], rng: np.random.Generator, markup_pct: int, cases: int) -> int:
    """Обчислює кількість виявлених завищених цін при індивідуальному забрудненні груп."""
    detected = 0
    n_groups = len(groups)
    for _ in range(cases):
        group = groups[int(rng.integers(0, n_groups))]
        value = math.log(marked_up_amount(group.median_kop, markup_pct))
        contaminated = (*group.log_prices, value)
        score = modified_z_score(value, robust_center(contaminated), robust_dispersion(contaminated))
        detected += int(score is not None and abs(score) > Z_MAD_LIMIT)
    return detected
