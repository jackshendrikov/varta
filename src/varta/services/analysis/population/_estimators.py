from collections.abc import Sequence
from fractions import Fraction

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis._schema import require_columns as _require_columns
from varta.services.analysis.population._types import (
    _CAP_TOLERANCE,
    _POPULATION,
    UNIT_PROCEDURE,
    VARIANCE_CAPPED,
    VARIANCE_DESIGN,
    VARIANCE_LINEARIZED,
    Estimate,
)
from varta.services.analysis.verification import Z_95, wilson_interval
from varta.services.prozorro.sampling import STRATUM_KEYS


def stratified_proportion(
    sample: pl.DataFrame,
    weights: pl.DataFrame,
    *,
    success: str,
    label: str,
    unit: str = UNIT_PROCEDURE,
    strata: Sequence[str] = tuple(STRATUM_KEYS),
    z: float = Z_95,
) -> Estimate:
    """Обчислює стратифіковану частку з інтервалом Вілсона на ефективному обсязі вибірки."""
    keys = list(strata)
    _require_columns(sample, [*keys, success], "вибірка")

    aggregated = sample.group_by(keys).agg(pl.len().alias("n"), pl.col(success).cast(pl.Int64).sum().alias("successes"))
    joined = _join_weights(aggregated, weights, keys)

    populations: list[int] = joined.get_column(_POPULATION).to_list()
    sizes: list[int] = joined.get_column("n").to_list()
    successes: list[int] = joined.get_column("successes").to_list()
    covered = sum(populations)

    point = float(_weighted_mean(populations, sizes, successes, covered))
    variance = sum(
        (population / covered) ** 2 * (hits / size) * (1.0 - hits / size) / size
        for population, size, hits in zip(populations, sizes, successes, strict=True)
    )

    return _assemble(
        label=label,
        unit=unit,
        point=point,
        variance=variance,
        populations=populations,
        sizes=sizes,
        informative=sum(sizes),
        numerator=sum(successes),
        denominator=sum(sizes),
        frame_population=int(weights.get_column(_POPULATION).sum()),
        z=z,
    )


def stratified_ratio(
    sample: pl.DataFrame,
    weights: pl.DataFrame,
    *,
    numerator: str,
    denominator: str,
    label: str,
    unit: str = UNIT_PROCEDURE,
    strata: Sequence[str] = tuple(STRATUM_KEYS),
    z: float = Z_95,
) -> Estimate:
    """Обчислює стратифіковане відношення сум із лінеаризованою дисперсією залишків."""
    keys = list(strata)
    _require_columns(sample, [*keys, numerator, denominator], "вибірка")

    aggregated = sample.group_by(keys).agg(
        pl.len().alias("n"),
        pl.col(numerator).cast(pl.Int64).sum().alias("num"),
        pl.col(denominator).cast(pl.Int64).sum().alias("den"),
    )
    joined = _join_weights(aggregated, weights, keys)

    populations: list[int] = joined.get_column(_POPULATION).to_list()
    sizes: list[int] = joined.get_column("n").to_list()
    top_sums: list[int] = joined.get_column("num").to_list()
    bottom_sums: list[int] = joined.get_column("den").to_list()
    covered = sum(populations)

    top = _weighted_mean(populations, sizes, top_sums, covered)
    bottom = _weighted_mean(populations, sizes, bottom_sums, covered)
    if bottom == 0:
        raise SchemaError(f"{label}: зважений знаменник відношення дорівнює нулю - оцінювати нічого")
    point = float(top / bottom)

    variance = _ratio_variance(sample, keys, numerator, denominator, point, joined, covered, float(bottom))
    footprint_populations, footprint_sizes = _compute_domain_footprint(sample, keys, denominator, joined)

    return _assemble(
        label=label,
        unit=unit,
        point=point,
        variance=variance,
        populations=populations,
        sizes=sizes,
        footprint_populations=footprint_populations,
        footprint_sizes=footprint_sizes,
        informative=sum(footprint_sizes),
        numerator=sum(top_sums),
        denominator=sum(bottom_sums),
        frame_population=int(weights.get_column(_POPULATION).sum()),
        z=z,
    )


def _compute_domain_footprint(
    sample: pl.DataFrame, keys: list[str], denominator: str, joined: pl.DataFrame
) -> tuple[list[float], list[int]]:
    """Обчислює зважений обсяг генеральної сукупності та розміри страт для домену ненульового знаменника."""
    domain_sizes = sample.filter(pl.col(denominator) != 0).group_by(keys).agg(pl.len().alias("n_domain"))
    footprint = joined.join(domain_sizes, on=keys, how="inner").sort(keys)

    totals: list[int] = footprint.get_column(_POPULATION).to_list()
    domain_counts: list[int] = footprint.get_column("n_domain").to_list()
    sample_sizes: list[int] = footprint.get_column("n").to_list()

    footprint_populations = [
        float(total * hits) / size for total, hits, size in zip(totals, domain_counts, sample_sizes, strict=True)
    ]
    return footprint_populations, domain_counts


def _join_weights(aggregated: pl.DataFrame, weights: pl.DataFrame, keys: Sequence[str]) -> pl.DataFrame:
    """Приєднує генеральні ваги страт до агрегованих вибіркових підсумків."""
    key_list = list(keys)
    _require_columns(weights, [*key_list, _POPULATION], "ваги страт")

    joined = aggregated.join(weights, on=key_list, how="left").sort(key_list)
    orphans = joined.filter(pl.col(_POPULATION).is_null())
    if orphans.height:
        shown = orphans.select(key_list).head(3).rows()
        raise SchemaError(f"ваги страт: у каркасі немає {orphans.height} страт вибірки, напр. {shown}")
    return joined


def _weighted_mean(populations: Sequence[int], sizes: Sequence[int], sums: Sequence[int], covered: int) -> Fraction:
    """Обчислює точне раціональне зважене середнє за стратами."""
    return sum(
        (
            Fraction(population, covered) * Fraction(total, size)
            for population, size, total in zip(populations, sizes, sums, strict=True)
        ),
        Fraction(0),
    )


def _ratio_variance(
    sample: pl.DataFrame,
    keys: Sequence[str],
    numerator: str,
    denominator: str,
    point: float,
    joined: pl.DataFrame,
    covered: int,
    bottom: float,
) -> float:
    """Обчислює лінеаризовану дисперсію відношення за залишками в розрізі страт."""
    key_list = list(keys)
    residual = pl.col(numerator).cast(pl.Float64) - point * pl.col(denominator).cast(pl.Float64)
    spread = (
        sample.with_columns(residual.alias("_residual"))
        .group_by(key_list)
        .agg(pl.col("_residual").var(ddof=1).alias("_var"))
    )

    merged = joined.join(spread, on=key_list, how="left")
    total = 0.0
    for row in merged.iter_rows(named=True):
        stratum_var = float(row["_var"]) if row["_var"] is not None else 0.0
        weight = int(row[_POPULATION]) / covered
        total += weight * weight * stratum_var / int(row["n"])

    return total / (bottom * bottom)


def _assemble(
    *,
    label: str,
    unit: str,
    point: float,
    variance: float,
    populations: Sequence[int],
    sizes: Sequence[int],
    informative: int,
    numerator: int,
    denominator: int,
    frame_population: int,
    z: float,
    footprint_populations: Sequence[float] | None = None,
    footprint_sizes: Sequence[int] | None = None,
) -> Estimate:
    """Формує підсумковий об'єкт оцінки з розрахунком ефекту дизайну та інтервалу Вілсона."""
    fp_populations = (
        list(footprint_populations) if footprint_populations is not None else [float(v) for v in populations]
    )
    fp_sizes = list(footprint_sizes) if footprint_sizes is not None else list(sizes)
    covered = sum(fp_populations)

    design_n = 1.0 / sum(
        (population / covered) ** 2 / size for population, size in zip(fp_populations, fp_sizes, strict=True)
    )

    if variance <= 0.0:
        unbounded, source = design_n, VARIANCE_DESIGN
    else:
        unbounded = point * (1.0 - point) / variance
        # Відсікання дисперсії при виродженні страти без подій
        source = VARIANCE_LINEARIZED if unbounded <= informative * (1.0 + _CAP_TOLERANCE) else VARIANCE_CAPPED

    n_eff = min(unbounded, float(informative))
    low, high = wilson_interval(point * n_eff, n_eff, z)

    return Estimate(
        label=label,
        unit=unit,
        point=point,
        ci_low=low,
        ci_high=high,
        n=informative,
        sample_numerator=numerator,
        sample_denominator=denominator,
        n_eff=n_eff,
        n_eff_unbounded=unbounded,
        design_effect=informative / n_eff,
        strata=len(fp_populations),
        min_stratum_n=min(fp_sizes),
        population=int(round(covered)),
        frame_population=frame_population,
        variance=source,
    )
