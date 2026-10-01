from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.domain.features import (
    FEATURES,
    RESERVED_CATEGORY_CODES,
    CategoryState,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
)

from ._constants import _emitted

__all__ = ["build_feature_coverage"]

_STATE_SHARES: Final[tuple[tuple[str, int], ...]] = tuple(
    (f"{state.name.lower()}_share", RESERVED_CATEGORY_CODES[state])
    for state in (CategoryState.UNKNOWN, CategoryState.NOT_ENRICHED, CategoryState.ABSENT)
)


def _coverage_exprs(names: Sequence[str]) -> list[pl.Expr]:
    """Генерує вирази агрегації часток пропусків та категорійних станів для списку ознак."""
    exprs: list[pl.Expr] = []
    for name in names:
        spec = FEATURES[name]
        col = pl.col(name)
        exprs.append(col.is_null().mean().alias(f"{name}|null_share"))
        if spec.dtype is FeatureDtype.CATEGORICAL:
            exprs.extend((col == code).mean().alias(f"{name}|{stat}") for stat, code in _STATE_SHARES)
        if spec.group is FeatureGroup.SUPPLIER_HISTORY:
            exprs.append(
                (pl.col("supplier_no_previous_history") == 1).mean().alias(f"{name}|no_previous_history_share")
            )
            exprs.append((pl.col("supplier_left_censored") == 1).mean().alias(f"{name}|left_censored_share"))
    return exprs


def _nest_shares(row: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any]:
    """Трансформує плаский рядок обчислених часток у вкладену структуру за ознаками."""
    features: dict[str, dict[str, float | None]] = {name: {} for name in names}
    for key, value in row.items():
        if "|" in key:
            feature, stat = key.split("|", 1)
            features[feature][stat] = None if value is None else float(value)
    return {"n_rows": int(row["__n"]), "features": features}


def _sliced_shares(frame: pl.LazyFrame, key: str, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Обчислює метрики покриття у розрізі значень вказаного поля групування."""
    grouped = (
        frame.group_by(key)
        .agg(*_coverage_exprs(names), pl.len().alias("__n"))
        .sort(key, nulls_last=True)
        .collect(engine="streaming")
    )
    return {
        "unknown" if row[key] is None else str(row[key]): _nest_shares(row, names)
        for row in grouped.iter_rows(named=True)
    }


def build_feature_coverage(
    indicators_path: Path, silver_path: Path, *, version: FeatureSetVersion, labeled_ids: Iterable[str] | None = None
) -> dict[str, Any]:
    """Обчислює частки пропусків та покриття нових ознак версії в різних розрізах."""
    baseline = frozenset(_emitted(FeatureSetVersion.V1))
    names = tuple(name for name in _emitted(version) if name not in baseline and not FEATURES[name].deferred)

    indicators = pl.scan_parquet(indicators_path).select("tender_id", *names)
    silver = pl.scan_parquet(silver_path).select(
        pl.col("id").alias("tender_id"),
        pl.col("regime_date").dt.year().alias("year"),
        pl.when(pl.col("enriched").fill_null(value=False))
        .then(pl.lit("enriched"))
        .otherwise(pl.lit("not_enriched"))
        .alias("enrichment"),
    )
    frame = indicators.join(silver, on="tender_id", how="left")

    has_labels = labeled_ids is not None
    if labeled_ids is not None:
        # pl.Series забезпечує пряму оптимізацію пошуку без зайвої реконверсії множин у списки.
        labeled_series = pl.Series("tender_id", list(labeled_ids), dtype=pl.String)
        frame = frame.with_columns(
            pl.when(pl.col("tender_id").is_in(labeled_series))
            .then(pl.lit("labeled"))
            .otherwise(pl.lit("unlabeled"))
            .alias("label_state")
        )

    overall = (
        frame.select(*_coverage_exprs(names), pl.len().alias("__n")).collect(engine="streaming").row(0, named=True)
    )

    return {
        "feature_set_version": version.value,
        "features": list(names),
        "overall": _nest_shares(overall, names),
        "by_year": _sliced_shares(frame, "year", names),
        "by_enrichment": _sliced_shares(frame, "enrichment", names),
        "by_label": _sliced_shares(frame, "label_state", names) if has_labels else None,
    }
