import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.stats import kendalltau, rankdata

from varta.core.exceptions import SchemaError
from varta.domain.indicators.supplier_history import left_censor_window
from varta.domain.indicators.watchlist import RuleState, assess
from varta.domain.scoring.support import (
    SUPPORT_MODEL_ID,
    ModelSupport,
    ScoreUnavailableReason,
    score_unavailable_reason,
)
from varta.domain.scoring.support_artifact import SupportArtifact
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.external_validity import compute_external_validity
from varta.services.analysis.indicator_watchlist_validation import read_monitoring_labels
from varta.services.analysis.scoring import _file_sha256
from varta.services.analysis.support_scorer import load_support_artifact
from varta.services.analysis.support_sensitivity import (
    SENSITIVITY_BASE_COLUMNS,
    compute_support_sensitivity,
    replay_identity,
)
from varta.services.analysis.support_validation_inputs import (
    ORIGINAL_SUFFIX,
    UNRESTORABLE_COLUMN,
    prepare_support_inputs,
    read_scored_inputs,
    restoration_report,
)
from varta.services.etl.external import load_threshold_rows

__all__ = ["SupportValidationInputs", "compute_support_validation", "decompose_unavailable", "rank_agreement"]

_RULES: Final = ("I1", "I2", "I3", "I4")
_RANK_NAMES: Final = (*_RULES, "log_amount")
_RULE_INPUTS: Final = (
    "series_sum_crosses_threshold",
    "in_salient_band_1pct",
    "buyer_hhi_window",
    "buyer_history_support_365d",
    "pair_prior_count_365d",
)
_REQUIRED: Final = ("tender_value_kop", "currency", "disclosure")
_PERCENTILES: Final = (2.5, 97.5)
_MIN_PAIRS: Final = 2


def _rank_correlations(score: npt.NDArray[np.float64], values: npt.NDArray[np.float64]) -> tuple[float, float] | None:
    """Спірмен і тау-b Кендалла; для ознаки 0/1 тау-b виводиться з U-статистики, що дає те саме за O(n log n)."""
    n = score.size
    if n < _MIN_PAIRS or np.ptp(score) == 0.0 or np.ptp(values) == 0.0:
        return None
    ranks = rankdata(score)
    if bool(np.isin(values, (0.0, 1.0)).all()):
        ones = values == 1.0
        n1 = float(np.count_nonzero(ones))
        n0 = n - n1
        _, counts = np.unique(score, return_counts=True)
        tied = float((counts * (counts - 1)).sum()) / 2
        u = float(ranks[ones].sum()) - n1 * (n1 + 1) / 2
        kendall = (2 * u - n1 * n0) / math.sqrt(n1 * n0 * (n * (n - 1) / 2 - tied))
        return float(np.corrcoef(ranks, values)[0, 1]), kendall
    return float(np.corrcoef(ranks, rankdata(values))[0, 1]), float(kendalltau(score, values).statistic)


def _interval(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    low, high = np.percentile(np.asarray(values, dtype=np.float64), _PERCENTILES)
    return {"low": float(low), "high": float(high)}


def _cluster_bootstrap(
    score: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    clusters: npt.NDArray[np.int64],
    *,
    random_state: int,
    repeats: int,
) -> dict[str, Any]:
    """Перцентильний ДІ ресемплом замовників цілком: процедури одного замовника корельовані."""
    n_clusters = int(clusters.max()) + 1 if clusters.size else 0
    if n_clusters < 2:
        return {
            "spearman": None,
            "kendall_tau_b": None,
            "n_bootstrap": 0,
            "n_clusters": n_clusters,
            "status": "insufficient_buyer_clusters",
        }
    rng = np.random.default_rng(random_state)
    rows = np.arange(score.size)
    spearman: list[float] = []
    kendall: list[float] = []
    for _ in range(repeats if n_clusters else 0):
        weights = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)[clusters]
        index = np.repeat(rows, weights)
        pair = _rank_correlations(score[index], values[index])
        if pair is not None:
            spearman.append(pair[0])
            kendall.append(pair[1])
    enough_resamples = len(spearman) >= max(2, repeats // 2)
    return {
        "spearman": _interval(spearman) if enough_resamples else None,
        "kendall_tau_b": _interval(kendall) if enough_resamples else None,
        "n_bootstrap": len(spearman),
        "n_clusters": n_clusters,
        "status": "ok" if enough_resamples else "insufficient_valid_resamples",
    }


def rank_agreement(
    rows: pl.DataFrame, *, names: Sequence[str] = _RANK_NAMES, random_state: int = 42, bootstrap_repeats: int = 2000
) -> dict[str, dict[str, Any]]:
    """Рангова узгодженість бала з кожною ознакою на відомих парах; невідомий стан правила не стає нулем."""
    scored = rows.filter(pl.col("score_final").is_not_null())
    cluster = pl.col("buyer_id").fill_null(pl.col("tender_id")) if "buyer_id" in rows.columns else pl.col("tender_id")
    result: dict[str, dict[str, Any]] = {}
    for name in names:
        pairs = scored.select(
            pl.col("score_final").cast(pl.Float64),
            pl.col(name).cast(pl.Float64).alias("value"),
            cluster.alias("cluster"),
        ).filter(pl.col("score_final").is_finite(), pl.col("value").is_finite())
        score = pairs["score_final"].to_numpy()
        values = pairs["value"].to_numpy()
        point = _rank_correlations(score, values)
        binary = pairs.height > 0 and bool(np.isin(values, (0.0, 1.0)).all())
        codes = pairs["cluster"].rank("dense").cast(pl.Int64).to_numpy() - 1
        result[name] = {
            "n_scored": scored.height,
            "n_pairs": pairs.height,
            "n_unknown": scored.height - pairs.height,
            "n_fired": int(np.count_nonzero(values == 1.0)) if binary else None,
            "spearman": None if point is None else point[0],
            "kendall_tau_b": None if point is None else point[1],
            "ci95_by_buyer": _cluster_bootstrap(
                score, values, codes, random_state=random_state, repeats=bootstrap_repeats
            )
            if point is not None
            else None,
        }
    return result


def decompose_unavailable(rows: pl.DataFrame, support: ModelSupport) -> dict[str, Any]:
    """Розділяє insufficient_inputs на нестачу обов'язкових входів і процедури області підтримки без бала."""
    selected = rows.filter(
        pl.col("segment") == "A", pl.col("score_unavailable_reason") == ScoreUnavailableReason.INSUFFICIENT_INPUTS.value
    )
    patterns: dict[str, int] = {}
    supported = {"with_feature_record": 0, "without_feature_record": 0}
    outside = 0
    with_score = 0
    for row in selected.iter_rows(named=True):
        if row["has_score"]:
            with_score += 1
            continue
        value = row["tender_value_kop"]
        # Від'ємна сума не є нестачею входу: скорер відносить її поза підтримку, тож це розбіжність джерел.
        reason = (
            ScoreUnavailableReason.OUTSIDE_MODEL_SUPPORT
            if value is not None and value < 0
            else score_unavailable_reason(value, row["currency"], row["disclosure"], support)
        )
        if reason is ScoreUnavailableReason.INSUFFICIENT_INPUTS:
            key = "+".join(name for name in _REQUIRED if row[name] is None)
            patterns[key] = patterns.get(key, 0) + 1
        elif reason is None:
            supported["with_feature_record" if row["feature_row_present"] else "without_feature_record"] += 1
        else:
            outside += 1
    total = selected.height
    missing = sum(patterns.values())
    in_support = sum(supported.values())

    def share(count: int) -> float | None:
        return count / total if total else None

    return {
        "n_insufficient_inputs": total,
        "missing_required_inputs": {
            "count": missing,
            "share": share(missing),
            "patterns": dict(sorted(patterns.items())),
        },
        "supported_complete_without_score": {"count": in_support, "share": share(in_support), **supported},
        "inconsistent_with_scoring_source": {"count": outside, "share": share(outside)},
        "n_with_score_and_reason": with_score,
        "required_inputs": list(_REQUIRED),
        "value_source": "fact_tender.tender_value",
        "note": "Причину перераховано доменною функцією score_unavailable_reason за сумою, валютою й режимом "
        "розкриття факту процедури. Для процедур з повними обов'язковими входами в межах підтримки без бала "
        "окремо звітується наявність запису ознак; його наявність може вказувати на розбіжність джерел скорування. "
        "Необов'язкові ознаки модель імпутує, тож їхній NULL до "
        "нестачі не входить. Розбіжність із джерелом скорування означає, що факт і silver різняться входами.",
    }


@dataclass(slots=True, frozen=True)
class SupportValidationInputs:
    """Фіксує продуктові входи незалежної перевірки та незмінний артефакт моделі."""

    facts: Path
    features: Path
    monitorings: Path
    artifact: Path
    thresholds: Path
    violation_mapping: Path


def _flag(value: float | None) -> int | None:
    return None if value is None else round(value)


def _with_rules(rows: pl.DataFrame, censor_end: date) -> pl.DataFrame:
    states: dict[str, list[int | None]] = {name: [] for name in _RULES}
    needed = (*_RULE_INPUTS, "regime_date")
    for row in rows.select(needed).iter_rows(named=True):
        result = assess(
            series_sum_crosses_threshold=_flag(row["series_sum_crosses_threshold"]),
            in_salient_band_1pct=_flag(row["in_salient_band_1pct"]),
            buyer_hhi_window=row["buyer_hhi_window"],
            buyer_history_support_365d=row["buyer_history_support_365d"],
            pair_prior_count_365d=_flag(row["pair_prior_count_365d"]),
            regime_date=row["regime_date"],
            deferred_censor_end=censor_end,
        )
        for name, state in zip(states, (result.i1, result.i2, result.i3, result.i4), strict=True):
            states[name].append(None if state is RuleState.UNKNOWN else int(state is RuleState.FIRED))
    return rows.with_columns(pl.Series(name, values, dtype=pl.Int8) for name, values in states.items())


def _without_restoration(rows: pl.DataFrame, artifact: SupportArtifact) -> pl.DataFrame:
    """Входи так, як їх містить продукт: без значень, відновлених із розкладки бала."""
    categorical = frozenset(artifact.scorer.categorical_feature_names)
    return rows.with_columns(
        pl.col(f"{name}{ORIGINAL_SUFFIX}").cast(pl.Int64 if name in categorical else pl.Float64).alias(name)
        for name in artifact.scorer.feature_names
    )


def _external_validity(
    scored: pl.DataFrame, inputs: SupportValidationInputs, directory: Path, artifact: SupportArtifact, **options: int
) -> dict[str, Any]:
    """Ліфт верхнього децилю серед оцінених процедур після навчального вікна; ранг будує сам звіт валідності."""
    scored.select("tender_id", "score_final").write_parquet(directory / "scores.parquet")
    scored.select("tender_id", "buyer_id", "regime_date").write_parquet(directory / "population.parquet")
    read_monitoring_labels(inputs.monitorings, inputs.violation_mapping).write_parquet(directory / "labels.parquet")
    validity = compute_external_validity(
        directory / "scores.parquet",
        directory / "labels.parquet",
        directory / "population.parquet",
        train_end=artifact.scorer.train_end,
        model_score_columns={SUPPORT_MODEL_ID: "score_final"},
        **options,
    ).as_metrics()
    validity["coverage_note"] = (
        "Ранг побудовано серед усіх оцінених процедур цього джерела після навчального вікна; мітки ДАСУ охоплюють "
        "лише перетин із ними. Ранг обмеженої вибірки не є рангом повної сукупності."
    )
    return validity


def compute_support_validation(
    inputs: SupportValidationInputs,
    *,
    scope: str,
    random_state: int = 42,
    bootstrap_repeats: int = 2000,
    cases: int = 200,
    carrier_rows: int = 50000,
    memory_limit_mb: int = 1024,
) -> dict[str, Any]:
    """Перевіряє опубліковані бали після навчального вікна й повертає метрики без перенавчання моделі."""
    artifact = load_support_artifact(inputs.artifact)
    if artifact.scorer.model_id != SUPPORT_MODEL_ID:
        raise SchemaError("support validation: очікується заморожена модель області підтримки")
    resolver = ThresholdResolver(load_threshold_rows(inputs.thresholds))
    censor_end = left_censor_window(resolver)[1]
    columns = [*SENSITIVITY_BASE_COLUMNS, *artifact.scorer.feature_names]
    with tempfile.TemporaryDirectory(prefix="support-validation-") as temporary:
        directory = Path(temporary)
        prepared = prepare_support_inputs(
            inputs.facts, inputs.features, directory, artifact, memory_limit_mb=memory_limit_mb
        )
        scored = read_scored_inputs(prepared, artifact)
        test = scored.filter(pl.col("regime_date") > artifact.scorer.train_end).sort("tender_id")
        if test.height == 0:
            raise SchemaError("support validation: немає оцінених процедур після навчального вікна")
        restorable = test.filter(pl.col(UNRESTORABLE_COLUMN) == 0)
        restoration = restoration_report(test, artifact)
        restoration["replay_identity"] = replay_identity(restorable.select(columns), artifact)
        restoration["negative_control_without_restoration"] = replay_identity(
            _without_restoration(restorable, artifact).select(columns), artifact
        )
        sensitivity = compute_support_sensitivity(
            restorable.select(columns).head(carrier_rows),
            test["score_final"].to_numpy(),
            artifact,
            resolver,
            cases=cases,
        )
        sensitivity["n_excluded_unrestorable"] = test.height - restorable.height
        validity = _external_validity(
            scored, inputs, directory, artifact, random_state=random_state, bootstrap_repeats=bootstrap_repeats
        )
        decomposition = decompose_unavailable(pl.read_parquet(prepared.insufficient), artifact.support)
    agreement = rank_agreement(
        _with_rules(test, censor_end), random_state=random_state, bootstrap_repeats=bootstrap_repeats
    )
    return {
        "input_rows": prepared.n_input_rows,
        "output_rows": test.height,
        "n_scored_rows": scored.height,
        "n_test_rows": test.height,
        "scope": scope,
        "model_id": artifact.scorer.model_id,
        "artifact_sha256": _file_sha256(inputs.artifact),
        "train_end": artifact.scorer.train_end.isoformat(),
        "deferred_censor_end": censor_end.isoformat(),
        "input_sha256": {item.name: _file_sha256(getattr(inputs, item.name)) for item in fields(inputs)},
        "params": {
            **{item.name: getattr(inputs, item.name).as_posix() for item in fields(inputs)},
            "random_state": random_state,
            "bootstrap_repeats": bootstrap_repeats,
            "cases_per_seed": cases,
            "carrier_rows": carrier_rows,
            "memory_limit_mb": memory_limit_mb,
        },
        "restoration": restoration,
        "external_validity": validity,
        "percentile_sensitivity": sensitivity,
        "rank_agreement": agreement,
        "insufficient_inputs": decomposition,
        "limitations": [
            "Моніторинги ДАСУ призначаються невипадково; це узгодженість із зовнішнім критерієм, а не точність.",
            "Невідомий стан правила виключено попарно, без прирівнювання до неспрацювання.",
            "ДІ рангової узгодженості - перцентильний бутстреп ресемплом замовників; він ширший за рядковий.",
            "Сукупність містить лише завершені процедури; скасовані й такі, що не відбулися, не оцінюються.",
        ]
        + (
            ["Обмежена вибірка перевіряє виконання коду; її ранг і метрики не репрезентують повну сукупність."]
            if scope != "population"
            else []
        ),
    }
