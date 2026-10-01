from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.domain.features import FeatureSetVersion
from varta.services.analysis.model_development import CandidateRegistry, CandidateSpec, _fit_candidate
from varta.services.analysis.scoring import (
    _SEARCH_N_ITER,
    PRACTICAL_DEV_DELTA_AUC,
    _auc_roc,
    _average_precision,
    _labeled_intersection,
)

from ._config import buyer_cluster_subsample
from ._constants import (
    _CURVE_PERCENTILES,
    _FULL_FRACTION,
    _HALF_FRACTION,
    _LABEL_COLUMN,
    _MONOTONE_DROP_TOLERANCE,
    _NO_GBM_GRID,
)

__all__ = ["LearningCurvePoint", "SampleLimitedVerdict", "_curve_point", "_fit_scores", "evaluate_sample_limited"]


@dataclass(slots=True, frozen=True)
class LearningCurvePoint:
    """Зберігає агреговані метрики якості та характеристики підвибірки для точки кривої навчання."""

    block_id: str
    fraction: float
    n_fits: int
    n_scored: int
    auc_median: float | None
    auc_p10: float | None
    auc_p90: float | None
    average_precision_median: float | None
    train_rows: int
    train_positive: int
    train_negative: int
    train_buyers: int

    def as_dict(self) -> dict[str, Any]:
        """Конвертує метрики точки кривої навчання у словник для JSON-звіту."""
        return {
            "block_id": self.block_id,
            "fraction": self.fraction,
            "n_fits": self.n_fits,
            "n_scored": self.n_scored,
            "auc_roc_median": self.auc_median,
            "auc_roc_p10": self.auc_p10,
            "auc_roc_p90": self.auc_p90,
            "average_precision_median": self.average_precision_median,
            "train_rows": self.train_rows,
            "train_positive": self.train_positive,
            "train_negative": self.train_negative,
            "train_buyers": self.train_buyers,
        }


@dataclass(slots=True, frozen=True)
class SampleLimitedVerdict:
    """Зберігає рішення та діагностичні показники щодо обмеженості моделі обсягом даних."""

    sample_limited: bool
    gain_threshold: float
    drop_tolerance: float
    gain_by_block: Mapping[str, float | None]
    worst_drop_by_block: Mapping[str, float | None]
    rule: str
    note: str

    def as_dict(self) -> dict[str, Any]:
        """Конвертує вердикт достатності вибірки у словник для JSON-звіту."""
        return {
            "sample_limited": self.sample_limited,
            "gain_threshold": self.gain_threshold,
            "drop_tolerance": self.drop_tolerance,
            "gain_by_block": dict(self.gain_by_block),
            "worst_drop_by_block": dict(self.worst_drop_by_block),
            "rule": self.rule,
            "note": self.note,
        }


def _median(values: Sequence[float]) -> float | None:
    """Обчислює медіану числової послідовності або повертає `None` для порожнього списку."""
    return float(np.median(np.asarray(values, dtype=np.float64))) if values else None


def evaluate_sample_limited(
    curve: Mapping[str, Mapping[float, float | None]],
    *,
    gain_threshold: float = PRACTICAL_DEV_DELTA_AUC,
    drop_tolerance: float = _MONOTONE_DROP_TOLERANCE,
) -> SampleLimitedVerdict:
    """Перевіряє критерій достатності обсягу вибірки за монотонністю та приростом медіани AUC."""
    gains: dict[str, float | None] = {}
    drops: dict[str, float | None] = {}

    for block, points in curve.items():
        full = points.get(_FULL_FRACTION)
        half = points.get(_HALF_FRACTION)
        gains[block] = None if full is None or half is None else full - half

        steps = sorted(val for val in points if val >= _HALF_FRACTION)
        observed = [
            prev - curr
            for lower, upper in zip(steps, steps[1:], strict=False)
            if (prev := points.get(lower)) is not None and (curr := points.get(upper)) is not None
        ]
        drops[block] = max(observed) if observed else None

    blocks = tuple(curve)
    decided = bool(blocks)
    for block in blocks:
        gain = gains[block]
        drop = drops[block]
        if gain is None or drop is None or gain < gain_threshold or drop > drop_tolerance:
            decided = False
            break

    rule_blocks = ", ".join(blocks) if blocks else "—"
    return SampleLimitedVerdict(
        sample_limited=decided,
        gain_threshold=gain_threshold,
        drop_tolerance=drop_tolerance,
        gain_by_block=gains,
        worst_drop_by_block=drops,
        rule=(
            f"AUC(100 %) - медіана AUC(50 %) >= {gain_threshold:.3f} на кожному з фолдів "
            f"{rule_blocks}; жодне падіння медіани на щаблях 50 -> 75 -> 100 % "
            f"не перевищує {drop_tolerance:.3f}"
        ),
        note=(
            "Діагностика потреби в даних, а не обіцянка екстрапольованого AUC: крива не каже, якою буде "
            "якість на більшій вибірці."
        ),
    )


def _fit_scores(
    spec: CandidateSpec,
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    *,
    names: tuple[str, ...],
    block_id: str,
    registry: CandidateRegistry,
    random_state: int,
    feature_set_version: FeatureSetVersion,
) -> npt.NDArray[np.float64]:
    """Навчає логістичного кандидата та повертає масив прогнозів для оцінювальної вибірки."""
    fitted = _fit_candidate(
        spec,
        train,
        evaluation,
        names=names,
        block_id=block_id,
        signed_weights={},
        grid=_NO_GBM_GRID,
        random_state=random_state,
        tuning_n_iter=_SEARCH_N_ITER,
        logistic_c_grid=registry.logistic_c_grid,
        feature_set_version=feature_set_version,
    )
    return fitted.scores


def _evaluate_seed_fit(
    spec: CandidateSpec,
    subsample: pl.DataFrame,
    evaluation: pl.DataFrame,
    y_eval: npt.NDArray[np.int8],
    *,
    names: tuple[str, ...],
    fit_block_id: str,
    registry: CandidateRegistry,
    random_state: int,
    feature_set_version: FeatureSetVersion,
) -> tuple[float | None, float | None]:
    """Обчислює метрики AUC-ROC та Average Precision для окремого підгону підвибірки."""
    scores = _fit_scores(
        spec,
        subsample,
        evaluation,
        names=names,
        block_id=fit_block_id,
        registry=registry,
        random_state=random_state,
        feature_set_version=feature_set_version,
    )
    keep = _labeled_intersection(evaluation.get_column(_LABEL_COLUMN).to_list(), {spec.name: scores})
    return _auc_roc(y_eval[keep], scores[keep]), _average_precision(y_eval[keep], scores[keep])


def _curve_point(
    spec: CandidateSpec,
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    *,
    block_id: str,
    fraction: float,
    seeds: Sequence[int],
    names: tuple[str, ...],
    registry: CandidateRegistry,
    random_state: int,
    feature_set_version: FeatureSetVersion,
) -> LearningCurvePoint:
    """Обчислює точку кривої навчання шляхом агрегації результатів серії псевдовипадкових підвибірок."""
    used_seeds = (random_state,) if fraction == _FULL_FRACTION else tuple(seeds)
    y_eval = evaluation.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8)

    aucs: list[float] = []
    aps: list[float] = []
    rows: list[int] = []
    positives: list[int] = []
    negatives: list[int] = []
    buyers: list[int] = []

    for seed in used_seeds:
        subsample = buyer_cluster_subsample(train, fraction=fraction, seed=seed)
        labels = subsample.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8)

        n_pos = int(np.count_nonzero(labels == 1))
        n_neg = int(np.count_nonzero(labels == 0))

        rows.append(subsample.height)
        positives.append(n_pos)
        negatives.append(n_neg)
        buyers.append(subsample.get_column("buyer_id").n_unique())

        if n_pos == 0 or n_neg == 0:
            continue

        auc, average_precision = _evaluate_seed_fit(
            spec,
            subsample,
            evaluation,
            y_eval,
            names=names,
            fit_block_id=f"{block_id}_f{int(fraction * 100)}_s{seed}",
            registry=registry,
            random_state=random_state,
            feature_set_version=feature_set_version,
        )
        if auc is not None:
            aucs.append(auc)
        if average_precision is not None:
            aps.append(average_precision)

    percentiles = np.percentile(np.asarray(aucs, dtype=np.float64), _CURVE_PERCENTILES) if aucs else None

    return LearningCurvePoint(
        block_id=block_id,
        fraction=fraction,
        n_fits=len(used_seeds),
        n_scored=len(aucs),
        auc_median=_median(aucs),
        auc_p10=float(percentiles[0]) if percentiles is not None else None,
        auc_p90=float(percentiles[1]) if percentiles is not None else None,
        average_precision_median=_median(aps),
        train_rows=int(np.median(rows)) if rows else 0,
        train_positive=int(np.median(positives)) if positives else 0,
        train_negative=int(np.median(negatives)) if negatives else 0,
        train_buyers=int(np.median(buyers)) if buyers else 0,
    )
