from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import polars as pl

from varta.core.exceptions import ScoringError
from varta.domain.features import FeatureSetVersion
from varta.services.analysis.audit_history_features import (
    AUDIT_HISTORY_FEATURES,
    audit_history_coverage,
    build_audit_history_features,
)
from varta.services.analysis.audit_labels import binary_labels_from_audit
from varta.services.analysis.model_development import (
    CandidateRegistry,
    CandidateSpec,
    DeltaWithCI,
    _labeled_frame,
    _paired_delta,
    candidate_feature_names,
)
from varta.services.analysis.scoring import (
    _LABEL_AVAILABILITY_COLUMN,
    PRACTICAL_DEV_DELTA_AUC,
    FoldSpec,
    _labeled_intersection,
    development_folds,
    training_labels_for_fold,
)

from ._constants import (
    _LABEL_COLUMN,
    _LEARNING_CURVE_NOTE,
    _MIN_SLICE_CLASS_ROWS,
    _MIN_SLICE_ROWS,
    _PRACTICAL_DELTA_NOTE,
    _TARGET_COLUMNS,
    _VIOLATION_TYPE_NOTE,
    Decision,
    PhaseStatus,
)
from ._errors import ErrorSlice, TargetSlice
from ._sample_limited import LearningCurvePoint, SampleLimitedVerdict, _fit_scores

__all__ = [
    "AucCeilingReport",
    "AuditHistoryPhase",
    "_audit_history_phase",
    "_blocks_for_learning_curve",
    "_decide_audit_history",
    "_error_frame",
    "_prior_labeled_appearances",
    "_with_audit_history",
]

_EXPECTED_DEV_BLOCKS: Final[frozenset[str]] = frozenset({"dev_2024h1", "dev_2024h2"})
_PHASE_B_RULE: Final[str] = (
    f"Прийняти історію моніторингу у заморожений scorer, якщо середній ΔAUC двох хронологічних "
    f"фолдів >= {PRACTICAL_DEV_DELTA_AUC:.3f} над `additive_context` і приріст на кожному фолді "
    "додатний; інакше - freeze_context"
)


@dataclass(slots=True, frozen=True)
class AuditHistoryPhase:
    """Зберігає стан та метрики експериментальної фази історії моніторингу."""

    status: PhaseStatus
    decision: Decision | None
    reason: str
    plan: Mapping[str, Any] | None
    coverage: Mapping[str, Any] | None
    feature_names: tuple[str, ...]
    delta_auc_by_block: Mapping[str, float | None]
    deltas: tuple[DeltaWithCI, ...]
    rule: str

    def as_dict(self) -> dict[str, Any]:
        """Конвертує фазу аудиту в серіалізований словник для формування JSON-звіту."""
        return {
            "status": self.status,
            "decision": self.decision,
            "reason": self.reason,
            "plan": dict(self.plan) if self.plan is not None else None,
            "coverage": dict(self.coverage) if self.coverage is not None else None,
            "feature_names": list(self.feature_names),
            "delta_auc_by_block": dict(self.delta_auc_by_block),
            "paired_deltas": [delta.as_dict() for delta in self.deltas],
            "rule": self.rule,
            "note": _PRACTICAL_DELTA_NOTE,
        }


def _pending_phase(status: PhaseStatus, reason: str, plan: Mapping[str, Any] | None) -> AuditHistoryPhase:
    """Створює екземпляр неактивної фази аудиту без проведення розрахунків."""
    return AuditHistoryPhase(
        status=status,
        decision="freeze_context" if status == "collection_not_feasible" else None,
        reason=reason,
        plan=plan,
        coverage=None,
        feature_names=(),
        delta_auc_by_block={},
        deltas=(),
        rule=_PHASE_B_RULE,
    )


@dataclass(slots=True, frozen=True)
class AucCeilingReport:
    """Містить діагностичний звіт стелі AUC, кривої навчання та чутливості таргетів."""

    registry_version: str
    registry_fingerprint: str
    reference_candidate: str
    practical_delta_auc: float
    feature_set_version: str
    context_feature_names: tuple[str, ...]
    manifest: tuple[FoldSpec, ...]
    learning_curve: tuple[LearningCurvePoint, ...]
    sample_limited: SampleLimitedVerdict
    error_slices: tuple[ErrorSlice, ...]
    block_ids: tuple[str, ...]
    n_error_rows: int
    target_sensitivity: tuple[TargetSlice, ...]
    audit_history: AuditHistoryPhase
    learning_curve_seeds: tuple[int, ...]
    learning_curve_fractions: tuple[float, ...]
    random_state: int
    input_sha256: Mapping[str, str] = field(default_factory=dict)

    def as_metrics(self) -> dict[str, Any]:
        """Конвертує метрики діагностики у формат звіту `auc_ceiling_diagnostic_v1`."""
        return {
            "registry_version": self.registry_version,
            "registry_fingerprint": self.registry_fingerprint,
            "reference_candidate": self.reference_candidate,
            "practical_delta_auc": self.practical_delta_auc,
            "practical_delta_note": _PRACTICAL_DELTA_NOTE,
            "feature_set_version": self.feature_set_version,
            "context_feature_names": list(self.context_feature_names),
            "random_state": self.random_state,
            "learning_curve_seeds": list(self.learning_curve_seeds),
            "learning_curve_fractions": list(self.learning_curve_fractions),
            "manifest": [fold.as_dict() for fold in self.manifest],
            "learning_curve": {
                "note": _LEARNING_CURVE_NOTE,
                "points": [point.as_dict() for point in self.learning_curve],
                "sample_limited": self.sample_limited.as_dict(),
            },
            "error_decomposition": {
                "candidate": self.reference_candidate,
                "blocks": list(self.block_ids),
                "n_rows": self.n_error_rows,
                "min_rows": _MIN_SLICE_ROWS,
                "min_class_rows": _MIN_SLICE_CLASS_ROWS,
                "violation_type_note": _VIOLATION_TYPE_NOTE,
                "slices": [item.as_dict() for item in self.error_slices],
            },
            "target_sensitivity": {
                "note": "Target задані наперед; найбільший AUC вибору target не робить.",
                "targets": [item.as_dict() for item in self.target_sensitivity],
            },
            "audit_history": self.audit_history.as_dict(),
            "input_sha256": dict(self.input_sha256),
        }


def _blocks_for_learning_curve(
    population: pl.DataFrame, labels: pl.DataFrame, *, label_column: str
) -> tuple[tuple[FoldSpec, pl.DataFrame, pl.DataFrame], ...]:
    """Формує тренувальні та валідаційні підвибірки для кожного хронологічного фолда."""
    manifest = development_folds(population, labels, label_column=label_column)
    ordered = population.sort(["regime_date", "tender_id"])
    final_labels = binary_labels_from_audit(labels, label_column=label_column)
    availability = {
        str(row["tender_id"]): row[_LABEL_AVAILABILITY_COLUMN]
        for row in labels.select("tender_id", _LABEL_AVAILABILITY_COLUMN).iter_rows(named=True)
    }

    blocks: list[tuple[FoldSpec, pl.DataFrame, pl.DataFrame]] = []
    for fold in manifest:
        train = _labeled_frame(
            ordered.filter(pl.col("regime_date").is_between(fold.train_start, fold.train_end)),
            training_labels_for_fold(labels, fold, label_column=label_column),
            availability,
        )
        evaluation = _labeled_frame(
            ordered.filter(pl.col("regime_date").is_between(fold.eval_start, fold.eval_end)), final_labels, availability
        )
        blocks.append((fold, train, evaluation))

    return tuple(blocks)


def _prior_labeled_appearances(population: pl.DataFrame) -> pl.DataFrame:
    """Визначає наявність попередніх мічених закупівель замовника до поточної дати."""
    base = population.select("tender_id", "buyer_id", "regime_date")
    prior = (
        base.join(base.select("buyer_id", pl.col("regime_date").alias("prior_date")), on="buyer_id", how="left")
        .filter(pl.col("prior_date") < pl.col("regime_date"))
        .group_by("tender_id")
        .len()
        .rename({"len": "prior_labeled"})
    )
    return (
        base.select("tender_id")
        .join(prior, on="tender_id", how="left")
        .select(
            "tender_id",
            pl.when(pl.col("prior_labeled").fill_null(0) > 0)
            .then(pl.lit("repeat_buyer"))
            .otherwise(pl.lit("new_buyer"))
            .alias("buyer_status"),
        )
    )


def _error_frame(
    predictions: pl.DataFrame, population: pl.DataFrame, labels: pl.DataFrame, *, candidate: str, blocks: Sequence[str]
) -> pl.DataFrame:
    """Формує датафрейм прогнозів опорного кандидата з вимірами для розкладу помилок."""
    scores = predictions.filter(pl.col("candidate") == candidate, pl.col("block").is_in(blocks))
    if scores.height == 0:
        raise ScoringError(f"auc ceiling: у заморожених прогнозах немає кандидата '{candidate}' на цих блоках")

    target_names = [name for name in (*_TARGET_COLUMNS, "violation_types") if name in labels.columns]

    return (
        scores.select("tender_id", "block", "score", pl.col("label").alias(_LABEL_COLUMN))
        .join(population.select("tender_id", "buyer_id", "regime_date", "method", "cpv2"), on="tender_id", how="inner")
        .join(_prior_labeled_appearances(population), on="tender_id", how="left")
        .join(labels.select("tender_id", *target_names), on="tender_id", how="left")
        .with_columns(pl.col("regime_date").dt.year().cast(pl.String).alias("year"))
    )


def _decide_audit_history(by_block: Mapping[str, float | None]) -> tuple[Decision, str]:
    """Приймає рішення щодо історії моніторингу за критерієм сукупного приросту AUC."""
    values = [val for val in by_block.values() if val is not None]
    has_valid_folds = by_block.keys() == _EXPECTED_DEV_BLOCKS and len(values) == 2
    mean_delta = float(np.mean(values)) if values else None

    accepted = (
        has_valid_folds
        and mean_delta is not None
        and mean_delta >= PRACTICAL_DEV_DELTA_AUC
        and all(val > 0.0 for val in values)
    )
    if accepted:
        return (
            "freeze_audit_history",
            f"середній приріст {mean_delta:.6f} досяг порога, приріст на кожному фолді додатний",
        )

    return "freeze_context", "середній приріст не досяг порога або один із фолдів не дав додатного ефекту"


def _evaluate_fold_delta(
    fold: FoldSpec,
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    conclusions: pl.DataFrame,
    *,
    reference: CandidateSpec,
    candidate: CandidateSpec,
    reference_names: tuple[str, ...],
    candidate_names: tuple[str, ...],
    registry: CandidateRegistry,
    random_state: int,
    bootstrap_repeats: int,
    feature_set_version: FeatureSetVersion,
) -> DeltaWithCI:
    """Обчислює парну різницю AUC між кандидатом і референсом на окремому фолді."""
    train_with_hist = _with_audit_history(train, conclusions)
    eval_with_hist = _with_audit_history(evaluation, conclusions)

    scores = {
        spec.name: _fit_scores(
            spec,
            train_with_hist,
            eval_with_hist,
            names=names,
            block_id=f"{fold.fold_id}_{spec.name}",
            registry=registry,
            random_state=random_state,
            feature_set_version=feature_set_version,
        )
        for spec, names in ((reference, reference_names), (candidate, candidate_names))
    }

    keep = _labeled_intersection(evaluation.get_column(_LABEL_COLUMN).to_list(), scores)
    y_eval = evaluation.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8)[keep]
    tender_ids = evaluation.get_column("tender_id").to_list()
    buyer_ids = evaluation.get_column("buyer_id").to_list()

    return _paired_delta(
        y_eval,
        scores[candidate.name][keep],
        scores[reference.name][keep],
        [tender_ids[idx] for idx in keep],
        [buyer_ids[idx] for idx in keep],
        candidate=candidate.name,
        reference=reference.name,
        random_state=random_state,
        bootstrap_repeats=bootstrap_repeats,
    )


def _audit_history_phase(
    blocks: Sequence[tuple[FoldSpec, pl.DataFrame, pl.DataFrame]],
    conclusions: pl.DataFrame | None,
    plan: Mapping[str, Any] | None,
    *,
    registry: CandidateRegistry,
    context_names: tuple[str, ...],
    random_state: int,
    bootstrap_repeats: int,
    feature_set_version: FeatureSetVersion,
) -> AuditHistoryPhase:
    """Оцінює вплив ознак історії моніторингу через парне порівняння AUC на фолдах."""
    if plan is not None and str(plan.get("status")) == "collection_not_feasible":
        return _pending_phase(
            "collection_not_feasible",
            f"дозбір перевищує cap: to_fetch {plan.get('to_fetch')} > cap {plan.get('cap')}",
            plan,
        )
    if conclusions is None:
        return _pending_phase("pending_collection", "адресний дозбір conclusions ще не виконано", plan)

    by_name = {spec.name: spec for spec in registry.candidates}
    reference = by_name[registry.reference_candidate]
    candidate = by_name[registry.importance_candidate]

    available = (*context_names, *AUDIT_HISTORY_FEATURES)
    candidate_names = candidate_feature_names(candidate, available)
    reference_names = candidate_feature_names(reference, available)

    deltas: list[DeltaWithCI] = []
    by_block: dict[str, float | None] = {}

    for fold, train, evaluation in blocks:
        delta = _evaluate_fold_delta(
            fold,
            train,
            evaluation,
            conclusions,
            reference=reference,
            candidate=candidate,
            reference_names=reference_names,
            candidate_names=candidate_names,
            registry=registry,
            random_state=random_state,
            bootstrap_repeats=bootstrap_repeats,
            feature_set_version=feature_set_version,
        )
        deltas.append(delta)
        by_block[fold.fold_id] = delta.delta_auc

    decision, reason = _decide_audit_history(by_block)
    selected_features = frozenset(candidate_names)

    return AuditHistoryPhase(
        status="evaluated",
        decision=decision,
        reason=reason,
        plan=plan,
        coverage=audit_history_coverage(conclusions),
        feature_names=tuple(name for name in AUDIT_HISTORY_FEATURES if name in selected_features),
        delta_auc_by_block=by_block,
        deltas=tuple(deltas),
        rule=_PHASE_B_RULE,
    )


def _with_audit_history(frame: pl.DataFrame, conclusions: pl.DataFrame) -> pl.DataFrame:
    """Збагачує вхідний фрейм ознаками історії моніторингу через left join за `tender_id`."""
    features = build_audit_history_features(frame.select("tender_id", "buyer_id", "regime_date"), conclusions)
    return frame.join(features, on="tender_id", how="left")
