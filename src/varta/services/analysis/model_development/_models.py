from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import polars as pl

from varta.domain.features import FeatureSetVersion
from varta.services.analysis.scoring import (
    _SEARCH_N_ITER,
    BlockKind,
    CohortStatus,
    FoldSpec,
    UnifiedMetrics,
    feature_set_fingerprint,
)

from ._constants import _PRACTICAL_DELTA_NOTE
from ._importance import GroupImportance
from ._registry import CandidateFamily
from ._scope import ScopeSelection
from ._stats import DeltaWithCI, GoNoGo

__all__ = ["CandidateResult", "DevelopmentBlock", "DevelopmentReport", "SkippedCandidate"]


def _tuning_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    """Витягує підсумкові параметри та агреговані результати тюнінгу моделі."""
    return {
        "skipped": record.get("skipped"),
        "reason": record.get("reason"),
        "selected": dict(record.get("selected", {})),
        "best_in_time_cv_auc_roc": record.get("best_in_time_cv_auc_roc"),
        "n_configurations": record.get("n_configurations"),
        "n_folds": record.get("n_folds"),
        "n_folds_scored": record.get("n_folds_scored"),
        "config_fingerprint": record.get("config_fingerprint"),
        "class_weight": record.get("class_weight"),
    }


@dataclass(slots=True, frozen=True)
class CandidateResult:
    """Зберігає розраховані метрики та конфігурацію кандидата в межах блоку."""

    name: str
    family: CandidateFamily
    variant: str
    feature_names: tuple[str, ...]
    categorical_features: tuple[str, ...]
    metrics: UnifiedMetrics
    buyer_cluster_auc_ci: Mapping[str, float | int] | None
    tuning: Mapping[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        """Конвертує метрики та метадані кандидата у словник для JSON-звіту."""
        payload = self.metrics.as_dict()
        cluster_ci = None if self.buyer_cluster_auc_ci is None else dict(self.buyer_cluster_auc_ci)
        tuning_summary = None if self.tuning is None else _tuning_summary(self.tuning)

        payload.update(
            {
                "family": self.family.value,
                "variant": self.variant,
                "n_features": len(self.feature_names),
                "feature_names": list(self.feature_names),
                "categorical_features": list(self.categorical_features),
                "buyer_cluster_auc_ci": cluster_ci,
                "tuning": tuning_summary,
            }
        )
        return payload


@dataclass(slots=True, frozen=True)
class SkippedCandidate:
    """Фіксує причину виключення кандидата з процесу валідації."""

    name: str
    family: CandidateFamily
    reason: str

    def as_dict(self) -> dict[str, Any]:
        """Повертає словник з інформацією про пропущеного кандидата."""
        return {"name": self.name, "family": self.family.value, "reason": self.reason}


@dataclass(slots=True, frozen=True)
class DevelopmentBlock:
    """Зберігає результати валідації та статистичні порівняння в межах блоку."""

    block_id: str
    block_kind: BlockKind
    cohort_status: CohortStatus
    train_label_cutoff: datetime | None
    train_max_date: date
    evaluation_min_date: date
    n_train_labeled: int
    n_train_positive: int
    n_train_buyers: int
    n_evaluation_labeled: int
    n_evaluation_buyers: int
    n_labeled_intersection: int
    candidates: Mapping[str, CandidateResult]
    paired_deltas: tuple[DeltaWithCI, ...]
    group_importance: tuple[GroupImportance, ...]

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує стан валідаційного блоку в словник."""
        cutoff = None if self.train_label_cutoff is None else self.train_label_cutoff.isoformat()
        return {
            "block_id": self.block_id,
            "block_kind": self.block_kind,
            "cohort_status": self.cohort_status,
            "train_label_cutoff": cutoff,
            "train_max_date": self.train_max_date.isoformat(),
            "evaluation_min_date": self.evaluation_min_date.isoformat(),
            "n_train_labeled": self.n_train_labeled,
            "n_train_positive": self.n_train_positive,
            "n_train_buyers": self.n_train_buyers,
            "n_evaluation_labeled": self.n_evaluation_labeled,
            "n_evaluation_buyers": self.n_evaluation_buyers,
            "n_labeled_intersection": self.n_labeled_intersection,
            "candidates": {name: result.as_dict() for name, result in self.candidates.items()},
            "paired_deltas": [delta.as_dict() for delta in self.paired_deltas],
            "group_importance": [item.as_dict() for item in self.group_importance],
        }


@dataclass(slots=True, frozen=True)
class DevelopmentReport:
    """Агрегує результати валідації, метрики стійкості та фінальне рішення."""

    feature_set_version: str
    feature_names: tuple[str, ...]
    registry_version: str
    registry_fingerprint: str
    reference_candidate: str
    practical_delta_auc: float
    evaluation_label_basis: str
    excluded_cohorts: tuple[str, ...]
    manifest: tuple[FoldSpec, ...]
    blocks: tuple[DevelopmentBlock, ...]
    skipped: tuple[SkippedCandidate, ...]
    go_no_go: GoNoGo
    stability: Mapping[str, Mapping[str, Any]]
    predictions: pl.DataFrame = field(compare=False)
    trials: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    tuning_grid_version: str = ""
    tuning_n_iter: int = _SEARCH_N_ITER
    random_state: int = 0
    input_sha256: Mapping[str, str] = field(default_factory=dict)
    scope_selection: ScopeSelection | None = None

    @property
    def feature_fingerprint(self) -> str:
        """Обчислює криптографічний хеш конфігурації набору ознак."""
        return feature_set_fingerprint(self.feature_names, FeatureSetVersion(self.feature_set_version))

    def as_metrics(self) -> dict[str, Any]:
        """Формує словник підсумкових метрик для звіту розробки моделі."""
        scope = None if self.scope_selection is None else self.scope_selection.as_dict()
        return {
            "feature_set_version": self.feature_set_version,
            "feature_fingerprint": self.feature_fingerprint,
            "feature_names": list(self.feature_names),
            "registry_version": self.registry_version,
            "registry_fingerprint": self.registry_fingerprint,
            "reference_candidate": self.reference_candidate,
            "practical_delta_auc": self.practical_delta_auc,
            "practical_delta_note": _PRACTICAL_DELTA_NOTE,
            "evaluation_label_basis": self.evaluation_label_basis,
            "excluded_cohorts": list(self.excluded_cohorts),
            "tuning_grid_version": self.tuning_grid_version,
            "tuning_n_iter": self.tuning_n_iter,
            "random_state": self.random_state,
            "manifest": [fold.as_dict() for fold in self.manifest],
            "blocks": [block.as_dict() for block in self.blocks],
            "skipped": [item.as_dict() for item in self.skipped],
            "go_no_go": self.go_no_go.as_dict(),
            "scope_selection": scope,
            "stability": {name: dict(record) for name, record in self.stability.items()},
            "input_sha256": dict(self.input_sha256),
        }
