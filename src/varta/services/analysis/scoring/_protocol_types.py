from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final, Literal

from varta.domain.features import DEFAULT_FEATURE_SET_VERSION, FeatureSetVersion

from ._folds_and_data import CohortStatus, FoldSpec, feature_set_fingerprint

PRACTICAL_DEV_DELTA_AUC: Final[float] = 0.02

BlockKind = Literal["chronological_fold", "buyer_disjoint"]

_ADDITIVE_MODEL: Final[str] = "additive_context"
_RANDOM_BASELINE: Final[str] = "random_baseline"
_AMOUNT_RANK_BASELINE: Final[str] = "amount_threshold_rank"
_AMOUNT_RANK_FEATURE: Final[str] = "amount_to_threshold_ratio"

_PROTOCOL_MODELS: Final[tuple[str, ...]] = (
    _ADDITIVE_MODEL,
    "weighted_index",
    "isolation_forest",
    "gbm",
    _RANDOM_BASELINE,
    _AMOUNT_RANK_BASELINE,
)
_PROTOCOL_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    (_ADDITIVE_MODEL, "gbm"),
    (_ADDITIVE_MODEL, "weighted_index"),
    (_ADDITIVE_MODEL, "isolation_forest"),
    (_ADDITIVE_MODEL, _RANDOM_BASELINE),
    (_ADDITIVE_MODEL, _AMOUNT_RANK_BASELINE),
    ("gbm", "weighted_index"),
    ("gbm", "isolation_forest"),
    ("isolation_forest", "weighted_index"),
)
_PROTOCOL_POPULATION_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "regime_date", "buyer_id")
_EVALUATION_LABEL_BASIS: Final[str] = "retrospective_final"
_GROUP_BLOCK_ID: Final[str] = "dev_buyer_disjoint"
_GROUP_EVAL_SHARE: Final[float] = 0.3


@dataclass(slots=True, frozen=True)
class UnifiedMetrics:
    """Зберігає уніфіковані метрики оцінки якості моделі на спільній вибірці."""

    n_labeled: int
    n_positive: int
    positive_rate: float
    auc_roc: float | None
    auc_roc_ci: Mapping[str, float | int] | None
    average_precision: float | None
    precision_at_k: Mapping[str, float]
    lift_at_k: Mapping[str, float]
    precision_at_k_ci: Mapping[str, Mapping[str, float | int]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує метрики моделі у формат словника."""
        return {
            "n_labeled": self.n_labeled,
            "n_positive": self.n_positive,
            "positive_rate": self.positive_rate,
            "auc_roc": self.auc_roc,
            "auc_roc_ci": None if self.auc_roc_ci is None else dict(self.auc_roc_ci),
            "average_precision": self.average_precision,
            "precision_at_k": dict(self.precision_at_k),
            "precision_at_k_ci": {k: dict(interval) for k, interval in self.precision_at_k_ci.items()},
            "lift_at_k": dict(self.lift_at_k),
        }


@dataclass(slots=True, frozen=True)
class PairedDelta:
    """Зберігає відносні різниці метрик між парою порівнюваних моделей."""

    model_a: str
    model_b: str
    n_labeled: int
    auc_a: float | None
    auc_b: float | None
    delta_auc: float | None
    exceeds_practical_threshold: bool
    delta_precision_at_k: Mapping[str, float]

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує показники парного порівняння у словник."""
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "n_labeled": self.n_labeled,
            "auc_a": self.auc_a,
            "auc_b": self.auc_b,
            "delta_auc": self.delta_auc,
            "practical_threshold": PRACTICAL_DEV_DELTA_AUC,
            "exceeds_practical_threshold": self.exceeds_practical_threshold,
            "delta_precision_at_k": dict(self.delta_precision_at_k),
        }


@dataclass(slots=True, frozen=True)
class ModelEvaluation:
    """Зберігає результати оцінювання моделі та її кластерний довірчий інтервал."""

    model: str
    metrics: UnifiedMetrics
    buyer_cluster_auc_ci: Mapping[str, float | int] | None

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує результати оцінювання моделі у словник зі збереженням кластерного інтервалу."""
        payload = self.metrics.as_dict()
        payload["buyer_cluster_auc_ci"] = None if self.buyer_cluster_auc_ci is None else dict(self.buyer_cluster_auc_ci)
        return payload


@dataclass(slots=True, frozen=True)
class EvaluationBlock:
    """Зберігає агреговані результати оцінки моделей у межах одного валідаційного блоку."""

    block_id: str
    block_kind: BlockKind
    cohort_status: CohortStatus
    train_label_cutoff: datetime | None
    n_train_rows: int
    n_train_labeled: int
    n_train_buyers: int
    n_evaluation_rows: int
    n_evaluation_buyers: int
    n_labeled_intersection: int
    models: Mapping[str, ModelEvaluation]
    paired_deltas: tuple[PairedDelta, ...]
    frozen_scorer_diagnostic: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує блок результатів валідації у словник метрик."""
        return {
            "block_id": self.block_id,
            "block_kind": self.block_kind,
            "cohort_status": self.cohort_status,
            "train_label_cutoff": None if self.train_label_cutoff is None else self.train_label_cutoff.isoformat(),
            "n_train_rows": self.n_train_rows,
            "n_train_labeled": self.n_train_labeled,
            "n_train_buyers": self.n_train_buyers,
            "n_evaluation_rows": self.n_evaluation_rows,
            "n_evaluation_buyers": self.n_evaluation_buyers,
            "n_labeled_intersection": self.n_labeled_intersection,
            "models": {name: evaluation.as_dict() for name, evaluation in self.models.items()},
            "paired_deltas": [delta.as_dict() for delta in self.paired_deltas],
            "frozen_scorer_diagnostic": (
                None if self.frozen_scorer_diagnostic is None else dict(self.frozen_scorer_diagnostic)
            ),
        }


@dataclass(slots=True, frozen=True)
class ProtocolReport:
    """Зберігає підсумковий звіт виконання протоколу оцінки та метадані конфігурації."""

    feature_names: tuple[str, ...]
    manifest: tuple[FoldSpec, ...]
    blocks: tuple[EvaluationBlock, ...]
    practical_delta_auc: float
    evaluation_label_basis: str
    additive_logistic_c: float
    additive_class_weight: str
    tuning_by_block: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    input_sha256: Mapping[str, str] = field(default_factory=dict)
    feature_set_version: str = DEFAULT_FEATURE_SET_VERSION.value

    @property
    def feature_fingerprint(self) -> str:
        """Обчислює контрольний відбиток простору ознак на основі версії набору."""
        return feature_set_fingerprint(self.feature_names, FeatureSetVersion(self.feature_set_version))

    @property
    def models(self) -> tuple[str, ...]:
        """Повертає впорядкований список унікальних моделей, фактично оцінених у звіті."""
        present = {name for block in self.blocks for name in block.models}
        return (*tuple(name for name in _PROTOCOL_MODELS if name in present), *sorted(present - set(_PROTOCOL_MODELS)))

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує підсумковий звіт протоколу у структуру словника для публікації."""
        return {
            "feature_set_version": self.feature_set_version,
            "feature_fingerprint": self.feature_fingerprint,
            "feature_names": list(self.feature_names),
            "models": list(self.models),
            "manifest": [fold.as_dict() for fold in self.manifest],
            "blocks": [block.as_dict() for block in self.blocks],
            "practical_delta_auc": self.practical_delta_auc,
            "evaluation_label_basis": self.evaluation_label_basis,
            "additive_logistic_c": self.additive_logistic_c,
            "additive_class_weight": self.additive_class_weight,
            "tuning_by_block": {name: dict(record) for name, record in self.tuning_by_block.items()},
            "input_sha256": dict(self.input_sha256),
        }
