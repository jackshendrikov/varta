from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Final, Literal

import polars as pl

from varta.domain.scoring.support import ModelSupport
from varta.services.analysis.model_development import DeltaWithCI
from varta.services.analysis.scoring import BlockKind, CohortStatus, FoldSpec, UnifiedMetrics

from ._config import SupportCandidateConfig
from ._metrics import CompetitionSensitivity, StratumAuc, SupportCoverage, TopKStability
from ._selection import CandidateEvidence, SupportSelection

__all__ = [
    "CandidateBlockResult",
    "LabeledCounts",
    "SupportBlock",
    "SupportDevelopmentReport",
    "SupportReusedReport",
    "empty_predictions",
]

CandidateRole = Literal["support", "reference"]
_REUSED_NOTE: Final[str] = (
    "reused: когорта 2025 уже використовувалася для оцінки замороженого скорера, тож оцінка не є confirmatory"
)
_TUNING_KEYS: Final[tuple[str, ...]] = (
    "skipped",
    "reason",
    "selected",
    "best_in_time_cv_auc_roc",
    "n_configurations",
    "n_folds",
    "class_weight",
    "preprocessing",
    "final_n_iter",
    "final_converged",
)
_PREDICTION_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "tender_id": pl.String,
    "block": pl.String,
    "candidate": pl.String,
    "score": pl.Float64,
    "label": pl.Int8,
}


def empty_predictions() -> pl.DataFrame:
    """Порожній кадр прогнозів із фіксованою схемою."""
    return pl.DataFrame(schema=_PREDICTION_SCHEMA)


@dataclass(slots=True, frozen=True)
class LabeledCounts:
    """Кількість мічених рядків блоку загалом і в області підтримки."""

    train_labeled: int
    train_positive: int
    train_in_support: int
    train_positive_in_support: int
    evaluation_labeled: int
    evaluation_positive: int
    evaluation_in_support: int
    evaluation_positive_in_support: int

    def as_dict(self) -> dict[str, int]:
        """Серіалізує лічильники для JSON-звіту."""
        return {
            "train_labeled": self.train_labeled,
            "train_positive": self.train_positive,
            "train_in_support": self.train_in_support,
            "train_positive_in_support": self.train_positive_in_support,
            "evaluation_labeled": self.evaluation_labeled,
            "evaluation_positive": self.evaluation_positive,
            "evaluation_in_support": self.evaluation_in_support,
            "evaluation_positive_in_support": self.evaluation_positive_in_support,
        }


@dataclass(slots=True, frozen=True)
class CandidateBlockResult:
    """Метрики одного кандидата в блоці на спільних рядках області підтримки."""

    name: str
    role: CandidateRole
    feature_names: tuple[str, ...]
    n_design_columns: int
    metrics: UnifiedMetrics
    buyer_cluster_auc_ci: Mapping[str, float | int] | None
    stratum: StratumAuc
    competition: tuple[CompetitionSensitivity, ...]
    topk: tuple[TopKStability, ...]
    tuning: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує кандидата для JSON-звіту."""
        return {
            "name": self.name,
            "role": self.role,
            "n_features": len(self.feature_names),
            "feature_names": list(self.feature_names),
            "n_design_columns": self.n_design_columns,
            **self.metrics.as_dict(),
            "auc_roc_ci_by_buyer": None if self.buyer_cluster_auc_ci is None else dict(self.buyer_cluster_auc_ci),
            "value_stratum": self.stratum.as_dict(),
            "competition_sensitivity": [item.as_dict() for item in self.competition],
            "topk_stability": [item.as_dict() for item in self.topk],
            "tuning": {key: self.tuning.get(key) for key in _TUNING_KEYS},
        }


@dataclass(slots=True, frozen=True)
class SupportBlock:
    """Результати блоку протоколу: межі підтримки, покриття, кандидати й парні різниці проти референса."""

    block_id: str
    block_kind: BlockKind
    cohort_status: CohortStatus
    train_label_cutoff: datetime
    train_max_date: date
    evaluation_min_date: date
    support: ModelSupport
    counts: LabeledCounts
    coverage: Mapping[str, SupportCoverage]
    candidates: Mapping[str, CandidateBlockResult]
    deltas: tuple[DeltaWithCI, ...]
    n_ranking: int | None

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує блок для JSON-звіту."""
        return {
            "block_id": self.block_id,
            "block_kind": self.block_kind,
            "cohort_status": self.cohort_status,
            "train_label_cutoff": self.train_label_cutoff.isoformat(),
            "train_max_date": self.train_max_date.isoformat(),
            "evaluation_min_date": self.evaluation_min_date.isoformat(),
            "support": {"min_value_kop": self.support.min_value_kop, "max_value_kop": self.support.max_value_kop},
            "labeled_counts": self.counts.as_dict(),
            "coverage": {window: item.as_dict() for window, item in self.coverage.items()},
            "n_ranking_population": self.n_ranking,
            "candidates": [item.as_dict() for item in self.candidates.values()],
            "paired_deltas": [delta.as_dict() for delta in self.deltas],
        }


def _config_dict(config: SupportCandidateConfig) -> dict[str, Any]:
    """Описує зареєстровану конфігурацію, під якою зроблено прогін."""
    return {
        "version": config.version,
        "registered_at": config.registered_at.isoformat(),
        "fingerprint": config.fingerprint,
        "model_id": config.model_id,
        "feature_scope": config.feature_scope.value,
        "support_quantiles": {
            "lower": [config.lower_quantile.numerator, config.lower_quantile.denominator],
            "upper": [config.upper_quantile.numerator, config.upper_quantile.denominator],
            "method": "lower",
        },
        "c_grid": list(config.c_grid),
        "value_stratum_min_kop": config.value_stratum_min_kop,
        "topk_ks": list(config.topk_ks),
        "candidates": [
            {"name": item.name, "drop_blocks": list(item.drop_blocks), "feature_names": list(item.feature_names)}
            for item in config.candidates
        ],
        "reference": {
            "name": config.reference.name,
            "model_id": config.reference.model_id,
            "feature_set_version": config.reference.feature_set_version.value,
            "feature_names": list(config.reference.feature_names),
        },
    }


@dataclass(slots=True, frozen=True)
class SupportDevelopmentReport:
    """Звіт розробки на dev-фолдах: блоки, докази й результат правила вибору."""

    config: SupportCandidateConfig
    manifest: tuple[FoldSpec, ...]
    blocks: tuple[SupportBlock, ...]
    evidence: tuple[CandidateEvidence, ...]
    selection: SupportSelection
    predictions: pl.DataFrame
    random_state: int
    bootstrap_repeats: int
    topk_refits: int
    n_labeled_rows: int
    input_sha256: Mapping[str, str] = field(default_factory=dict)

    def as_metrics(self) -> dict[str, Any]:
        """Змістовні показники звіту без часу запуску, щоб повтор давав той самий словник."""
        return {
            "config": _config_dict(self.config),
            "random_state": self.random_state,
            "bootstrap_repeats": self.bootstrap_repeats,
            "topk_bootstrap_refits": self.topk_refits,
            "excluded_cohorts": list(self.config.excluded_folds),
            "manifest": [fold.as_dict() for fold in self.manifest],
            "n_labeled_rows": self.n_labeled_rows,
            "blocks": [block.as_dict() for block in self.blocks],
            "evidence": [item.as_dict() for item in self.evidence],
            "selection": self.selection.as_dict(),
            "input_sha256": dict(self.input_sha256),
        }


@dataclass(slots=True, frozen=True)
class SupportReusedReport:
    """Одноразова оцінка обраного кандидата й референса на reused_2025."""

    config: SupportCandidateConfig
    selected: str
    fold: FoldSpec
    blocks: tuple[SupportBlock, ...]
    predictions: pl.DataFrame
    random_state: int
    bootstrap_repeats: int
    topk_refits: int
    n_labeled_rows: int
    development_metrics_sha256: str | None = None
    input_sha256: Mapping[str, str] = field(default_factory=dict)

    def as_metrics(self) -> dict[str, Any]:
        """Змістовні показники reused-оцінки без часу запуску."""
        return {
            "config": _config_dict(self.config),
            "cohort_status": self.fold.cohort_status,
            "interpretation": _REUSED_NOTE,
            "selected": self.selected,
            "random_state": self.random_state,
            "bootstrap_repeats": self.bootstrap_repeats,
            "topk_bootstrap_refits": self.topk_refits,
            "manifest": [self.fold.as_dict()],
            "n_labeled_rows": self.n_labeled_rows,
            "development_metrics_sha256": self.development_metrics_sha256,
            "blocks": [block.as_dict() for block in self.blocks],
            "input_sha256": dict(self.input_sha256),
        }
