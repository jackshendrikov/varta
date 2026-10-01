from pathlib import Path
from typing import Final, Literal

from varta.services.analysis.scoring import TuningGrid

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[5]
AUC_CEILING_REGISTRY_PATH: Final[Path] = _REPO_ROOT / "config" / "auc_ceiling_v1.json"
AUDIT_VIOLATION_TYPES_PATH: Final[Path] = _REPO_ROOT / "config" / "audit_violation_types_v1.csv"

_LABEL_COLUMN: Final[str] = "label"
_FULL_FRACTION: Final[float] = 1.0
_HALF_FRACTION: Final[float] = 0.5
_DEFAULT_FRACTIONS: Final[tuple[float, ...]] = (0.25, 0.5, 0.75, 1.0)
_DEFAULT_SEEDS: Final[tuple[int, ...]] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
_CURVE_PERCENTILES: Final[tuple[float, float]] = (10.0, 90.0)
_MONOTONE_DROP_TOLERANCE: Final[float] = 0.005
_MIN_SLICE_ROWS: Final[int] = 100
_MIN_SLICE_CLASS_ROWS: Final[int] = 20
_SLICE_PUBLISHED: Final[str] = "published"
_SLICE_INSUFFICIENT: Final[str] = "insufficient_support"
_SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "segment",
    "regime_date",
    "buyer_id",
    "procurement_method_type",
    "cpv2",
)
_TARGET_COLUMNS: Final[tuple[str, ...]] = ("primary_label", "unanimous_label", "secondary_label")
# Реєстр стелі допускає лише логістичні моделі; TuningGrid для GBM лишається неактивним.
_NO_GBM_GRID: Final[TuningGrid] = TuningGrid(version="unused", params={}, source="")
_PRACTICAL_DELTA_NOTE: Final[str] = (
    "Критерій фіналізації вимагає середній ΔAUC двох хронологічних фолдів не менше порога та "
    "додатний приріст на кожному фолді; це робочий поріг користі, а не тест статистичної значущості."
)
_VIOLATION_TYPE_NOTE: Final[str] = (
    "Позитивні групи типів порушення перетинаються: одна процедура може мати кілька кодів, і кожен "
    "зріз порівнюється з усіма primary-негативами. Це опис структури помилок, а не незалежні тести."
)
_LEARNING_CURVE_NOTE: Final[str] = (
    "Кожен fit виконує власний inner-forward підбір C і власний train-only preprocessing; підвибірка "
    "бере цілих замовників, бо процедури одного замовника корельовані."
)

PhaseStatus = Literal["pending_collection", "collection_not_feasible", "evaluated"]
Decision = Literal["freeze_context", "freeze_audit_history"]

__all__ = [
    "AUC_CEILING_REGISTRY_PATH",
    "AUDIT_VIOLATION_TYPES_PATH",
    "Decision",
    "PhaseStatus",
    "_CURVE_PERCENTILES",
    "_DEFAULT_FRACTIONS",
    "_DEFAULT_SEEDS",
    "_FULL_FRACTION",
    "_HALF_FRACTION",
    "_LABEL_COLUMN",
    "_LEARNING_CURVE_NOTE",
    "_MIN_SLICE_CLASS_ROWS",
    "_MIN_SLICE_ROWS",
    "_MONOTONE_DROP_TOLERANCE",
    "_NO_GBM_GRID",
    "_PRACTICAL_DELTA_NOTE",
    "_REPO_ROOT",
    "_SILVER_COLUMNS",
    "_SLICE_INSUFFICIENT",
    "_SLICE_PUBLISHED",
    "_TARGET_COLUMNS",
    "_VIOLATION_TYPE_NOTE",
]
