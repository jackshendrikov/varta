from collections.abc import Mapping
from pathlib import Path
from typing import Final

from varta.domain.features import FeatureGroup

# Запобігає розходженню обчислень із замороженим протоколом
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[5]
MODEL_DEVELOPMENT_REGISTRY_PATH: Final[Path] = _REPO_ROOT / "config" / "model_development_v1.json"

__all__ = [
    "MODEL_DEVELOPMENT_REGISTRY_PATH",
    "_DEAD_DATE_FEATURES",
    "_ENRICHMENT_FLAG",
    "_FINGERPRINT_CHARS",
    "_LABEL_COLUMN",
    "_PACKAGE_GROUPS",
    "_PERMUTATION_REPEATS",
    "_POPULATION_COLUMNS",
    "_PRACTICAL_DELTA_NOTE",
    "_PREDICTION_COLUMNS",
    "_SILVER_COLUMNS",
]

_POPULATION_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "regime_date", "buyer_id")
_SILVER_COLUMNS: Final[tuple[str, ...]] = ("id", "segment", "regime_date", "buyer_id")
_LABEL_COLUMN: Final[str] = "label"
_FINGERPRINT_CHARS: Final[int] = 16

# Поле contract_date_signed відсутнє після травня 2024
_DEAD_DATE_FEATURES: Final[frozenset[str]] = frozenset({"days_to_award", "supplier_age_days"})
_ENRICHMENT_FLAG: Final[str] = "context_not_enriched"

_PACKAGE_GROUPS: Final[Mapping[str, tuple[FeatureGroup, ...]]] = {
    "package_a": (FeatureGroup.CONTEXT, FeatureGroup.SUPPLIER_HISTORY),
    "package_b": (FeatureGroup.PAIR_HISTORY,),
}

_PERMUTATION_REPEATS: Final[int] = 5
_PREDICTION_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "block", "candidate", "score", "label")
_PRACTICAL_DELTA_NOTE: Final[str] = (
    "Робочий поріг узгоджено до прогону: він фіксує, яку різницю визнано вартою зміни моделі, і не є "
    "критерієм статистичної значущості - помилки першого роду він не контролює."
)
