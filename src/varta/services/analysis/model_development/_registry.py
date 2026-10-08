import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, FeatureGroup, FeatureSetVersion
from varta.domain.scoring.gbm import ClassWeight
from varta.domain.scoring.support import SUPPORT_MODEL_FEATURES
from varta.services.analysis.scoring import PRACTICAL_DEV_DELTA_AUC

from ._constants import _DEAD_DATE_FEATURES, _ENRICHMENT_FLAG, _FINGERPRINT_CHARS

__all__ = [
    "CandidateFamily",
    "CandidateRegistry",
    "CandidateSpec",
    "Decision",
    "FeatureScope",
    "MonotoneMode",
    "candidate_feature_names",
    "load_candidate_registry",
]


class CandidateFamily(StrEnum):
    """Визначає сімейство моделі кандидата."""

    RANDOM = "random"
    GBM = "gbm"
    GBM_MISSINGNESS = "gbm_missingness"
    WEIGHTED_INDEX = "weighted_index"
    ISOLATION_FOREST = "isolation_forest"
    LOGISTIC = "logistic"


class MonotoneMode(StrEnum):
    """Визначає режим монотонних обмежень ознак."""

    NONE = "none"
    REFERENCE = "reference"
    SELECTED = "selected"


class FeatureScope(StrEnum):
    """Визначає іменовану підмножину простору ознак."""

    NONE = "none"
    THRESHOLD = "threshold"
    CONTEXT = "context"
    CONTEXT_AUDIT_HISTORY = "context_audit_history"
    V1 = "v1"
    V2 = "v2"
    V3 = "v3"
    V3_WITHOUT_DEAD_DATE = "v3_without_dead_date"
    V3_WITHOUT_CONCENTRATION = "v3_without_concentration"
    V3_WITHOUT_CONTEXT_NOT_ENRICHED = "v3_without_context_not_enriched"
    SUPPORT_V4 = "support_v4"


Decision = Literal["go", "no_go"]


@dataclass(slots=True, frozen=True)
class CandidateSpec:
    """Зберігає параметри конфігурації кандидата з реєстру."""

    name: str
    family: CandidateFamily
    scope: FeatureScope
    variant: str
    monotone: MonotoneMode
    class_weight: ClassWeight
    categorical: bool
    requires_version: FeatureSetVersion
    monotone_features: tuple[str, ...]
    implemented: bool
    note: str


@dataclass(slots=True, frozen=True)
class CandidateRegistry:
    """Зберігає зареєстрованих кандидатів та конфігурацію експерименту."""

    version: str
    reference_candidate: str
    importance_candidate: str
    practical_delta_auc: float
    excluded_cohorts: tuple[str, ...]
    logistic_c_grid: tuple[float, ...]
    extra_pairs: tuple[tuple[str, str], ...]
    scope_ladder: tuple[str, ...]
    candidates: tuple[CandidateSpec, ...]
    source: str

    @property
    def fingerprint(self) -> str:
        """Обчислює криптографічний хеш тексту конфігурації реєстру."""
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()[:_FINGERPRINT_CHARS]


def _spec_from_row(row: Mapping[str, Any], file_name: str) -> CandidateSpec:
    """Створює об'єкт CandidateSpec із рядка конфігурації JSON з валідацією полів."""
    name = str(row.get("name", "")).strip()
    if not name:
        raise ScoringError(f"model development: {file_name} - кандидат без назви")
    try:
        family = CandidateFamily(row["family"])
        scope = FeatureScope(row["feature_scope"])
        monotone = MonotoneMode(row["monotone"])
        class_weight = ClassWeight(row["class_weight"])
        requires_version = FeatureSetVersion(row["requires_version"])
    except (KeyError, ValueError) as exc:
        raise ScoringError(f"model development: {file_name} - кандидат '{name}' описаний хибно: {exc}") from None

    monotone_features = tuple(str(value) for value in row.get("monotone_features", ()))
    unknown = [feature for feature in monotone_features if feature not in FEATURES]
    if unknown:
        raise ScoringError(f"model development: кандидат '{name}' називає ознаки поза реєстром: {', '.join(unknown)}")
    if monotone is MonotoneMode.SELECTED and not monotone_features:
        raise ScoringError(f"model development: кандидат '{name}' з відібраними обмеженнями не називає жодної ознаки")

    return CandidateSpec(
        name=name,
        family=family,
        scope=scope,
        variant=str(row.get("variant", "native")),
        monotone=monotone,
        class_weight=class_weight,
        categorical=bool(row.get("categorical", False)),
        requires_version=requires_version,
        monotone_features=monotone_features,
        implemented=bool(row.get("implemented", True)),
        note=str(row.get("note", "")),
    )


def _validate_registry_metadata(payload: Mapping[str, Any], candidate_names: Sequence[str], path: Path) -> None:
    """Перевіряє наявність обов'язкових кандидатів та дублікатів у реєстрі."""
    duplicated = sorted({name for name in candidate_names if candidate_names.count(name) > 1})
    if duplicated:
        raise ScoringError(f"model development: {path.name} - кандидат повторюється: {', '.join(duplicated)}")

    candidates_set = frozenset(candidate_names)
    reference = str(payload.get("reference_candidate", ""))
    importance = str(payload.get("importance_candidate", ""))

    for role, value in (("опорного", reference), ("важливості", importance)):
        if value not in candidates_set:
            raise ScoringError(f"model development: {path.name} - кандидата {role} немає в переліку: '{value}'")


def load_candidate_registry(path: Path) -> CandidateRegistry:
    """Завантажує та валідує реєстр кандидатів розробки моделі з JSON-файлу."""
    if not path.exists():
        raise ScoringError(f"model development: реєстр кандидатів не знайдено - {path}")

    source = path.read_text(encoding="utf-8")
    payload = json.loads(source)

    threshold = float(payload.get("practical_delta_auc", 0.0))
    if threshold != PRACTICAL_DEV_DELTA_AUC:
        raise ScoringError(
            f"model development: {path.name} називає робочий поріг {threshold}, а протокол - {PRACTICAL_DEV_DELTA_AUC}"
        )

    raw_candidates = payload.get("candidates", ())
    candidates = tuple(_spec_from_row(row, path.name) for row in raw_candidates)
    if not candidates:
        raise ScoringError(f"model development: {path.name} не містить жодного кандидата")

    names = [spec.name for spec in candidates]
    _validate_registry_metadata(payload, names, path)

    extra_pairs = tuple((str(pair[0]), str(pair[1])) for pair in payload.get("extra_pairs", ()))
    ladder = tuple(str(value) for value in payload.get("scope_ladder", ()))
    _validate_scope_ladder(ladder, candidates, extra_pairs, file_name=path.name)

    return CandidateRegistry(
        version=str(payload.get("version", path.stem)),
        reference_candidate=str(payload.get("reference_candidate", "")),
        importance_candidate=str(payload.get("importance_candidate", "")),
        practical_delta_auc=threshold,
        excluded_cohorts=tuple(str(value) for value in payload.get("excluded_cohorts", ())),
        logistic_c_grid=tuple(float(value) for value in payload.get("logistic_c_grid", ())),
        extra_pairs=extra_pairs,
        scope_ladder=ladder,
        candidates=candidates,
        source=source,
    )


def _validate_scope_ladder(
    ladder: Sequence[str],
    candidates: Sequence[CandidateSpec],
    extra_pairs: Sequence[tuple[str, str]],
    *,
    file_name: str,
) -> None:
    """Перевіряє однорідність сімейств і наявність пар порівнянь у драбині scope."""
    by_name = {spec.name: spec for spec in candidates}
    for name in ladder:
        spec = by_name.get(name)
        if spec is None:
            raise ScoringError(
                f"model development: {file_name} - драбина scope називає кандидата поза переліком: '{name}'"
            )
        if spec.family is not CandidateFamily.LOGISTIC:
            raise ScoringError(
                f"model development: {file_name} - щабель драбини '{name}' має сімейство "
                f"{spec.family.value}, а драбина порівнює лише {CandidateFamily.LOGISTIC.value}"
            )

    saved = frozenset((pair[0], pair[1]) for pair in extra_pairs)
    missing = [
        f"{higher} проти {lower}"
        for index, lower in enumerate(ladder)
        for higher in ladder[index + 1 :]
        if (higher, lower) not in saved
    ]
    if missing:
        raise ScoringError(f"model development: {file_name} - пар щаблів немає в extra_pairs: {', '.join(missing)}")


def candidate_feature_names(spec: CandidateSpec, available: Sequence[str]) -> tuple[str, ...]:
    """Фільтрує доступні ознаки відповідно до заданого feature scope кандидата."""
    names = tuple(available)
    match spec.scope:
        case FeatureScope.NONE:
            return ()
        case FeatureScope.THRESHOLD:
            return tuple(name for name in names if FEATURES[name].group is FeatureGroup.THRESHOLD)
        case FeatureScope.CONTEXT:
            return tuple(name for name in names if FEATURES[name].group is FeatureGroup.CONTEXT)
        case FeatureScope.CONTEXT_AUDIT_HISTORY:
            # Ознаки аудиту передаються в available окремо від основного простору ind_tender
            return tuple(
                name for name in names if FEATURES[name].group in (FeatureGroup.CONTEXT, FeatureGroup.AUDIT_HISTORY)
            )
        case FeatureScope.V1:
            return tuple(name for name in names if FEATURES[name].since is FeatureSetVersion.V1)
        case FeatureScope.V2:
            return tuple(name for name in names if FEATURES[name].since in (FeatureSetVersion.V1, FeatureSetVersion.V2))
        case FeatureScope.V3_WITHOUT_DEAD_DATE:
            return tuple(name for name in names if name not in _DEAD_DATE_FEATURES)
        case FeatureScope.V3_WITHOUT_CONCENTRATION:
            return tuple(name for name in names if FEATURES[name].group is not FeatureGroup.CONCENTRATION)
        case FeatureScope.V3_WITHOUT_CONTEXT_NOT_ENRICHED:
            return tuple(name for name in names if name != _ENRICHMENT_FLAG)
        case FeatureScope.SUPPORT_V4:
            # Порядок доменної специфікації задає розкладку колонок матриці, а не порядок переданого простору
            present = frozenset(names)
            return tuple(name for name in SUPPORT_MODEL_FEATURES if name in present)
        case _:
            return names
