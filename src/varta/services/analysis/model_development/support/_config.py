import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, FeatureGroup, FeatureSetVersion
from varta.domain.scoring.gbm import ClassWeight
from varta.domain.scoring.support import (
    SUBJECT_INDICATOR_FEATURES,
    SUPPORT_FEATURE_SET_VERSION,
    SUPPORT_MODEL_FEATURES,
    SUPPORT_MODEL_ID,
    THRESHOLD_BAND_FEATURES,
)
from varta.services.analysis.frozen_scorer import _frozen_feature_names, load_frozen_scorer_spec
from varta.services.analysis.model_development import (
    CandidateFamily,
    CandidateSpec,
    FeatureScope,
    MonotoneMode,
    candidate_feature_names,
    load_candidate_registry,
)
from varta.services.analysis.scoring import _PRECISION_KS, _SEARCH_N_SPLITS, _planned_folds

__all__ = [
    "SUPPORT_CANDIDATES_PATH",
    "ReferenceCandidate",
    "SelectionInterval",
    "SelectionRule",
    "SupportCandidate",
    "SupportCandidateConfig",
    "load_support_candidates",
]

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[6]
SUPPORT_CANDIDATES_PATH: Final[Path] = _REPO_ROOT / "config" / "support_candidates_v1.json"

_MAX_CANDIDATES: Final[int] = 6
_FINGERPRINT_CHARS: Final[int] = 16
_REUSED_FOLD: Final[str] = "reused_2025"
_EVERY_FOLD: Final[str] = "every_fold"
_LOWER_METHOD: Final[str] = "lower"
_ORDER: Final[tuple[str, ...]] = ("fewest_features", "highest_mean_auc")
_ENRICHMENT_DEPENDENT: Final[tuple[str, ...]] = ("entity_kind_code", "buyer_region_code")
# Блоки абляцій прив'язані до доменних констант: розбіжність файлу з кодом зупиняє завантаження
_DOMAIN_BLOCKS: Final[Mapping[str, tuple[str, ...]]] = {
    "enrichment_dependent": _ENRICHMENT_DEPENDENT,
    "audit_history": tuple(
        name for name in SUPPORT_MODEL_FEATURES if FEATURES[name].group is FeatureGroup.AUDIT_HISTORY
    ),
    "subject_indicators": SUBJECT_INDICATOR_FEATURES,
    "threshold_bands": THRESHOLD_BAND_FEATURES,
}


class SelectionInterval(StrEnum):
    """Вид бутстреп-інтервалу парної різниці AUC, на якому стоїть правило вибору."""

    ROW = "row_bootstrap"
    BUYER_CLUSTER = "buyer_cluster_bootstrap"


@dataclass(slots=True, frozen=True)
class SelectionRule:
    """Наперед зафіксоване правило найменшого достатнього кандидата."""

    comparator: str
    margin: float
    interval: SelectionInterval
    folds: tuple[str, ...]
    reference_interval: SelectionInterval | None = None

    def describe(self) -> str:
        """Формулює правило текстом для звіту."""
        folds = ", ".join(self.folds)
        reference = "" if self.reference_interval is None else f"; {self.reference_interval.value} - лише довідково"
        return (
            f"нижня межа 95 % ДІ ({self.interval.value}) ΔAUC проти `{self.comparator}` >= {self.margin:.3f} "
            f"на кожному з фолдів {folds}; серед допустимих - найменше ознак, далі вищий середній AUC; "
            f"немає допустимих - no_candidate; нерозв'язана рівність - tie_unresolved{reference}"
        )


@dataclass(slots=True, frozen=True)
class SupportCandidate:
    """Кандидат області підтримки: базова специфікація без названих блоків ознак."""

    name: str
    drop_blocks: tuple[str, ...]
    feature_names: tuple[str, ...]
    note: str


@dataclass(slots=True, frozen=True)
class ReferenceCandidate:
    """Рецепт замороженого скорера, що перенавчається на рядках області підтримки."""

    name: str
    model_id: str
    feature_set_version: FeatureSetVersion
    feature_names: tuple[str, ...]
    balanced: bool
    registry_path: Path
    spec_path: Path
    note: str


@dataclass(slots=True, frozen=True)
class SupportCandidateConfig:
    """Попередньо зареєстрований перелік кандидатів, процедура меж підтримки й правило вибору."""

    version: str
    registered_at: date
    model_id: str
    feature_scope: FeatureScope
    random_state: int
    bootstrap_repeats: int
    c_grid: tuple[float, ...]
    balanced: bool
    inner_splits: int
    lower_quantile: Fraction
    upper_quantile: Fraction
    selection_folds: tuple[str, ...]
    sensitivity_blocks: tuple[str, ...]
    excluded_folds: tuple[str, ...]
    candidates: tuple[SupportCandidate, ...]
    reference: ReferenceCandidate
    selection: SelectionRule
    precision_ks: tuple[int, ...]
    value_stratum_min_kop: int
    topk_ks: tuple[int, ...]
    topk_refits: int
    competition_targets: tuple[str, ...]
    input_sha256: Mapping[str, str | None]
    source: str

    @property
    def fingerprint(self) -> str:
        """Повертає скорочений SHA-256 тексту файлу як ідентичність реєстрації."""
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()[:_FINGERPRINT_CHARS]

    @property
    def candidate_names(self) -> tuple[str, ...]:
        """Перелічує кандидатів підтримки й референс останнім."""
        return (*(candidate.name for candidate in self.candidates), self.reference.name)

    def candidate(self, name: str) -> SupportCandidate:
        """Повертає кандидата підтримки за назвою."""
        found = next((candidate for candidate in self.candidates if candidate.name == name), None)
        if found is None:
            known = ", ".join(candidate.name for candidate in self.candidates)
            raise ScoringError(f"support candidates: кандидата '{name}' немає серед зареєстрованих ({known})")
        return found


def _file_sha256(path: Path) -> str:
    """Обчислює SHA-256 вмісту файлу."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _require(condition: bool, message: str) -> None:
    """Зупиняє завантаження з поясненням, якщо умова реєстрації порушена."""
    if not condition:
        raise ScoringError(f"support candidates: {message}")


def _fraction(value: Sequence[int], label: str) -> Fraction:
    """Читає квантиль як точний дріб [чисельник, знаменник]."""
    _require(len(value) == 2 and int(value[1]) > 0, f"квантиль {label} має бути парою [чисельник, знаменник]")
    return Fraction(int(value[0]), int(value[1]))


def _base_features(scope: FeatureScope) -> tuple[str, ...]:
    """Розгортає базову специфікацію через реєстр областей ознак."""
    spec = CandidateSpec(
        name="base",
        family=CandidateFamily.LOGISTIC,
        scope=scope,
        variant="common",
        monotone=MonotoneMode.NONE,
        class_weight=ClassWeight.BALANCED,
        categorical=False,
        requires_version=SUPPORT_FEATURE_SET_VERSION,
        monotone_features=(),
        implemented=True,
        note="",
    )
    return candidate_feature_names(spec, tuple(FEATURES))


def _check_blocks(payload: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Звіряє блоки абляцій файлу з доменними константами."""
    blocks = {str(name): tuple(str(item) for item in names) for name, names in payload.items()}
    _require(set(blocks) == set(_DOMAIN_BLOCKS), f"блоки {sorted(blocks)} не збігаються з {sorted(_DOMAIN_BLOCKS)}")
    for name, names in blocks.items():
        _require(names == _DOMAIN_BLOCKS[name], f"блок {name} розійшовся з доменною специфікацією")
    return blocks


def _candidates(
    rows: Sequence[Mapping[str, Any]], blocks: Mapping[str, tuple[str, ...]], base: tuple[str, ...]
) -> tuple[SupportCandidate, ...]:
    """Розгортає кандидатів як базову специфікацію без названих блоків."""
    result: list[SupportCandidate] = []
    for row in rows:
        name = str(row.get("name", "")).strip()
        _require(bool(name), "кандидат без назви")
        drops = tuple(str(block) for block in row.get("drop_blocks", ()))
        unknown = [block for block in drops if block not in blocks]
        _require(not unknown, f"кандидат '{name}' називає невідомі блоки: {', '.join(unknown)}")
        dropped = {feature for block in drops for feature in blocks[block]}
        names = tuple(feature for feature in base if feature not in dropped)
        _require(bool(names), f"кандидат '{name}' не має жодної ознаки")
        result.append(
            SupportCandidate(name=name, drop_blocks=drops, feature_names=names, note=str(row.get("note", "")))
        )
    return tuple(result)


def _reference(
    payload: Mapping[str, Any], repo_root: Path, expected: Mapping[str, str | None]
) -> tuple[ReferenceCandidate, tuple[float, ...]]:
    """Відтворює рецепт замороженого скорера з його реєстру й специфікації лише на читання."""
    registry_path = repo_root / str(payload["registry"])
    spec_path = repo_root / str(payload["scorer_spec"])
    for key, path in (("reference_registry", registry_path), ("reference_spec", spec_path)):
        _require(path.exists(), f"{key} не знайдено - {path}")
        _require(_file_sha256(path) == expected.get(key), f"{key} {path.name} не відповідає зареєстрованому хешу")

    registry = load_candidate_registry(registry_path)
    spec = load_frozen_scorer_spec(spec_path, registry)
    candidate = next(item for item in registry.candidates if item.name == spec.candidate)
    reference = ReferenceCandidate(
        name=str(payload["name"]),
        model_id=spec.candidate,
        feature_set_version=spec.feature_set_version,
        feature_names=_frozen_feature_names(candidate, spec.feature_set_version),
        balanced=candidate.class_weight is ClassWeight.BALANCED,
        registry_path=registry_path,
        spec_path=spec_path,
        note=str(payload.get("note", "")),
    )
    return reference, registry.logistic_c_grid


def _selection_rule(payload: Mapping[str, Any], reference: str, folds: tuple[str, ...]) -> SelectionRule:
    """Перевіряє, що правило вибору таке, як зареєстровано: кожен фолд, запас, порядок рівностей."""
    rule_folds = tuple(str(fold) for fold in payload.get("folds", ()))
    _require(_REUSED_FOLD not in rule_folds, f"{_REUSED_FOLD} не може брати участі у виборі")
    _require(rule_folds == folds, f"фолди правила {rule_folds} не збігаються з фолдами вибору {folds}")
    _require(str(payload.get("aggregation")) == _EVERY_FOLD, f"правило має агрегувати як {_EVERY_FOLD}")
    _require(tuple(payload.get("order", ())) == _ORDER, f"порядок вибору має бути {_ORDER}")
    _require(str(payload.get("comparator")) == reference, "порівняння ведеться лише проти референса")
    margin = float(payload["margin"])
    _require(margin < 0.0, "запас неменшовартісності має бути від'ємним")
    try:
        interval = SelectionInterval(str(payload["interval"]))
        auxiliary = SelectionInterval(str(payload["reference_interval"]))
    except (KeyError, ValueError):
        raise ScoringError(
            "support candidates: інтервали правила мають бути row_bootstrap або buyer_cluster_bootstrap"
        ) from None
    _require(auxiliary is not interval, "довідковий інтервал має відрізнятися від того, що вирішує")
    return SelectionRule(
        comparator=reference, margin=margin, interval=interval, folds=rule_folds, reference_interval=auxiliary
    )


def _folds(payload: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Звіряє фолди вибору з протоколом і перевіряє виключення reused_2025."""
    selection = tuple(str(fold) for fold in payload.get("selection", ()))
    excluded = tuple(str(fold) for fold in payload.get("excluded", ()))
    development = tuple(fold.fold_id for fold in _planned_folds() if fold.cohort_status == "development")
    _require(_REUSED_FOLD in excluded, f"{_REUSED_FOLD} має бути виключеним із розробки")
    _require(_REUSED_FOLD not in selection, f"{_REUSED_FOLD} не може бути фолдом вибору")
    _require(selection == development, f"фолди вибору {selection} не збігаються з протоколом {development}")
    return selection, tuple(str(block) for block in payload.get("sensitivity", ())), excluded


def load_support_candidates(
    path: Path = SUPPORT_CANDIDATES_PATH, *, repo_root: Path = _REPO_ROOT
) -> SupportCandidateConfig:
    """Завантажує й валідує попередньо зареєстрований перелік кандидатів області підтримки."""
    _require(path.exists(), f"реєстр кандидатів не знайдено - {path}")
    source = path.read_text(encoding="utf-8")
    payload = json.loads(source)

    _require(str(payload.get("model_id")) == SUPPORT_MODEL_ID, f"model_id має бути {SUPPORT_MODEL_ID}")
    _require(
        FeatureSetVersion(str(payload.get("feature_set_version"))) is SUPPORT_FEATURE_SET_VERSION,
        f"набір ознак має бути {SUPPORT_FEATURE_SET_VERSION.value}",
    )
    scope = FeatureScope(str(payload.get("feature_scope")))
    _require(scope is FeatureScope.SUPPORT_V4, f"область ознак має бути {FeatureScope.SUPPORT_V4.value}")
    base = _base_features(scope)
    _require(base == SUPPORT_MODEL_FEATURES, "базова специфікація розійшлася з SUPPORT_MODEL_FEATURES")

    expected: dict[str, str | None] = {
        str(key): (None if value is None else str(value)) for key, value in payload.get("input_sha256", {}).items()
    }
    reference, registry_grid = _reference(payload["reference"], repo_root, expected)
    candidates = _candidates(payload.get("candidates", ()), _check_blocks(payload.get("feature_blocks", {})), base)
    names = [*(candidate.name for candidate in candidates), reference.name]
    _require(
        len(names) <= _MAX_CANDIDATES, f"зареєстровано {len(names)} кандидатів, дозволено не більше {_MAX_CANDIDATES}"
    )
    _require(len(set(names)) == len(names), "назви кандидатів повторюються")

    logistic = payload["logistic"]
    c_grid = tuple(float(value) for value in logistic["c_grid"])
    _require(c_grid == registry_grid, f"сітка C {c_grid} не збігається із сіткою замороженого реєстру {registry_grid}")
    balanced = str(logistic["class_weight"]) == ClassWeight.BALANCED.value
    _require(balanced == reference.balanced, "вага класів кандидатів має збігатися з референсом")
    inner_splits = int(logistic["inner_splits"])
    _require(inner_splits == _SEARCH_N_SPLITS, f"inner CV має мати {_SEARCH_N_SPLITS} розбиттів, як у референса")

    support = payload["support"]
    _require(
        str(support.get("quantile_method")) == _LOWER_METHOD, f"квантиль меж має рахуватися методом {_LOWER_METHOD}"
    )
    lower = _fraction(support["lower_quantile"], "lower")
    upper = _fraction(support["upper_quantile"], "upper")
    _require(0 < lower < upper < 1, "квантилі меж мають задовольняти 0 < lower < upper < 1")

    selection_folds, sensitivity, excluded = _folds(payload["folds"])
    metrics = payload["metrics"]
    topk = metrics["topk"]
    precision_ks = tuple(int(value) for value in metrics["precision_ks"])
    _require(precision_ks == _PRECISION_KS, f"P@k мають бути {_PRECISION_KS}, як у протоколу")
    refits = int(topk["bootstrap_refits"])
    _require(refits >= 2, "стійкість топ-K потребує щонайменше двох перенавчань")

    return SupportCandidateConfig(
        version=str(payload["version"]),
        registered_at=date.fromisoformat(str(payload["registered_at"])),
        model_id=SUPPORT_MODEL_ID,
        feature_scope=scope,
        random_state=int(payload["random_state"]),
        bootstrap_repeats=int(payload["bootstrap_repeats"]),
        c_grid=c_grid,
        balanced=balanced,
        inner_splits=inner_splits,
        lower_quantile=lower,
        upper_quantile=upper,
        selection_folds=selection_folds,
        sensitivity_blocks=sensitivity,
        excluded_folds=excluded,
        candidates=candidates,
        reference=reference,
        selection=_selection_rule(payload["selection_rule"], reference.name, selection_folds),
        precision_ks=precision_ks,
        value_stratum_min_kop=int(metrics["value_stratum_min_kop"]),
        topk_ks=tuple(int(value) for value in topk["ks"]),
        topk_refits=refits,
        competition_targets=tuple(str(value) for value in metrics["competition_targets"]),
        input_sha256=expected,
        source=source,
    )
