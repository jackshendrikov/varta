import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import (
    FEATURES,
    RESERVED_CATEGORY_CODES,
    CategoryState,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
    LabelProvenance,
    RobustScalerParams,
    feature_space,
)
from varta.domain.scoring.categorical import fold_seen_category_codes, map_unseen_categories_to_unknown
from varta.domain.scoring.gbm import ClassWeight, GBMScorer
from varta.domain.scoring.isolation import IsolationForestScorer
from varta.domain.scoring.logistic import LearnedAdditiveIndexScorer
from varta.domain.scoring.weighted_index import WeightedIndexScorer
from varta.domain.segments import Segment
from varta.services.analysis.audit_labels import binary_labels_from_audit

# Метрики, розбиття й підбір беруться з модуля замороженого протоколу, а не дублюються тут: два
# обчислення тих самих чисел розходяться при першій же зміні, і тоді таблиця абляції порівнювалася б
# із замороженим протоколом за іншими правилами, ніж усередині себе.
from varta.services.analysis.scoring import (
    _ADR_010_TRAIN_FLOOR,
    _BOOTSTRAP_PERCENTILES,
    _BOOTSTRAP_REPEATS,
    _CUTOFF_EPSILON,
    _DEVELOPMENT_END,
    _EVALUATION_LABEL_BASIS,
    _GROUP_BLOCK_ID,
    _LABEL_AVAILABILITY_COLUMN,
    _PRECISION_KS,
    _SEARCH_N_ITER,
    _SEARCH_N_SPLITS,
    PRACTICAL_DEV_DELTA_AUC,
    BlockKind,
    CohortStatus,
    FoldSpec,
    TuningGrid,
    UnifiedMetrics,
    _auc_roc,
    _average_precision,
    _bootstrap_auc_ci_by_buyer,
    _buyer_disjoint_split,
    _fit_block_scaler,
    _fit_cutoff,
    _fold_local_categories,
    _forward_block_splits,
    _impute_and_scale,
    _labeled_intersection,
    _monotone_constraints,
    _precision_at_k,
    _raw_matrix,
    _read_protocol_labels,
    _search_gbm_params,
    _unified_metrics,
    development_folds,
    feature_set_fingerprint,
    load_scoring_weights,
    load_tuning_grid,
    missingness_matrix,
    training_labels_for_fold,
)

_REPO_ROOT: Final = Path(__file__).resolve().parents[4]
MODEL_DEVELOPMENT_REGISTRY_PATH: Final = _REPO_ROOT / "config" / "model_development_v1.json"

_POPULATION_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "regime_date", "buyer_id")
_SILVER_COLUMNS: Final[tuple[str, ...]] = ("id", "segment", "regime_date", "buyer_id")
_LABEL_COLUMN: Final = "label"
_FINGERPRINT_CHARS: Final = 16
# Ознаки, датовані contract_date_signed: поле обривається у травні 2024, тож на пізніших
# рядках їх немає структурно. Перелік є даними абляції drop_dead_date, а не оптимізацією.
_DEAD_DATE_FEATURES: Final[frozenset[str]] = frozenset({"days_to_award", "supplier_age_days"})
_ENRICHMENT_FLAG: Final = "context_not_enriched"
# Пакети §14.4: A - контекст і спостережена історія постачальника, B - історія пари замовник-постачальник.
_PACKAGE_GROUPS: Final[Mapping[str, tuple[FeatureGroup, ...]]] = {
    "package_a": (FeatureGroup.CONTEXT, FeatureGroup.SUPPLIER_HISTORY),
    "package_b": (FeatureGroup.PAIR_HISTORY,),
}
# Перестановок на групу: середнє з п'яти стабілізує оцінку, не роблячи прогін дорожчим за сам підбір.
_PERMUTATION_REPEATS: Final = 5
_PREDICTION_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "block", "candidate", "score", "label")
_PRACTICAL_DELTA_NOTE: Final = (
    "Робочий поріг узгоджено до прогону: він фіксує, яку різницю визнано вартою зміни моделі, і не є "
    "критерієм статистичної значущості - помилки першого роду він не контролює."
)


class CandidateFamily(StrEnum):
    """Сімейство моделі кандидата; визначає, яку матрицю він отримує і що саме підбирається."""

    RANDOM = "random"
    GBM = "gbm"
    GBM_MISSINGNESS = "gbm_missingness"
    WEIGHTED_INDEX = "weighted_index"
    ISOLATION_FOREST = "isolation_forest"
    LOGISTIC = "logistic"


class MonotoneMode(StrEnum):
    """Режим обмежень напряму: без них, за довідником ваг або лише для названих у довіднику ознак."""

    NONE = "none"
    REFERENCE = "reference"
    SELECTED = "selected"


class FeatureScope(StrEnum):
    """Іменована підмножина простору ознак; склад виводиться з реєстру, а не перелічується в коді."""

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


Decision = Literal["go", "no_go"]


@dataclass(slots=True, frozen=True)
class CandidateSpec:
    """Один рядок реєстру кандидатів: що навчається, на яких ознаках і з якими пріорами."""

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
    """Реєстр кандидатів із config/model_development_<версія>.json разом із текстом для відбитка."""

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
        """sha256 тексту довідника: зміна складу кандидатів лишає слід у звіті прогону."""
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()[:_FINGERPRINT_CHARS]


def _spec_from_row(row: Mapping[str, Any], file_name: str) -> CandidateSpec:
    """Рядок JSON -> CandidateSpec із перевіркою кожного перерахування; невідоме значення зупиняє прогін."""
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


def load_candidate_registry(path: Path) -> CandidateRegistry:
    """Читає реєстр кандидатів порівняння; робочий поріг звіряється з константою протоколу.

    Перелік кандидатів - дані, а не код: додавання абляції не має правити модуль. Але робочий поріг
    користі має одне джерело, тому розбіжність довідника з PRACTICAL_DEV_DELTA_AUC зупиняє прогін -
    інакше звіт називав би поріг, за яким рішення насправді не приймалося.
    """
    if not path.exists():
        raise ScoringError(f"model development: реєстр кандидатів не знайдено - {path}")
    source = path.read_text(encoding="utf-8")
    payload = json.loads(source)
    threshold = float(payload.get("practical_delta_auc", 0.0))
    if threshold != PRACTICAL_DEV_DELTA_AUC:
        raise ScoringError(
            f"model development: {path.name} називає робочий поріг {threshold}, а протокол - {PRACTICAL_DEV_DELTA_AUC}"
        )
    candidates = tuple(_spec_from_row(row, path.name) for row in payload.get("candidates", ()))
    if not candidates:
        raise ScoringError(f"model development: {path.name} не містить жодного кандидата")
    names = [spec.name for spec in candidates]
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise ScoringError(f"model development: {path.name} - кандидат повторюється: {', '.join(duplicated)}")
    reference = str(payload.get("reference_candidate", ""))
    importance = str(payload.get("importance_candidate", ""))
    for role, value in (("опорного", reference), ("важливості", importance)):
        if value not in names:
            raise ScoringError(f"model development: {path.name} - кандидата {role} немає в переліку: '{value}'")
    extra_pairs = tuple((str(pair[0]), str(pair[1])) for pair in payload.get("extra_pairs", ()))
    ladder = tuple(str(value) for value in payload.get("scope_ladder", ()))
    _validate_scope_ladder(ladder, candidates, extra_pairs, file_name=path.name)
    return CandidateRegistry(
        version=str(payload.get("version", path.stem)),
        reference_candidate=reference,
        importance_candidate=importance,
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
    """Драбина вибору scope має бути вимірюваною: ті самі моделі, і кожна пара щаблів збережена.

    Щаблі різного сімейства порівнювали б не обсяг набору ознак, а класи моделей. Відсутня пара в
    extra_pairs дала б невизначену різницю, яку правило прочитало б як відсутність приросту, тож
    вибір мовчки лишився б на нижньому щаблі.
    """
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
    saved = {(pair[0], pair[1]) for pair in extra_pairs}
    missing = [
        f"{higher} проти {lower}"
        for index, lower in enumerate(ladder)
        for higher in ladder[index + 1 :]
        if (higher, lower) not in saved
    ]
    if missing:
        raise ScoringError(f"model development: {file_name} - пар щаблів немає в extra_pairs: {', '.join(missing)}")


def candidate_feature_names(spec: CandidateSpec, available: Sequence[str]) -> tuple[str, ...]:
    """Склад ознак кандидата в порядку реєстру; підмножина виводиться з FeatureSpec, а не з переліку в коді."""
    names = tuple(available)
    if spec.scope is FeatureScope.NONE:
        return ()
    if spec.scope is FeatureScope.THRESHOLD:
        return tuple(name for name in names if FEATURES[name].group is FeatureGroup.THRESHOLD)
    if spec.scope is FeatureScope.CONTEXT:
        return tuple(name for name in names if FEATURES[name].group is FeatureGroup.CONTEXT)
    if spec.scope is FeatureScope.CONTEXT_AUDIT_HISTORY:
        # Блок історії моніторингу не належить простору ind_tender, тому приходить у available окремо.
        return tuple(
            name for name in names if FEATURES[name].group in (FeatureGroup.CONTEXT, FeatureGroup.AUDIT_HISTORY)
        )
    if spec.scope is FeatureScope.V1:
        return tuple(name for name in names if FEATURES[name].since is FeatureSetVersion.V1)
    if spec.scope is FeatureScope.V2:
        return tuple(name for name in names if FEATURES[name].since in (FeatureSetVersion.V1, FeatureSetVersion.V2))
    if spec.scope is FeatureScope.V3_WITHOUT_DEAD_DATE:
        return tuple(name for name in names if name not in _DEAD_DATE_FEATURES)
    if spec.scope is FeatureScope.V3_WITHOUT_CONCENTRATION:
        return tuple(name for name in names if FEATURES[name].group is not FeatureGroup.CONCENTRATION)
    if spec.scope is FeatureScope.V3_WITHOUT_CONTEXT_NOT_ENRICHED:
        return tuple(name for name in names if name != _ENRICHMENT_FLAG)
    return names


def _released(version: FeatureSetVersion) -> frozenset[FeatureSetVersion]:
    """Версії набору, випущені не пізніше за задану; потрібні, щоб відсіяти кандидата без своїх ознак."""
    order = (FeatureSetVersion.V1, FeatureSetVersion.V2, FeatureSetVersion.V3)
    return frozenset(order[: order.index(version) + 1])


# ── парна різниця AUC з довірчим інтервалом ─────────────────────────────────


def _delta_auc_ci(
    y_true: npt.NDArray[np.int8],
    scores_a: npt.NDArray[np.float64],
    scores_b: npt.NDArray[np.float64],
    *,
    random_state: int,
    repeats: int = _BOOTSTRAP_REPEATS,
    buyer_ids: Sequence[str] | None = None,
) -> dict[str, float | int] | None:
    """Перцентильний інтервал різниці AUC двох кандидатів на спільних рядках.

    Ресемпл спільний для обох кандидатів: незалежні інтервали кожного з них перекривалися б навіть
    тоді, коли на кожному ресемплі один стабільно кращий за другий, бо в них входить і спільна
    мінливість складу вибірки. Одиницею ресемплу може бути рядок або замовник: процедури одного
    замовника корельовані, тож кластерний варіант ширший і подається поруч, а не замість.
    Однокласовий ресемпл пропускається - різниця невизначених AUC змісту не має.
    """
    if len(np.unique(y_true)) < 2:
        return None
    rng = np.random.default_rng(random_state)
    blocks: list[npt.NDArray[np.intp]]
    if buyer_ids is None:
        blocks = [np.array([position], dtype=np.intp) for position in range(len(y_true))]
    else:
        if len(buyer_ids) != len(y_true):
            raise ScoringError(f"model development: {len(buyer_ids)} замовників на {len(y_true)} мічених рядків")
        clusters: dict[str, list[int]] = {}
        for position, buyer in enumerate(buyer_ids):
            clusters.setdefault(buyer, []).append(position)
        # Ключі впорядковані: склад ресемплу має залежати від seed, а не від порядку читання рядків.
        blocks = [np.array(clusters[buyer], dtype=np.intp) for buyer in sorted(clusters)]
    values: list[float] = []
    for _ in range(repeats):
        chosen = rng.integers(0, len(blocks), len(blocks))
        index = np.concatenate([blocks[int(i)] for i in chosen])
        resampled = y_true[index]
        if len(np.unique(resampled)) < 2:
            continue
        auc_a = _auc_roc(resampled, scores_a[index])
        auc_b = _auc_roc(resampled, scores_b[index])
        if auc_a is None or auc_b is None:
            continue
        values.append(auc_a - auc_b)
    if not values:
        return None
    low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
    interval: dict[str, float | int] = {"low": float(low), "high": float(high), "n_bootstrap": len(values)}
    if buyer_ids is not None:
        interval["n_clusters"] = len(blocks)
    return interval


@dataclass(slots=True, frozen=True)
class DeltaWithCI:
    """Різниця кандидата з опорною моделлю на спільному міченому перетині блоку."""

    candidate: str
    reference: str
    n_labeled: int
    auc_candidate: float | None
    auc_reference: float | None
    delta_auc: float | None
    delta_auc_ci: Mapping[str, float | int] | None
    delta_auc_ci_by_buyer: Mapping[str, float | int] | None
    delta_average_precision: float | None
    delta_lift_at_k: Mapping[str, float]
    exceeds_practical_threshold: bool

    def as_dict(self) -> dict[str, Any]:
        """Рядок парного порівняння для JSON-звіту."""
        return {
            "candidate": self.candidate,
            "reference": self.reference,
            "n_labeled": self.n_labeled,
            "auc_candidate": self.auc_candidate,
            "auc_reference": self.auc_reference,
            "delta_auc": self.delta_auc,
            "delta_auc_ci": None if self.delta_auc_ci is None else dict(self.delta_auc_ci),
            "delta_auc_ci_by_buyer": (None if self.delta_auc_ci_by_buyer is None else dict(self.delta_auc_ci_by_buyer)),
            "delta_average_precision": self.delta_average_precision,
            "delta_lift_at_k": dict(self.delta_lift_at_k),
            "practical_threshold": PRACTICAL_DEV_DELTA_AUC,
            "exceeds_practical_threshold": self.exceeds_practical_threshold,
        }


def _lift_at_k(
    y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64], tender_ids: Sequence[str]
) -> dict[str, float]:
    """Ліфт у топ-k відносно частки позитивного класу; без позитивних рядків ліфт не визначений."""
    positive_rate = float(np.count_nonzero(y_true == 1)) / len(y_true) if len(y_true) else 0.0
    if positive_rate <= 0.0:
        return {}
    precision = _precision_at_k(y_true, scores, tender_ids, _PRECISION_KS)
    return {k: value / positive_rate for k, value in precision.items()}


def _paired_delta(
    y_true: npt.NDArray[np.int8],
    scores_candidate: npt.NDArray[np.float64],
    scores_reference: npt.NDArray[np.float64],
    tender_ids: Sequence[str],
    buyer_ids: Sequence[str],
    *,
    candidate: str,
    reference: str,
    random_state: int,
    bootstrap_repeats: int,
) -> DeltaWithCI:
    """Повна різниця пари: AUC з інтервалами двох схем ресемплу, AP і ліфт у топ-k."""
    auc_candidate = _auc_roc(y_true, scores_candidate)
    auc_reference = _auc_roc(y_true, scores_reference)
    delta = None if auc_candidate is None or auc_reference is None else auc_candidate - auc_reference
    ap_candidate = _average_precision(y_true, scores_candidate)
    ap_reference = _average_precision(y_true, scores_reference)
    lift_candidate = _lift_at_k(y_true, scores_candidate, tender_ids)
    lift_reference = _lift_at_k(y_true, scores_reference, tender_ids)
    return DeltaWithCI(
        candidate=candidate,
        reference=reference,
        n_labeled=len(y_true),
        auc_candidate=auc_candidate,
        auc_reference=auc_reference,
        delta_auc=delta,
        delta_auc_ci=_delta_auc_ci(
            y_true, scores_candidate, scores_reference, random_state=random_state, repeats=bootstrap_repeats
        ),
        delta_auc_ci_by_buyer=_delta_auc_ci(
            y_true,
            scores_candidate,
            scores_reference,
            random_state=random_state,
            repeats=bootstrap_repeats,
            buyer_ids=buyer_ids,
        ),
        delta_average_precision=(None if ap_candidate is None or ap_reference is None else ap_candidate - ap_reference),
        delta_lift_at_k={k: lift_candidate[k] - lift_reference[k] for k in lift_candidate if k in lift_reference},
        exceeds_practical_threshold=delta is not None and delta >= PRACTICAL_DEV_DELTA_AUC,
    )


# ── правило зупинки ─────────────────────────────────────────────────────────


@dataclass(slots=True, frozen=True)
class GoNoGo:
    """Рішення про продовження: який кандидат дав робочий приріст на кожному development-фолді."""

    decision: Decision
    reference: str
    practical_delta_auc: float
    blocks: tuple[str, ...]
    qualifying: tuple[str, ...]
    rule: str
    note: str

    def as_dict(self) -> dict[str, Any]:
        """Рішення у форматі JSON-звіту."""
        return {
            "decision": self.decision,
            "reference": self.reference,
            "practical_delta_auc": self.practical_delta_auc,
            "blocks": list(self.blocks),
            "qualifying": list(self.qualifying),
            "rule": self.rule,
            "note": self.note,
        }


def _clears(delta: float | None, practical_delta_auc: float) -> bool:
    """Невизначена різниця кваліфікацією не є: однокласовий перетин не дорівнює нульовому приросту."""
    return delta is not None and delta >= practical_delta_auc


def _go_no_go(
    deltas: Mapping[str, Mapping[str, float | None]], *, reference: str, practical_delta_auc: float
) -> GoNoGo:
    """Кандидат проходить, лише якщо перевищив робочий поріг на КОЖНОМУ хронологічному фолді розвитку.

    Виграш на одному фолді з двох - не стійкий результат, а різниця складу вікон: частка позитивного
    класу між фолдами різна, тож окремий фолд легко дає приріст, який не повторюється. Невизначена
    різниця (однокласовий перетин) кваліфікацією не є й нулем не замінюється.
    """
    blocks = tuple(deltas)
    candidates = sorted({name for record in deltas.values() for name in record} - {reference})
    qualifying = tuple(
        name
        for name in candidates
        if blocks and all(_clears(deltas[block].get(name), practical_delta_auc) for block in blocks)
    )
    return GoNoGo(
        decision="go" if qualifying else "no_go",
        reference=reference,
        practical_delta_auc=practical_delta_auc,
        blocks=blocks,
        qualifying=qualifying,
        rule=(
            f"ΔAUC ≥ {practical_delta_auc:.3f} над `{reference}` на кожному з фолдів "
            f"{', '.join(blocks) if blocks else '—'}"
        ),
        note=_PRACTICAL_DELTA_NOTE,
    )


# ── драбина feature scope ───────────────────────────────────────────────────


@dataclass(slots=True, frozen=True)
class ScopeStep:
    """Один крок драбини: претендент проти поточного обраного набору на кожному хронологічному фолді."""

    candidate: str
    incumbent: str
    delta_auc_by_block: Mapping[str, float | None]
    accepted: bool

    def as_dict(self) -> dict[str, Any]:
        """Крок драбини для JSON-звіту."""
        return {
            "candidate": self.candidate,
            "incumbent": self.incumbent,
            "delta_auc_by_block": dict(self.delta_auc_by_block),
            "accepted": self.accepted,
        }


@dataclass(slots=True, frozen=True)
class ScopeSelection:
    """Результат наперед зафіксованого правила вибору обсягу набору ознак."""

    selected: str
    ladder: tuple[str, ...]
    practical_delta_auc: float
    blocks: tuple[str, ...]
    steps: tuple[ScopeStep, ...]
    rule: str

    def as_dict(self) -> dict[str, Any]:
        """Вибір scope у форматі JSON-звіту."""
        return {
            "selected": self.selected,
            "ladder": list(self.ladder),
            "practical_delta_auc": self.practical_delta_auc,
            "blocks": list(self.blocks),
            "steps": [step.as_dict() for step in self.steps],
            "rule": self.rule,
            "note": _PRACTICAL_DELTA_NOTE,
        }


def _scope_selection(
    deltas: Mapping[str, Mapping[tuple[str, str], float | None]], *, ladder: Sequence[str], practical_delta_auc: float
) -> ScopeSelection | None:
    """Обсяг набору ознак за правилом, зафіксованим до прогону: ширший береться лише за приріст.

    Рух іде знизу: поточним обраним є найменший щабель, а наступний приймається тільки тоді, коли
    перевищив робочий поріг над ПОТОЧНИМ обраним на кожному хронологічному фолді. Після відхилення
    щабля наступний міряється проти того, що лишився обраним, а не проти відхиленого - інакше
    приріст рахувався б від набору, який у підсумковій моделі не використовується. Блок за
    замовниками і когорта 2025 року в рішення не входять: перший перевіряє перенос між замовниками,
    друга взагалі не оцінюється на етапі розвитку.
    """
    rungs = tuple(ladder)
    if not rungs:
        return None
    blocks = tuple(deltas)
    current = rungs[0]
    steps: list[ScopeStep] = []
    for challenger in rungs[1:]:
        by_block: dict[str, float | None] = {block: deltas[block].get((challenger, current)) for block in blocks}
        accepted = bool(blocks) and all(_clears(by_block[block], practical_delta_auc) for block in blocks)
        steps.append(ScopeStep(candidate=challenger, incumbent=current, delta_auc_by_block=by_block, accepted=accepted))
        if accepted:
            current = challenger
    return ScopeSelection(
        selected=current,
        ladder=rungs,
        practical_delta_auc=practical_delta_auc,
        blocks=blocks,
        steps=tuple(steps),
        rule=(
            f"ΔAUC ≥ {practical_delta_auc:.3f} над поточним обраним щаблем на кожному з фолдів "
            f"{', '.join(blocks) if blocks else '—'}; щаблі {' → '.join(rungs)}"
        ),
    )


# ── навчання одного кандидата ───────────────────────────────────────────────


def _gbm_matrices(
    train: pl.DataFrame, evaluation: pl.DataFrame, names: Sequence[str], categorical: Sequence[str]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Сирі матриці блоку; коди категорій, не бачені в його train, зводяться в оцінюванні до UNKNOWN."""
    train_matrix = _raw_matrix(train, names)
    evaluation_matrix = _fold_local_categories(
        train_matrix, _raw_matrix(evaluation, names), feature_names=names, categorical_features=categorical
    )
    return train_matrix, evaluation_matrix


def _candidate_categorical(spec: CandidateSpec, names: Sequence[str]) -> tuple[str, ...]:
    """Колонки, подані LightGBM як номінальні: лише категорійні за реєстром і лише коли кандидат цього просить."""
    if not spec.categorical:
        return ()
    return tuple(name for name in names if FEATURES[name].dtype is FeatureDtype.CATEGORICAL)


def _candidate_constraints(
    spec: CandidateSpec, names: Sequence[str], signed_weights: Mapping[str, float]
) -> tuple[int, ...] | None:
    """Вектор напрямів кандидата: без обмежень, усі з довідника ваг або лише названі в реєстрі кандидатів."""
    if spec.monotone is MonotoneMode.NONE:
        return None
    if spec.monotone is MonotoneMode.REFERENCE:
        return _monotone_constraints(names, signed_weights)
    selected = set(spec.monotone_features)
    return tuple(int(np.sign(signed_weights.get(name, 0.0))) if name in selected else 0 for name in names)


@dataclass(slots=True, frozen=True)
class _Fitted:
    """Навчений кандидат: бали вікна оцінювання плюс те, що потрібно для перестановочної важливості."""

    feature_names: tuple[str, ...]
    categorical_features: tuple[str, ...]
    scores: npt.NDArray[np.float64]
    tuning: dict[str, Any] | None
    evaluation_matrix: npt.NDArray[np.float64] | None
    score_fn: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]] | None


@dataclass(slots=True, frozen=True)
class _LogisticPreprocessor:
    """Train-фітоване перетворення адитивної моделі без порядкової семантики кодів категорій."""

    source_feature_names: tuple[str, ...]
    numeric_feature_names: tuple[str, ...]
    categorical_feature_names: tuple[str, ...]
    category_levels: Mapping[str, tuple[int, ...]]
    scaler: RobustScalerParams

    @property
    def output_feature_names(self) -> tuple[str, ...]:
        """Імена фактичних колонок моделі: числа, one-hot категорії та прапорці пропусків."""
        categories = tuple(
            f"{name}=={code}" for name in self.categorical_feature_names for code in self.category_levels[name]
        )
        missing = tuple(f"{name}__missing" for name in self.source_feature_names)
        return (*self.numeric_feature_names, *categories, *missing)

    def transform(self, frame: pl.DataFrame) -> npt.NDArray[np.float64]:
        """Застосовує статистики train і зводить небачені категорії до зарезервованого UNKNOWN."""
        parts: list[npt.NDArray[np.float64]] = []
        if self.numeric_feature_names:
            parts.append(_impute_and_scale(frame, self.numeric_feature_names, self.scaler))
        if self.categorical_feature_names:
            raw = _raw_matrix(frame, self.categorical_feature_names)
            seen = {name: frozenset(levels) for name, levels in self.category_levels.items()}
            mapped = map_unseen_categories_to_unknown(
                raw, feature_names=self.categorical_feature_names, seen_codes=seen
            )
            mapped[np.isnan(mapped)] = float(RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN])
            parts.extend(
                (mapped[:, index] == float(code)).astype(np.float64).reshape(-1, 1)
                for index, name in enumerate(self.categorical_feature_names)
                for code in self.category_levels[name]
            )
        parts.append(missingness_matrix(frame, self.source_feature_names))
        return np.hstack(parts)


def _fit_logistic_preprocessor(
    train: pl.DataFrame, feature_names: Sequence[str], *, block_id: str
) -> _LogisticPreprocessor:
    """Підбирає scaler і словник категорій тільки на переданій навчальній частині фолду."""
    names = tuple(feature_names)
    categorical = tuple(name for name in names if FEATURES[name].dtype is FeatureDtype.CATEGORICAL)
    numeric = tuple(name for name in names if name not in set(categorical))
    scaler = _fit_block_scaler(train, numeric, block_id=block_id)
    raw = _raw_matrix(train, names)
    seen = fold_seen_category_codes(raw, feature_names=names, categorical_features=categorical)
    reserved = frozenset(RESERVED_CATEGORY_CODES.values())
    levels = {name: tuple(sorted(seen[name] | reserved)) for name in categorical}
    return _LogisticPreprocessor(names, numeric, categorical, levels, scaler)


def _search_logistic_c(
    train: pl.DataFrame,
    *,
    feature_names: Sequence[str],
    c_grid: Sequence[float],
    balanced: bool,
    n_splits: int = _SEARCH_N_SPLITS,
) -> dict[str, Any]:
    """Підбір сили регуляризації на тих самих inner forward-фолдах, що й для бустингу.

    Простір пошуку приходить із довідника кандидатів: коефіцієнт у логіці не хардкодиться. Правило
    те саме, що в GBM - навчальна частина фолду строго раніша за валідаційну, а мітки в ній обрізані
    межею доступності її власного дня.
    """
    if not c_grid:
        raise ScoringError("model development: довідник не називає жодного значення C для адитивного індексу")
    ordered = train.sort(["regime_date", "tender_id"])
    y_sorted = ordered.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8)
    dates_sorted = ordered.get_column("regime_date").to_list()
    availability_sorted = ordered.get_column(_LABEL_AVAILABILITY_COLUMN).to_list()
    splits = _forward_block_splits(dates_sorted, n_splits=n_splits)
    trials: list[dict[str, Any]] = []
    best_c, best_score = float(c_grid[0]), None
    for value in c_grid:
        fold_scores: list[float] = []
        fold_iterations: list[int] = []
        fold_converged: list[bool] = []
        for original_train_index, valid_index in splits:
            cutoff = _fit_cutoff(dates_sorted[int(original_train_index[-1])])
            train_index = np.array(
                [i for i in original_train_index if availability_sorted[int(i)] < cutoff], dtype=np.intp
            )
            if train_index.size == 0:
                continue
            y_train, y_valid = y_sorted[train_index], y_sorted[valid_index]
            if len(np.unique(y_train)) < 2 or len(np.unique(y_valid)) < 2:
                continue
            inner_train = ordered[train_index]
            inner_valid = ordered[valid_index]
            preprocessor = _fit_logistic_preprocessor(
                inner_train, feature_names, block_id=f"logistic_inner_{dates_sorted[int(valid_index[0])].isoformat()}"
            )
            X_train = preprocessor.transform(inner_train)  # noqa: N806 - усталена назва матриці
            X_valid = preprocessor.transform(inner_valid)  # noqa: N806 - усталена назва матриці
            scorer = LearnedAdditiveIndexScorer(preprocessor.output_feature_names, c=float(value), balanced=balanced)
            scores = scorer.fit(X_train, y_train).score(X_valid)
            auc = _auc_roc(y_valid, scores)
            if auc is not None:
                fold_scores.append(auc)
                fold_iterations.append(scorer.n_iter_)
                fold_converged.append(scorer.converged_)
        mean_auc = float(np.mean(fold_scores)) if fold_scores else None
        trials.append(
            {
                "params": {"C": float(value)},
                "mean_inner_forward_roc_auc": mean_auc,
                "fold_roc_auc": list(fold_scores),
                "n_folds_scored": len(fold_scores),
                "best_iterations": fold_iterations,
                "fold_converged": fold_converged,
            }
        )
        if mean_auc is not None and (best_score is None or mean_auc > best_score):
            best_c, best_score = float(value), mean_auc
    return {
        "skipped": best_score is None,
        "reason": None if best_score is not None else "жоден inner-фолд не дав визначеного AUC",
        "grid_version": "logistic_c",
        "config_fingerprint": None,
        "n_iter": len(c_grid),
        "n_configurations": len(c_grid),
        "n_splits": n_splits,
        "n_folds": len(splits),
        "n_folds_scored": max((trial["n_folds_scored"] for trial in trials), default=0),
        "scoring": "roc_auc",
        "categorical_features": [],
        "preprocessing": {
            "fit_scope": "inner_train",
            "numeric": "robust_scaler_train_only",
            "categorical": "one_hot_train_vocabulary_unseen_to_unknown",
            "missingness_flags": True,
        },
        "class_weight": ClassWeight.BALANCED.value if balanced else ClassWeight.NONE.value,
        "selected": {"C": best_c},
        "best_in_time_cv_auc_roc": best_score,
        "trials": trials,
    }


def _fit_candidate(
    spec: CandidateSpec,
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    *,
    names: tuple[str, ...],
    block_id: str,
    signed_weights: Mapping[str, float],
    grid: TuningGrid,
    random_state: int,
    tuning_n_iter: int,
    logistic_c_grid: Sequence[float],
    feature_set_version: FeatureSetVersion,
) -> _Fitted:
    """Навчає кандидата на train блоку й повертає бали його вікна оцінювання.

    Усе, що підбирається - гіперпараметри бустингу, сила регуляризації індексу, скейлер і словник
    категорій фолду, - бачить лише навчальну частину блоку. Вікно оцінювання в підбір не входить
    навіть як early stopping (§14.5).
    """
    y_train = train.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8)
    train_dates = train.get_column("regime_date").to_list()
    if spec.family is CandidateFamily.RANDOM:
        rng = np.random.default_rng(random_state)
        return _Fitted((), (), rng.random(evaluation.height), None, None, None)

    if spec.family in (CandidateFamily.GBM, CandidateFamily.GBM_MISSINGNESS):
        categorical = _candidate_categorical(spec, names)
        if spec.family is CandidateFamily.GBM:
            train_matrix, evaluation_matrix = _gbm_matrices(train, evaluation, names, categorical)
        else:
            # Матриця заповненості значень не несе, тому категорійних колонок у ній немає за побудовою.
            categorical = ()
            train_matrix = missingness_matrix(train, names)
            evaluation_matrix = missingness_matrix(evaluation, names)
        constraints = _candidate_constraints(spec, names, signed_weights)
        record = _search_gbm_params(
            train_matrix,
            y_train,
            train_dates,
            available_at=train.get_column(_LABEL_AVAILABILITY_COLUMN).to_list(),
            feature_names=names,
            random_state=random_state,
            monotone_constraints=constraints if constraints is not None else tuple(0 for _ in names),
            grid=grid,
            n_iter=tuning_n_iter,
            feature_set_version=feature_set_version,
            categorical_features=categorical,
            class_weight=spec.class_weight,
            collect_trials=True,
        )
        scorer = GBMScorer(
            names,
            random_state=random_state,
            monotone_constraints=constraints,
            categorical_features=categorical,
            class_weight=spec.class_weight,
            feature_set_version=feature_set_version,
            **record["selected"],
        ).fit(train_matrix, y_train, dates=train_dates)
        return _Fitted(names, categorical, scorer.score(evaluation_matrix), record, evaluation_matrix, scorer.score)

    if spec.family in (CandidateFamily.WEIGHTED_INDEX, CandidateFamily.ISOLATION_FOREST):
        scaler = _fit_block_scaler(train, names, block_id=f"{block_id}_{spec.name}")
        train_scaled = _impute_and_scale(train, names, scaler)
        evaluation_scaled = _impute_and_scale(evaluation, names, scaler)
    if spec.family is CandidateFamily.WEIGHTED_INDEX:
        # Ознаки поза довідником ваг напряму не мають, тому їхня вага нульова, а не вигадана.
        weights = {name: float(signed_weights.get(name, 0.0)) for name in names}
        index = WeightedIndexScorer(names, weights).fit(train_scaled)
        return _Fitted(names, (), index.score(evaluation_scaled), None, evaluation_scaled, index.score)
    if spec.family is CandidateFamily.ISOLATION_FOREST:
        forest = IsolationForestScorer(names, random_state=random_state).fit(train_scaled)
        return _Fitted(names, (), forest.score(evaluation_scaled), None, evaluation_scaled, forest.score)

    preprocessor = _fit_logistic_preprocessor(train, names, block_id=f"{block_id}_{spec.name}")
    train_matrix = preprocessor.transform(train)
    evaluation_matrix = preprocessor.transform(evaluation)
    record = _search_logistic_c(
        train, feature_names=names, c_grid=logistic_c_grid, balanced=spec.class_weight is ClassWeight.BALANCED
    )
    logistic = LearnedAdditiveIndexScorer(
        preprocessor.output_feature_names,
        c=float(record["selected"]["C"]),
        balanced=spec.class_weight is ClassWeight.BALANCED,
    ).fit(train_matrix, y_train)
    record["final_n_iter"] = logistic.n_iter_
    record["final_converged"] = logistic.converged_
    record["n_nonconverged_inner_fits"] = sum(
        not converged for trial in record["trials"] for converged in trial["fold_converged"]
    )
    return _Fitted(
        preprocessor.output_feature_names,
        (),
        logistic.score(evaluation_matrix),
        record,
        evaluation_matrix,
        logistic.score,
    )


# ── групова перестановочна важливість ───────────────────────────────────────


@dataclass(slots=True, frozen=True)
class GroupImportance:
    """Падіння AUC після перестановки цілої групи ознак у вікні оцінювання."""

    candidate: str
    group: str
    n_features: int
    auc_base: float | None
    auc_permuted_mean: float | None
    delta_auc_mean: float | None
    repeats: int

    def as_dict(self) -> dict[str, Any]:
        """Рядок важливості для JSON-звіту."""
        return {
            "candidate": self.candidate,
            "group": self.group,
            "n_features": self.n_features,
            "auc_base": self.auc_base,
            "auc_permuted_mean": self.auc_permuted_mean,
            "delta_auc_mean": self.delta_auc_mean,
            "repeats": self.repeats,
        }


def _importance_groups(names: Sequence[str]) -> dict[str, tuple[int, ...]]:
    """Групи колонок для перестановки: тематичний блок реєстру плюс пакети A і B цілком.

    Колонка поза реєстром (наприклад прапорець пропуску адитивного індексу) групи не має й у
    перестановку не входить: приписати їй чужий блок означало б приписати чужу важливість.
    """
    members_by_index = {index: FEATURES[name].group for index, name in enumerate(names) if name in FEATURES}
    groups: dict[str, tuple[int, ...]] = {}
    for group in FeatureGroup:
        indices = tuple(index for index, value in members_by_index.items() if value is group)
        if indices:
            groups[group.value] = indices
    for package, members in _PACKAGE_GROUPS.items():
        indices = tuple(index for index, value in members_by_index.items() if value in members)
        if indices:
            groups[package] = indices
    return groups


def _group_permutation_importance(
    fitted: _Fitted,
    *,
    candidate: str,
    y_true: npt.NDArray[np.int8],
    keep: npt.NDArray[np.intp],
    random_state: int,
    repeats: int = _PERMUTATION_REPEATS,
) -> tuple[GroupImportance, ...]:
    """Нативна перестановочна важливість на вікні оцінювання: скільки AUC втрачає модель без групи.

    Перестановка робиться всередині групи одним і тим самим порядком рядків, тому зв'язки між її
    колонками зберігаються і руйнується лише зв'язок групи з міткою. Training gain цього не показує:
    він міряє, як часто ознака ділила вузол, а не чи додає вона впорядкування понад решту.
    """
    if fitted.evaluation_matrix is None or fitted.score_fn is None or not fitted.feature_names:
        return ()
    base = _auc_roc(y_true, fitted.scores[keep])
    results: list[GroupImportance] = []
    for group, indices in _importance_groups(fitted.feature_names).items():
        rng = np.random.default_rng(random_state)
        columns = list(indices)
        permuted: list[float] = []
        for _ in range(repeats):
            matrix = np.array(fitted.evaluation_matrix, dtype=np.float64, copy=True)
            order = rng.permutation(matrix.shape[0])
            matrix[:, columns] = matrix[order][:, columns]
            auc = _auc_roc(y_true, fitted.score_fn(matrix)[keep])
            if auc is not None:
                permuted.append(auc)
        mean = float(np.mean(permuted)) if permuted else None
        results.append(
            GroupImportance(
                candidate=candidate,
                group=group,
                n_features=len(columns),
                auc_base=base,
                auc_permuted_mean=mean,
                delta_auc_mean=None if base is None or mean is None else base - mean,
                repeats=repeats,
            )
        )
    return tuple(results)


# ── блок порівняння ─────────────────────────────────────────────────────────


@dataclass(slots=True, frozen=True)
class CandidateResult:
    """Один кандидат у межах блоку: уніфіковані метрики, склад ознак і запис підбору."""

    name: str
    family: CandidateFamily
    variant: str
    feature_names: tuple[str, ...]
    categorical_features: tuple[str, ...]
    metrics: UnifiedMetrics
    buyer_cluster_auc_ci: Mapping[str, float | int] | None
    tuning: Mapping[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        """Метрики кандидата разом зі складом ознак для JSON-звіту."""
        payload = self.metrics.as_dict()
        payload.update(
            {
                "family": self.family.value,
                "variant": self.variant,
                "n_features": len(self.feature_names),
                "feature_names": list(self.feature_names),
                "categorical_features": list(self.categorical_features),
                "buyer_cluster_auc_ci": (
                    None if self.buyer_cluster_auc_ci is None else dict(self.buyer_cluster_auc_ci)
                ),
                # Журнал trial лежить в окремому артефакті: у метриках від нього потрібен лише підсумок
                "tuning": None if self.tuning is None else _tuning_summary(self.tuning),
            }
        )
        return payload


def _tuning_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    """Підсумок підбору без переліку trial: обрані параметри, якість і бюджет."""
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
class SkippedCandidate:
    """Кандидат, для якого метрик немає; причина називається текстом, а не нулем у таблиці."""

    name: str
    family: CandidateFamily
    reason: str

    def as_dict(self) -> dict[str, Any]:
        """Рядок невиконаного кандидата для JSON-звіту."""
        return {"name": self.name, "family": self.family.value, "reason": self.reason}


@dataclass(slots=True, frozen=True)
class DevelopmentBlock:
    """Результат одного розбиття: усі кандидати на тих самих рядках і ті самі метрики."""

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
        """Блок метрик для JSON-звіту."""
        return {
            "block_id": self.block_id,
            "block_kind": self.block_kind,
            "cohort_status": self.cohort_status,
            "train_label_cutoff": None if self.train_label_cutoff is None else self.train_label_cutoff.isoformat(),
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
    """Підсумок обмеженого експерименту: кандидати, різниці з опорним, важливість груп і рішення."""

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
    # Журнал підбору лежить у звіті, але не в метриках: у reports/metrics це були б сотні рядків
    # службових чисел, тоді як артефакт trials читається окремо.
    trials: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    tuning_grid_version: str = ""
    tuning_n_iter: int = _SEARCH_N_ITER
    random_state: int = 0
    input_sha256: Mapping[str, str] = field(default_factory=dict)
    # Вибору немає, коли реєстр не називає драбини: порожній результат не підмінюється нижнім щаблем.
    scope_selection: ScopeSelection | None = None

    @property
    def feature_fingerprint(self) -> str:
        """Відбиток складу простору ознак: імена, шкали, версії випуску й версія набору."""
        return feature_set_fingerprint(self.feature_names, FeatureSetVersion(self.feature_set_version))

    def as_metrics(self) -> dict[str, Any]:
        """Метрики у форматі reports/metrics/model_development.json."""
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
            "scope_selection": None if self.scope_selection is None else self.scope_selection.as_dict(),
            "stability": {name: dict(record) for name, record in self.stability.items()},
            "input_sha256": dict(self.input_sha256),
        }


def _labeled_frame(
    frame: pl.DataFrame, labels: Mapping[str, int], availability: Mapping[str, datetime]
) -> pl.DataFrame:
    """Рядки з відомою міткою: мітка й момент її доступності стають колонками матриці розвитку."""
    return (
        frame.with_columns(
            pl.col("tender_id").replace_strict(dict(labels), default=None, return_dtype=pl.Int8).alias(_LABEL_COLUMN),
            pl.col("tender_id")
            .replace_strict(dict(availability), default=None, return_dtype=pl.Datetime("us", "UTC"))
            .alias(_LABEL_AVAILABILITY_COLUMN),
        )
        .filter(pl.col(_LABEL_COLUMN).is_not_null())
        .sort(["regime_date", "tender_id"])
    )


def _date_bounds(frame: pl.DataFrame) -> tuple[date, date]:
    """Перша й остання дата блоку: порівняння меж робить часовий порядок блоків перевірюваним у звіті."""
    values: list[date] = frame.get_column("regime_date").to_list()
    return min(values), max(values)


def _require_two_classes(frame: pl.DataFrame, *, block_id: str, part: str) -> npt.NDArray[np.int8]:
    """Однокласова частина блоку не дає визначеного AUC - це причина зупинки, а не бал 0,5."""
    values = frame.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8)
    if len(np.unique(values)) < 2:
        raise ScoringError(
            f"model development: блок {block_id} - {part} з {frame.height} мічених рядків не містить обох класів"
        )
    return values


def _evaluate_development_block(
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    specs: Sequence[CandidateSpec],
    *,
    block_id: str,
    block_kind: BlockKind,
    cohort_status: CohortStatus,
    train_label_cutoff: datetime | None,
    registry: CandidateRegistry,
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    grid: TuningGrid,
    random_state: int,
    tuning_n_iter: int,
    bootstrap_repeats: int,
    feature_set_version: FeatureSetVersion,
) -> tuple[DevelopmentBlock, dict[str, dict[str, Any]], pl.DataFrame]:
    """Усі кандидати на одному розбитті; повертає блок, журнали trial і бали для parquet-артефакту."""
    _require_two_classes(train, block_id=block_id, part="навчальна частина")
    fitted: dict[str, _Fitted] = {}
    for spec in specs:
        names = candidate_feature_names(spec, feature_names)
        fitted[spec.name] = _fit_candidate(
            spec,
            train,
            evaluation,
            names=names,
            block_id=block_id,
            signed_weights=signed_weights,
            grid=grid,
            random_state=random_state,
            tuning_n_iter=tuning_n_iter,
            logistic_c_grid=registry.logistic_c_grid,
            feature_set_version=feature_set_version,
        )

    evaluation_ids = evaluation.get_column("tender_id").to_list()
    evaluation_buyers = evaluation.get_column("buyer_id").to_list()
    evaluation_labels = evaluation.get_column(_LABEL_COLUMN).to_list()
    scores = {name: item.scores for name, item in fitted.items()}
    keep = _labeled_intersection(evaluation_labels, scores)
    y_eval = np.array([int(evaluation_labels[i]) for i in keep], dtype=np.int8)
    if len(np.unique(y_eval)) < 2:
        raise ScoringError(
            f"model development: блок {block_id} - мічений перетин вікна оцінювання ({len(keep)} рядків) "
            f"не містить обох класів, AUC на ньому невизначений"
        )
    kept_ids = [evaluation_ids[i] for i in keep]
    kept_buyers = [evaluation_buyers[i] for i in keep]

    candidates: dict[str, CandidateResult] = {}
    trials: dict[str, dict[str, Any]] = {}
    prediction_frames: list[pl.DataFrame] = []
    for spec in specs:
        item = fitted[spec.name]
        kept_scores = item.scores[keep]
        candidates[spec.name] = CandidateResult(
            name=spec.name,
            family=spec.family,
            variant=spec.variant,
            feature_names=item.feature_names,
            categorical_features=item.categorical_features,
            metrics=_unified_metrics(
                y_eval, kept_scores, kept_ids, random_state=random_state, bootstrap_repeats=bootstrap_repeats
            ),
            buyer_cluster_auc_ci=_bootstrap_auc_ci_by_buyer(
                y_eval, kept_scores, kept_buyers, random_state=random_state, repeats=bootstrap_repeats
            ),
            tuning=item.tuning,
        )
        if item.tuning is not None:
            trials[spec.name] = dict(item.tuning)
        prediction_frames.append(
            pl.DataFrame(
                {
                    "tender_id": kept_ids,
                    "block": [block_id] * len(kept_ids),
                    "candidate": [spec.name] * len(kept_ids),
                    "score": kept_scores.astype(np.float64),
                    "label": y_eval.astype(np.int8),
                }
            )
        )

    reference = registry.reference_candidate
    pairs = [(spec.name, reference) for spec in specs if spec.name != reference]
    # Додаткові пари довідника (наприклад V2 проти V3) не дублюють порівнянь з опорним кандидатом:
    # той самий рядок двічі читався б як два незалежні вимірювання
    pairs.extend(
        pair for pair in registry.extra_pairs if pair[0] in candidates and pair[1] in candidates and pair not in pairs
    )
    deltas = tuple(
        _paired_delta(
            y_eval,
            fitted[candidate].scores[keep],
            fitted[base].scores[keep],
            kept_ids,
            kept_buyers,
            candidate=candidate,
            reference=base,
            random_state=random_state,
            bootstrap_repeats=bootstrap_repeats,
        )
        for candidate, base in pairs
    )
    importance = (
        _group_permutation_importance(
            fitted[registry.importance_candidate],
            candidate=registry.importance_candidate,
            y_true=y_eval,
            keep=keep,
            random_state=random_state,
        )
        if registry.importance_candidate in fitted
        else ()
    )
    block = DevelopmentBlock(
        block_id=block_id,
        block_kind=block_kind,
        cohort_status=cohort_status,
        train_label_cutoff=train_label_cutoff,
        train_max_date=_date_bounds(train)[1],
        evaluation_min_date=_date_bounds(evaluation)[0],
        n_train_labeled=train.height,
        n_train_positive=int(np.count_nonzero(train.get_column(_LABEL_COLUMN).to_numpy() == 1)),
        n_train_buyers=train.get_column("buyer_id").n_unique(),
        n_evaluation_labeled=evaluation.height,
        n_evaluation_buyers=evaluation.get_column("buyer_id").n_unique(),
        n_labeled_intersection=len(keep),
        candidates=candidates,
        paired_deltas=deltas,
        group_importance=importance,
    )
    return block, trials, pl.concat(prediction_frames) if prediction_frames else _empty_predictions()


def _empty_predictions() -> pl.DataFrame:
    """Порожній кадр балів із тими самими колонками: артефакт має схему навіть без жодного кандидата."""
    return pl.DataFrame(
        schema={
            "tender_id": pl.String,
            "block": pl.String,
            "candidate": pl.String,
            "score": pl.Float64,
            "label": pl.Int8,
        }
    )


def run_model_development(
    population: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    registry: CandidateRegistry,
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    grid: TuningGrid,
    random_state: int,
    label_column: str = "primary_label",
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    tuning_n_iter: int = _SEARCH_N_ITER,
    feature_set_version: FeatureSetVersion = FeatureSetVersion.V3,
    input_sha256: Mapping[str, str] | None = None,
) -> DevelopmentReport:
    """Обмежене порівняння кандидатів на міченій development-матриці (§14.5).

    Беруть участь лише фолди зі статусом development і sensitivity-блок за замовниками: 2025 рік не
    впливає ні на вибір конфігурації, ні на порівняння кандидатів, і в цьому звіті не оцінюється
    взагалі. Усі кандидати кожного блоку міряються на тому самому міченому перетині, тому різниця
    між ними не змішується з різницею складу вибірки. Читання файлів лишається у викликача, тому
    функція детермінована й залежить тільки від переданих даних.
    """
    missing = [name for name in (*_POPULATION_COLUMNS, *feature_names) if name not in population.columns]
    if missing:
        raise SchemaError(f"model development: у сукупності бракує колонок {', '.join(missing)}")

    manifest = development_folds(population, labels, label_column=label_column)
    ordered = population.sort(["regime_date", "tender_id"])
    final_labels = binary_labels_from_audit(labels, label_column=label_column)
    availability = {
        str(row["tender_id"]): row[_LABEL_AVAILABILITY_COLUMN]
        for row in labels.select("tender_id", _LABEL_AVAILABILITY_COLUMN).iter_rows(named=True)
    }
    released = _released(feature_set_version)
    specs = [spec for spec in registry.candidates if spec.implemented and spec.requires_version in released]
    skipped = tuple(
        SkippedCandidate(
            name=spec.name,
            family=spec.family,
            reason=(
                f"ознаки не реалізовані. {spec.note}"
                if not spec.implemented
                else f"ознаки потребують набору {spec.requires_version.value}, прогін іде на "
                f"{feature_set_version.value}"
            ),
        )
        for spec in registry.candidates
        if not (spec.implemented and spec.requires_version in released)
    )
    if registry.reference_candidate not in {spec.name for spec in specs}:
        raise ScoringError(
            f"model development: опорний кандидат '{registry.reference_candidate}' не бере участі в порівнянні"
        )

    shared: dict[str, Any] = {
        "registry": registry,
        "feature_names": feature_names,
        "signed_weights": signed_weights,
        "grid": grid,
        "random_state": random_state,
        "tuning_n_iter": tuning_n_iter,
        "bootstrap_repeats": bootstrap_repeats,
        "feature_set_version": feature_set_version,
    }
    blocks: list[DevelopmentBlock] = []
    trials_by_block: dict[str, dict[str, Any]] = {}
    predictions: list[pl.DataFrame] = []
    for fold in manifest:
        train = _labeled_frame(
            ordered.filter(pl.col("regime_date").is_between(fold.train_start, fold.train_end)),
            training_labels_for_fold(labels, fold, label_column=label_column),
            availability,
        )
        evaluation = _labeled_frame(
            ordered.filter(pl.col("regime_date").is_between(fold.eval_start, fold.eval_end)), final_labels, availability
        )
        block, trials, frame = _evaluate_development_block(
            train,
            evaluation,
            specs,
            block_id=fold.fold_id,
            block_kind="chronological_fold",
            cohort_status=fold.cohort_status,
            train_label_cutoff=_fit_cutoff(fold.train_end) - _CUTOFF_EPSILON,
            **shared,
        )
        blocks.append(block)
        trials_by_block[fold.fold_id] = trials
        predictions.append(frame)

    group_cutoff = _fit_cutoff(_DEVELOPMENT_END) - _CUTOFF_EPSILON
    development = _labeled_frame(
        ordered.filter(pl.col("regime_date").is_between(_ADR_010_TRAIN_FLOOR, _DEVELOPMENT_END)),
        binary_labels_from_audit(labels, label_column=label_column, available_by=group_cutoff),
        availability,
    )
    _, eval_index = _buyer_disjoint_split(development.get_column("buyer_id").to_list(), random_state=random_state)
    in_evaluation = np.zeros(development.height, dtype=bool)
    in_evaluation[eval_index] = True
    block, trials, frame = _evaluate_development_block(
        development.filter(pl.Series(~in_evaluation)),
        development.filter(pl.Series(in_evaluation)),
        specs,
        block_id=_GROUP_BLOCK_ID,
        block_kind="buyer_disjoint",
        cohort_status="development",
        train_label_cutoff=group_cutoff,
        **shared,
    )
    blocks.append(block)
    trials_by_block[_GROUP_BLOCK_ID] = trials
    predictions.append(frame)

    chronological = [item for item in blocks if item.block_kind == "chronological_fold"]
    deltas = {
        item.block_id: {
            delta.candidate: delta.delta_auc
            for delta in item.paired_deltas
            if delta.reference == registry.reference_candidate
        }
        for item in chronological
    }
    # Драбина scope вирішує лише на хронологічних фолдах: блок за замовниками перевіряє перенос між
    # замовниками, а не приріст у часі, тому в правило вибору обсягу набору ознак він не входить.
    pair_deltas = {
        item.block_id: {(delta.candidate, delta.reference): delta.delta_auc for delta in item.paired_deltas}
        for item in chronological
    }
    stability = {
        spec.name: {
            "auc_roc_by_block": {item.block_id: item.candidates[spec.name].metrics.auc_roc for item in chronological},
            "auc_roc_buyer_disjoint": next(
                (item.candidates[spec.name].metrics.auc_roc for item in blocks if item.block_kind == "buyer_disjoint"),
                None,
            ),
            "auc_roc_spread": _spread([item.candidates[spec.name].metrics.auc_roc for item in chronological]),
        }
        for spec in specs
    }
    return DevelopmentReport(
        feature_set_version=feature_set_version.value,
        feature_names=tuple(feature_names),
        registry_version=registry.version,
        registry_fingerprint=registry.fingerprint,
        reference_candidate=registry.reference_candidate,
        practical_delta_auc=registry.practical_delta_auc,
        evaluation_label_basis=_EVALUATION_LABEL_BASIS,
        excluded_cohorts=registry.excluded_cohorts,
        manifest=manifest,
        blocks=tuple(blocks),
        skipped=skipped,
        go_no_go=_go_no_go(
            deltas, reference=registry.reference_candidate, practical_delta_auc=registry.practical_delta_auc
        ),
        scope_selection=_scope_selection(
            pair_deltas, ladder=registry.scope_ladder, practical_delta_auc=registry.practical_delta_auc
        ),
        stability=stability,
        predictions=pl.concat(predictions) if predictions else _empty_predictions(),
        trials=trials_by_block,
        tuning_grid_version=grid.version,
        tuning_n_iter=tuning_n_iter,
        random_state=random_state,
        input_sha256=dict(input_sha256 or {}),
    )


def _spread(values: Sequence[float | None]) -> float | None:
    """Розмах AUC між фолдами; з невизначеним значенням хоча б на одному фолді розмах не існує."""
    known = [value for value in values if value is not None]
    if len(known) != len(values) or not known:
        return None
    return max(known) - min(known)


# ── вхід із диска ───────────────────────────────────────────────────────────


def _file_sha256(path: Path) -> str:
    """Відбиток фактичних байтів входу, щоб звіт однозначно називав використаний snapshot."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_labeled_population(
    indicators_path: Path, silver_path: Path, *, feature_names: Sequence[str], tender_ids: Sequence[str]
) -> pl.DataFrame:
    """Мічений зріз неконкурентної сукупності: порівняння кандидатів іде на development-матриці.

    Повна сукупність у 12,88 млн рядків тут не потрібна: кожен кандидат навчається й оцінюється лише
    на процедурах із відомою міткою ДАСУ, і читання решти коштувало б десятки гігабайт на жодне
    число у звіті (§14.5).
    """
    keep = pl.Series("tender_id", sorted(set(tender_ids)), dtype=pl.String)
    indicators = pl.scan_parquet(indicators_path)
    present = set(indicators.collect_schema().names())
    missing = [name for name in ("tender_id", *feature_names) if name not in present]
    if missing:
        raise SchemaError(f"model development: у {indicators_path.name} бракує колонок {', '.join(missing)}")
    silver = pl.scan_parquet(silver_path)
    silver_present = set(silver.collect_schema().names())
    missing_silver = [name for name in _SILVER_COLUMNS if name not in silver_present]
    if missing_silver:
        raise SchemaError(f"model development: у {silver_path.name} бракує колонок {', '.join(missing_silver)}")
    return (
        indicators.select("tender_id", *feature_names)
        .filter(pl.col("tender_id").is_in(keep))
        .join(
            silver.select(_SILVER_COLUMNS).rename({"id": "tender_id"}).filter(pl.col("tender_id").is_in(keep)),
            on="tender_id",
            how="inner",
        )
        .filter(pl.col("segment") == str(Segment.A), pl.col("regime_date").is_not_null())
        .drop("segment")
        .collect()
    )


def build_model_development_report(
    indicators_path: Path,
    silver_path: Path,
    labels_path: Path,
    weights_path: Path,
    tuning_grid_path: Path,
    registry_path: Path = MODEL_DEVELOPMENT_REGISTRY_PATH,
    *,
    random_state: int,
    label_column: str = "primary_label",
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    tuning_n_iter: int = _SEARCH_N_ITER,
    feature_set_version: FeatureSetVersion = FeatureSetVersion.V3,
) -> DevelopmentReport:
    """Вхід порівняння з диска: сукупність, мітки, ваги, сітка підбору й реєстр кандидатів -> звіт.

    Увесь I/O зібраний тут, щоб run_model_development лишався детермінованою функцією над даними.
    """
    inputs = {
        "indicators": indicators_path,
        "silver": silver_path,
        "labels": labels_path,
        "weights": weights_path,
        "tuning_grid": tuning_grid_path,
        "candidate_registry": registry_path,
    }
    absent = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if absent:
        raise IngestError(f"Model development: не знайдено вхідних файлів: {', '.join(absent)}")
    if feature_set_version is FeatureSetVersion.V1:
        raise ScoringError(
            "model development: набір V1 не містить контексту процедури, тому опорний кандидат "
            "context_only на ньому не визначений; оберіть v2 або v3"
        )
    if not 1 <= tuning_n_iter <= _SEARCH_N_ITER:
        raise ScoringError(f"model development: бюджет підбору має бути в межах 1…{_SEARCH_N_ITER}")

    registry = load_candidate_registry(registry_path)
    _, signed_weights = load_scoring_weights(weights_path)
    feature_names = feature_space(LabelProvenance.EXTERNAL, version=feature_set_version, registry=FEATURES)
    labels = _read_protocol_labels(labels_path, label_column)
    population = _read_labeled_population(
        indicators_path, silver_path, feature_names=feature_names, tender_ids=labels.get_column("tender_id").to_list()
    )
    return run_model_development(
        population,
        labels,
        registry=registry,
        feature_names=feature_names,
        signed_weights=signed_weights,
        grid=load_tuning_grid(tuning_grid_path),
        random_state=random_state,
        label_column=label_column,
        bootstrap_repeats=bootstrap_repeats,
        tuning_n_iter=tuning_n_iter,
        feature_set_version=feature_set_version,
        input_sha256={name: _file_sha256(path) for name, path in inputs.items()},
    )


# ── артефакти ───────────────────────────────────────────────────────────────

_EMPTY_CELL: Final = "—"
_BLOCK_KIND_LABELS: Final[Mapping[str, str]] = {
    "chronological_fold": "хронологічний фолд",
    "buyer_disjoint": "розбиття за замовниками",
}
_CANDIDATE_HEADER: Final = (
    "| Кандидат | Сімейство | Ознак | Мічених | Частка позитивних | AUC-ROC | 95 % ДІ (рядки) "
    "| 95 % ДІ (замовники) | AP | P@k | Ліфт@k |"
)
_CANDIDATE_DIVIDER: Final = "|---|---|---:|---:|---:|---:|---|---|---:|---|---|"
_DELTA_HEADER: Final = (
    "| Кандидат | Опорний | ΔAUC | 95 % ДІ різниці (рядки) | 95 % ДІ різниці (замовники) | ΔAP "
    "| Δліфт@k | Робочий поріг |"
)
_DELTA_DIVIDER: Final = "|---|---|---:|---|---|---:|---|---|"
_IMPORTANCE_HEADER: Final = "| Група | Ознак | AUC базовий | AUC після перестановки | Падіння AUC |"
_IMPORTANCE_DIVIDER: Final = "|---|---:|---:|---:|---:|"
_SCOPE_HEADER: Final = "| Крок | Претендент | Поточний щабель | ΔAUC за фолдами | Рішення |"
_SCOPE_DIVIDER: Final = "|---:|---|---|---|---|"


def _md_number(value: float | None) -> str:
    """Число метрики у фіксованому форматі; відсутнє значення не підмінюється нулем."""
    return _EMPTY_CELL if value is None else f"{value:.4f}"


def _md_signed(value: float | None) -> str:
    """Різниця зі знаком: напрям видно без порівняння двох клітинок."""
    return _EMPTY_CELL if value is None else f"{value:+.4f}"


def _md_interval(interval: Mapping[str, float | int] | None) -> str:
    """Довірчий інтервал із кількістю ресемплів; для кластерної схеми - ще й кількістю замовників."""
    if interval is None:
        return _EMPTY_CELL
    text = f"[{float(interval['low']):.4f}; {float(interval['high']):.4f}] n={int(interval['n_bootstrap'])}"
    clusters = interval.get("n_clusters")
    return text if clusters is None else f"{text}, кластерів {int(clusters)}"


def _md_at_k(values: Mapping[str, float], *, signed: bool = False) -> str:
    """Метрики топ-k одним осередком; k впорядковані числом, щоб текст не залежав від порядку ключів."""
    if not values:
        return _EMPTY_CELL
    pattern = "{0}: {1:+.4f}" if signed else "{0}: {1:.4f}"
    return "; ".join(pattern.format(k, values[k]) for k in sorted(values, key=int))


def _render_block(block: DevelopmentBlock) -> list[str]:
    """Розділ markdown-звіту для одного блоку: обсяги, кандидати, різниці й важливість груп."""
    cutoff = _EMPTY_CELL if block.train_label_cutoff is None else block.train_label_cutoff.isoformat()
    lines = [
        "",
        f"## Блок `{block.block_id}` ({_BLOCK_KIND_LABELS[block.block_kind]})",
        "",
        f"- Навчання: {block.n_train_labeled} мічених рядків ({block.n_train_positive} позитивних), "
        f"замовників {block.n_train_buyers}; остання дата {block.train_max_date.isoformat()}",
        f"- Оцінювання: {block.n_evaluation_labeled} мічених рядків, замовників {block.n_evaluation_buyers}; "
        f"спільний перетин {block.n_labeled_intersection}; перша дата {block.evaluation_min_date.isoformat()}",
        f"- Межа доступності навчальних міток: {cutoff}",
        "",
        _CANDIDATE_HEADER,
        _CANDIDATE_DIVIDER,
    ]
    for name, result in block.candidates.items():
        metrics = result.metrics
        lines.append(
            f"| `{name}` | {result.family.value} | {len(result.feature_names)} | {metrics.n_labeled} "
            f"| {metrics.positive_rate:.4f} | {_md_number(metrics.auc_roc)} | {_md_interval(metrics.auc_roc_ci)} "
            f"| {_md_interval(result.buyer_cluster_auc_ci)} | {_md_number(metrics.average_precision)} "
            f"| {_md_at_k(metrics.precision_at_k)} | {_md_at_k(metrics.lift_at_k)} |"
        )
    lines.extend(["", "### Парні різниці", "", _DELTA_HEADER, _DELTA_DIVIDER])
    for delta in block.paired_deltas:
        verdict = "перевищено" if delta.exceeds_practical_threshold else "не перевищено"
        lines.append(
            f"| `{delta.candidate}` | `{delta.reference}` | {_md_signed(delta.delta_auc)} "
            f"| {_md_interval(delta.delta_auc_ci)} | {_md_interval(delta.delta_auc_ci_by_buyer)} "
            f"| {_md_signed(delta.delta_average_precision)} | {_md_at_k(delta.delta_lift_at_k, signed=True)} "
            f"| {verdict if delta.delta_auc is not None else _EMPTY_CELL} |"
        )
    if block.group_importance:
        candidate = block.group_importance[0].candidate
        lines.extend(
            ["", f"### Перестановочна важливість груп (`{candidate}`)", "", _IMPORTANCE_HEADER, _IMPORTANCE_DIVIDER]
        )
        lines.extend(
            f"| `{item.group}` | {item.n_features} | {_md_number(item.auc_base)} "
            f"| {_md_number(item.auc_permuted_mean)} | {_md_signed(item.delta_auc_mean)} |"
            for item in block.group_importance
        )
    return lines


def _render_scope_selection(selection: ScopeSelection) -> list[str]:
    """Розділ вибору обсягу набору ознак: драбина, правило й доля кожного щабля."""
    lines = [
        "",
        "## Вибір feature scope",
        "",
        f"- Драбина: {' → '.join(f'`{name}`' for name in selection.ladder)}",
        f"- Правило: {selection.rule}",
        f"- Обраний набір: `{selection.selected}`",
        "",
        _SCOPE_HEADER,
        _SCOPE_DIVIDER,
    ]
    for number, step in enumerate(selection.steps, start=1):
        by_block = "; ".join(f"{block}: {_md_signed(value)}" for block, value in step.delta_auc_by_block.items())
        lines.append(
            f"| {number} | `{step.candidate}` | `{step.incumbent}` | {by_block or _EMPTY_CELL} "
            f"| {'прийнято' if step.accepted else 'відхилено'} |"
        )
    return lines


def render_model_ablation_markdown(report: DevelopmentReport) -> str:
    """Таблиця абляції для reports/tables/model_ablation.md; чиста функція без I/O.

    У таблиці лишаються всі кандидати, зокрема невдалі: невдалий варіант - результат вимірювання, а
    його відсутність у звіті перетворює порівняння на добір того, що спрацювало. Кандидати без
    метрик подаються окремим переліком із причиною, а не нулями в колонках метрик.
    """
    lines = [
        "# Порівняння кандидатів на development-вікні",
        "",
        "Реєстр кандидатів, опорна модель і робочий поріг користі зафіксовані до прогону.",
        "",
        f"- Набір ознак: `{report.feature_set_version}` ({len(report.feature_names)} ознак), "
        f"відбиток `{report.feature_fingerprint[:16]}`",
        f"- Реєстр кандидатів: версія `{report.registry_version}`, відбиток `{report.registry_fingerprint}`",
        f"- Сітка підбору: `{report.tuning_grid_version}`, бюджет {report.tuning_n_iter} конфігурацій, "
        f"seed {report.random_state}",
        f"- Опорний кандидат порівнянь: `{report.reference_candidate}`",
        f"- Мітки вікна оцінювання: `{report.evaluation_label_basis}`",
        f"- Робочий поріг практичної користі: ΔAUC = {report.practical_delta_auc:.3f}. {_PRACTICAL_DELTA_NOTE}",
        f"- Когорти поза порівнянням: {', '.join(f'`{name}`' for name in report.excluded_cohorts) or _EMPTY_CELL} "
        "- на них не робиться жоден вибір, і в цьому звіті вони не оцінюються",
        "",
        "## Маніфест фолдів",
        "",
        "| Фолд | Навчання | Оцінювання | Статус когорти |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| `{fold.fold_id}` | {fold.train_start.isoformat()} - {fold.train_end.isoformat()} "
        f"| {fold.eval_start.isoformat()} - {fold.eval_end.isoformat()} | `{fold.cohort_status}` |"
        for fold in report.manifest
    )
    for block in report.blocks:
        lines.extend(_render_block(block))
    lines.extend(["", "## Кандидати без метрик", "", "| Кандидат | Сімейство | Причина |", "|---|---|---|"])
    if report.skipped:
        lines.extend(
            f"| `{item.name}` | {item.family.value} | не оцінювалось: {item.reason} |" for item in report.skipped
        )
    else:
        lines.append(f"| {_EMPTY_CELL} | {_EMPTY_CELL} | усі кандидати реєстру оцінені |")
    lines.extend(["", "## Стійкість між фолдами", "", "| Кандидат | AUC за фолдами | Розмах | За замовниками |"])
    lines.append("|---|---|---:|---:|")
    for name, record in report.stability.items():
        by_block = record["auc_roc_by_block"]
        values = "; ".join(f"{block}: {_md_number(by_block[block])}" for block in by_block)
        lines.append(
            f"| `{name}` | {values} | {_md_number(record['auc_roc_spread'])} "
            f"| {_md_number(record['auc_roc_buyer_disjoint'])} |"
        )
    if report.scope_selection is not None:
        lines.extend(_render_scope_selection(report.scope_selection))
    decision = report.go_no_go
    qualifying = ", ".join(f"`{name}`" for name in decision.qualifying) or _EMPTY_CELL
    lines.extend(
        [
            "",
            "## Рішення",
            "",
            f"- Правило: {decision.rule}",
            f"- Кандидати, що його виконали: {qualifying}",
            f"- Рішення: **{decision.decision}**",
            f"- {decision.note}",
        ]
    )
    return "\n".join(lines) + "\n"


def render_model_development_trials_json(report: DevelopmentReport) -> str:
    """Журнал підбору: кожен оцінений trial кожного кандидата в кожному блоці.

    Переможець без решти кандидатів не показує, наскільки вибір узагалі був змістовним: якщо всі
    конфігурації дали той самий AUC, обраний набір параметрів нічого не означає.
    """
    payload = {
        "registry_version": report.registry_version,
        "registry_fingerprint": report.registry_fingerprint,
        "feature_set_version": report.feature_set_version,
        "tuning_grid_version": report.tuning_grid_version,
        "tuning_n_iter": report.tuning_n_iter,
        "random_state": report.random_state,
        "input_sha256": dict(report.input_sha256),
        "blocks": {
            block: {name: dict(record) for name, record in items.items()} for block, items in report.trials.items()
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
