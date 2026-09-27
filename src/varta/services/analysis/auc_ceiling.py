import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import FEATURES, FeatureGroup, FeatureSetVersion, LabelProvenance, feature_space
from varta.domain.segments import Segment
from varta.services.analysis.audit_history_features import (
    AUDIT_HISTORY_FEATURES,
    audit_history_coverage,
    build_audit_history_features,
    read_audit_history_conclusions,
)
from varta.services.analysis.audit_labels import binary_labels_from_audit

# Кандидати, підбір C, preprocessing і парна різниця беруться з модуля розвитку: стеля вимірюється тим
# самим кодом, що й заморожений результат SCR-1g, інакше різниця між ними змішувалася б із різницею
# реалізацій.
from varta.services.analysis.model_development import (
    CandidateFamily,
    CandidateRegistry,
    CandidateSpec,
    DeltaWithCI,
    _fit_candidate,
    _labeled_frame,
    _paired_delta,
    candidate_feature_names,
    load_candidate_registry,
)
from varta.services.analysis.scoring import (
    _BOOTSTRAP_REPEATS,
    _LABEL_AVAILABILITY_COLUMN,
    _SEARCH_N_ITER,
    PRACTICAL_DEV_DELTA_AUC,
    FoldSpec,
    TuningGrid,
    _auc_roc,
    _average_precision,
    _labeled_intersection,
    _read_protocol_labels,
    development_folds,
    training_labels_for_fold,
)

_REPO_ROOT: Final = Path(__file__).resolve().parents[4]
AUC_CEILING_REGISTRY_PATH: Final = _REPO_ROOT / "config" / "auc_ceiling_v1.json"
AUDIT_VIOLATION_TYPES_PATH: Final = _REPO_ROOT / "config" / "audit_violation_types_v1.csv"

_LABEL_COLUMN: Final = "label"
_FULL_FRACTION: Final = 1.0
_HALF_FRACTION: Final = 0.5
_DEFAULT_FRACTIONS: Final[tuple[float, ...]] = (0.25, 0.5, 0.75, 1.0)
_DEFAULT_SEEDS: Final[tuple[int, ...]] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
_CURVE_PERCENTILES: Final[tuple[float, float]] = (10.0, 90.0)
# Падіння медіани на сусідньому щаблі, яке ще вважається шумом підвибірки, а не насиченням кривої.
_MONOTONE_DROP_TOLERANCE: Final = 0.005
# Мінімальна підтримка зрізу: менше - число публікується як відсутність підтримки, а не як результат.
_MIN_SLICE_ROWS: Final = 100
_MIN_SLICE_CLASS_ROWS: Final = 20
_SLICE_PUBLISHED: Final = "published"
_SLICE_INSUFFICIENT: Final = "insufficient_support"
_SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "segment",
    "regime_date",
    "buyer_id",
    "procurement_method_type",
    "cpv2",
)
_TARGET_COLUMNS: Final[tuple[str, ...]] = ("primary_label", "unanimous_label", "secondary_label")
# Сітка бустингу тут не використовується: реєстр стелі допускає лише логістичних кандидатів.
_NO_GBM_GRID: Final = TuningGrid(version="unused", params={}, source="")
_PRACTICAL_DELTA_NOTE: Final = (
    "Критерій фіналізації вимагає середній ΔAUC двох хронологічних фолдів не менше порога та "
    "додатний приріст на кожному фолді; це робочий поріг користі, а не тест статистичної значущості."
)
_VIOLATION_TYPE_NOTE: Final = (
    "Позитивні групи типів порушення перетинаються: одна процедура може мати кілька кодів, і кожен "
    "зріз порівнюється з усіма primary-негативами. Це опис структури помилок, а не незалежні тести."
)
_LEARNING_CURVE_NOTE: Final = (
    "Кожен fit виконує власний inner-forward підбір C і власний train-only preprocessing; підвибірка "
    "бере цілих замовників, бо процедури одного замовника корельовані."
)

PhaseStatus = Literal["pending_collection", "collection_not_feasible", "evaluated"]
Decision = Literal["freeze_context", "freeze_audit_history"]


# ── конфігурація прогону ────────────────────────────────────────────────────


@dataclass(slots=True, frozen=True)
class AucCeilingConfig:
    """Реєстр двох кандидатів плюс наперед задані частки й seed кривої навчання."""

    registry: CandidateRegistry
    fractions: tuple[float, ...]
    seeds: tuple[int, ...]


def load_auc_ceiling_config(path: Path = AUC_CEILING_REGISTRY_PATH) -> AucCeilingConfig:
    """Читає реєстр стелі; склад кандидатів і сітка seed - дані, а не код.

    Реєстр перевіряється тими самими правилами, що й реєстр розвитку. Додатково вимагається, щоб усі
    кандидати були логістичними: порівняння має міряти обсяг набору ознак, а не клас моделі.
    """
    registry = load_candidate_registry(path)
    foreign = [spec.name for spec in registry.candidates if spec.family is not CandidateFamily.LOGISTIC]
    if foreign:
        raise ScoringError(
            f"auc ceiling: {path.name} містить нелогістичних кандидатів ({', '.join(foreign)}); "
            f"експеримент стелі порівнює лише адитивні індекси"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    fractions = tuple(float(value) for value in payload.get("learning_curve_fractions", _DEFAULT_FRACTIONS))
    seeds = tuple(int(value) for value in payload.get("learning_curve_seeds", _DEFAULT_SEEDS))
    if not fractions or _FULL_FRACTION not in fractions:
        raise ScoringError(f"auc ceiling: {path.name} - серед часток кривої навчання немає повної вибірки")
    if any(not 0.0 < value <= _FULL_FRACTION for value in fractions):
        raise ScoringError(f"auc ceiling: {path.name} - частка кривої навчання поза межами (0; 1]")
    if not seeds:
        raise ScoringError(f"auc ceiling: {path.name} - перелік seed кривої навчання порожній")
    return AucCeilingConfig(registry=registry, fractions=tuple(sorted(fractions)), seeds=seeds)


# ── підвибірка цілих замовників ─────────────────────────────────────────────


def buyer_cluster_subsample(frame: pl.DataFrame, *, fraction: float, seed: int) -> pl.DataFrame:
    """Підвибірка цілих замовників із наближеним збереженням часток класів.

    Одиниця - замовник, а не рядок: процедури одного замовника корельовані, тому рядкова підвибірка
    завищувала б ефективний обсяг навчання і робила б криву пласкішою, ніж вона є. Стратифікація йде за
    домінантною міткою замовника (позитивів більше за негативи), тому частка позитивних зберігається
    лише наближено: розбити замовника між стратами означало б розбити кластер.
    """
    if not 0.0 < fraction <= _FULL_FRACTION:
        raise ScoringError(f"auc ceiling: частка підвибірки має лежати в (0; 1], отримано {fraction}")
    missing = [name for name in ("buyer_id", _LABEL_COLUMN) if name not in frame.columns]
    if missing:
        raise SchemaError(f"auc ceiling: у навчальному кадрі бракує колонок {', '.join(missing)}")
    if fraction == _FULL_FRACTION:
        return frame
    by_buyer = frame.group_by("buyer_id").agg(
        (pl.col(_LABEL_COLUMN) == 1).sum().alias("positive"), (pl.col(_LABEL_COLUMN) == 0).sum().alias("negative")
    )
    rng = np.random.default_rng(seed)
    selected: list[str] = []
    for dominant in (1, 0):
        # Ключі впорядковані: склад підвибірки має залежати від seed, а не від порядку читання рядків.
        stratum = sorted(
            str(row["buyer_id"])
            for row in by_buyer.iter_rows(named=True)
            if (int(row["positive"]) > int(row["negative"])) == (dominant == 1)
        )
        if not stratum:
            continue
        take = max(1, int(round(fraction * len(stratum))))
        order = rng.permutation(len(stratum))
        selected.extend(stratum[int(index)] for index in order[:take])
    return frame.filter(pl.col("buyer_id").is_in(selected))


# ── крива навчання ──────────────────────────────────────────────────────────


@dataclass(slots=True, frozen=True)
class LearningCurvePoint:
    """Одна точка кривої: частка навчальної вибірки фолду і розподіл якості за seed."""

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
        """Точка кривої для JSON-звіту."""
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
    """Наперед задане правило: чи впирається якість у обсяг навчальної вибірки, а не в набір ознак."""

    sample_limited: bool
    gain_threshold: float
    drop_tolerance: float
    gain_by_block: Mapping[str, float | None]
    worst_drop_by_block: Mapping[str, float | None]
    rule: str
    note: str

    def as_dict(self) -> dict[str, Any]:
        """Рішення про обмеженість обсягом для JSON-звіту."""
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
    """Медіана або None на порожньому переліку: відсутність вимірів нулем не замінюється."""
    return float(np.median(np.asarray(values, dtype=np.float64))) if values else None


def evaluate_sample_limited(
    curve: Mapping[str, Mapping[float, float | None]],
    *,
    gain_threshold: float = PRACTICAL_DEV_DELTA_AUC,
    drop_tolerance: float = _MONOTONE_DROP_TOLERANCE,
) -> SampleLimitedVerdict:
    """Правило зупинки кривої: приріст від половини до повної вибірки на КОЖНОМУ фолді й без падінь.

    Виграш на одному фолді - різниця складу вікон, а не потреба в даних. Падіння медіани на щаблі
    50 -> 75 -> 100 % означає, що крива вже не росте, тож приріст на кінці пояснюється не обсягом.
    Невизначена точка кваліфікацією не є й нулем не замінюється.
    """
    gains: dict[str, float | None] = {}
    drops: dict[str, float | None] = {}
    for block, points in curve.items():
        full = points.get(_FULL_FRACTION)
        half = points.get(_HALF_FRACTION)
        gains[block] = None if full is None or half is None else full - half
        steps = sorted(value for value in points if value >= _HALF_FRACTION)
        observed = [
            previous - current
            for lower, upper in zip(steps, steps[1:], strict=False)
            if (previous := points.get(lower)) is not None and (current := points.get(upper)) is not None
        ]
        drops[block] = max(observed) if observed else None
    blocks = tuple(curve)
    decided = bool(blocks)
    for block in blocks:
        gain, drop = gains[block], drops[block]
        if gain is None or drop is None or gain < gain_threshold or drop > drop_tolerance:
            decided = False
    return SampleLimitedVerdict(
        sample_limited=decided,
        gain_threshold=gain_threshold,
        drop_tolerance=drop_tolerance,
        gain_by_block=gains,
        worst_drop_by_block=drops,
        rule=(
            f"AUC(100 %) - медіана AUC(50 %) >= {gain_threshold:.3f} на кожному з фолдів "
            f"{', '.join(blocks) if blocks else '—'}; жодне падіння медіани на щаблях 50 -> 75 -> 100 % "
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
    """Навчає одного логістичного кандидата й повертає його бали на вікні оцінювання блоку."""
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
    """Одна точка кривої: повторні підвибірки за seed, кожна зі своїм підбором C і скейлером."""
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
        rows.append(subsample.height)
        positives.append(int(np.count_nonzero(labels == 1)))
        negatives.append(int(np.count_nonzero(labels == 0)))
        buyers.append(subsample.get_column("buyer_id").n_unique())
        # Однокласова підвибірка не дає визначеного AUC: такий fit не рахується нулем, його просто немає.
        if len(np.unique(labels)) < 2:
            continue
        scores = _fit_scores(
            spec,
            subsample,
            evaluation,
            names=names,
            block_id=f"{block_id}_f{int(fraction * 100)}_s{seed}",
            registry=registry,
            random_state=random_state,
            feature_set_version=feature_set_version,
        )
        keep = _labeled_intersection(evaluation.get_column(_LABEL_COLUMN).to_list(), {spec.name: scores})
        auc = _auc_roc(y_eval[keep], scores[keep])
        average_precision = _average_precision(y_eval[keep], scores[keep])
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
        auc_p10=None if percentiles is None else float(percentiles[0]),
        auc_p90=None if percentiles is None else float(percentiles[1]),
        average_precision_median=_median(aps),
        train_rows=int(np.median(rows)) if rows else 0,
        train_positive=int(np.median(positives)) if positives else 0,
        train_negative=int(np.median(negatives)) if negatives else 0,
        train_buyers=int(np.median(buyers)) if buyers else 0,
    )


# ── розклад помилок на заморожених прогнозах ────────────────────────────────


@dataclass(slots=True, frozen=True)
class ErrorSlice:
    """Один зріз замороженого OOF-прогнозу: підтримка, частка класу і якість усередині зрізу."""

    dimension: str
    value: str
    n: int
    n_positive: int
    n_negative: int
    auc_roc: float | None
    average_precision: float | None
    status: str

    def as_dict(self) -> dict[str, Any]:
        """Рядок розкладу помилок для JSON-звіту."""
        return {
            "dimension": self.dimension,
            "value": self.value,
            "n": self.n,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "positive_rate": self.n_positive / self.n if self.n else 0.0,
            "auc_roc": self.auc_roc,
            "average_precision": self.average_precision,
            "status": self.status,
        }


def _slice_metrics(
    dimension: str, value: str, labels: npt.NDArray[np.int8], scores: npt.NDArray[np.float64]
) -> ErrorSlice:
    """Метрики зрізу з наперед заданими воротами підтримки; слабкий зріз лишається в таблиці без чисел."""
    n_positive = int(np.count_nonzero(labels == 1))
    n_negative = int(np.count_nonzero(labels == 0))
    supported = (
        len(labels) >= _MIN_SLICE_ROWS and n_positive >= _MIN_SLICE_CLASS_ROWS and n_negative >= _MIN_SLICE_CLASS_ROWS
    )
    return ErrorSlice(
        dimension=dimension,
        value=value,
        n=len(labels),
        n_positive=n_positive,
        n_negative=n_negative,
        auc_roc=_auc_roc(labels, scores) if supported else None,
        average_precision=_average_precision(labels, scores) if supported else None,
        status=_SLICE_PUBLISHED if supported else _SLICE_INSUFFICIENT,
    )


def _categorical_slices(frame: pl.DataFrame, dimension: str) -> list[ErrorSlice]:
    """Зрізи за значенням однієї колонки; порядок значень лексикографічний, щоб таблиця не залежала від читання."""
    values = sorted({str(value) for value in frame.get_column(dimension).to_list()})
    slices: list[ErrorSlice] = []
    for value in values:
        subset = frame.filter(pl.col(dimension).cast(pl.String) == value)
        slices.append(
            _slice_metrics(
                dimension,
                value,
                subset.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8),
                subset.get_column("score").to_numpy().astype(np.float64),
            )
        )
    return slices


def _violation_type_slices(frame: pl.DataFrame) -> list[ErrorSlice]:
    """Зрізи за типом порушення: позитиви цього типу проти всіх primary-негативів.

    Негативи спільні для всіх типів, тому зрізи не є незалежними тестами; позитиви теж перетинаються,
    бо одна процедура може мати кілька кодів. Це показує, де саме модель упорядковує, а не скільки
    незалежних гіпотез підтверджено.
    """
    negatives = frame.filter(pl.col(_LABEL_COLUMN) == 0)
    positives = frame.filter(pl.col(_LABEL_COLUMN) == 1)
    codes = sorted({str(code) for row in positives.get_column("violation_types").to_list() for code in (row or [])})
    slices: list[ErrorSlice] = []
    for code in codes:
        subset = pl.concat([positives.filter(pl.col("violation_types").list.contains(code)), negatives])
        slices.append(
            _slice_metrics(
                "violation_type",
                code,
                subset.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8),
                subset.get_column("score").to_numpy().astype(np.float64),
            )
        )
    return slices


@dataclass(slots=True, frozen=True)
class TargetSlice:
    """Якість тих самих заморожених балів під іншим наперед визначеним target."""

    target: str
    n: int
    n_positive: int
    auc_roc: float | None
    average_precision: float | None
    status: str

    def as_dict(self) -> dict[str, Any]:
        """Рядок чутливості до target для JSON-звіту."""
        return {
            "target": self.target,
            "n": self.n,
            "n_positive": self.n_positive,
            "positive_rate": self.n_positive / self.n if self.n else 0.0,
            "auc_roc": self.auc_roc,
            "average_precision": self.average_precision,
            "status": self.status,
        }


def _target_sensitivity(frame: pl.DataFrame, targets: Sequence[str]) -> tuple[TargetSlice, ...]:
    """AUC тих самих балів на власному визначеному перетині кожного target; вибір target цим не робиться."""
    results: list[TargetSlice] = []
    for target in targets:
        if target not in frame.columns:
            results.append(TargetSlice(target, 0, 0, None, None, _SLICE_INSUFFICIENT))
            continue
        subset = frame.filter(pl.col(target).is_not_null())
        labels = subset.get_column(target).to_numpy().astype(np.int8)
        scores = subset.get_column("score").to_numpy().astype(np.float64)
        n_positive = int(np.count_nonzero(labels == 1))
        n_negative = int(np.count_nonzero(labels == 0))
        supported = (
            subset.height >= _MIN_SLICE_ROWS
            and n_positive >= _MIN_SLICE_CLASS_ROWS
            and n_negative >= _MIN_SLICE_CLASS_ROWS
        )
        results.append(
            TargetSlice(
                target=target,
                n=subset.height,
                n_positive=n_positive,
                auc_roc=_auc_roc(labels, scores) if supported else None,
                average_precision=_average_precision(labels, scores) if supported else None,
                status=_SLICE_PUBLISHED if supported else _SLICE_INSUFFICIENT,
            )
        )
    return tuple(results)


# ── фаза B: один кандидат з історією моніторингу ────────────────────────────


@dataclass(slots=True, frozen=True)
class AuditHistoryPhase:
    """Стан і результат єдиного дозволеного pilot-порівняння історії моніторингу замовника."""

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
        """Фаза B у форматі JSON-звіту."""
        return {
            "status": self.status,
            "decision": self.decision,
            "reason": self.reason,
            "plan": None if self.plan is None else dict(self.plan),
            "coverage": None if self.coverage is None else dict(self.coverage),
            "feature_names": list(self.feature_names),
            "delta_auc_by_block": dict(self.delta_auc_by_block),
            "paired_deltas": [delta.as_dict() for delta in self.deltas],
            "rule": self.rule,
            "note": _PRACTICAL_DELTA_NOTE,
        }


_PHASE_B_RULE: Final = (
    f"Прийняти історію моніторингу у заморожений scorer, якщо середній ΔAUC двох хронологічних "
    f"фолдів >= {PRACTICAL_DEV_DELTA_AUC:.3f} над `additive_context` і приріст на кожному фолді "
    "додатний; інакше - freeze_context"
)


def _pending_phase(status: PhaseStatus, reason: str, plan: Mapping[str, Any] | None) -> AuditHistoryPhase:
    """Фаза без порівняння: стан збору названий текстом, а рішення не вигадується з відсутніх даних."""
    return AuditHistoryPhase(
        status=status,
        # Недосяжний збір - наперед визначена причина заморозити контекст; незавершений збір рішення не дає.
        decision="freeze_context" if status == "collection_not_feasible" else None,
        reason=reason,
        plan=plan,
        coverage=None,
        feature_names=(),
        delta_auc_by_block={},
        deltas=(),
        rule=_PHASE_B_RULE,
    )


# ── звіт ────────────────────────────────────────────────────────────────────


@dataclass(slots=True, frozen=True)
class AucCeilingReport:
    """Підсумок обмеженої перевірки стелі: крива навчання, розклад помилок, чутливість і фаза B."""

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
        """Метрики у форматі reports/metrics/auc_ceiling_diagnostic_v1.json."""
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


# ── прогін ──────────────────────────────────────────────────────────────────


def _blocks_for_learning_curve(
    population: pl.DataFrame, labels: pl.DataFrame, *, label_column: str
) -> tuple[tuple[FoldSpec, pl.DataFrame, pl.DataFrame], ...]:
    """Два хронологічні фолди розвитку з мічених рядків: навчальна частина і вікно оцінювання кожного."""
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
    """Чи мав замовник раніше міченої процедури: події того самого дня попередніми не вважаються."""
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
    """Заморожені бали опорного кандидата разом із вимірами розкладу помилок.

    Беруться лише хронологічні фолди: вікна оцінювання в них не перетинаються, тоді як блок за
    замовниками оцінює ті самі процедури вдруге, і об'єднання рахувало б частину рядків двічі.
    """
    scores = predictions.filter(pl.col("candidate") == candidate, pl.col("block").is_in(list(blocks)))
    if scores.height == 0:
        raise ScoringError(f"auc ceiling: у заморожених прогнозах немає кандидата '{candidate}' на цих блоках")
    return (
        scores.select("tender_id", "block", "score", pl.col("label").alias(_LABEL_COLUMN))
        .join(population.select("tender_id", "buyer_id", "regime_date", "method", "cpv2"), on="tender_id", how="inner")
        .join(_prior_labeled_appearances(population), on="tender_id", how="left")
        .join(
            labels.select(
                "tender_id", *(name for name in (*_TARGET_COLUMNS, "violation_types") if name in labels.columns)
            ),
            on="tender_id",
            how="left",
        )
        .with_columns(pl.col("regime_date").dt.year().cast(pl.String).alias("year"))
    )


def _decide_audit_history(by_block: Mapping[str, float | None]) -> tuple[Decision, str]:
    """Приймає блок за середнім приростом двох фолдів, якщо жоден фолд не має від'ємного ефекту.

    Середнє відображає сукупну часову відтворюваність пакета, а вимога додатного ефекту не дозволяє
    сильному результату одного періоду приховати погіршення в іншому.
    """
    values = [value for value in by_block.values() if value is not None]
    complete = set(by_block) == {"dev_2024h1", "dev_2024h2"} and len(values) == 2
    mean_delta = float(np.mean(values)) if values else None
    accepted = (
        complete
        and mean_delta is not None
        and mean_delta >= PRACTICAL_DEV_DELTA_AUC
        and all(value > 0.0 for value in values)
    )
    decision: Decision = "freeze_audit_history" if accepted else "freeze_context"
    if accepted:
        reason = f"середній приріст {mean_delta:.6f} досяг порога, приріст на кожному фолді додатний"
    else:
        reason = "середній приріст не досяг порога або один із фолдів не дав додатного ефекту"
    return decision, reason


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
    """Фаза B: два кандидати на тих самих фолдах і фінальне версійне правило за парною різницею."""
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
        train_with_history = _with_audit_history(train, conclusions)
        evaluation_with_history = _with_audit_history(evaluation, conclusions)
        scores = {
            spec.name: _fit_scores(
                spec,
                train_with_history,
                evaluation_with_history,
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
        identifiers = evaluation.get_column("tender_id").to_list()
        buyer_ids = evaluation.get_column("buyer_id").to_list()
        kept_ids = [identifiers[index] for index in keep]
        kept_buyers = [buyer_ids[index] for index in keep]
        delta = _paired_delta(
            y_eval,
            scores[candidate.name][keep],
            scores[reference.name][keep],
            kept_ids,
            kept_buyers,
            candidate=candidate.name,
            reference=reference.name,
            random_state=random_state,
            bootstrap_repeats=bootstrap_repeats,
        )
        deltas.append(delta)
        by_block[fold.fold_id] = delta.delta_auc
    decision, reason = _decide_audit_history(by_block)
    return AuditHistoryPhase(
        status="evaluated",
        decision=decision,
        reason=reason,
        plan=plan,
        coverage=audit_history_coverage(conclusions),
        feature_names=tuple(name for name in AUDIT_HISTORY_FEATURES if name in set(candidate_names)),
        delta_auc_by_block=by_block,
        deltas=tuple(deltas),
        rule=_PHASE_B_RULE,
    )


def _with_audit_history(frame: pl.DataFrame, conclusions: pl.DataFrame) -> pl.DataFrame:
    """Додає сім колонок історії моніторингу до мічених рядків блоку, не змінюючи їх складу."""
    features = build_audit_history_features(frame.select("tender_id", "buyer_id", "regime_date"), conclusions)
    return frame.join(features, on="tender_id", how="left")


def run_auc_ceiling(
    population: pl.DataFrame,
    labels: pl.DataFrame,
    predictions: pl.DataFrame,
    *,
    config: AucCeilingConfig,
    context_feature_names: Sequence[str],
    random_state: int,
    conclusions: pl.DataFrame | None = None,
    plan: Mapping[str, Any] | None = None,
    label_column: str = "primary_label",
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    feature_set_version: FeatureSetVersion = FeatureSetVersion.V3,
    input_sha256: Mapping[str, str] | None = None,
) -> AucCeilingReport:
    """Остання обмежена перевірка стелі AUC: крива навчання, розклад помилок і один pilot історії.

    Фаза A не потребує мережі й виконується завжди: вона міряє незмінний `additive_context` на тих
    самих фолдах, що й SCR-1g, і розкладає його заморожені OOF-прогнози. Фаза B виконується лише тоді,
    коли адресний дозбір conclusions завершено; фінальне правило агрегує два хронологічні фолди
    й не дозволяє прийняти кандидата, який погіршує хоча б один із них. Читання файлів лишається у викликача.
    """
    registry = config.registry
    required = ("tender_id", "regime_date", "buyer_id", "method", "cpv2", *context_feature_names)
    missing = [name for name in required if name not in population.columns]
    if missing:
        raise SchemaError(f"auc ceiling: у сукупності бракує колонок {', '.join(missing)}")

    blocks = _blocks_for_learning_curve(population, labels, label_column=label_column)
    reference = next(spec for spec in registry.candidates if spec.name == registry.reference_candidate)
    names = candidate_feature_names(reference, tuple(context_feature_names))
    points = [
        _curve_point(
            reference,
            train,
            evaluation,
            block_id=fold.fold_id,
            fraction=fraction,
            seeds=config.seeds,
            names=names,
            registry=registry,
            random_state=random_state,
            feature_set_version=feature_set_version,
        )
        for fold, train, evaluation in blocks
        for fraction in config.fractions
    ]
    curve: dict[str, dict[float, float | None]] = {}
    for point in points:
        curve.setdefault(point.block_id, {})[point.fraction] = point.auc_median

    block_ids = tuple(fold.fold_id for fold, _, _ in blocks)
    errors = _error_frame(predictions, population, labels, candidate=registry.reference_candidate, blocks=block_ids)
    slices = [
        item
        for dimension in ("year", "method", "cpv2", "buyer_status")
        for item in _categorical_slices(errors, dimension)
    ]
    if "violation_types" in errors.columns:
        slices.extend(_violation_type_slices(errors))
    return AucCeilingReport(
        registry_version=registry.version,
        registry_fingerprint=registry.fingerprint,
        reference_candidate=registry.reference_candidate,
        practical_delta_auc=registry.practical_delta_auc,
        feature_set_version=feature_set_version.value,
        context_feature_names=tuple(names),
        manifest=tuple(fold for fold, _, _ in blocks),
        learning_curve=tuple(points),
        sample_limited=evaluate_sample_limited(curve),
        error_slices=tuple(slices),
        block_ids=block_ids,
        n_error_rows=errors.height,
        target_sensitivity=_target_sensitivity(errors, _TARGET_COLUMNS),
        audit_history=_audit_history_phase(
            blocks,
            conclusions,
            plan,
            registry=registry,
            context_names=tuple(names),
            random_state=random_state,
            bootstrap_repeats=bootstrap_repeats,
            feature_set_version=feature_set_version,
        ),
        learning_curve_seeds=config.seeds,
        learning_curve_fractions=config.fractions,
        random_state=random_state,
        input_sha256=dict(input_sha256 or {}),
    )


# ── вхід із диска ───────────────────────────────────────────────────────────


def _file_sha256(path: Path) -> str:
    """Відбиток фактичних байтів входу, щоб звіт однозначно називав використаний snapshot."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_population(
    indicators_path: Path, silver_path: Path, *, feature_names: Sequence[str], tender_ids: Sequence[str]
) -> pl.DataFrame:
    """Мічений неконкурентний зріз із контекстними ознаками і вимірами розкладу помилок."""
    keep = pl.Series("tender_id", sorted(set(tender_ids)), dtype=pl.String)
    indicators = pl.scan_parquet(indicators_path)
    present = set(indicators.collect_schema().names())
    missing = [name for name in ("tender_id", *feature_names) if name not in present]
    if missing:
        raise SchemaError(f"auc ceiling: у {indicators_path.name} бракує колонок {', '.join(missing)}")
    silver = pl.scan_parquet(silver_path)
    missing_silver = [name for name in _SILVER_COLUMNS if name not in set(silver.collect_schema().names())]
    if missing_silver:
        raise SchemaError(f"auc ceiling: у {silver_path.name} бракує колонок {', '.join(missing_silver)}")
    return (
        indicators.select("tender_id", *feature_names)
        .filter(pl.col("tender_id").is_in(keep))
        .join(
            silver.select(_SILVER_COLUMNS)
            .rename({"id": "tender_id", "procurement_method_type": "method"})
            .filter(pl.col("tender_id").is_in(keep)),
            on="tender_id",
            how="inner",
        )
        .filter(pl.col("segment") == str(Segment.A), pl.col("regime_date").is_not_null())
        .drop("segment")
        .with_columns(
            pl.col("method").fill_null("unknown"),
            # Дивізіон CPV доповнюється до двох символів перед зрізом, як і при з'єднанні з довідником.
            pl.col("cpv2").cast(pl.String).str.zfill(2).fill_null("unknown"),
        )
        .collect()
    )


def _read_plan(path: Path | None) -> Mapping[str, Any] | None:
    """Читає план адресного дозбору, якщо він уже порахований; його відсутність - не помилка."""
    if path is None or not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def build_auc_ceiling_report(
    indicators_path: Path,
    silver_path: Path,
    labels_path: Path,
    predictions_path: Path,
    registry_path: Path = AUC_CEILING_REGISTRY_PATH,
    *,
    random_state: int,
    audit_details_path: Path | None = None,
    plan_path: Path | None = None,
    mapping_path: Path = AUDIT_VIOLATION_TYPES_PATH,
    label_column: str = "primary_label",
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    feature_set_version: FeatureSetVersion = FeatureSetVersion.V3,
) -> AucCeilingReport:
    """Вхід перевірки стелі з диска: сукупність, мітки, заморожені прогнози й (за наявності) історія ДАСУ."""
    inputs = {
        "indicators": indicators_path,
        "silver": silver_path,
        "labels": labels_path,
        "predictions": predictions_path,
        "candidate_registry": registry_path,
    }
    absent = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if absent:
        raise IngestError(f"AUC ceiling: не знайдено вхідних файлів: {', '.join(absent)}")

    config = load_auc_ceiling_config(registry_path)
    context_names = tuple(
        name
        for name in feature_space(LabelProvenance.EXTERNAL, version=feature_set_version, registry=FEATURES)
        if FEATURES[name].group is FeatureGroup.CONTEXT
    )
    labels = _read_protocol_labels_with_targets(labels_path, label_column)
    population = _read_population(
        indicators_path, silver_path, feature_names=context_names, tender_ids=labels.get_column("tender_id").to_list()
    )
    conclusions: pl.DataFrame | None = None
    sha = {name: _file_sha256(path) for name, path in inputs.items()}
    if audit_details_path is not None and audit_details_path.exists():
        conclusions = read_audit_history_conclusions(audit_details_path, silver_path, mapping_path)
        sha["audit_details"] = _file_sha256(audit_details_path)
    return run_auc_ceiling(
        population,
        labels,
        pl.read_parquet(predictions_path),
        config=config,
        context_feature_names=context_names,
        random_state=random_state,
        conclusions=conclusions,
        plan=_read_plan(plan_path),
        label_column=label_column,
        bootstrap_repeats=bootstrap_repeats,
        feature_set_version=feature_set_version,
        input_sha256=sha,
    )


def _read_protocol_labels_with_targets(path: Path, label_column: str) -> pl.DataFrame:
    """Мітки протоколу плюс наперед наявні альтернативні target і коди порушень для розкладу помилок."""
    base = _read_protocol_labels(path, label_column)
    present = set(pl.scan_parquet(path).collect_schema().names())
    extra = [name for name in (*_TARGET_COLUMNS, "violation_types") if name in present and name not in base.columns]
    if not extra:
        return base
    return base.join(pl.read_parquet(path).select("tender_id", *extra), on="tender_id", how="left")


# ── артефакти ───────────────────────────────────────────────────────────────

_EMPTY_CELL: Final = "—"
_CURVE_HEADER: Final = (
    "| Частка train | Рядків | Позитивних | Негативних | Замовників | Фітів | AUC-ROC (медіана) "
    "| 10-й перцентиль | 90-й перцентиль | AP (медіана) |"
)
_CURVE_DIVIDER: Final = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
_ERROR_HEADER: Final = "| Вимір | Значення | Рядків | Позитивних | Негативних | Частка позитивних | AUC-ROC | AP |"
_ERROR_DIVIDER: Final = "|---|---|---:|---:|---:|---:|---:|---:|"


def _md_number(value: float | None) -> str:
    """Число метрики у фіксованому форматі; відсутнє значення не підмінюється нулем."""
    return _EMPTY_CELL if value is None else f"{value:.4f}"


def _md_signed(value: float | None) -> str:
    """Різниця зі знаком: напрям видно без порівняння двох клітинок."""
    return _EMPTY_CELL if value is None else f"{value:+.4f}"


def render_auc_learning_curve_markdown(report: AucCeilingReport) -> str:
    """Таблиця кривої навчання для reports/tables/auc_learning_curve_v1.md; чиста функція без I/O."""
    verdict = report.sample_limited
    lines = [
        "# Крива навчання замороженого адитивного кандидата",
        "",
        f"- Кандидат: `{report.reference_candidate}` ({len(report.context_feature_names)} ознак контексту), "
        f"набір `{report.feature_set_version}`",
        f"- Реєстр: версія `{report.registry_version}`, відбиток `{report.registry_fingerprint}`",
        f"- Частки навчальної вибірки: {', '.join(f'{value:.0%}' for value in report.learning_curve_fractions)}; "
        f"seed підвибірки: {', '.join(str(value) for value in report.learning_curve_seeds)} "
        f"(повна вибірка рахується один раз, seed {report.random_state})",
        f"- {_LEARNING_CURVE_NOTE}",
    ]
    for block in report.block_ids:
        lines.extend(["", f"## Блок `{block}`", "", _CURVE_HEADER, _CURVE_DIVIDER])
        lines.extend(
            f"| {point.fraction:.0%} | {point.train_rows} | {point.train_positive} | {point.train_negative} "
            f"| {point.train_buyers} | {point.n_scored}/{point.n_fits} | {_md_number(point.auc_median)} "
            f"| {_md_number(point.auc_p10)} | {_md_number(point.auc_p90)} "
            f"| {_md_number(point.average_precision_median)} |"
            for point in report.learning_curve
            if point.block_id == block
        )
    lines.extend(
        [
            "",
            "## Правило обмеженості обсягом",
            "",
            f"- Правило: {verdict.rule}",
            "- Приріст 50 % -> 100 %: "
            + "; ".join(f"{block}: {_md_signed(value)}" for block, value in verdict.gain_by_block.items()),
            "- Найбільше падіння медіани на щаблях: "
            + "; ".join(f"{block}: {_md_signed(value)}" for block, value in verdict.worst_drop_by_block.items()),
            f"- Рішення: **sample_limited = {'так' if verdict.sample_limited else 'ні'}**",
            f"- {verdict.note}",
        ]
    )
    return "\n".join(lines) + "\n"


def render_model_errors_markdown(report: AucCeilingReport) -> str:
    """Таблиця розкладу помилок і чутливості до target для reports/tables/model_errors_v1.md."""
    lines = [
        "# Розклад помилок замороженого кандидата",
        "",
        f"- Бали: незмінні OOF-прогнози `{report.reference_candidate}` на блоках "
        f"{', '.join(f'`{block}`' for block in report.block_ids)}; модель не перенавчалась",
        f"- Рядків у розкладі: {report.n_error_rows}",
        f"- Ворота публікації зрізу: n >= {_MIN_SLICE_ROWS} і щонайменше {_MIN_SLICE_CLASS_ROWS} рядків "
        "кожного класу; решта лишається в таблиці як відсутність підтримки",
        f"- {_VIOLATION_TYPE_NOTE}",
        "",
        "## Зрізи",
        "",
        _ERROR_HEADER,
        _ERROR_DIVIDER,
    ]
    lines.extend(
        f"| {item.dimension} | `{item.value}` | {item.n} | {item.n_positive} | {item.n_negative} "
        f"| {item.n_positive / item.n if item.n else 0.0:.4f} "
        f"| {_md_number(item.auc_roc) if item.status == _SLICE_PUBLISHED else _SLICE_INSUFFICIENT} "
        f"| {_md_number(item.average_precision) if item.status == _SLICE_PUBLISHED else _SLICE_INSUFFICIENT} |"
        for item in report.error_slices
    )
    lines.extend(
        [
            "",
            "## Чутливість до визначення target",
            "",
            "| Target | Рядків | Позитивних | Частка позитивних | AUC-ROC | AP |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    lines.extend(
        f"| `{item.target}` | {item.n} | {item.n_positive} | {item.n_positive / item.n if item.n else 0.0:.4f} "
        f"| {_md_number(item.auc_roc) if item.status == _SLICE_PUBLISHED else _SLICE_INSUFFICIENT} "
        f"| {_md_number(item.average_precision) if item.status == _SLICE_PUBLISHED else _SLICE_INSUFFICIENT} |"
        for item in report.target_sensitivity
    )
    phase = report.audit_history
    lines.extend(
        [
            "",
            "## Фаза B: історія моніторингу замовника",
            "",
            f"- Стан збору: `{phase.status}` - {phase.reason}",
            f"- Правило: {phase.rule}",
            "- ΔAUC за фолдами: "
            + (
                "; ".join(f"{block}: {_md_signed(value)}" for block, value in phase.delta_auc_by_block.items())
                or _EMPTY_CELL
            ),
            f"- Рішення: **{phase.decision or 'не ухвалено'}**",
        ]
    )
    return "\n".join(lines) + "\n"


def render_auc_ceiling_metrics_json(report: AucCeilingReport, *, generated_at: datetime) -> str:
    """Метрики прогону разом із моментом побудови; файл читається як самостійний артефакт."""
    payload = {"generated_at": generated_at.isoformat(), **report.as_metrics()}
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
