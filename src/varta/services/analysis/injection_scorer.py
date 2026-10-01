import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy import stats

from varta.core.exceptions import IngestError, SchemaError
from varta.domain.enums import DisclosureRegime
from varta.domain.scoring.artifact import ScorerArtifact, replay_scores
from varta.domain.segments import Segment
from varta.domain.thresholds import RESOLVABLE_CATEGORIES, ThresholdResolver
from varta.services.analysis.audit_history_features import AUDIT_HISTORY_FEATURES, build_audit_history_features
from varta.services.analysis.injection import (
    _CARRIER_COLUMNS,
    CARRIER_ROWS,
    CASES_PER_LEVEL,
    OVERSHOOT_PCT,
    SEEDS,
    SHIFT_DELTAS_BP,
    SPLIT_PARTS,
    _carrier_rows,
    _date_span,
    _injection_window,
    _is_mandatory,
    shifted_amount,
    split_amount,
)
from varta.services.analysis.scope import _scan
from varta.services.analysis.scoring import _check_category_vocabulary, _file_sha256, preprocessor_from_artifact
from varta.services.analysis.verification import wilson_interval
from varta.services.etl.indicators import _is_multi_lot_value, amount_context_exprs
from varta.services.etl.silver import _threshold_lookup, _with_thresholds

RECOMPUTED_FEATURES: Final[tuple[str, ...]] = ("log_amount", "amount_to_threshold_ratio")
_RECOMPUTED_FEATURES_SET: Final[frozenset[str]] = frozenset(RECOMPUTED_FEATURES)
_AUDIT_HISTORY_FEATURES_SET: Final[frozenset[str]] = frozenset(AUDIT_HISTORY_FEATURES)

_SPLITTING: Final[str] = "splitting"
_SHIFT: Final[str] = "threshold_shift"
_PRICE: Final[str] = "price_markup"
_MEAN_FRAGMENT: Final[str] = "mean_fragment"
_MAX_FRAGMENT: Final[str] = "max_fragment"
_INJECTED: Final[str] = "injected"

_SEGMENT_A: Final[str] = str(Segment.A)
_UAH: Final[str] = "UAH"
_MANDATORY: Final[str] = DisclosureRegime.MANDATORY.value
_PERCENT: Final[float] = 100.0
_CI_QUANTILE: Final[float] = 0.975
_IDENTITY_TOLERANCE: Final[float] = 1e-12
_HOST_COLUMNS: Final[tuple[str, ...]] = (*_CARRIER_COLUMNS, "segment")
_INDICATORS_SOURCE: Final[str] = "indicators (ознаки замороженого скорера)"

_ROW_SCHEMA: Final[dict[str, pl.DataType]] = {
    "key": pl.Int64(),
    "tender_id": pl.String(),
    "regime_date": pl.Date(),
    "category": pl.String(),
    "currency": pl.String(),
    "tender_value_kop": pl.Int64(),
    "value_source": pl.String(),
    "n_lots": pl.Int64(),
}

_SCORER_NOTE: Final[str] = (
    "Заморожений скорер оцінюється на реальних рядках носія: дев'ять контекстних ознак беруться з indicators "
    "як є, а log_amount і amount_to_threshold_ratio перераховуються для підставленої суми тим самим шляхом, "
    "що й у збірці ознак (поріг - _with_thresholds кроку silver над ThresholdResolver, ознаки - вираз "
    "amount_context_exprs). disclosure_code теж залежить від смуги суми, але лишається оригінальним: і "
    "оригінал, і підставлена сума лежать у смугах mandatory. Перцентиль - середній ранг серед оригінальних "
    "балів еталону (зв'язки діляться навпіл), 0-100; зсув у в.п. додатний, коли підставлена сума піднімає "
    "процедуру в ранжуванні. Це чутливість скорера до патерну суми, а не повнота виявлення: порогу "
    "спрацювання у скорера немає."
)
_HOST_NOTE: Final[str] = (
    "Носій випадку - рядок сегмента A (сукупність, яку скорер оцінює у вітрині) у вікні mandatory-режиму, "
    "одна процедура в гривні, чия сума лежить на 101-130 % вище за застосовний поріг своєї категорії - той "
    "самий OVERSHOOT_PCT, що й у дизайні дроблення. Дроблення ділить саме цю суму на N рівних частин, зсув "
    "ставить її на δ нижче того самого порога. Рівень приймає носія, лише якщо найменша підставлена сума теж "
    "лежить у смузі mandatory. Носій розігрується рівномірно з поверненням, окремим генератором на кожен "
    "seed і рівень; рядок без ознак в indicators не імпутується, а рахується як missing_features."
)
_SEED_NOTE: Final[str] = (
    "mean - середнє з середніх по seed, ci95 - t-інтервал за цими середніми (seed - незалежні повтори "
    "розіграшу, їх лише кілька); median - медіана всіх випадків разом; частки напряму - з інтервалом "
    "Вілсона на всіх випадках рівня."
)
_PRICE_NOTE: Final[str] = (
    "Жодна з ознак замороженого скорера не читає одиничну ціну позиції, тож завищення ціни не змінює вхід "
    "моделі за побудовою. Це не нульова повнота, а відсутність патерну в просторі ознак."
)
_IDENTITY_NOTE: Final[str] = (
    "Негативний контроль: носій із власною сумою, пропущеною через той самий перерахунок, має отримати "
    "свій збережений бал. Розбіжність означає, що indicators зібрано з іншим довідником порогів або іншою "
    "версією виразу, і зсуви вище змішують ефект патерну з цією розбіжністю."
)


@dataclass(slots=True, frozen=True)
class ShiftSummary:
    """Зберігає розподіл зсувів перцентильного рангу за випадковими повторами."""

    shifts_by_seed: tuple[tuple[float, ...], ...]

    def as_dict(self) -> dict[str, Any]:
        """Генерує словник агрегованих статистик зсуву з довірчими інтервалами."""
        pooled = [value for seed in self.shifts_by_seed for value in seed]
        seed_means = [float(np.mean(seed)) if seed else None for seed in self.shifts_by_seed]
        observed = [value for value in seed_means if value is not None]
        return {
            "n": len(pooled),
            "mean": float(np.mean(observed)) if observed else None,
            "median": float(np.median(pooled)) if pooled else None,
            "ci95": _t_interval(observed),
            "by_seed": seed_means,
            "moved_up": _direction(sum(1 for value in pooled if value > 0.0), len(pooled)),
            "moved_down": _direction(sum(1 for value in pooled if value < 0.0), len(pooled)),
            "unchanged": _direction(sum(1 for value in pooled if value == 0.0), len(pooled)),
        }


@dataclass(slots=True, frozen=True)
class RankStatistic:
    """Зберігає показники перцентилів та статистику зсуву рангу."""

    percentiles: tuple[float, ...]
    shift: ShiftSummary

    def as_dict(self) -> dict[str, Any]:
        """Формує словник перцентильної статистики та її відносного зсуву."""
        return {"percentile_mean": _mean(self.percentiles), "shift": self.shift.as_dict()}


@dataclass(slots=True, frozen=True)
class SensitivityPoint:
    """Зберігає результати моделювання чутливості скорера для конкретного рівня інтенсивності."""

    intensity: float
    eligible_hosts: int
    drawn: int
    missing_features: int
    original_percentiles: tuple[float, ...]
    statistics: Mapping[str, RankStatistic]

    def as_dict(self) -> dict[str, Any]:
        """Конвертує точку вимірювання чутливості у словник метрик."""
        return {
            "intensity": self.intensity,
            "eligible_hosts": self.eligible_hosts,
            "drawn": self.drawn,
            "missing_features": self.missing_features,
            "scored": self.drawn - self.missing_features,
            "original_percentile_mean": _mean(self.original_percentiles),
            "statistics": {name: stat.as_dict() for name, stat in self.statistics.items()},
        }


@dataclass(slots=True, frozen=True)
class PatternSensitivity:
    """Зберігає оцінки чутливості скорера до маніпуляцій за всією сіткою інтенсивностей."""

    pattern: str
    intensity_unit: str
    points: tuple[SensitivityPoint, ...]

    def as_dict(self) -> dict[str, Any]:
        """Конвертує метрики чутливості патерну у словниковий вигляд."""
        return {
            "pattern": self.pattern,
            "intensity_unit": self.intensity_unit,
            "points": [point.as_dict() for point in self.points],
        }


@dataclass(slots=True, frozen=True)
class IdentityControl:
    """Зберігає результати верифікації негативного контролю тотожності скорингу."""

    hosts: int
    mismatched: int
    max_abs_score_diff: float

    def as_dict(self) -> dict[str, Any]:
        """Формує словник показників перевірки тотожності перерахованих балів."""
        return {
            "hosts": self.hosts,
            "mismatched": self.mismatched,
            "max_abs_score_diff": self.max_abs_score_diff,
            "tolerance": _IDENTITY_TOLERANCE,
            "note": _IDENTITY_NOTE,
        }


@dataclass(slots=True, frozen=True)
class ScorerSensitivity:
    """Зберігає повний звіт оцінки стійкості замороженого скорера до штучних ін'єкцій."""

    model_id: str
    artifact_sha256: str
    category_vocabulary_sha256: str
    input_sha256: Mapping[str, str]
    feature_names: tuple[str, ...]
    indicators_source: str
    window: tuple[date, date]
    carrier_rows: int
    candidates: int
    reference_rows: int
    hosts: int
    cases_per_level: int
    seeds: tuple[int, ...]
    patterns: tuple[PatternSensitivity, ...]
    identity: IdentityControl

    def as_dict(self) -> dict[str, Any]:
        """Формує фінальний структурований словник результатів аналізу чутливості."""
        return {
            "model_id": self.model_id,
            "artifact_sha256": self.artifact_sha256,
            "category_vocabulary_sha256": self.category_vocabulary_sha256,
            "input_sha256": dict(self.input_sha256),
            "feature_names": list(self.feature_names),
            "recomputed_features": list(RECOMPUTED_FEATURES),
            "indicators_source": self.indicators_source,
            "design": {
                "cases_per_level": self.cases_per_level,
                "seeds": list(self.seeds),
                "overshoot_pct": [OVERSHOOT_PCT[0], OVERSHOOT_PCT[1] - 1],
                "disclosure": _MANDATORY,
                "window": [self.window[0].isoformat(), self.window[1].isoformat()],
                "shift_unit": "в.п. перцентильного рангу",
                "note": _SCORER_NOTE,
                "host_note": _HOST_NOTE,
                "seed_note": _SEED_NOTE,
            },
            "reference": {
                "carrier_rows": self.carrier_rows,
                "segment_a_in_window": self.candidates,
                "rows": self.reference_rows,
                "missing_features": self.candidates - self.reference_rows,
            },
            "hosts": {"eligible": self.hosts},
            "identity_control": self.identity.as_dict(),
            "patterns": [
                *(pattern.as_dict() for pattern in self.patterns),
                {
                    "pattern": _PRICE,
                    "status": "not_in_feature_space",
                    "feature_names": list(self.feature_names),
                    "note": _PRICE_NOTE,
                },
            ],
        }


@dataclass(slots=True, frozen=True)
class _Host:
    """Зберігає параметри оригінальної процедури-носія для генерації зсувів."""

    tender_id: str
    day: date
    category: str
    amount_kop: int
    threshold_kop: int
    value_source: str | None
    n_lots: int | None


@dataclass(slots=True, frozen=True)
class _Case:
    """Зберігає згенерований випадок модифікації суми на основі процедури-носія."""

    pattern: str
    level: int
    seed: int
    host: _Host
    amounts: tuple[int, ...]


def percentile_rank(reference: npt.NDArray[np.float64], values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Обчислює перцентильні ранги значень відносно відсортованого еталонного масиву."""
    below = np.searchsorted(reference, values, side="left")
    not_above = np.searchsorted(reference, values, side="right")
    return np.asarray(_PERCENT * (below + not_above) / (2.0 * len(reference)), dtype=np.float64)


def recompute_amount_features(rows: pl.DataFrame, resolver: ThresholdResolver) -> pl.DataFrame:
    """Перераховує ознаки суми процедури та їхнє відношення до законодавчих порогів."""
    lazy = rows.lazy()
    lookup, ladder = _threshold_lookup(lazy, resolver)
    return _with_thresholds(lazy, lookup, ladder).select("key", *amount_context_exprs()).collect()


def _validate_sensitivity_inputs(artifact: ScorerArtifact, category_vocabulary_path: Path) -> None:
    """Перевіряє наявність чутливих до суми ознак у моделі та валідність словника категорій."""
    absent = sorted(_RECOMPUTED_FEATURES_SET - set(artifact.feature_names))
    if absent:
        raise SchemaError(
            f"injection: заморожений скорер не читає {', '.join(absent)} - чутливість до суми не визначена"
        )
    if not category_vocabulary_path.exists():
        raise IngestError(f"injection: не знайдено словник категорій скорера - {category_vocabulary_path}")
    _check_category_vocabulary(artifact, category_vocabulary_path)


def _prepare_reference_dataset(
    candidates: pl.DataFrame, indicators_path: Path, artifact: ScorerArtifact, audit_conclusions: pl.DataFrame | None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Завантажує контекстні ознаки для кандидатів і формує еталонний набір для скорингу."""
    candidate_ids = candidates.get_column("id").to_list()
    audit_names = set(artifact.feature_names) & _AUDIT_HISTORY_FEATURES_SET
    source_names = tuple(name for name in artifact.feature_names if name not in _AUDIT_HISTORY_FEATURES_SET)

    features = _context_features(indicators_path, source_names, candidate_ids)
    if audit_names:
        if audit_conclusions is None:
            raise IngestError("injection: audit-history скорер вимагає висновків ДАСУ")
        audit_features = build_audit_history_features(
            candidates.select(pl.col("id").alias("tender_id"), "buyer_id", "regime_date"), audit_conclusions
        )
        features = features.join(audit_features, on="tender_id", how="left")

    reference = candidates.select(pl.col("id").alias("tender_id")).join(features, on="tender_id", how="inner")
    if reference.height == 0:
        raise SchemaError("injection: у носії немає жодного рядка сегмента A з ознаками скорера - еталону рангу немає")

    return features, reference


def _build_patterns_sensitivity(
    drawn: Mapping[tuple[str, int], tuple[int, tuple[_Case, ...]]],
    seeds: Sequence[int],
    original: Mapping[str, float],
    part_scores: Mapping[tuple[_Case, int], float],
    ranked: npt.NDArray[np.float64],
) -> tuple[PatternSensitivity, ...]:
    """Формує збірку обчислених точок чутливості за всіма патернами та їхніми сітками рівнів."""
    configs = ((_SPLITTING, "кількість частин серії", SPLIT_PARTS), (_SHIFT, "зсув під поріг, %", SHIFT_DELTAS_BP))
    patterns: list[PatternSensitivity] = []

    for pattern, unit, levels in configs:
        points = tuple(
            _point(
                pattern,
                _intensity(pattern, level),
                *drawn[pattern, level],
                seeds=seeds,
                original=original,
                part_scores=part_scores,
                ranked=ranked,
            )
            for level in levels
        )
        patterns.append(PatternSensitivity(pattern=pattern, intensity_unit=unit, points=points))

    return tuple(patterns)


def compute_scorer_sensitivity(
    silver_path: Path,
    indicators_path: Path,
    resolver: ThresholdResolver,
    artifact: ScorerArtifact,
    *,
    artifact_sha256: str,
    category_vocabulary_path: Path,
    carrier_rows: int = CARRIER_ROWS,
    cases_per_level: int = CASES_PER_LEVEL,
    seeds: Sequence[int] = SEEDS,
    audit_conclusions: pl.DataFrame | None = None,
) -> ScorerSensitivity:
    """Оцінює зміну рангу процедур у замороженому скорері під впливом дроблення або зсуву суми."""
    _validate_sensitivity_inputs(artifact, category_vocabulary_path)

    frame = _carrier_rows(silver_path, carrier_rows, _HOST_COLUMNS)
    window = _injection_window(resolver, *_date_span(frame))
    candidates = frame.filter(pl.col("segment") == _SEGMENT_A, pl.col("regime_date").is_between(*window)).sort("id")

    features, reference = _prepare_reference_dataset(candidates, indicators_path, artifact, audit_conclusions)

    original_scores = _scores(artifact, reference)
    original = dict(zip(reference.get_column("tender_id").to_list(), original_scores.tolist(), strict=True))
    ranked = np.sort(original_scores)

    hosts = tuple(host for row in candidates.iter_rows(named=True) if (host := _host(row, resolver)) is not None)

    drawn = {
        (pattern, level): _draw(hosts, resolver, pattern, level, cases_per_level, seeds)
        for pattern, levels in ((_SPLITTING, SPLIT_PARTS), (_SHIFT, SHIFT_DELTAS_BP))
        for level in levels
    }
    cases = [case for _, level_cases in drawn.values() for case in level_cases]
    part_scores, identity = _score_cases(cases, features, original, artifact, resolver)

    patterns = _build_patterns_sensitivity(drawn, seeds, original, part_scores, ranked)

    return ScorerSensitivity(
        model_id=artifact.model_id,
        artifact_sha256=artifact_sha256,
        category_vocabulary_sha256=artifact.category_vocabulary_sha256,
        input_sha256={
            "silver": _file_sha256(silver_path),
            "indicators": _file_sha256(indicators_path),
            "category_vocabulary": _file_sha256(category_vocabulary_path),
        },
        feature_names=artifact.feature_names,
        indicators_source=str(indicators_path),
        window=window,
        carrier_rows=frame.height,
        candidates=candidates.height,
        reference_rows=reference.height,
        hosts=len(hosts),
        cases_per_level=cases_per_level,
        seeds=tuple(seeds),
        patterns=patterns,
        identity=identity,
    )


def _context_features(path: Path, feature_names: Sequence[str], ids: Sequence[str]) -> pl.DataFrame:
    """Вибирає вектор контекстних ознак скорера для цільового переліку ідентифікаторів процедур."""
    frame = (
        _scan(path, ("tender_id", *feature_names), _INDICATORS_SOURCE).filter(pl.col("tender_id").is_in(ids)).collect()
    )
    if frame.get_column("tender_id").is_duplicated().any():
        raise SchemaError(f"{_INDICATORS_SOURCE}: tender_id повторюється - ознаки рядка носія неоднозначні")
    return frame


def _scores(artifact: ScorerArtifact, frame: pl.DataFrame) -> npt.NDArray[np.float64]:
    """Обчислює модельний бал для набору спостережень через препроцесор артефакту."""
    return replay_scores(artifact, preprocessor_from_artifact(artifact).transform(frame))


def _host(row: dict[str, Any], resolver: ThresholdResolver) -> _Host | None:
    """Визначає придатність процедури як носія штучної ін'єкції за валютою, категорією та діапазоном суми."""
    amount, category, day = row["tender_value_kop"], row["category"], row["regime_date"]
    if (
        row["currency"] != _UAH
        or amount is None
        or amount <= 0
        or category not in RESOLVABLE_CATEGORIES
        or _is_multi_lot_value(row)
    ):
        return None

    band = resolver.resolve(day, category, amount)
    if band is None or band.amount_kop <= 0:
        return None

    lower_bound = band.amount_kop * OVERSHOOT_PCT[0]
    upper_bound = band.amount_kop * OVERSHOOT_PCT[1]
    if not (lower_bound <= amount * _PERCENT < upper_bound):
        return None

    if not _is_mandatory(resolver, day, category, amount):
        return None

    return _Host(
        tender_id=str(row["id"]),
        day=day,
        category=category,
        amount_kop=amount,
        threshold_kop=band.amount_kop,
        value_source=row["value_source"],
        n_lots=row["n_lots"],
    )


def _injected_amounts(pattern: str, host: _Host, level: int) -> tuple[int, ...]:
    """Генерує набір підставлених сум залежно від обраного патерну маніпуляції та рівня інтенсивності."""
    if pattern == _SPLITTING:
        return split_amount(host.amount_kop, level)
    return (shifted_amount(host.threshold_kop, level),)


def _intensity(pattern: str, level: int) -> float:
    """Перетворює дискретний рівень інтенсивності у порівнювану числову шкалу."""
    return float(level) if pattern == _SPLITTING else level / _PERCENT


def _draw(
    hosts: Sequence[_Host], resolver: ThresholdResolver, pattern: str, level: int, cases: int, seeds: Sequence[int]
) -> tuple[int, tuple[_Case, ...]]:
    """Здійснює псевдовипадковий вибір процедур-носіїв для кожного seed із поверненням."""
    eligible = [
        host
        for host in hosts
        if _is_mandatory(resolver, host.day, host.category, min(_injected_amounts(pattern, host, level)))
    ]
    if not eligible:
        return 0, ()

    drawn_cases: list[_Case] = []
    num_eligible = len(eligible)

    for seed in seeds:
        indices = np.random.default_rng(seed).integers(0, num_eligible, cases)
        for idx in indices:
            host = eligible[int(idx)]
            drawn_cases.append(_Case(pattern, level, seed, host, _injected_amounts(pattern, host, level)))

    return num_eligible, tuple(drawn_cases)


def _score_cases(
    cases: Sequence[_Case],
    features: pl.DataFrame,
    original: Mapping[str, float],
    artifact: ScorerArtifact,
    resolver: ThresholdResolver,
) -> tuple[dict[tuple[_Case, int], float], IdentityControl]:
    """Оцінює скорером модифіковані фрагменти процедур та обчислює негативний контроль тотожності."""
    rows: list[dict[str, Any]] = []
    positions: list[tuple[_Case, int]] = []

    for case in cases:
        if case.host.tender_id not in original:
            continue
        for part, amount in enumerate(case.amounts):
            positions.append((case, part))
            rows.append(_row(len(rows), case.host, amount))

    identity_hosts = sorted({case.host for case in cases if case.host.tender_id in original}, key=lambda h: h.tender_id)
    identity_start = len(rows)
    for index, host in enumerate(identity_hosts):
        rows.append(_row(identity_start + index, host, host.amount_kop))

    if not rows:
        return {}, IdentityControl(hosts=0, mismatched=0, max_abs_score_diff=0.0)

    frame = pl.DataFrame(rows, schema=_ROW_SCHEMA)
    injected = (
        frame.select("key", "tender_id")
        .join(recompute_amount_features(frame, resolver), on="key", how="inner")
        .join(features.drop(RECOMPUTED_FEATURES), on="tender_id", how="inner")
        .sort("key")
    )
    if injected.height != frame.height:
        raise SchemaError(f"injection: перерахунок ознак суми втратив {frame.height - injected.height} рядків")

    scores = _scores(artifact, injected).tolist()

    diffs = [
        abs(scores[identity_start + index] - original[host.tender_id]) for index, host in enumerate(identity_hosts)
    ]
    identity = IdentityControl(
        hosts=len(identity_hosts),
        mismatched=sum(1 for diff in diffs if diff > _IDENTITY_TOLERANCE),
        max_abs_score_diff=max(diffs, default=0.0),
    )
    return dict(zip(positions, scores[:identity_start], strict=True)), identity


def _row(key: int, host: _Host, amount_kop: int) -> dict[str, Any]:
    """Створює словниковий запис спостереження для подальшого формування DataFrame."""
    return {
        "key": key,
        "tender_id": host.tender_id,
        "regime_date": host.day,
        "category": host.category,
        "currency": _UAH,
        "tender_value_kop": amount_kop,
        "value_source": host.value_source,
        "n_lots": host.n_lots,
    }


def _point(
    pattern: str,
    intensity: float,
    eligible_hosts: int,
    cases: Sequence[_Case],
    *,
    seeds: Sequence[int],
    original: Mapping[str, float],
    part_scores: Mapping[tuple[_Case, int], float],
    ranked: npt.NDArray[np.float64],
) -> SensitivityPoint:
    """Обчислює метрики зсуву перцентилів та рангові статистики для експериментальної точки."""
    names = (_MEAN_FRAGMENT, _MAX_FRAGMENT) if pattern == _SPLITTING else (_INJECTED,)
    originals: list[float] = []
    percentiles: dict[str, list[float]] = {name: [] for name in names}
    shifts: dict[str, dict[int, list[float]]] = {name: {seed: [] for seed in seeds} for name in names}
    missing = 0

    for case in cases:
        if case.host.tender_id not in original:
            missing += 1
            continue

        base = float(percentile_rank(ranked, np.array([original[case.host.tender_id]]))[0])
        parts = percentile_rank(
            ranked,
            np.fromiter(
                (part_scores[case, part] for part in range(len(case.amounts))),
                dtype=np.float64,
                count=len(case.amounts),
            ),
        )
        values = {_MEAN_FRAGMENT: float(parts.mean()), _MAX_FRAGMENT: float(parts.max()), _INJECTED: float(parts[0])}
        originals.append(base)

        for name in names:
            percentiles[name].append(values[name])
            shifts[name][case.seed].append(values[name] - base)

    statistics_map = {
        name: RankStatistic(
            percentiles=tuple(percentiles[name]),
            shift=ShiftSummary(shifts_by_seed=tuple(tuple(shifts[name][seed]) for seed in seeds)),
        )
        for name in names
    }

    return SensitivityPoint(
        intensity=intensity,
        eligible_hosts=eligible_hosts,
        drawn=len(cases),
        missing_features=missing,
        original_percentiles=tuple(originals),
        statistics=statistics_map,
    )


def _t_interval(values: Sequence[float]) -> dict[str, float] | None:
    """Обчислює параметри 95% t-довірчого інтервалу Стьюдента для вибіркового середнього."""
    if len(values) < 2:
        return None
    array = np.asarray(values, dtype=np.float64)
    center = float(array.mean())
    scale = float(array.std(ddof=1)) / math.sqrt(len(values))
    half = float(stats.t.ppf(_CI_QUANTILE, len(values) - 1)) * scale
    return {"low": center - half, "high": center + half}


def _direction(count: int, total: int) -> dict[str, Any]:
    """Обчислює частку випадків спрямованого зсуву з довірчим інтервалом Вілсона."""
    if total == 0:
        return {"count": 0, "share": None, "ci95": None}
    low, high = wilson_interval(count, total)
    return {"count": count, "share": count / total, "ci95": {"low": low, "high": high}}


def _mean(values: Sequence[float]) -> float | None:
    """Обчислює арифметичне середнє або повертає None для порожньої послідовності."""
    return float(np.mean(values)) if values else None
