from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis.audit_labels import LABEL_POLICY_VERSION, binary_labels_from_audit
from varta.services.analysis.scope import _scan
from varta.services.analysis.scoring import UnifiedMetrics, _auc_roc, _unified_metrics, binary_labels_from_monitoring

__all__ = [
    "DecileBin",
    "ExternalValidityReport",
    "ModelRanking",
    "binary_labels_from_monitoring",
    "compute_external_validity",
]

_REQUIRED_SCORES_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "score_final")
_MODEL_SCORE_COLUMNS: Final[Mapping[str, str]] = {
    "additive_context": "score_final",
    "weighted_index": "score_weighted_index",
    "isolation_forest": "score_isolation",
    "gbm": "score_gbm",
}
_POPULATION_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "regime_date", "buyer_id")
_LEGACY_MONITORING_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "status")
_PRIMARY_POLICY: Final[str] = "primary_label"
_LABEL_POLICIES: Final[tuple[str, ...]] = (_PRIMARY_POLICY, "status_compat_label", "status_terminal_label")
_LABEL_AVAILABILITY_COLUMN: Final[str] = "label_available_at"
_SCORES_SOURCE: Final[str] = "gold/scores.parquet"
_POPULATION_SOURCE: Final[str] = "gold/mart_tender.parquet"
_MONITORING_SOURCE: Final[str] = "silver/audit_labels_v1.parquet"

_RANK_KEY: Final[tuple[str, ...]] = ("score_final", "tender_id")

_BOOTSTRAP_REPEATS: Final[int] = 2000
_BOOTSTRAP_PERCENTILES: Final[tuple[float, float]] = (2.5, 97.5)

_DESIGN_NOTE: Final[str] = (
    "Моніторинги ДАСУ призначаються не випадково: відомство відбирає процедури за власними ризик-індикаторами. "
    "Тому це порівняння за схемою «випадок - контроль», а не оцінювання на генеральній сукупності, і результат "
    "формулюється як узгодженість рангу із зовнішнім критерієм, а не як точність виявлення порушень."
)

_COVERAGE_NOTE: Final[str] = (
    "`n_labeled` - це перетин, а не весь обсяг зовнішнього критерію: мітки ДАСУ охоплюють 2018-2026 роки й усі "
    "методи закупівлі, тоді як `score_final` існує лише для неконкурентної тестової популяції одного року "
    "(`gold/scores.parquet`, прогін скорингу). Повний обсяг критерію - `n_external_labels` (усі методи закупівлі, без "
    "перетину зі скорованою популяцією); `n_scored_population` наводиться окремо саме тому, що знаменники різні."
)

_LABEL_RULE_NOTE: Final[str] = (
    "Основна версійована мітка порушення: будь-який conclusion.violationOccurred=true дає 1; 0 можливий лише за явно "
    "опублікованим false без невирішеного моніторингу; missing/invalid conclusion лишається unknown. "
    "Дата доступності - conclusion.datePublished; target-поля не входять до predictors."
)

_TRAIN_WINDOW_NOTE: Final[str] = (
    "Процедури з `regime_date` у вікні навчання продуктового скорера виключені з тестової популяції: на них "
    "бал порахований in-sample, і залишити їх заради більшого `n_labeled` означало б назвати навчальну вибірку "
    "незалежною перевіркою. Скільки саме рядків вибуло, показують `n_train_window_rows` і "
    "`n_without_population_match` - без них зменшення перетину не відрізнити від зміни даних."
)

_LABEL_POLICY_NOTE: Final[str] = (
    "Знаменник тут - скорована тестова популяція, а не весь versioned-шар міток: `unknown` означає скорований "
    "рядок без визначеної мітки за цією політикою. Структура полів збігається з "
    "reports/metrics/label_sensitivity.json, щоб рахунки двох знаменників читалися поруч."
)

_CLUSTER_NOTE: Final[str] = (
    "Процедури одного замовника корельовані, тому поруч із рядковим інтервалом ліфта подається кластерний: "
    "одиниця ресемплу - замовник цілком. Він ширший і є sensitivity, а не заміною рядковому."
)


@dataclass(slots=True, frozen=True)
class DecileBin:
    """Зберігає кількісні характеристики біна рангу та зафіксовані порушення."""

    bin: int
    n_scored: int
    n_labeled: int
    n_addressed: int
    addressed_share: float | None

    def as_dict(self) -> dict[str, Any]:
        """Конвертує атрибути біна у словник."""
        return {
            "bin": self.bin,
            "n_scored": self.n_scored,
            "n_labeled": self.n_labeled,
            "n_addressed": self.n_addressed,
            "addressed_share": self.addressed_share,
        }


@dataclass(slots=True, frozen=True)
class ModelRanking:
    """Зберігає розраховані метрики ранжування моделі на міченому перетині."""

    model: str
    score_column: str
    metrics: UnifiedMetrics

    def as_dict(self) -> dict[str, Any]:
        """Конвертує метрики моделі у словник із зазначенням вихідної колонки бала."""
        payload = self.metrics.as_dict()
        payload["score_column"] = self.score_column
        return payload


@dataclass(slots=True, frozen=True)
class ExternalValidityReport:
    """Зберігає агреговані результати аналізу зовнішньої валідності моделі скорингу."""

    n_input_rows: int
    n_without_population_match: int
    n_train_window_rows: int
    train_end: date
    n_scored_population: int
    n_labeled: int
    n_external_labels: int
    base_rate: float
    bins: tuple[DecileBin, ...]
    top_bin_lift: float | None
    top_bin_lift_ci: dict[str, float | int] | None
    top_bin_lift_ci_by_buyer: dict[str, float | int] | None
    cumulative_curve: tuple[dict[str, float], ...]
    models: tuple[ModelRanking, ...]
    label_policies: Mapping[str, Mapping[str, Any]]

    @property
    def n_addressed(self) -> int:
        """Повертає сумарну кількість процедур із підтвердженими порушеннями за всіма бінами."""
        return sum(item.n_addressed for item in self.bins)

    def as_metrics(self) -> dict[str, Any]:
        """Повертає серіалізований словник метрик валідності для формування звіту."""
        return {
            "n_input_rows": self.n_input_rows,
            "n_without_population_match": self.n_without_population_match,
            "n_train_window_rows": self.n_train_window_rows,
            "train_end": self.train_end.isoformat(),
            "n_scored_population": self.n_scored_population,
            "n_labeled": self.n_labeled,
            "n_external_labels": self.n_external_labels,
            "n_addressed": self.n_addressed,
            "base_rate": self.base_rate,
            "n_bins": len(self.bins),
            "bins": [item.as_dict() for item in self.bins],
            "top_bin_lift": self.top_bin_lift,
            "top_bin_lift_ci": self.top_bin_lift_ci,
            "top_bin_lift_ci_by_buyer": self.top_bin_lift_ci_by_buyer,
            "cumulative_curve": [dict(point) for point in self.cumulative_curve],
            "models": {item.model: item.as_dict() for item in self.models},
            "label_policies": {
                "policy_version": LABEL_POLICY_VERSION,
                "policies": {name: dict(record) for name, record in self.label_policies.items()},
                "note": _LABEL_POLICY_NOTE,
            },
            "design_note": _DESIGN_NOTE,
            "coverage_note": _COVERAGE_NOTE,
            "label_rule_note": _LABEL_RULE_NOTE,
            "train_window_note": _TRAIN_WINDOW_NOTE,
            "cluster_note": _CLUSTER_NOTE,
        }


def _score_columns(path: Path, model_score_columns: Mapping[str, str]) -> tuple[str, ...]:
    """Визначає перелік наявних у файлі колонок модельних балів."""
    _scan(path, _REQUIRED_SCORES_COLUMNS, _SCORES_SOURCE)
    present = set(pl.scan_parquet(path).collect_schema().names())
    return tuple(dict.fromkeys(col for col in model_score_columns.values() if col in present))


def _ranked_population(
    scores_path: Path, population_path: Path, *, n_bins: int, train_end: date, model_score_columns: Mapping[str, str]
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Формує ранжовану тестову популяцію за скоринговим балом та розбиває її на квантильні біни."""
    columns = _score_columns(scores_path, model_score_columns)
    scores = _scan(scores_path, ("tender_id", *columns), _SCORES_SOURCE).collect()
    population = _scan(population_path, _POPULATION_COLUMNS, _POPULATION_SOURCE).collect()

    joined = scores.join(population, on="tender_id", how="left")
    matched = joined.filter(pl.col("regime_date").is_not_null())
    frame = matched.filter(pl.col("regime_date") > train_end).sort(_RANK_KEY)

    intake = {
        "n_input_rows": scores.height,
        "n_without_population_match": scores.height - matched.height,
        "n_train_window_rows": matched.height - frame.height,
    }
    if frame.height == 0:
        raise SchemaError(
            f"{_SCORES_SOURCE}: після відсікання вікна навчання (до {train_end.isoformat()} включно) "
            "тестова популяція порожня - ранг не будується"
        )

    # Детермінований розрахунок номерів бінів за позицією рангу без використання квантильних функцій.
    ranked = frame.with_row_index("row_rank").with_columns(
        ((pl.col("row_rank").cast(pl.Int64) * n_bins) // frame.height + 1)
        .clip(upper_bound=n_bins)
        .cast(pl.Int32)
        .alias("bin"),
        pl.col("buyer_id").fill_null(pl.col("tender_id")).alias("buyer_id"),
    )
    return ranked, intake


def _read_monitoring(path: Path) -> pl.DataFrame:
    """Зчитує датафрейм моніторингу, адаптуючись до поточної або застарілої схеми колонок."""
    present = set(pl.scan_parquet(path).collect_schema().names()) if path.exists() else set()
    if _PRIMARY_POLICY not in present:
        return _scan(path, _LEGACY_MONITORING_COLUMNS, _MONITORING_SOURCE).collect()

    policies = tuple(name for name in _LABEL_POLICIES if name in present)
    return _scan(path, ("tender_id", *policies, _LABEL_AVAILABILITY_COLUMN), _MONITORING_SOURCE).collect()


def _labeled_subset(ranked: pl.DataFrame, labels: Mapping[str, int]) -> pl.DataFrame:
    """Виділяє мічену підмножину тестової вибірки зі збереженням детермінованого сортування."""
    label_frame = pl.DataFrame(
        {"tender_id": list(labels), "label": list(labels.values())}, schema={"tender_id": pl.String, "label": pl.Int8}
    )
    return ranked.join(label_frame, on="tender_id", how="inner").sort(_RANK_KEY)


def _model_rankings(
    labeled: pl.DataFrame, *, random_state: int, bootstrap_repeats: int, model_score_columns: Mapping[str, str]
) -> tuple[ModelRanking, ...]:
    """Обчислює метрики узгодженості ранжування для всіх наявних модельних скорів на міченому зрізі."""
    if labeled.height == 0:
        return ()

    tender_ids = labeled.get_column("tender_id").to_list()
    y_true: npt.NDArray[np.int8] = labeled.get_column("label").to_numpy().astype(np.int8)

    return tuple(
        ModelRanking(
            model=model,
            score_column=column,
            metrics=_unified_metrics(
                y_true,
                labeled.get_column(column).to_numpy().astype(np.float64),
                tender_ids,
                random_state=random_state,
                bootstrap_repeats=bootstrap_repeats,
            ),
        )
        for model, column in model_score_columns.items()
        if column in labeled.columns
    )


def _policy_labels(monitoring: pl.DataFrame, policy: str) -> Mapping[str, int]:
    """Витягує зіставлення процедур та бінарних міток відповідно до обраної політики."""
    if policy not in monitoring.columns:
        return binary_labels_from_monitoring(monitoring)
    return binary_labels_from_audit(monitoring, label_column=policy)


def _bins(ranked: pl.DataFrame, labeled: pl.DataFrame, n_bins: int) -> tuple[DecileBin, ...]:
    """Групує скоровану та мічену вибірки за бінами рангу та розраховує частки порушень."""
    scored = {
        int(row["bin"]): int(row["n_scored"])
        for row in ranked.group_by("bin").agg(pl.len().alias("n_scored")).iter_rows(named=True)
    }
    marked = {
        int(row["bin"]): (int(row["n_labeled"]), int(row["n_addressed"]))
        for row in labeled.group_by("bin")
        .agg(pl.len().alias("n_labeled"), pl.col("label").sum().alias("n_addressed"))
        .iter_rows(named=True)
    }

    result: list[DecileBin] = []
    for index in range(1, n_bins + 1):
        n_labeled_count, n_addressed_count = marked.get(index, (0, 0))
        result.append(
            DecileBin(
                bin=index,
                n_scored=scored.get(index, 0),
                n_labeled=n_labeled_count,
                n_addressed=n_addressed_count,
                addressed_share=n_addressed_count / n_labeled_count if n_labeled_count else None,
            )
        )
    return tuple(result)


def _top_bin_lift(top: DecileBin, base_rate: float) -> float | None:
    """Обчислює коефіцієнт ліфта концентрації порушень у верхньому біні відносно базової частки."""
    if base_rate == 0.0 or top.addressed_share is None:
        return None
    return top.addressed_share / base_rate


def _lift_from_resample(labels: npt.NDArray[np.int64], in_top: npt.NDArray[np.bool_]) -> float | None:
    """Обчислює значення ліфта для однієї бутстреп-вибірки з перевіркою визначеності знаменника."""
    n_top = int(np.count_nonzero(in_top))
    base_rate = float(labels.mean()) if labels.size else 0.0
    if base_rate == 0.0 or n_top == 0:
        return None
    return float(labels[in_top].sum()) / n_top / base_rate


def _percentile_interval(values: Sequence[float], extra: Mapping[str, int] | None = None) -> dict[str, float | int]:
    """Визначає границі перцентильного інтервалу та формує результуючий словник."""
    low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
    interval: dict[str, float | int] = {"low": float(low), "high": float(high), "n_bootstrap": len(values)}
    interval.update(extra or {})
    return interval


def _bootstrap_lift_ci(
    labeled: pl.DataFrame, *, n_bins: int, random_state: int, repeats: int = _BOOTSTRAP_REPEATS
) -> dict[str, float | int] | None:
    """Обчислює перцентильний довірчий інтервал ліфта верхнього біна шляхом рядкового бутстрепу."""
    n_rows = labeled.height
    if n_rows == 0:
        return None

    labels: npt.NDArray[np.int64] = labeled.get_column("label").to_numpy().astype(np.int64)
    in_top: npt.NDArray[np.bool_] = labeled.get_column("bin").to_numpy() == n_bins

    rng = np.random.default_rng(random_state)
    values: list[float] = []
    for _ in range(repeats):
        index = rng.integers(0, n_rows, n_rows)
        lift = _lift_from_resample(labels[index], in_top[index])
        if lift is not None:
            values.append(lift)

    return _percentile_interval(values) if values else None


def _bootstrap_lift_ci_by_buyer(
    labeled: pl.DataFrame, *, n_bins: int, random_state: int, repeats: int = _BOOTSTRAP_REPEATS
) -> dict[str, float | int] | None:
    """Обчислює довірчий інтервал ліфта через кластерний бутстреп на рівні замовників."""
    if labeled.height == 0:
        return None

    labels: npt.NDArray[np.int64] = labeled.get_column("label").to_numpy().astype(np.int64)
    in_top: npt.NDArray[np.bool_] = labeled.get_column("bin").to_numpy() == n_bins

    clusters: dict[str, list[int]] = {}
    for position, buyer in enumerate(labeled.get_column("buyer_id").to_list()):
        clusters.setdefault(str(buyer), []).append(position)

    blocks = [np.array(clusters[buyer], dtype=np.intp) for buyer in sorted(clusters)]
    rng = np.random.default_rng(random_state)
    values: list[float] = []

    for _ in range(repeats):
        chosen = rng.integers(0, len(blocks), len(blocks))
        index = np.concatenate([blocks[int(i)] for i in chosen])
        lift = _lift_from_resample(labels[index], in_top[index])
        if lift is not None:
            values.append(lift)

    return _percentile_interval(values, {"n_clusters": len(blocks)}) if values else None


def _cumulative_curve(labeled: pl.DataFrame) -> tuple[dict[str, float], ...]:
    """Будує кумулятивну криву захоплення порушень у міру зростання частки скорованого рангу."""
    ordered = labeled.sort(_RANK_KEY, descending=[True, True])
    labels = ordered.get_column("label").to_numpy().astype(np.int64)
    total = int(labels.sum())
    if total == 0:
        return ()

    n_rows = len(labels)
    cumulative = np.cumsum(labels).tolist()
    return tuple(
        {"population_share": (pos + 1) / n_rows, "capture_share": int(val) / total}
        for pos, val in enumerate(cumulative)
    )


def _label_policies(ranked: pl.DataFrame, monitoring: pl.DataFrame, *, n_bins: int) -> dict[str, dict[str, Any]]:
    """Розраховує метрики валідності для різних альтернативних політик розмітки порушень."""
    policies = tuple(name for name in _LABEL_POLICIES if name in monitoring.columns) or (_PRIMARY_POLICY,)
    result: dict[str, dict[str, Any]] = {}

    for policy in policies:
        labels = _policy_labels(monitoring, policy)
        subset = _labeled_subset(ranked, labels)
        values: npt.NDArray[np.int8] = subset.get_column("label").to_numpy().astype(np.int8)
        positive = int(np.count_nonzero(values == 1))
        base_rate = float(values.mean()) if subset.height else 0.0
        bins = _bins(ranked, subset, n_bins)
        result[policy] = {
            "positive": positive,
            "negative": subset.height - positive,
            "unknown": ranked.height - subset.height,
            "n_labeled": subset.height,
            "base_rate": base_rate,
            "top_bin_lift": _top_bin_lift(bins[-1], base_rate),
            "auc_roc": _auc_roc(values, subset.get_column("score_final").to_numpy().astype(np.float64)),
        }

    return result


def compute_external_validity(
    scores_path: Path,
    monitoring_index_path: Path,
    population_path: Path,
    *,
    train_end: date,
    n_bins: int = 10,
    random_state: int,
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    model_score_columns: Mapping[str, str] = _MODEL_SCORE_COLUMNS,
) -> ExternalValidityReport:
    """Оцінює зовнішню валідність моделі скорингу шляхом порівняння з результатами моніторингів."""
    if n_bins < 1:
        raise SchemaError(f"external_validity: кількість бінів має бути додатною, отримано {n_bins}")

    ranked, intake = _ranked_population(
        scores_path, population_path, n_bins=n_bins, train_end=train_end, model_score_columns=model_score_columns
    )
    monitoring = _read_monitoring(monitoring_index_path)
    labels = binary_labels_from_monitoring(monitoring)
    labeled = _labeled_subset(ranked, labels)

    bins = _bins(ranked, labeled, n_bins)
    n_labeled = labeled.height
    n_addressed = sum(item.n_addressed for item in bins)
    base_rate = n_addressed / n_labeled if n_labeled else 0.0

    return ExternalValidityReport(
        n_input_rows=intake["n_input_rows"],
        n_without_population_match=intake["n_without_population_match"],
        n_train_window_rows=intake["n_train_window_rows"],
        train_end=train_end,
        n_scored_population=ranked.height,
        n_labeled=n_labeled,
        n_external_labels=len(labels),
        base_rate=base_rate,
        bins=bins,
        top_bin_lift=_top_bin_lift(bins[-1], base_rate),
        top_bin_lift_ci=_bootstrap_lift_ci(
            labeled, n_bins=n_bins, random_state=random_state, repeats=bootstrap_repeats
        ),
        top_bin_lift_ci_by_buyer=_bootstrap_lift_ci_by_buyer(
            labeled, n_bins=n_bins, random_state=random_state, repeats=bootstrap_repeats
        ),
        cumulative_curve=_cumulative_curve(labeled),
        models=_model_rankings(
            labeled,
            random_state=random_state,
            bootstrap_repeats=bootstrap_repeats,
            model_score_columns=model_score_columns,
        ),
        label_policies=_label_policies(ranked, monitoring, n_bins=n_bins),
    )
