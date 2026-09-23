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

# score_final обов'язковий, решта балів читається за наявності: файли ранніх прогонів несуть лише його
_REQUIRED_SCORES_COLUMNS: Final = ("tender_id", "score_final")
# Відповідність кандидата колонці балів у gold/scores.parquet; порядок - порядок звіту
_MODEL_SCORE_COLUMNS: Final[Mapping[str, str]] = {
    "additive_context": "score_final",
    "weighted_index": "score_weighted_index",
    "isolation_forest": "score_isolation",
    "gbm": "score_gbm",
}
_POPULATION_COLUMNS: Final = ("tender_id", "regime_date", "buyer_id")
_LEGACY_MONITORING_COLUMNS: Final = ("tender_id", "status")
_PRIMARY_POLICY: Final = "primary_label"
# Політики мітки, які звітуються поруч; склад і назви - ті самі, що в reports/metrics/label_sensitivity.json
_LABEL_POLICIES: Final[tuple[str, ...]] = (_PRIMARY_POLICY, "status_compat_label", "status_terminal_label")
_LABEL_AVAILABILITY_COLUMN: Final = "label_available_at"
_SCORES_SOURCE: Final = "gold/scores.parquet"
_POPULATION_SOURCE: Final = "gold/mart_tender.parquet"
_MONITORING_SOURCE: Final = "silver/audit_labels_v1.parquet"

_RANK_KEY: Final = ("score_final", "tender_id")

# Перцентильний бутстреп ліфта: точкове відношення двох часток на кількох тисячах мічених рядків
# без інтервалу не показує, чи відрізняється воно від 1,0. Та сама схема, що й _bootstrap_auc_ci (SCR-1c).
_BOOTSTRAP_REPEATS: Final = 2000
_BOOTSTRAP_PERCENTILES: Final = (2.5, 97.5)

_DESIGN_NOTE: Final = (
    "Моніторинги ДАСУ призначаються не випадково: відомство відбирає процедури за власними ризик-індикаторами. "
    "Тому це порівняння за схемою «випадок - контроль», а не оцінювання на генеральній сукупності, і результат "
    "формулюється як узгодженість рангу із зовнішнім критерієм, а не як точність виявлення порушень."
)

_COVERAGE_NOTE: Final = (
    "`n_labeled` - це перетин, а не весь обсяг зовнішнього критерію: мітки ДАСУ охоплюють 2018-2026 роки й усі "
    "методи закупівлі, тоді як `score_final` існує лише для неконкурентної тестової популяції одного року "
    "(`gold/scores.parquet`, SCR-1). Повний обсяг критерію - `n_external_labels` (усі методи закупівлі, без "
    "перетину зі скорованою популяцією); `n_scored_population` наводиться окремо саме тому, що знаменники різні."
)

_LABEL_RULE_NOTE: Final = (
    "ING-7b primary label: будь-який conclusion.violationOccurred=true дає 1; 0 можливий лише за явно "
    "опублікованим false без невирішеного моніторингу; missing/invalid conclusion лишається unknown. "
    "Дата доступності - conclusion.datePublished; target-поля не входять до predictors."
)

_TRAIN_WINDOW_NOTE: Final = (
    "Процедури з `regime_date` у вікні навчання продуктового скорера виключені з тестової популяції: на них "
    "бал порахований in-sample, і залишити їх заради більшого `n_labeled` означало б назвати навчальну вибірку "
    "незалежною перевіркою. Скільки саме рядків вибуло, показують `n_train_window_rows` і "
    "`n_without_population_match` - без них зменшення перетину не відрізнити від зміни даних."
)

_LABEL_POLICY_NOTE: Final = (
    "Знаменник тут - скорована тестова популяція, а не весь versioned-шар міток: `unknown` означає скорований "
    "рядок без визначеної мітки за цією політикою. Структура полів збігається з "
    "reports/metrics/label_sensitivity.json, щоб рахунки двох знаменників читалися поруч."
)

_CLUSTER_NOTE: Final = (
    "Процедури одного замовника корельовані, тому поруч із рядковим інтервалом ліфта подається кластерний: "
    "одиниця ресемплу - замовник цілком. Він ширший і є sensitivity, а не заміною рядковому."
)


@dataclass(slots=True, frozen=True)
class DecileBin:
    """Один бін рангу: обсяг популяції в ньому й що з нього потрапило під моніторинг ДАСУ."""

    bin: int
    n_scored: int
    n_labeled: int
    n_addressed: int
    addressed_share: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "bin": self.bin,
            "n_scored": self.n_scored,
            "n_labeled": self.n_labeled,
            "n_addressed": self.n_addressed,
            "addressed_share": self.addressed_share,
        }


@dataclass(slots=True, frozen=True)
class ModelRanking:
    """Уніфіковані метрики одного бала на тому самому міченому перетині, що й решта кандидатів."""

    model: str
    score_column: str
    metrics: UnifiedMetrics

    def as_dict(self) -> dict[str, Any]:
        payload = self.metrics.as_dict()
        payload["score_column"] = self.score_column
        return payload


@dataclass(slots=True, frozen=True)
class ExternalValidityReport:
    """Підсумок SCR-5: розподіл встановлених порушень за бінами нашого рангу, ліфт верхнього біна й крива."""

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
        """Чисельник базової частки; без нього base_rate у звіті не звіряється з бінами."""
        return sum(item.n_addressed for item in self.bins)

    def as_metrics(self) -> dict[str, Any]:
        """Метрики у форматі reports/metrics/external_validity.json; обгортку (git_sha, params) додає CLI."""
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


def compute_external_validity(
    scores_path: Path,
    monitoring_index_path: Path,
    population_path: Path,
    *,
    train_end: date,
    n_bins: int = 10,
    random_state: int,
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
) -> ExternalValidityReport:
    """Зовнішня критеріальна валідація: чи концентруються встановлені ДАСУ порушення у верхніх бінах рангу.

    population_path приносить `regime_date` і `buyer_id`, яких у gold/scores.parquet немає: перший
    відсікає навчальне вікно скорера від тестової популяції, другий дає кластерний ресемпл. Обидва
    бали моделей порівняння й обидві додаткові політики мітки рахуються на тому самому перетині.
    """
    if n_bins < 1:
        raise SchemaError(f"external_validity: кількість бінів має бути додатною, отримано {n_bins}")

    ranked, intake = _ranked_population(scores_path, population_path, n_bins=n_bins, train_end=train_end)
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
        models=_model_rankings(labeled, random_state=random_state, bootstrap_repeats=bootstrap_repeats),
        label_policies=_label_policies(ranked, monitoring, n_bins=n_bins),
    )


def _score_columns(path: Path) -> tuple[str, ...]:
    """Колонки балів, справді присутні у файлі: score_final обов'язковий, решта кандидатів - за наявності."""
    _scan(path, _REQUIRED_SCORES_COLUMNS, _SCORES_SOURCE)
    present = set(pl.scan_parquet(path).collect_schema().names())
    return tuple(dict.fromkeys(column for column in _MODEL_SCORE_COLUMNS.values() if column in present))


def _ranked_population(
    scores_path: Path, population_path: Path, *, n_bins: int, train_end: date
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Ранг тестової популяції за (score_final, tender_id) і номер біна від 1 до n_bins.

    Тай-брейк по tender_id обов'язковий: за збігу score_final сортування лише за балом лишає порядок
    читання parquet, і два прогони з тими самими даними дають різні межі бінів. Біни рахуються цілим
    діленням рангу, а не квантилями бібліотеки: межа залежить лише від позиції рядка.

    Перед побудовою рангу відсікаються два класи рядків, і обидва рахуються у звіті: без пари
    (regime_date, buyer_id) з вітрини рядок неможливо ні перевірити на навчальне вікно, ні віднести
    до кластера; рядок із датою всередині вікна навчання скорера оцінюється своєю ж навчальною
    вибіркою, і його присутність завищила б узгодженість рангу із зовнішнім критерієм.
    """
    columns = _score_columns(scores_path)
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
            f"тестова популяція порожня - ранг не будується"
        )
    ranked = frame.with_row_index("row_rank").with_columns(
        # clip - арифметичний запобіжник: ранг не перевищує n_rows-1, тому формула й так не виходить за n_bins
        ((pl.col("row_rank").cast(pl.Int64) * n_bins) // frame.height + 1)
        .clip(upper_bound=n_bins)
        .cast(pl.Int32)
        .alias("bin"),
        # Замовник невідомий -> рядок стає власним кластером: злиття всіх невідомих в один роздуло б
        # інтервал штучно, а відкидання таких рядків змінило б саму популяцію.
        pl.col("buyer_id").fill_null(pl.col("tender_id")).alias("buyer_id"),
    )
    return ranked, intake


def _read_monitoring(path: Path) -> pl.DataFrame:
    """Версійовані мітки ING-7b з усіма доступними політиками або застарілий monitoring index."""
    present = set(pl.scan_parquet(path).collect_schema().names()) if path.exists() else set()
    if _PRIMARY_POLICY not in present:
        return _scan(path, _LEGACY_MONITORING_COLUMNS, _MONITORING_SOURCE).collect()
    policies = tuple(name for name in _LABEL_POLICIES if name in present)
    return _scan(path, ("tender_id", *policies, _LABEL_AVAILABILITY_COLUMN), _MONITORING_SOURCE).collect()


def _labeled_subset(ranked: pl.DataFrame, labels: Mapping[str, int]) -> pl.DataFrame:
    """Мічена підмножина: inner-join міток ДАСУ на ранжовану популяцію, у тому самому порядку рангу.

    Порядок фіксується сортуванням, а не порядком join: ресемпли бутстрепа адресують ПОЗИЦІЇ цієї
    підмножини, тож при заданому random_state межі інтервалу мають не залежати від реалізації join.
    """
    label_frame = pl.DataFrame(
        {"tender_id": list(labels), "label": list(labels.values())}, schema={"tender_id": pl.String, "label": pl.Int8}
    )
    return ranked.join(label_frame, on="tender_id", how="inner").sort(_RANK_KEY)


def _model_rankings(labeled: pl.DataFrame, *, random_state: int, bootstrap_repeats: int) -> tuple[ModelRanking, ...]:
    """Однаковий набір метрик для кожного наявного бала на тому самому міченому перетині.

    Формули не дублюються: AUC, AUC-PR, P@k і ліфт рахує _unified_metrics зі scoring.py тим самим
    tie-break (бал спадає, tender_id зростає), тому числа тут і в протоколі порівнянні між собою.
    """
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
        for model, column in _MODEL_SCORE_COLUMNS.items()
        if column in labeled.columns
    )


def _policy_labels(monitoring: pl.DataFrame, policy: str) -> Mapping[str, int]:
    """Мітки однієї політики; застарілий monitoring index має лише правило status для primary."""
    if policy not in monitoring.columns:
        return binary_labels_from_monitoring(monitoring)
    return binary_labels_from_audit(monitoring, label_column=policy)


def _label_policies(ranked: pl.DataFrame, monitoring: pl.DataFrame, *, n_bins: int) -> dict[str, dict[str, Any]]:
    """Рахунки й ліфт для кожної політики мітки на тій самій скорованій популяції.

    addressed/declined (primary) і completed/closed (status_*) - різні правила, і розбіжність між
    ними є властивістю критерію, а не наслідком іншої вибірки: усі вони міряються на тих самих рядках.
    """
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


def _bins(ranked: pl.DataFrame, labeled: pl.DataFrame, n_bins: int) -> tuple[DecileBin, ...]:
    """Рахунки по кожному біну від 1 до n_bins; бін без мічених рядків має частку None, а не 0."""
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
        n_labeled, n_addressed = marked.get(index, (0, 0))
        result.append(
            DecileBin(
                bin=index,
                n_scored=scored.get(index, 0),
                n_labeled=n_labeled,
                n_addressed=n_addressed,
                addressed_share=n_addressed / n_labeled if n_labeled else None,
            )
        )
    return tuple(result)


def _top_bin_lift(top: DecileBin, base_rate: float) -> float | None:
    """Частка addressed у верхньому біні відносно базової частки міченої підмножини.

    None означає невизначеність, а не одиницю: без жодного addressed у підмножині ділити нема на що,
    без мічених рядків у верхньому біні - нема що ділити.
    """
    if base_rate == 0.0 or top.addressed_share is None:
        return None
    return top.addressed_share / base_rate


def _lift_from_resample(labels: npt.NDArray[np.int64], in_top: npt.NDArray[np.bool_]) -> float | None:
    """Ліфт одного ресемплу; невизначений (без addressed або без рядків верхнього біна) відкидається."""
    n_top = int(np.count_nonzero(in_top))
    base_rate = float(labels.mean()) if labels.size else 0.0
    if base_rate == 0.0 or n_top == 0:
        return None
    return float(labels[in_top].sum()) / n_top / base_rate


def _percentile_interval(values: Sequence[float], extra: Mapping[str, int] | None = None) -> dict[str, float | int]:
    """Межі перцентильного інтервалу разом із кількістю ресемплів, на яких він справді порахований."""
    low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
    interval: dict[str, float | int] = {"low": float(low), "high": float(high), "n_bootstrap": len(values)}
    interval.update(extra or {})
    return interval


def _bootstrap_lift_ci(
    labeled: pl.DataFrame, *, n_bins: int, random_state: int, repeats: int = _BOOTSTRAP_REPEATS
) -> dict[str, float | int] | None:
    """Перцентильний бутстреп ліфта верхнього біна по позиціях міченої підмножини.

    Належність до верхнього біна береться з початкового рангу всієї популяції і на ресемплі не
    перераховується: межі бінів - властивість скорованої популяції, а не міченої підмножини.
    Ресемпл без addressed або без жодного рядка верхнього біна дає невизначене відношення й
    відкидається; n_bootstrap у звіті - скільки ресемплів справді пораховано, а не repeats.
    """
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
    """Той самий інтервал ліфта, але одиниця ресемплу - замовник цілком, а не окремий рядок.

    Окрема функція, а не виклик _bootstrap_auc_ci_by_buyer зі scoring.py: спільним лишається лише
    принцип кластерного ресемплу, а статистика тут - відношення двох часток, а не AUC, і належність
    до верхнього біна береться з рангу популяції. Процедури одного замовника корельовані (спільні
    віконні агрегати портфеля, та сама закупівельна практика), тож рядковий інтервал трактує їх як
    незалежні спостереження й систематично вужчий. buyer_id - код організації, не персональні дані.
    """
    if labeled.height == 0:
        return None
    labels: npt.NDArray[np.int64] = labeled.get_column("label").to_numpy().astype(np.int64)
    in_top: npt.NDArray[np.bool_] = labeled.get_column("bin").to_numpy() == n_bins
    clusters: dict[str, list[int]] = {}
    for position, buyer in enumerate(labeled.get_column("buyer_id").to_list()):
        clusters.setdefault(str(buyer), []).append(position)
    # Ключі впорядковані: інакше склад ресемплу залежав би від порядку читання рядків, а не від seed.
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
    """Крива накопиченої частки порушень: яку частку addressed зібрано в перших k % рангу за спаданням балу.

    Без жодного addressed крива не існує (знаменник нульовий), тому повертається порожня послідовність.
    Порядок - точний розворот _RANK_KEY (score_final, tender_id), обидва зростаючі: `descending=[True, True]`,
    а не лише за балом. Інакше в межах зв'язки за баллом тай-брейк лишався б зростаючим по tender_id і в
    прямому, і в зворотному проході, тобто НЕ був би розворотом рангу з `_ranked_population`/`_bins` - той
    самий бал за різного порядку рядків давав би різний внесок у капчу (реальний зсув на реальних даних:
    604 унікальних бали на 666 мічених рядків, 62 у зв'язках).
    """
    ordered = labeled.sort(_RANK_KEY, descending=[True, True])
    labels = ordered.get_column("label").to_numpy().astype(np.int64)
    total = int(labels.sum())
    if total == 0:
        return ()
    n_rows = len(labels)
    cumulative = np.cumsum(labels).tolist()
    return tuple(
        {"population_share": (position + 1) / n_rows, "capture_share": int(value) / total}
        for position, value in enumerate(cumulative)
    )
