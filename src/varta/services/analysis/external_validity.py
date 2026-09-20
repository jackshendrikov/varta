from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis.scope import _scan
from varta.services.analysis.scoring import binary_labels_from_monitoring

__all__ = ["DecileBin", "ExternalValidityReport", "binary_labels_from_monitoring", "compute_external_validity"]

_SCORES_COLUMNS: Final = ("tender_id", "score_final")
_LEGACY_MONITORING_COLUMNS: Final = ("tender_id", "status")
_CONCLUSION_LABEL_COLUMNS: Final = ("tender_id", "primary_label", "label_available_at")
_SCORES_SOURCE: Final = "gold/scores.parquet"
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
class ExternalValidityReport:
    """Підсумок SCR-5: розподіл встановлених порушень за бінами нашого рангу, ліфт верхнього біна й крива."""

    n_scored_population: int
    n_labeled: int
    n_external_labels: int
    base_rate: float
    bins: tuple[DecileBin, ...]
    top_bin_lift: float | None
    top_bin_lift_ci: dict[str, float | int] | None
    cumulative_curve: tuple[dict[str, float], ...]

    @property
    def n_addressed(self) -> int:
        """Чисельник базової частки; без нього base_rate у звіті не звіряється з бінами."""
        return sum(item.n_addressed for item in self.bins)

    def as_metrics(self) -> dict[str, Any]:
        """Метрики у форматі reports/metrics/external_validity.json; обгортку (git_sha, params) додає CLI."""
        return {
            "n_scored_population": self.n_scored_population,
            "n_labeled": self.n_labeled,
            "n_external_labels": self.n_external_labels,
            "n_addressed": self.n_addressed,
            "base_rate": self.base_rate,
            "n_bins": len(self.bins),
            "bins": [item.as_dict() for item in self.bins],
            "top_bin_lift": self.top_bin_lift,
            "top_bin_lift_ci": self.top_bin_lift_ci,
            "cumulative_curve": [dict(point) for point in self.cumulative_curve],
            "design_note": _DESIGN_NOTE,
            "coverage_note": _COVERAGE_NOTE,
            "label_rule_note": _LABEL_RULE_NOTE,
        }


def compute_external_validity(
    scores_path: Path, monitoring_index_path: Path, *, n_bins: int = 10, random_state: int
) -> ExternalValidityReport:
    """Зовнішня критеріальна валідація: чи концентруються встановлені ДАСУ порушення у верхніх бінах рангу."""
    if n_bins < 1:
        raise SchemaError(f"external_validity: кількість бінів має бути додатною, отримано {n_bins}")

    ranked = _ranked_population(scores_path, n_bins)
    source_scan = pl.scan_parquet(monitoring_index_path)
    columns = (
        _CONCLUSION_LABEL_COLUMNS
        if "primary_label" in source_scan.collect_schema().names()
        else _LEGACY_MONITORING_COLUMNS
    )
    monitoring = _scan(monitoring_index_path, columns, _MONITORING_SOURCE).collect()
    labels = binary_labels_from_monitoring(monitoring)
    labeled = _labeled_subset(ranked, labels)

    bins = _bins(ranked, labeled, n_bins)
    n_labeled = labeled.height
    n_addressed = sum(item.n_addressed for item in bins)
    base_rate = n_addressed / n_labeled if n_labeled else 0.0
    top_bin_lift = _top_bin_lift(bins[-1], base_rate)

    return ExternalValidityReport(
        n_scored_population=ranked.height,
        n_labeled=n_labeled,
        n_external_labels=len(labels),
        base_rate=base_rate,
        bins=bins,
        top_bin_lift=top_bin_lift,
        top_bin_lift_ci=_bootstrap_lift_ci(labeled, n_bins=n_bins, random_state=random_state),
        cumulative_curve=_cumulative_curve(labeled),
    )


def _ranked_population(path: Path, n_bins: int) -> pl.DataFrame:
    """Повний ранг скорованої популяції за (score_final, tender_id) і номер біна від 1 до n_bins.

    Тай-брейк по tender_id обов'язковий: за збігу score_final сортування лише за балом лишає порядок
    читання parquet, і два прогони з тими самими даними дають різні межі бінів. Біни рахуються цілим
    діленням рангу, а не квантилями бібліотеки: межа залежить лише від позиції рядка.
    """
    frame = _scan(path, _SCORES_COLUMNS, _SCORES_SOURCE).collect().sort(_RANK_KEY)
    n_rows = frame.height
    if n_rows == 0:
        raise SchemaError(f"{_SCORES_SOURCE}: скорована популяція порожня, ранг не будується")
    return frame.with_row_index("row_rank").with_columns(
        # clip - арифметичний запобіжник: ранг не перевищує n_rows-1, тому формула й так не виходить за n_bins
        ((pl.col("row_rank").cast(pl.Int64) * n_bins) // n_rows + 1)
        .clip(upper_bound=n_bins)
        .cast(pl.Int32)
        .alias("bin")
    )


def _labeled_subset(ranked: pl.DataFrame, labels: Mapping[str, int]) -> pl.DataFrame:
    """Мічена підмножина: inner-join міток ДАСУ на ранжовану популяцію, у тому самому порядку рангу.

    Порядок фіксується сортуванням, а не порядком join: ресемпли бутстрепа адресують ПОЗИЦІЇ цієї
    підмножини, тож при заданому random_state межі інтервалу мають не залежати від реалізації join.
    """
    label_frame = pl.DataFrame(
        {"tender_id": list(labels), "label": list(labels.values())}, schema={"tender_id": pl.String, "label": pl.Int8}
    )
    return ranked.join(label_frame, on="tender_id", how="inner").sort(_RANK_KEY)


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


def _bootstrap_lift_ci(labeled: pl.DataFrame, *, n_bins: int, random_state: int) -> dict[str, float | int] | None:
    """Перцентильний бутстреп ліфта верхнього біна по позиціях міченої підмножини.

    Належність до верхнього біна береться з початкового рангу всієї популяції і на ресемплі не
    перераховується: межі бінів - властивість скорованої популяції, а не міченої підмножини.
    Ресемпл без addressed або без жодного рядка верхнього біна дає невизначене відношення й
    відкидається; n_bootstrap у звіті - скільки ресемплів справді пораховано, а не _BOOTSTRAP_REPEATS.
    """
    n_rows = labeled.height
    if n_rows == 0:
        return None
    labels: npt.NDArray[np.int64] = labeled.get_column("label").to_numpy().astype(np.int64)
    in_top: npt.NDArray[np.bool_] = labeled.get_column("bin").to_numpy() == n_bins

    rng = np.random.default_rng(random_state)
    values: list[float] = []
    for _ in range(_BOOTSTRAP_REPEATS):
        index = rng.integers(0, n_rows, n_rows)
        resampled, top = labels[index], in_top[index]
        n_top = int(np.count_nonzero(top))
        base_rate = float(resampled.mean())
        if base_rate == 0.0 or n_top == 0:
            continue
        values.append(float(resampled[top].sum()) / n_top / base_rate)
    if not values:
        return None
    low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
    return {"low": float(low), "high": float(high), "n_bootstrap": len(values)}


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
