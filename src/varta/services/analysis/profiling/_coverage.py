import calendar
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.profiling._common import _MIXED, _label, _month_key, _require_columns

_CONTROL_METRIC: Final[str] = "n_open_selective"
_FOCUS_METRIC: Final[str] = "n_limited"

PROCUREMENT_METHODS: Final[tuple[str, ...]] = ("limited", "open", "selective")
COVERAGE_COLUMNS: Final[tuple[str, ...]] = (
    "published_date",
    "year",
    "procurement_method",
    "currency",
    "tender_value",
    "award_value",
    "is_competitive",
    "is_single_bidder",
)

_PRE_WINDOW: Final[tuple[int, int]] = (1, 2)
_DIP_WINDOW: Final[tuple[int, int]] = (3, 10)
_REBOUND_WINDOW: Final[tuple[int, int]] = (11, 12)
_BASELINE_WINDOW: Final[tuple[int, int]] = (1, 12)
_DIP_MAX_SHARE: Final[float] = 0.40
_REBOUND_MIN_RATIO: Final[float] = 2.0
_REJECT_MIN_SHARE: Final[float] = 0.80

_POPULATION_NOTE: Final[str] = (
    "Числа описують каркас цілком (суцільний підрахунок), а не вибірку з нього, "
    "тому довірчих інтервалів немає. Каркас містить лише завершені процедури: "
    "скасованих і таких, що не відбулися, у ньому немає, тож перенесення часток "
    "на генеральну сукупність закупівель не робиться."
)

_UAH: Final[str] = "UAH"


class Verdict(StrEnum):
    """Визначає результат перевірки правила рішення."""

    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"


@dataclass(slots=True, frozen=True)
class DisclosureSpan:
    """Зберігає параметри режиму розкриття протягом місяця."""

    value: str
    boundary_date: date | None = None
    before: str | None = None
    after: str | None = None


@dataclass(slots=True, frozen=True)
class MonthCoverage:
    """Зберігає показники помісячного покриття каркаса й режим розкриття."""

    month: date
    n_procedures: int
    n_uah: int
    n_non_uah: int
    tender_value_uah_kop: int
    award_value_uah_kop: int
    by_procurement_method: dict[str, int]
    n_competitive: int
    n_single_bidder: int
    disclosure: DisclosureSpan


@dataclass(slots=True, frozen=True)
class WindowStats:
    """Зберігає агреговані статистичні показники метрики у часовому вікні."""

    label: str
    months: tuple[str, ...]
    n_months: int
    total: int
    mean: float


@dataclass(slots=True, frozen=True)
class MetricWindows:
    """Зберігає статистику метрики за вікнами правила та розраховані відношення."""

    metric: str
    pre: WindowStats
    dip: WindowStats
    rebound: WindowStats
    baseline: WindowStats
    dip_ratio: float | None
    jump_ratio: float | None


@dataclass(slots=True, frozen=True)
class HypothesisCheck:
    """Зберігає результат верифікації гіпотези для фокус-метрики."""

    windows: MetricWindows
    verdict: Verdict
    verdict_note: str


@dataclass(slots=True, frozen=True)
class YearCrosscheck:
    """Зберігає результати звірки року дати публікації з атрибутом року."""

    focus_year: int
    by_published_date: int
    by_year_column: int
    both: int
    published_date_only: int
    year_column_only: int


@dataclass(slots=True, frozen=True)
class CoverageReport:
    """Зберігає підсумковий звіт помісячного покриття та результати валідації."""

    focus_year: int
    baseline_year: int
    total_rows: int
    rows_without_date: int
    months: tuple[MonthCoverage, ...]
    year_crosscheck: YearCrosscheck
    hypothesis: HypothesisCheck
    control: MetricWindows

    def as_metrics(self) -> dict[str, Any]:
        """Серіалізує звіт у формат словника метрик."""
        return {
            "focus_year": self.focus_year,
            "baseline_year": self.baseline_year,
            "rows_without_date": self.rows_without_date,
            "population": {"unit": "процедура каркаса", "census": True, "interval": None, "note": _POPULATION_NOTE},
            "decision_rule": _decision_rule(),
            "months": [_month_metrics(item) for item in self.months],
            "year_column_crosscheck": {
                "focus_year": self.year_crosscheck.focus_year,
                "by_published_date": self.year_crosscheck.by_published_date,
                "by_year_column": self.year_crosscheck.by_year_column,
                "both": self.year_crosscheck.both,
                "published_date_only": self.year_crosscheck.published_date_only,
                "year_column_only": self.year_crosscheck.year_column_only,
            },
            "hypothesis": {
                **_windows_metrics(self.hypothesis.windows),
                "verdict": str(self.hypothesis.verdict),
                "verdict_note": self.hypothesis.verdict_note,
            },
            "control": _windows_metrics(self.control),
        }


def profile_coverage(
    frame: pl.DataFrame, resolver: ThresholdResolver, focus_year: int, baseline_year: int
) -> CoverageReport:
    """Профілює помісячне покриття каркаса та обчислює перевірку гіпотези відкладеного розкриття."""
    _require_columns(frame, COVERAGE_COLUMNS)
    dated = frame.filter(pl.col("published_date").is_not_null())
    monthly = _monthly(dated)
    focus = _metric_windows(monthly, _FOCUS_METRIC, focus_year, baseline_year)
    verdict, note = _apply_rule(focus, baseline_year)
    return CoverageReport(
        focus_year=focus_year,
        baseline_year=baseline_year,
        total_rows=frame.height,
        rows_without_date=frame.height - dated.height,
        months=tuple(_month_coverage(row, resolver) for row in monthly.iter_rows(named=True)),
        year_crosscheck=_year_crosscheck(dated, focus_year),
        hypothesis=HypothesisCheck(windows=focus, verdict=verdict, verdict_note=note),
        control=_metric_windows(monthly, _CONTROL_METRIC, focus_year, baseline_year),
    )


def _monthly(frame: pl.DataFrame) -> pl.DataFrame:
    """Агрегує дані каркаса за календарними місяцями з фільтрацією гривневих сум."""
    # Значення валют, відмінних від UAH, не підсумовуються для уникнення змішування номіналів
    uah = (pl.col("currency") == _UAH).fill_null(value=False)
    return (
        frame.group_by(pl.col("published_date").dt.truncate("1mo").dt.date().alias("month"))
        .agg(
            pl.len().alias("n_procedures"),
            uah.sum().alias("n_uah"),
            pl.col("tender_value").filter(uah).sum().alias("tender_value_uah_kop"),
            pl.col("award_value").filter(uah).sum().alias("award_value_uah_kop"),
            *(
                (pl.col("procurement_method") == method).fill_null(value=False).sum().alias(f"n_{method}")
                for method in PROCUREMENT_METHODS
            ),
            pl.col("is_competitive").sum().alias("n_competitive"),
            pl.col("is_single_bidder").sum().alias("n_single_bidder"),
        )
        .with_columns((pl.col("n_open") + pl.col("n_selective")).alias(_CONTROL_METRIC))
        .sort("month")
    )


def _month_coverage(row: dict[str, Any], resolver: ThresholdResolver) -> MonthCoverage:
    """Формує MonthCoverage з агрегованого рядка датафрейму та резолвера порогів."""
    month: date = row["month"]
    n_procedures = int(row["n_procedures"])
    n_uah = int(row["n_uah"])
    return MonthCoverage(
        month=month,
        n_procedures=n_procedures,
        n_uah=n_uah,
        n_non_uah=n_procedures - n_uah,
        tender_value_uah_kop=int(row["tender_value_uah_kop"] or 0),
        award_value_uah_kop=int(row["award_value_uah_kop"] or 0),
        by_procurement_method={method: int(row[f"n_{method}"]) for method in PROCUREMENT_METHODS},
        n_competitive=int(row["n_competitive"] or 0),
        n_single_bidder=int(row["n_single_bidder"] or 0),
        disclosure=_disclosure_span(resolver, month),
    )


def _disclosure_span(resolver: ThresholdResolver, month: date) -> DisclosureSpan:
    """Визначає режим розкриття інформації для вказаного місяця."""
    days = _month_days(month)
    labels = [_label(resolver.floor_disclosure(day)) for day in days]
    opening = labels[0]
    changed_at = next((index for index, label in enumerate(labels) if label != opening), None)
    if changed_at is None:
        return DisclosureSpan(value=opening)

    # Допускається не більше одного переходу режиму розкриття протягом одного календарного місяця
    unique_labels = set(labels)
    if len(unique_labels) > 2 or opening in labels[changed_at:]:
        transition_path = " -> ".join(dict.fromkeys(labels))
        raise SchemaError(
            f"coverage: місяць {_month_key(month)} охоплює більш ніж один перехід режиму розкриття "
            f"({transition_path}) - довідник змінився, потрібна багатоперехідна модель"
        )
    return DisclosureSpan(value=_MIXED, boundary_date=days[changed_at], before=opening, after=labels[changed_at])


def _month_days(month: date) -> list[date]:
    """Повертає список усіх днів календарного місяця."""
    last_day = calendar.monthrange(month.year, month.month)[1]
    return [date(month.year, month.month, day) for day in range(1, last_day + 1)]


def _metric_windows(monthly: pl.DataFrame, column: str, focus_year: int, baseline_year: int) -> MetricWindows:
    """Розраховує метрики у часових вікнах та їхні відносні співвідношення."""
    pre = _window(monthly, column, focus_year, _PRE_WINDOW)
    dip = _window(monthly, column, focus_year, _DIP_WINDOW)
    rebound = _window(monthly, column, focus_year, _REBOUND_WINDOW)
    baseline = _window(monthly, column, baseline_year, _BASELINE_WINDOW)
    return MetricWindows(
        metric=column,
        pre=pre,
        dip=dip,
        rebound=rebound,
        baseline=baseline,
        dip_ratio=_ratio(dip.mean, baseline.mean),
        jump_ratio=_ratio(rebound.mean, dip.mean),
    )


def _window(monthly: pl.DataFrame, column: str, year: int, months: tuple[int, int]) -> WindowStats:
    """Обчислює агреговані значення метрики у заданому діапазоні місяців року."""
    nominal = months[1] - months[0] + 1
    selected = monthly.filter(
        (pl.col("month").dt.year() == year)
        & (pl.col("month").dt.month() >= months[0])
        & (pl.col("month").dt.month() <= months[1])
    ).sort("month")
    total = int(selected.get_column(column).sum() or 0)
    return WindowStats(
        label=f"{year}-{months[0]:02d}..{year}-{months[1]:02d}",
        months=tuple(_month_key(value) for value in selected.get_column("month").to_list()),
        n_months=nominal,
        total=total,
        mean=total / nominal,
    )


def _ratio(numerator: float, denominator: float) -> float | None:
    """Обчислює частку від ділення або повертає None при нульовому знаменнику."""
    return numerator / denominator if denominator else None


def _apply_rule(windows: MetricWindows, baseline_year: int) -> tuple[Verdict, str]:
    """Застосовує формалізоване правило рішення до розрахованих віконних метрик."""
    dip_ratio, jump_ratio = windows.dip_ratio, windows.jump_ratio
    if dip_ratio is None:
        return Verdict.INCONCLUSIVE, (
            f"Рівень {baseline_year} року дорівнює нулю, тож відношення провалу не визначене "
            "і правило рішення незастосовне."
        )
    if dip_ratio <= _DIP_MAX_SHARE and jump_ratio is not None and jump_ratio >= _REBOUND_MIN_RATIO:
        return Verdict.CONFIRMED, (
            f"Карту режимів підтверджено: у вікні {windows.dip.label} середньомісячна кількість "
            f"процедур '{windows.metric}' становить {windows.dip.mean:.1f} - це {dip_ratio:.1%} "
            f"рівня {baseline_year} року ({windows.baseline.mean:.1f}), а у вікні {windows.rebound.label} "
            f"вона зростає до {windows.rebound.mean:.1f}, тобто у {jump_ratio:.1f} раза."
        )
    if dip_ratio >= _REJECT_MIN_SHARE:
        return Verdict.REJECTED, (
            f"Карту режимів спростовано: у вікні {windows.dip.label} середньомісячна кількість "
            f"процедур '{windows.metric}' становить {windows.dip.mean:.1f}, тобто {dip_ratio:.1%} "
            f"рівня {baseline_year} року, - провалу немає."
        )
    return Verdict.INCONCLUSIVE, (
        f"Жодне з двох зареєстрованих правил не спрацювало: відношення провалу {dip_ratio:.3f} "
        f"(підтвердження при <= {_DIP_MAX_SHARE}, спростування при >= {_REJECT_MIN_SHARE}), "
        f"відношення повернення {_optional(jump_ratio)} (підтвердження при >= {_REBOUND_MIN_RATIO})."
    )


def _year_crosscheck(frame: pl.DataFrame, focus_year: int) -> YearCrosscheck:
    """Виконує перехресну звірку року публікації з атрибутом року."""
    tagged = frame.select(
        (pl.col("published_date").dt.year() == focus_year).fill_null(value=False).alias("by_date"),
        (pl.col("year") == focus_year).fill_null(value=False).alias("by_column"),
    )
    by_date = int(tagged.get_column("by_date").sum())
    by_column = int(tagged.get_column("by_column").sum())
    both = int(tagged.select((pl.col("by_date") & pl.col("by_column")).sum()).item())
    return YearCrosscheck(
        focus_year=focus_year,
        by_published_date=by_date,
        by_year_column=by_column,
        both=both,
        published_date_only=by_date - both,
        year_column_only=by_column - both,
    )


def _decision_rule() -> dict[str, Any]:
    """Повертає конфігурацію параметрів правила валідації."""
    return {
        "focus_metric": _FOCUS_METRIC,
        "control_metric": _CONTROL_METRIC,
        "registered_before_run": True,
        "pre_window_months": list(_PRE_WINDOW),
        "dip_window_months": list(_DIP_WINDOW),
        "rebound_window_months": list(_REBOUND_WINDOW),
        "dip_max_share_of_baseline": _DIP_MAX_SHARE,
        "rebound_min_ratio": _REBOUND_MIN_RATIO,
        "reject_min_share_of_baseline": _REJECT_MIN_SHARE,
    }


def _month_metrics(item: MonthCoverage) -> dict[str, Any]:
    """Серіалізує об'єкт MonthCoverage у словник метрик."""
    span = item.disclosure
    return {
        "month": _month_key(item.month),
        "n_procedures": item.n_procedures,
        "n_uah": item.n_uah,
        "n_non_uah": item.n_non_uah,
        "non_uah_share": item.n_non_uah / item.n_procedures if item.n_procedures else 0.0,
        "tender_value_uah_kop": item.tender_value_uah_kop,
        "award_value_uah_kop": item.award_value_uah_kop,
        "by_procurement_method": dict(item.by_procurement_method),
        "n_competitive": item.n_competitive,
        "n_single_bidder": item.n_single_bidder,
        "disclosure": span.value,
        "disclosure_change": (
            None
            if span.boundary_date is None
            else {"boundary_date": span.boundary_date.isoformat(), "before": span.before, "after": span.after}
        ),
    }


def _windows_metrics(windows: MetricWindows) -> dict[str, Any]:
    """Серіалізує розрахунки часових вікон у словник метрик."""
    return {
        "metric": windows.metric,
        "pre_window": _window_metrics(windows.pre),
        "dip_window": _window_metrics(windows.dip),
        "rebound_window": _window_metrics(windows.rebound),
        "baseline_window": _window_metrics(windows.baseline),
        "dip_ratio": windows.dip_ratio,
        "jump_ratio": windows.jump_ratio,
    }


def _window_metrics(window: WindowStats) -> dict[str, Any]:
    """Серіалізує об'єкт WindowStats у словник метрик."""
    return {
        "label": window.label,
        "months": list(window.months),
        "n_months": window.n_months,
        "total": window.total,
        "mean": window.mean,
    }


def _optional(value: float | None) -> str:
    """Форматує числове значення або повертає текстову позначку невизначеності."""
    return "невизначене" if value is None else f"{value:.3f}"
