import calendar
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.identifiers import IdentifierClassifier, IdentifierForm
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.verification import render_markdown
from varta.services.etl.external import PlaceholderRule

_UAH: Final = "UAH"
_MIXED: Final = "mixed"
_UNCOVERED: Final = "uncovered"

PROCUREMENT_METHODS: Final = ("limited", "open", "selective")
COVERAGE_COLUMNS: Final = (
    "published_date",
    "year",
    "procurement_method",
    "currency",
    "tender_value",
    "award_value",
    "is_competitive",
    "is_single_bidder",
)

_FOCUS_METRIC: Final = "n_limited"
_CONTROL_METRIC: Final = "n_open_selective"

_PRE_WINDOW: Final = (1, 2)
_DIP_WINDOW: Final = (3, 10)
_REBOUND_WINDOW: Final = (11, 12)
_BASELINE_WINDOW: Final = (1, 12)
_DIP_MAX_SHARE: Final = 0.40
_REBOUND_MIN_RATIO: Final = 2.0
_REJECT_MIN_SHARE: Final = 0.80

_POPULATION_NOTE: Final = (
    "Числа описують каркас цілком (суцільний підрахунок), а не вибірку з нього, "
    "тому довірчих інтервалів немає. Каркас містить лише завершені процедури: "
    "скасованих і таких, що не відбулися, у ньому немає, тож перенесення часток "
    "на генеральну сукупність закупівель не робиться."
)


class Verdict(StrEnum):
    """Результат перевірки зареєстрованого правила рішення."""

    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"


@dataclass(slots=True, frozen=True)
class DisclosureSpan:
    """Режим розкриття місяця: однорідний або зі зміною всередині місяця."""

    value: str
    boundary_date: date | None = None
    before: str | None = None
    after: str | None = None


@dataclass(slots=True, frozen=True)
class MonthCoverage:
    """Помісячний зріз каркаса з позначкою режиму розкриття."""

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
    """Сума й середньомісячне значення метрики у вікні місяців."""

    label: str
    months: tuple[str, ...]
    n_months: int
    total: int
    mean: float


@dataclass(slots=True, frozen=True)
class MetricWindows:
    """Метрика в чотирьох вікнах правила рішення та похідні відношення."""

    metric: str
    pre: WindowStats
    dip: WindowStats
    rebound: WindowStats
    baseline: WindowStats
    dip_ratio: float | None
    jump_ratio: float | None


@dataclass(slots=True, frozen=True)
class HypothesisCheck:
    """Застосування правила рішення до фокус-метрики."""

    windows: MetricWindows
    verdict: Verdict
    verdict_note: str


@dataclass(slots=True, frozen=True)
class YearCrosscheck:
    """Зіставлення року published_date з датасетною колонкою year для фокусного року."""

    focus_year: int
    by_published_date: int
    by_year_column: int
    both: int
    published_date_only: int
    year_column_only: int


@dataclass(slots=True, frozen=True)
class CoverageReport:
    """Помісячне покриття каркаса: ворота карти режимів розкриття."""

    focus_year: int
    baseline_year: int
    total_rows: int
    rows_without_date: int
    months: tuple[MonthCoverage, ...]
    year_crosscheck: YearCrosscheck
    hypothesis: HypothesisCheck
    control: MetricWindows

    def as_metrics(self) -> dict[str, Any]:
        """Повертає метрики для coverage_by_month.json."""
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
    """Рахує помісячне покриття каркаса й перевіряє гіпотезу про відкладене розкриття 2022 року."""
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


def _require_columns(frame: pl.DataFrame, columns: Sequence[str], context: str = "coverage") -> None:
    """Перевіряє наявність обов'язкових колонок каркаса."""
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise SchemaError(f"{context}: у каркасі бракує колонок {', '.join(missing)}")


def _monthly(frame: pl.DataFrame) -> pl.DataFrame:
    """Групує каркас за календарним місяцем київського часу; суми беруться лише по гривневих процедурах."""
    # Валюта, відмінна від UAH або невідома, не підсумовується: копійки різних валют не додаються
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
    """Складає запис місяця з агрегату Polars і позначки режиму розкриття."""
    month: date = row["month"]
    return MonthCoverage(
        month=month,
        n_procedures=int(row["n_procedures"]),
        n_uah=int(row["n_uah"]),
        n_non_uah=int(row["n_procedures"]) - int(row["n_uah"]),
        tender_value_uah_kop=int(row["tender_value_uah_kop"] or 0),
        award_value_uah_kop=int(row["award_value_uah_kop"] or 0),
        by_procurement_method={method: int(row[f"n_{method}"]) for method in PROCUREMENT_METHODS},
        n_competitive=int(row["n_competitive"] or 0),
        n_single_bidder=int(row["n_single_bidder"] or 0),
        disclosure=_disclosure_span(resolver, month),
    )


def _disclosure_span(resolver: ThresholdResolver, month: date) -> DisclosureSpan:
    """Режим розкриття місяця; один перехід усередині місяця дає mixed, кілька - помилку."""
    days = _month_days(month)
    labels = [_label(resolver.floor_disclosure(day)) for day in days]
    opening = labels[0]
    changed_at = next((index for index, label in enumerate(labels) if label != opening), None)
    if changed_at is None:
        return DisclosureSpan(value=opening)
    # Модель місяця витримує рівно один перехід: повернення до opening або третій режим -
    # це зміна довідника, а не звичайна межа регулювання, і мовчазна мітка тут була б хибною
    if len(set(labels)) > 2 or opening in labels[changed_at:]:
        raise SchemaError(
            f"coverage: місяць {_month_key(month)} охоплює більш ніж один перехід режиму розкриття "
            f"({' -> '.join(dict.fromkeys(labels))}) - довідник змінився, потрібна багатоперехідна модель"
        )
    return DisclosureSpan(value=_MIXED, boundary_date=days[changed_at], before=opening, after=labels[changed_at])


def _month_days(month: date) -> list[date]:
    """Усі календарні дні місяця, від першого до останнього."""
    last_day = calendar.monthrange(month.year, month.month)[1]
    return [date(month.year, month.month, day) for day in range(1, last_day + 1)]


def _label(disclosure: str | None) -> str:
    """Дата поза покриттям довідника - це відмова резолвера, а не відсутній режим."""
    return _UNCOVERED if disclosure is None else disclosure


def _metric_windows(monthly: pl.DataFrame, column: str, focus_year: int, baseline_year: int) -> MetricWindows:
    """Обчислює середні метрики у вікнах правила рішення та відношення провалу і повернення."""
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
    """Підсумовує метрику у вікні; середнє ділиться на номінальну ширину вікна, відсутній місяць = 0."""
    # Ворота шукають провал: місяць із нульовою кількістю процедур відсутній у monthly,
    # і ділити на фактичну кількість наявних місяців означало б замаскувати цей провал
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
    """Порожній знаменник робить відношення невизначеним, а не нульовим."""
    return numerator / denominator if denominator else None


def _apply_rule(windows: MetricWindows, baseline_year: int) -> tuple[Verdict, str]:
    """Застосовує зареєстроване правило рішення до фокус-метрики."""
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
    """Порівнює рік published_date з датасетною колонкою year у обидва боки."""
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
    """Повертає правило рішення таким, яким воно зафіксоване в коді до прогону."""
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
    """Формує запис одного місяця."""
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
    """Формує блок метрики у вікнах правила рішення."""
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
    """Формує запис одного вікна."""
    return {
        "label": window.label,
        "months": list(window.months),
        "n_months": window.n_months,
        "total": window.total,
        "mean": window.mean,
    }


def _month_key(value: date) -> str:
    """Ключ місяця у форматі YYYY-MM."""
    return f"{value.year:04d}-{value.month:02d}"


def _optional(value: float | None) -> str:
    """Форматує відношення, що може бути невизначеним."""
    return "невизначене" if value is None else f"{value:.3f}"


# ── Профіль якості шару (VER-3, ітерація 2) ─────────────────────────────────

_TENDER_CATEGORIES: Final = ("goods", "services", "works")
_MONEY_COLUMNS: Final = (
    "tender_value",
    "award_value",
    "award_value_total",
    "award_value_max",
    "award_value_min",
    "award_value_mean",
    "award_value_std",
)
_ORG_ID_COLUMNS: Final = ("buyer_id", "procuring_entity_id", "supplier_id")
_PLACEHOLDER_ORG_COLUMNS: Final = ("buyer_id", "supplier_id")
_PLACEHOLDER_PERCENTILE: Final = 0.999
_VALUE_QUANTILES: Final = (0.1, 0.25, 0.5, 0.75, 0.9)
_CANDIDATE_ACTION: Final = "candidate"
_EXCLUDE_ACTION: Final = "exclude"

QUALITY_COLUMNS: Final = ("tender_id", "currency", "number_of_awards", *_MONEY_COLUMNS)
REFERENCE_COLUMNS: Final = (
    "published_date",
    "main_procurement_category",
    "main_cpv_2_digit",
    "tender_value",
    "currency",
    *_ORG_ID_COLUMNS,
)
PROFILE_COLUMNS: Final = tuple(dict.fromkeys((*QUALITY_COLUMNS, *REFERENCE_COLUMNS)))

_THRESHOLD_COVERAGE_NOTE: Final = (
    "thresholds_coverage рахує частку процедур, для яких на дату публікації існує "
    "щонайменше один значущий поріг (salient_thresholds непорожня). Поза вікном, де "
    "порогів немає за законом, ця частка дорівнює 1.0. Показник resolve_coverage "
    "додатково відсіює вікно 01.01-27.02.2022: у ньому resolve() повертає None через "
    "невизначеність ладдера utility/general, а не через відсутність порогів."
)


@dataclass(slots=True, frozen=True)
class ColumnNulls:
    """Пропуски в одній колонці шару."""

    column: str
    n_null: int
    null_share: float


@dataclass(slots=True, frozen=True)
class AnomalyCount:
    """Кількість рядків, що порушують одну семантичну умову, і знаменник частки."""

    code: str
    description: str
    n: int
    n_considered: int
    share: float


@dataclass(slots=True, frozen=True)
class QualityReport:
    """Профіль якості шару: обсяг, пропуски по колонках, дублікати ключа, аномалії."""

    layer: str
    n_rows: int
    columns: tuple[ColumnNulls, ...]
    duplicate_tender_id: int
    anomalies: tuple[AnomalyCount, ...]

    def as_metrics(self) -> dict[str, Any]:
        """Повертає метрики для quality_<layer>.json."""
        return {
            "layer": self.layer,
            "n_rows": self.n_rows,
            "duplicate_tender_id": self.duplicate_tender_id,
            "columns": {col.column: {"n_null": col.n_null, "null_share": col.null_share} for col in self.columns},
            "anomalies": [
                {
                    "code": item.code,
                    "description": item.description,
                    "n": item.n,
                    "n_considered": item.n_considered,
                    "share": item.share,
                }
                for item in self.anomalies
            ],
        }


@dataclass(slots=True, frozen=True)
class ShareStat:
    """Частка з абсолютною кількістю і знаменником."""

    n: int
    total: int
    share: float


@dataclass(slots=True, frozen=True)
class ThresholdsCoverage:
    """Покриття довідника порогів по процедурах, придатних до зіставлення."""

    n_eligible: int
    salient: ShareStat
    resolve: ShareStat
    empty_window: tuple[date, date] | None
    coverage_outside_empty_window: float
    coverage_inside_empty_window: float
    by_month: tuple[tuple[str, int, float, float], ...]


@dataclass(slots=True, frozen=True)
class PlaceholderFinding:
    """Оцінка одного коду-кандидата в заглушки за подвійним критерієм."""

    column: str
    code: str
    frequency: int
    percentile_threshold: float
    checksum_applicable: bool
    checksum_fails: bool
    anomalous_frequency: bool
    decision: str  # exclude | review | keep


@dataclass(slots=True, frozen=True)
class ProfileReport:
    """Покриття довідників, форми ідентифікаторів, заглушки і смуга до 50 тис."""

    n_rows: int
    thresholds: ThresholdsCoverage
    cpv_unmapped: ShareStat
    cpv_null: int
    disclosure_dropped: ShareStat
    identifier_forms: dict[str, dict[str, int]]
    placeholders: tuple[PlaceholderFinding, ...]
    outright_exclude: tuple[str, ...]
    below_band: dict[str, Any]

    def as_metrics(self) -> dict[str, Any]:
        """Повертає метрики для profile.json."""
        return {
            "n_rows": self.n_rows,
            "thresholds_coverage": {
                "n_eligible": self.thresholds.n_eligible,
                "salient": _share_dict(self.thresholds.salient),
                "resolve": _share_dict(self.thresholds.resolve),
                "empty_window": (
                    None
                    if self.thresholds.empty_window is None
                    else {
                        "from": self.thresholds.empty_window[0].isoformat(),
                        "to": self.thresholds.empty_window[1].isoformat(),
                    }
                ),
                "coverage_outside_empty_window": self.thresholds.coverage_outside_empty_window,
                "coverage_inside_empty_window": self.thresholds.coverage_inside_empty_window,
                "by_month": [
                    {"month": month, "n_eligible": n, "salient_share": salient, "resolve_share": resolve}
                    for month, n, salient, resolve in self.thresholds.by_month
                ],
                "note": _THRESHOLD_COVERAGE_NOTE,
            },
            "cpv_unmapped_share": _share_dict(self.cpv_unmapped),
            "cpv_null_rows": self.cpv_null,
            "disclosure_dropped_share": _share_dict(self.disclosure_dropped),
            "identifier_forms": self.identifier_forms,
            "placeholders": {
                "criterion": "checksum_fails AND anomalous_frequency (лише для 8-значного ЄДРПОУ)",
                "percentile": _PLACEHOLDER_PERCENTILE,
                "candidates": [
                    {
                        "column": item.column,
                        "code": item.code,
                        "frequency": item.frequency,
                        "percentile_threshold": item.percentile_threshold,
                        "checksum_applicable": item.checksum_applicable,
                        "checksum_fails": item.checksum_fails,
                        "anomalous_frequency": item.anomalous_frequency,
                        "decision": item.decision,
                    }
                    for item in self.placeholders
                ],
                "confirmed_exclusions": [item.code for item in self.placeholders if item.decision == "exclude"],
                "needs_review": [item.code for item in self.placeholders if item.decision == "review"],
                "outright_exclude_patterns": list(self.outright_exclude),
            },
            "below_band": self.below_band,
        }


def profile_quality(frame: pl.DataFrame, layer: str) -> QualityReport:
    """Профілює якість шару: пропуски, дублікати ключа й семантичні аномалії."""
    _require_columns(frame, QUALITY_COLUMNS, "quality")
    n_rows = frame.height
    nulls = frame.null_count()
    columns = tuple(
        ColumnNulls(
            column=name,
            n_null=int(nulls.get_column(name)[0]),
            null_share=int(nulls.get_column(name)[0]) / n_rows if n_rows else 0.0,
        )
        for name in frame.columns
    )
    duplicate = n_rows - int(frame.get_column("tender_id").n_unique())
    return QualityReport(
        layer=layer, n_rows=n_rows, columns=columns, duplicate_tender_id=duplicate, anomalies=_anomalies(frame, n_rows)
    )


def _anomalies(frame: pl.DataFrame, n_rows: int) -> tuple[AnomalyCount, ...]:
    """Рахує три семантичні аномалії шару з відповідними знаменниками."""
    money = [name for name in _MONEY_COLUMNS if name in frame.columns]
    negative = pl.any_horizontal([(pl.col(name) < 0).fill_null(value=False) for name in money])
    # Порівняння award/tender коректне лише в гривні: суми в різних валютах непорівнянні
    comparable = (
        pl.col("award_value").is_not_null() & pl.col("tender_value").is_not_null() & (pl.col("currency") == _UAH)
    )
    award_gt_tender = comparable & (pl.col("award_value") > pl.col("tender_value"))
    awarded = pl.col("award_value").is_not_null() & (pl.col("award_value") > 0)
    no_award_count = awarded & (pl.col("number_of_awards").is_null() | (pl.col("number_of_awards") == 0))
    agg = frame.select(
        negative.sum().alias("neg"),
        award_gt_tender.sum().alias("gt"),
        comparable.sum().alias("gt_den"),
        no_award_count.sum().alias("zero"),
        awarded.sum().alias("zero_den"),
    ).row(0, named=True)
    return (
        _anomaly("negative_money_value", "від'ємне значення в грошовій колонці", int(agg["neg"]), n_rows),
        _anomaly(
            "award_value_gt_tender_value",
            "сума договору перевищує очікувану вартість (обидва не порожні, UAH)",
            int(agg["gt"]),
            int(agg["gt_den"]),
        ),
        _anomaly(
            "awarded_without_award_count",
            "додатна сума договору за нульової або відсутньої кількості договорів",
            int(agg["zero"]),
            int(agg["zero_den"]),
        ),
    )


def _anomaly(code: str, description: str, n: int, n_considered: int) -> AnomalyCount:
    """Складає запис аномалії з часткою від знаменника."""
    return AnomalyCount(
        code=code,
        description=description,
        n=n,
        n_considered=n_considered,
        share=n / n_considered if n_considered else 0.0,
    )


def render_quality_markdown(report: QualityReport) -> str:
    """Рендерить профіль якості шару у Markdown у стилі verification.render_markdown."""
    summary = pl.DataFrame(
        {
            "показник": ["шар", "рядків", "дублікатів tender_id"],
            "значення": [report.layer, str(report.n_rows), str(report.duplicate_tender_id)],
        }
    )
    nulls = pl.DataFrame(
        {
            "колонка": [col.column for col in report.columns],
            "пропусків": [col.n_null for col in report.columns],
            "частка": [f"{col.null_share:.4%}" for col in report.columns],
        }
    )
    anomalies = pl.DataFrame(
        {
            "аномалія": [item.code for item in report.anomalies],
            "опис": [item.description for item in report.anomalies],
            "рядків": [item.n for item in report.anomalies],
            "зі знаменника": [item.n_considered for item in report.anomalies],
            "частка": [f"{item.share:.4%}" for item in report.anomalies],
        }
    )
    blocks = (("## Обсяг шару", summary), ("## Пропуски по колонках", nulls), ("## Семантичні аномалії", anomalies))
    return "\n\n".join(f"{title}\n\n{render_markdown(table)}" for title, table in blocks) + "\n"


def profile_references(
    frame: pl.DataFrame,
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: Sequence[PlaceholderRule],
) -> ProfileReport:
    """Покриття довідників, форми ідентифікаторів, підтвердження заглушок і смуга до 50 тис."""
    _require_columns(frame, REFERENCE_COLUMNS, "references")
    n_rows = frame.height
    day = pl.col("published_date").dt.date()
    findings = _placeholder_findings(frame, classifier, placeholders)
    outright = [rule for rule in placeholders if rule.action == _EXCLUDE_ACTION]
    confirmed = {item.code for item in findings if item.decision == "exclude"}

    def _is_placeholder(code: str) -> bool:
        return code in confirmed or _matches_rules(code, outright)

    return ProfileReport(
        n_rows=n_rows,
        thresholds=_thresholds_coverage(frame, resolver, day),
        cpv_unmapped=_cpv_unmapped(frame, cpv_map, n_rows),
        cpv_null=int(frame.get_column("main_cpv_2_digit").null_count()),
        disclosure_dropped=_disclosure_dropped(frame, resolver, day, n_rows),
        identifier_forms={
            name: _form_distribution(frame.get_column(name), classifier, _is_placeholder) for name in _ORG_ID_COLUMNS
        },
        placeholders=findings,
        outright_exclude=tuple(rule.value for rule in outright),
        below_band=_below_band(frame, resolver, day),
    )


def _thresholds_coverage(frame: pl.DataFrame, resolver: ThresholdResolver, day: pl.Expr) -> ThresholdsCoverage:
    """Частка процедур із визначеним порогом; знаменник - гривневі процедури goods/services/works."""
    eligible = frame.filter(
        (pl.col("currency") == _UAH)
        & pl.col("main_procurement_category").is_in(_TENDER_CATEGORIES)
        & pl.col("tender_value").is_not_null()
        & (pl.col("tender_value") >= 0)
    ).select(day.alias("d"))
    n_eligible = eligible.height
    if n_eligible == 0:
        empty = ShareStat(0, 0, 0.0)
        return ThresholdsCoverage(0, empty, empty, None, 0.0, 0.0, ())

    distinct = sorted(eligible.get_column("d").unique().drop_nulls().to_list())
    flags = pl.DataFrame(
        {
            "d": distinct,
            "salient_ok": [len(resolver.salient_thresholds(value)) > 0 for value in distinct],
            "resolve_ok": [resolver.resolve(value, "goods", 0) is not None for value in distinct],
        },
        schema={"d": pl.Date, "salient_ok": pl.Boolean, "resolve_ok": pl.Boolean},
    )
    joined = eligible.join(flags, on="d", how="left").with_columns(
        pl.date(pl.col("d").dt.year(), pl.col("d").dt.month(), 1).alias("month")
    )
    window = _empty_salient_window(resolver)
    inside = pl.col("d").is_between(window[0], window[1]) if window else pl.lit(value=False)
    by_month = (
        joined.group_by("month")
        .agg(pl.len().alias("n"), pl.col("salient_ok").mean().alias("s"), pl.col("resolve_ok").mean().alias("r"))
        .sort("month")
    )
    return ThresholdsCoverage(
        n_eligible=n_eligible,
        salient=_share_stat(int(joined.get_column("salient_ok").sum()), n_eligible),
        resolve=_share_stat(int(joined.get_column("resolve_ok").sum()), n_eligible),
        empty_window=window,
        coverage_outside_empty_window=_mean_or_one(joined.filter(~inside).get_column("salient_ok")),
        coverage_inside_empty_window=_mean_or_zero(joined.filter(inside).get_column("salient_ok")),
        by_month=tuple(
            (_month_key(row["month"]), int(row["n"]), float(row["s"]), float(row["r"]))
            for row in by_month.iter_rows(named=True)
        ),
    )


def _empty_salient_window(resolver: ThresholdResolver) -> tuple[date, date] | None:
    """Максимальний відрізок 2022 року, де множина значущих порогів порожня."""
    start = date(2022, 1, 1)
    days = [start + timedelta(days=offset) for offset in range((date(2023, 1, 1) - start).days)]
    empty = [value for value in days if not resolver.salient_thresholds(value)]
    return (empty[0], empty[-1]) if empty else None


def _cpv_unmapped(frame: pl.DataFrame, cpv_map: Mapping[str, str], n_rows: int) -> ShareStat:
    """Частка процедур, у яких дивізіон CPV не мапиться в категорію (null - теж не мапиться)."""
    known = list(cpv_map.keys())
    col = pl.col("main_cpv_2_digit")
    n_unmapped = int(frame.select((col.is_null() | ~col.is_in(known)).sum()).item())
    return _share_stat(n_unmapped, n_rows)


def _disclosure_dropped(frame: pl.DataFrame, resolver: ThresholdResolver, day: pl.Expr, n_rows: int) -> ShareStat:
    """Частка процедур, дата яких потрапляє в режим deferred (звіти відкладено законом)."""
    dates = frame.select(day.alias("d"))
    distinct = dates.get_column("d").unique().drop_nulls().to_list()
    deferred = [value for value in distinct if resolver.floor_disclosure(value) == "deferred"]
    n_deferred = int(dates.select(pl.col("d").is_in(deferred).sum()).item())
    return _share_stat(n_deferred, n_rows)


def _form_distribution(
    codes: pl.Series, classifier: IdentifierClassifier, is_placeholder: Callable[[str], bool]
) -> dict[str, int]:
    """Розподіл форм ідентифікатора за унікальними кодами; заглушки й null - окремими відрами."""
    counts: dict[str, int] = {str(form): 0 for form in IdentifierForm}
    counts["placeholder"] = 0
    counts["null"] = int(codes.null_count())
    vc = codes.drop_nulls().value_counts()
    code_col, count_col = vc.columns[0], vc.columns[1]
    for code, n in zip(vc.get_column(code_col).to_list(), vc.get_column(count_col).to_list(), strict=True):
        bucket = "placeholder" if is_placeholder(code) else str(classifier.form(code))
        counts[bucket] += int(n)
    return counts


def _placeholder_findings(
    frame: pl.DataFrame, classifier: IdentifierClassifier, placeholders: Sequence[PlaceholderRule]
) -> tuple[PlaceholderFinding, ...]:
    """Оцінює кожен код-кандидат у заглушки за подвійним критерієм: контрольна сума і частота."""
    candidates = [rule for rule in placeholders if rule.action == _CANDIDATE_ACTION]
    outright = [rule for rule in placeholders if rule.action == _EXCLUDE_ACTION]
    findings: list[PlaceholderFinding] = []
    for column in _PLACEHOLDER_ORG_COLUMNS:
        vc = frame.get_column(column).drop_nulls().value_counts(sort=True)
        if vc.height == 0:
            continue
        code_col, count_col = vc.columns[0], vc.columns[1]
        threshold = float(vc.get_column(count_col).quantile(_PLACEHOLDER_PERCENTILE, "nearest") or 0.0)
        for code, freq in zip(vc.get_column(code_col).to_list(), vc.get_column(count_col).to_list(), strict=True):
            # Код, що вже підпадає під правило exclude (напр. усі нулі), не є кандидатом:
            # він виключається без емпіричного підтвердження, тож у подвійний критерій не входить
            if _matches_rules(code, outright) or not _matches_rules(code, candidates):
                continue
            # Контрольна сума визначена лише для 8-значного ЄДРПОУ; для РНОКПП її в довіднику немає,
            # тож подвійний критерій до 10-значних кодів незастосовний
            applicable = classifier.form(code) is IdentifierForm.LEGAL_ENTITY
            checksum_fails = applicable and not classifier.edrpou_checksum_ok(code)
            anomalous = int(freq) > threshold
            findings.append(
                PlaceholderFinding(
                    column=column,
                    code=code,
                    frequency=int(freq),
                    percentile_threshold=threshold,
                    checksum_applicable=applicable,
                    checksum_fails=checksum_fails,
                    anomalous_frequency=anomalous,
                    decision=_placeholder_decision(applicable, checksum_fails, anomalous),
                )
            )
    return tuple(sorted(findings, key=lambda item: (item.column, item.code)))


def _placeholder_decision(applicable: bool, checksum_fails: bool, anomalous: bool) -> str:
    """Подвійний критерій: exclude лише коли контрольна сума провалена й частота аномальна."""
    if checksum_fails and anomalous:
        return "exclude"
    # частий 10-значний код-кандидат: критерій незастосовний, лишається ручна перевірка
    if anomalous and not applicable:
        return "review"
    return "keep"


def _matches_rules(code: str, rules: Sequence[PlaceholderRule]) -> bool:
    """Чи збігається код із будь-яким рядком набору (літерал - точно, патерн - регулярним виразом)."""
    for rule in rules:
        if rule.kind == "literal" and code == rule.value:
            return True
        if rule.kind == "pattern" and re.search(rule.value, code) is not None:
            return True
    return False


def _disclosure_periods(resolver: ThresholdResolver, last: date) -> list[tuple[str, date, date]]:
    """Суцільні відрізки одного режиму розкриття від 2022-01-01 до last."""
    periods: list[tuple[str, date, date]] = []
    label: str | None = None
    start = date(2022, 1, 1)
    day = start
    while day <= last:
        current = _label(resolver.floor_disclosure(day))
        if current != label:
            if label is not None:
                periods.append((label, start, day - timedelta(days=1)))
            label, start = current, day
        day += timedelta(days=1)
    if label is not None:
        periods.append((label, start, last))
    return periods


def _below_band(frame: pl.DataFrame, resolver: ThresholdResolver, day: pl.Expr) -> dict[str, Any]:
    """Розподіл tender_value у смузі під найнижчим порогом, окремо по кожному режимі розкриття."""
    uah = frame.filter(
        (pl.col("currency") == _UAH) & pl.col("tender_value").is_not_null() & (pl.col("tender_value") >= 0)
    ).select(pl.col("tender_value").alias("v"), day.alias("d"))
    raw_last = uah.get_column("d").max()
    last_day = raw_last if isinstance(raw_last, date) else None
    out: dict[str, Any] = {"periods": []}
    by_regime: dict[str, dict[str, Any]] = {}
    for regime, lo, hi in _disclosure_periods(resolver, last_day) if last_day is not None else []:
        part = uah.filter(pl.col("d").is_between(lo, hi))
        salient = resolver.salient_thresholds(lo)
        # Смуга задається найнижчим значущим порогом на дату; у вікні без порогів смуги не існує
        band = salient[0] if salient else None
        values = part.get_column("v")
        record: dict[str, Any] = {
            "regime": regime,
            "from": lo.isoformat(),
            "to": hi.isoformat(),
            "band_max_kop": band,
            "n_uah": part.height,
            "tender_value_kop_quantiles": {
                str(q): _optional_float(values.quantile(q, "nearest")) for q in _VALUE_QUANTILES
            },
        }
        if band is not None and part.height:
            n_below = int(part.select((pl.col("v") < band).sum()).item())
            record["n_below_band"] = n_below
            record["share_below_band"] = n_below / part.height
        out["periods"].append(record)
        by_regime.setdefault(regime, record)
    mandatory, voluntary = by_regime.get("mandatory"), by_regime.get("voluntary")
    if mandatory and voluntary and "share_below_band" in mandatory and "share_below_band" in voluntary:
        out["mandatory_to_voluntary"] = {
            "band_max_kop": mandatory["band_max_kop"],
            "share_below_mandatory": mandatory["share_below_band"],
            "share_below_voluntary": voluntary["share_below_band"],
            "drop": mandatory["share_below_band"] - voluntary["share_below_band"],
            "note": (
                "voluntary - самовідібрана сукупність, тож частка під порогом є нижньою оцінкою; "
                "падіння формулюється як 'не менш ніж'"
            ),
        }
    return out


def _share_stat(n: int, total: int) -> ShareStat:
    """Складає ShareStat із часткою від знаменника."""
    return ShareStat(n=n, total=total, share=n / total if total else 0.0)


def _share_dict(stat: ShareStat) -> dict[str, Any]:
    """Серіалізує ShareStat у словник метрик."""
    return {"n": stat.n, "total": stat.total, "share": stat.share}


def _mean_or_one(series: pl.Series) -> float:
    """Середнє булевої серії; порожня серія означає відсутність винятків - 1.0."""
    return _optional_float(series.mean()) or 0.0 if series.len() else 1.0


def _mean_or_zero(series: pl.Series) -> float:
    """Середнє булевої серії; порожня серія - 0.0."""
    return _optional_float(series.mean()) or 0.0 if series.len() else 0.0


def _optional_float(value: Any) -> float | None:
    """Перетворює агрегат Polars на float без втрати null."""
    return None if value is None else float(value)
