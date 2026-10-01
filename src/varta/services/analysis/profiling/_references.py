import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Final

import polars as pl

from varta.domain.enums import DisclosureRegime, PlaceholderAction
from varta.domain.identifiers import IdentifierClassifier, IdentifierForm
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.profiling._common import _UAH, _label, _month_key, _optional_float, _require_columns
from varta.services.etl.external import PlaceholderRule

_TENDER_CATEGORIES: Final[frozenset[str]] = frozenset({"goods", "services", "works"})
_ORG_ID_COLUMNS: Final[tuple[str, ...]] = ("buyer_id", "procuring_entity_id", "supplier_id")
_PLACEHOLDER_ORG_COLUMNS: Final[tuple[str, ...]] = ("buyer_id", "supplier_id")
_PLACEHOLDER_PERCENTILE: Final[float] = 0.999
_VALUE_QUANTILES: Final[tuple[float, ...]] = (0.1, 0.25, 0.5, 0.75, 0.9)
_CANDIDATE_ACTION: Final[str] = PlaceholderAction.CANDIDATE.value
_EXCLUDE_ACTION: Final[str] = PlaceholderAction.EXCLUDE.value

REFERENCE_COLUMNS: Final[tuple[str, ...]] = (
    "published_date",
    "main_procurement_category",
    "main_cpv_2_digit",
    "tender_value",
    "currency",
    *_ORG_ID_COLUMNS,
)

_THRESHOLD_COVERAGE_NOTE: Final[str] = (
    "thresholds_coverage рахує частку процедур, для яких на дату публікації існує "
    "щонайменше один значущий поріг (salient_thresholds непорожня). Поза вікном, де "
    "порогів немає за законом, ця частка дорівнює 1.0. Показник resolve_coverage "
    "додатково відсіює вікно 01.01-27.02.2022: у ньому resolve() повертає None через "
    "невизначеність ладдера utility/general, а не через відсутність порогів."
)


@dataclass(slots=True, frozen=True)
class ShareStat:
    """Зберігає кількісні показники та розраховану частку від знаменника."""

    n: int
    total: int
    share: float


@dataclass(slots=True, frozen=True)
class ThresholdsCoverage:
    """Зберігає показники покриття довідника порогів для процедур."""

    n_eligible: int
    salient: ShareStat
    resolve: ShareStat
    empty_window: tuple[date, date] | None
    coverage_outside_empty_window: float
    coverage_inside_empty_window: float
    by_month: tuple[tuple[str, int, float, float], ...]


@dataclass(slots=True, frozen=True)
class PlaceholderFinding:
    """Зберігає результат діагностики коду-кандидата на статус фіктивного ідентифікатора."""

    column: str
    code: str
    frequency: int
    percentile_threshold: float
    checksum_applicable: bool
    checksum_fails: bool
    anomalous_frequency: bool
    decision: str


@dataclass(slots=True, frozen=True)
class ProfileReport:
    """Зберігає зведений звіт профілювання довідників, кодів і порогових смуг."""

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
        """Серіалізує результати профілювання нормативних довідників у словник метрик."""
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
                "confirmed_exclusions": [item.code for item in self.placeholders if item.decision == _EXCLUDE_ACTION],
                "needs_review": [item.code for item in self.placeholders if item.decision == "review"],
                "outright_exclude_patterns": list(self.outright_exclude),
            },
            "below_band": self.below_band,
        }


def profile_references(
    frame: pl.DataFrame,
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: Sequence[PlaceholderRule],
) -> ProfileReport:
    """Профілює відповідність нормативним довідникам, форми ідентифікаторів та аномалії."""
    _require_columns(frame, REFERENCE_COLUMNS, "references")
    n_rows = frame.height
    day = pl.col("published_date").dt.date()
    findings = _placeholder_findings(frame, classifier, placeholders)
    outright = [rule for rule in placeholders if rule.action == _EXCLUDE_ACTION]
    confirmed = {item.code for item in findings if item.decision == _EXCLUDE_ACTION}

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
    """Розраховує частку процедур із валідними порогами серед гривневих закупівель."""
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
    """Визначає часові межі неперервного періоду 2022 року з порожніми значущими порогами."""
    start = date(2022, 1, 1)
    days = [start + timedelta(days=offset) for offset in range((date(2023, 1, 1) - start).days)]
    empty = [value for value in days if not resolver.salient_thresholds(value)]
    return (empty[0], empty[-1]) if empty else None


def _cpv_unmapped(frame: pl.DataFrame, cpv_map: Mapping[str, str], n_rows: int) -> ShareStat:
    """Обчислює частку рядків, у яких код CPV відсутній або не співставляється з класифікатором."""
    known_cpv = set(cpv_map.keys())
    col = pl.col("main_cpv_2_digit")
    n_unmapped = int(frame.select((col.is_null() | ~col.is_in(known_cpv)).sum()).item())
    return _share_stat(n_unmapped, n_rows)


def _disclosure_dropped(frame: pl.DataFrame, resolver: ThresholdResolver, day: pl.Expr, n_rows: int) -> ShareStat:
    """Обчислює частку процедур, дати яких потрапляють у період відкладеного розкриття."""
    dates = frame.select(day.alias("d"))
    distinct = dates.get_column("d").unique().drop_nulls().to_list()
    deferred = {value for value in distinct if resolver.floor_disclosure(value) == DisclosureRegime.DEFERRED.value}
    n_deferred = int(dates.select(pl.col("d").is_in(deferred).sum()).item())
    return _share_stat(n_deferred, n_rows)


def _form_distribution(
    codes: pl.Series, classifier: IdentifierClassifier, is_placeholder: Callable[[str], bool]
) -> dict[str, int]:
    """Підраховує розподіл категорій ідентифікаторів за унікальними значеннями."""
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
    """Виявляє потенційні коди-заглушки за критеріями контрольної суми та аномальної частоти."""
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
            # Коди безумовного виключення не верифікуються статистичним критерієм
            if _matches_rules(code, outright) or not _matches_rules(code, candidates):
                continue
            # Контрольна сума валідується виключно для 8-значних кодів ЄДРПОУ юридичних осіб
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
    """Визначає дію для підозрілого коду на основі перевірки суми та статистичної частоти."""
    if checksum_fails and anomalous:
        return _EXCLUDE_ACTION
    if anomalous and not applicable:
        return "review"
    return "keep"


def _matches_rules(code: str, rules: Sequence[PlaceholderRule]) -> bool:
    """Перевіряє відповідність рядка правилам фільтрації за літералом або патерном."""
    for rule in rules:
        if rule.kind == "literal" and code == rule.value:
            return True
        if rule.kind == "pattern" and re.search(rule.value, code) is not None:
            return True
    return False


def _disclosure_periods(resolver: ThresholdResolver, last: date) -> list[tuple[str, date, date]]:
    """Розбиває часовий діапазон на безперервні періоди дії режимів розкриття."""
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
    """Аналізує розподіл очікуваної вартості закупівель нижче мінімального порогу."""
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
        # Нижня межа відповідає мінімальному значущому порогу для поточної дати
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
    mandatory = by_regime.get(DisclosureRegime.MANDATORY.value)
    voluntary = by_regime.get(DisclosureRegime.VOLUNTARY.value)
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
    """Формує екземпляр ShareStat із розрахунком частки."""
    return ShareStat(n=n, total=total, share=n / total if total else 0.0)


def _share_dict(stat: ShareStat) -> dict[str, Any]:
    """Конвертує екземпляр ShareStat у словникове представлення."""
    return {"n": stat.n, "total": stat.total, "share": stat.share}


def _mean_or_one(series: pl.Series) -> float:
    """Обчислює середнє значення булевої серії або повертає 1.0 для порожньої вибірки."""
    return _optional_float(series.mean()) or 0.0 if series.len() else 1.0


def _mean_or_zero(series: pl.Series) -> float:
    """Обчислює середнє значення булевої серії або повертає 0.0 для порожньої вибірки."""
    return _optional_float(series.mean()) or 0.0 if series.len() else 0.0
