from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from tests.constants import VALID_COMPANY_CODE_1, VALID_COMPANY_CODE_2
from tests.unit.analysis.tables import coverage_row, coverage_table, profile_row, profile_table
from varta.core.exceptions import SchemaError
from varta.domain.identifiers import IdentifierClassifier
from varta.domain.thresholds import ThresholdResolver, ThresholdRow
from varta.services.analysis.profiling import (
    CoverageReport,
    MonthCoverage,
    ProfileReport,
    Verdict,
    profile_coverage,
    profile_quality,
    profile_references,
    render_quality_markdown,
)
from varta.services.etl.external import (
    PlaceholderRule,
    load_edrpou_placeholders,
    load_edrpou_validation_rows,
    load_threshold_rows,
)

_EXTERNAL_DIR = Path(__file__).parents[3] / "data" / "external"
_THRESHOLDS_CSV = _EXTERNAL_DIR / "thresholds.csv"
_VALIDATION_CSV = _EXTERNAL_DIR / "edrpou_validation.csv"
_PLACEHOLDERS_CSV = _EXTERNAL_DIR / "edrpou_placeholders.csv"

_FOCUS_YEAR = 2022
_BASELINE_YEAR = 2023


@pytest.fixture
def resolver() -> ThresholdResolver:
    return ThresholdResolver(load_threshold_rows(_THRESHOLDS_CSV))


def _frame(counts: Mapping[tuple[int, int], int], **overrides: Any) -> pl.DataFrame:
    """Каркас із наперед відомою кількістю процедур у кожному місяці."""
    rows = [coverage_row(year, month, **overrides) for (year, month), n in counts.items() for _ in range(n)]
    return coverage_table(rows)


def _dip_counts() -> dict[tuple[int, int], int]:
    """Каркас із провалом у березні-жовтні 2022 і поверненням із листопада."""
    counts = {(_FOCUS_YEAR, month): 10 for month in (1, 2, 11, 12)}
    counts |= {(_FOCUS_YEAR, month): 1 for month in range(3, 11)}
    counts |= {(_BASELINE_YEAR, month): 10 for month in range(1, 13)}
    return counts


def _flat_counts() -> dict[tuple[int, int], int]:
    """Каркас без провалу: рівна крива у 2022 і 2023 роках."""
    return {(year, month): 10 for year in (_FOCUS_YEAR, _BASELINE_YEAR) for month in range(1, 13)}


def _run(frame: pl.DataFrame, resolver: ThresholdResolver) -> CoverageReport:
    return profile_coverage(frame, resolver, _FOCUS_YEAR, _BASELINE_YEAR)


def _floor_resolver(*spans: tuple[date, date | None, str]) -> ThresholdResolver:
    """Резолвер лише зі смуги-підлоги all/general із заданими відрізками режиму розкриття."""
    return ThresholdResolver(
        [ThresholdRow(start, end, "all", "general", 0, "report", disclosure, "x") for start, end, disclosure in spans]
    )


def _month(report: CoverageReport, key: date) -> MonthCoverage:
    return next(item for item in report.months if item.month == key)


# ── Помісячні лічильники ────────────────────────────────────────────────────


def test_months_when_counts_are_known_then_emits_every_month_of_frame(resolver: ThresholdResolver) -> None:
    frame = _frame(_dip_counts())

    report = _run(frame, resolver)

    assert [item.month for item in report.months][:3] == [date(2022, 1, 1), date(2022, 2, 1), date(2022, 3, 1)]
    assert len(report.months) == 24
    assert _month(report, date(2022, 5, 1)).n_procedures == 1
    assert _month(report, date(2022, 11, 1)).n_procedures == 10


def test_by_procurement_method_when_frame_mixes_methods_then_counts_each_separately(
    resolver: ThresholdResolver,
) -> None:
    frame = coverage_table(
        [
            coverage_row(2022, 1),
            coverage_row(2022, 1, procurement_method="open"),
            coverage_row(2022, 1, procurement_method="open"),
            coverage_row(2022, 1, procurement_method="selective"),
        ]
    )

    report = _run(frame, resolver)

    assert _month(report, date(2022, 1, 1)).by_procurement_method == {"limited": 1, "open": 2, "selective": 1}


def test_competitive_counters_when_flags_are_set_then_summed_per_month(resolver: ThresholdResolver) -> None:
    frame = coverage_table(
        [
            coverage_row(2022, 1, is_competitive=1, is_single_bidder=0),
            coverage_row(2022, 1, is_competitive=1, is_single_bidder=1),
            coverage_row(2022, 1, is_competitive=0, is_single_bidder=1),
        ]
    )

    report = _run(frame, resolver)

    month = _month(report, date(2022, 1, 1))
    assert (month.n_competitive, month.n_single_bidder) == (2, 2)


# ── Валюта ──────────────────────────────────────────────────────────────────


def test_sums_when_row_is_in_eur_then_excluded_from_uah_totals(resolver: ThresholdResolver) -> None:
    frame = coverage_table(
        [
            coverage_row(2022, 1, tender_value=100_000, award_value=90_000),
            coverage_row(2022, 1, currency="EUR", tender_value=500_000, award_value=400_000),
        ]
    )

    report = _run(frame, resolver)

    month = _month(report, date(2022, 1, 1))
    assert (month.n_procedures, month.n_uah, month.n_non_uah) == (2, 1, 1)
    assert (month.tender_value_uah_kop, month.award_value_uah_kop) == (100_000, 90_000)


def test_sums_when_currency_is_null_then_counted_as_non_uah(resolver: ThresholdResolver) -> None:
    frame = coverage_table([coverage_row(2022, 1, currency=None, tender_value=700_000)])

    report = _run(frame, resolver)

    month = _month(report, date(2022, 1, 1))
    assert (month.n_uah, month.n_non_uah, month.tender_value_uah_kop) == (0, 1, 0)


# ── Позначка режиму розкриття ───────────────────────────────────────────────


def test_disclosure_when_january_2022_then_mandatory(resolver: ThresholdResolver) -> None:
    frame = _frame({(2022, 1): 1})

    report = _run(frame, resolver)

    assert _month(report, date(2022, 1, 1)).disclosure.value == "mandatory"


def test_disclosure_when_february_2022_then_mixed_with_boundary_on_resolution_169(resolver: ThresholdResolver) -> None:
    frame = _frame({(2022, 2): 1})

    span = _month(_run(frame, resolver), date(2022, 2, 1)).disclosure

    assert (span.value, span.boundary_date, span.before, span.after) == (
        "mixed",
        date(2022, 2, 28),
        "mandatory",
        "deferred",
    )


def test_disclosure_when_june_2022_then_deferred_without_boundary(resolver: ThresholdResolver) -> None:
    frame = _frame({(2022, 6): 1})

    span = _month(_run(frame, resolver), date(2022, 6, 1)).disclosure

    # 29.06.2022 змінюється ладдер порогів (постанова 723), але не режим розкриття смуги-підлоги
    assert (span.value, span.boundary_date) == ("deferred", None)


def test_disclosure_when_october_2022_then_mixed_with_boundary_on_resolution_1178(resolver: ThresholdResolver) -> None:
    frame = _frame({(2022, 10): 1})

    span = _month(_run(frame, resolver), date(2022, 10, 1)).disclosure

    assert (span.value, span.boundary_date, span.before, span.after) == (
        "mixed",
        date(2022, 10, 19),
        "deferred",
        "voluntary",
    )


def test_disclosure_when_month_precedes_reference_coverage_then_uncovered(resolver: ThresholdResolver) -> None:
    frame = _frame({(2021, 12): 1})

    assert _month(_run(frame, resolver), date(2021, 12, 1)).disclosure.value == "uncovered"


def test_disclosure_when_month_has_three_regimes_then_schema_error() -> None:
    # довідник із трьома короткими режимами в межах одного місяця - модель місяця це не витримує
    resolver = _floor_resolver(
        (date(2023, 3, 1), date(2023, 3, 10), "mandatory"),
        (date(2023, 3, 11), date(2023, 3, 20), "deferred"),
        (date(2023, 3, 21), None, "voluntary"),
    )
    frame = _frame({(2023, 3): 1})

    with pytest.raises(SchemaError, match="більш ніж один перехід"):
        _run(frame, resolver)


def test_disclosure_when_regime_returns_to_opening_within_month_then_schema_error() -> None:
    # X -> Y -> X усередині місяця: перша зміна не описує місяць повністю
    resolver = _floor_resolver(
        (date(2023, 1, 1), date(2023, 3, 9), "mandatory"),
        (date(2023, 3, 10), date(2023, 3, 20), "voluntary"),
        (date(2023, 3, 21), None, "mandatory"),
    )
    frame = _frame({(2023, 3): 1})

    with pytest.raises(SchemaError, match="більш ніж один перехід"):
        _run(frame, resolver)


# ── Звірка з датасетною колонкою year ───────────────────────────────────────


def test_year_column_crosscheck_when_year_shifted_then_counted_in_both_directions(resolver: ThresholdResolver) -> None:
    frame = coverage_table(
        [
            coverage_row(2022, 5),
            coverage_row(2022, 5),
            # Процедура створена 2021 року, а останню зміну запису датовано 2022-м
            coverage_row(2022, 1) | {"year": 2021},
            # Процедура з датасетним роком 2022, але published_date уже 2023-го
            coverage_row(2023, 2) | {"year": 2022},
        ]
    )

    crosscheck = _run(frame, resolver).year_crosscheck

    assert (crosscheck.by_published_date, crosscheck.by_year_column, crosscheck.both) == (3, 3, 2)
    assert (crosscheck.published_date_only, crosscheck.year_column_only) == (1, 1)


# ── Правило рішення ─────────────────────────────────────────────────────────


def test_verdict_when_frame_has_dip_and_rebound_then_confirmed(resolver: ThresholdResolver) -> None:
    frame = _frame(_dip_counts())

    hypothesis = _run(frame, resolver).hypothesis

    assert hypothesis.verdict is Verdict.CONFIRMED
    assert (hypothesis.windows.dip.mean, hypothesis.windows.baseline.mean) == (1.0, 10.0)
    assert (hypothesis.windows.dip_ratio, hypothesis.windows.jump_ratio) == (0.1, 10.0)


def test_verdict_when_curve_is_flat_then_rejected(resolver: ThresholdResolver) -> None:
    frame = _frame(_flat_counts())

    hypothesis = _run(frame, resolver).hypothesis

    assert hypothesis.verdict is Verdict.REJECTED
    assert (hypothesis.windows.dip_ratio, hypothesis.windows.jump_ratio) == (1.0, 1.0)


def test_verdict_when_dip_is_shallow_and_rebound_weak_then_inconclusive(resolver: ThresholdResolver) -> None:
    counts = {(_FOCUS_YEAR, month): 10 for month in (1, 2, 11, 12)}
    counts |= {(_FOCUS_YEAR, month): 6 for month in range(3, 11)}
    counts |= {(_BASELINE_YEAR, month): 10 for month in range(1, 13)}
    frame = _frame(counts)

    hypothesis = _run(frame, resolver).hypothesis

    assert hypothesis.verdict is Verdict.INCONCLUSIVE
    assert hypothesis.windows.dip_ratio == 0.6


def test_verdict_when_baseline_year_absent_then_inconclusive(resolver: ThresholdResolver) -> None:
    frame = _frame({(_FOCUS_YEAR, month): 10 for month in range(1, 13)})

    hypothesis = _run(frame, resolver).hypothesis

    assert hypothesis.verdict is Verdict.INCONCLUSIVE
    assert hypothesis.windows.dip_ratio is None


def test_window_mean_when_dip_month_is_absent_then_divided_by_nominal_width(resolver: ThresholdResolver) -> None:
    # травень 2022 випав повністю: ділити середнє на 7 наявних місяців замаскувало б провал
    counts = _dip_counts()
    del counts[(_FOCUS_YEAR, 5)]
    frame = _frame(counts)

    dip = _run(frame, resolver).hypothesis.windows.dip

    assert (dip.total, dip.n_months, len(dip.months)) == (7, 8, 7)
    assert dip.mean == 7 / 8


def test_baseline_mean_when_year_is_incomplete_then_divided_by_twelve(resolver: ThresholdResolver) -> None:
    counts = {(_FOCUS_YEAR, month): 10 for month in range(1, 13)}
    counts |= {(_BASELINE_YEAR, month): 12 for month in range(1, 7)}  # лише пів року бази
    frame = _frame(counts)

    baseline = _run(frame, resolver).hypothesis.windows.baseline

    assert (baseline.total, baseline.n_months, baseline.mean) == (72, 12, 6.0)


def test_control_metric_when_only_limited_collapses_then_competitive_curve_stays_flat(
    resolver: ThresholdResolver,
) -> None:
    counts = _dip_counts()
    frame = coverage_table(
        [coverage_row(year, month) for (year, month), n in counts.items() for _ in range(n)]
        + [coverage_row(year, month, procurement_method="open") for year in (2022, 2023) for month in range(1, 13)]
    )

    control = _run(frame, resolver).control

    assert control.metric == "n_open_selective"
    assert (control.dip.mean, control.baseline.mean, control.dip_ratio) == (1.0, 1.0, 1.0)


# ── Негативні випадки ───────────────────────────────────────────────────────


def test_profile_coverage_when_column_missing_then_schema_error(resolver: ThresholdResolver) -> None:
    frame = _frame({(2022, 1): 1}).drop("is_single_bidder")

    with pytest.raises(SchemaError, match="is_single_bidder"):
        _run(frame, resolver)


def test_profile_coverage_when_published_date_is_null_then_row_counted_but_not_grouped(
    resolver: ThresholdResolver,
) -> None:
    frame = coverage_table([coverage_row(2022, 1), coverage_row(2022, 1) | {"published_date": None}])

    report = _run(frame, resolver)

    assert (report.total_rows, report.rows_without_date) == (2, 1)
    assert _month(report, date(2022, 1, 1)).n_procedures == 1


def test_as_metrics_when_report_is_built_then_numbers_stay_numbers(resolver: ThresholdResolver) -> None:
    report = _run(_frame(_dip_counts()), resolver)

    metrics = report.as_metrics()

    assert metrics["decision_rule"]["dip_max_share_of_baseline"] == 0.4
    assert metrics["months"][0]["month"] == "2022-01"
    assert isinstance(metrics["months"][0]["n_procedures"], int)
    assert isinstance(metrics["hypothesis"]["dip_ratio"], float)
    assert metrics["hypothesis"]["verdict"] == "confirmed"
    assert metrics["months"][1]["disclosure_change"]["boundary_date"] == "2022-02-28"


# ── Профіль якості шару (ітерація 2) ────────────────────────────────────────


@pytest.fixture
def classifier() -> IdentifierClassifier:
    return IdentifierClassifier(load_edrpou_validation_rows(_VALIDATION_CSV))


@pytest.fixture
def placeholders() -> list[PlaceholderRule]:
    return load_edrpou_placeholders(_PLACEHOLDERS_CSV)


@pytest.fixture
def cpv_map() -> dict[str, str]:
    return {"09": "goods", "45": "works", "79": "services"}


def _references(
    rows: list[dict[str, Any]],
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> ProfileReport:
    return profile_references(profile_table(rows), resolver, cpv_map, classifier, placeholders)


def test_profile_quality_when_column_has_nulls_then_counted_with_share() -> None:
    frame = profile_table([profile_row(tender_id="a", award_value=None), profile_row(tender_id="b")])

    report = profile_quality(frame, "bronze")

    award = next(col for col in report.columns if col.column == "award_value")
    assert (award.n_null, award.null_share) == (1, 0.5)
    assert report.n_rows == 2


def test_profile_quality_when_tender_id_duplicated_then_counted() -> None:
    frame = profile_table([profile_row(tender_id="dup"), profile_row(tender_id="dup"), profile_row(tender_id="x")])

    assert profile_quality(frame, "bronze").duplicate_tender_id == 1


def test_profile_quality_when_money_column_negative_then_anomaly() -> None:
    frame = profile_table([profile_row(tender_id="a", tender_value=-100), profile_row(tender_id="b")])

    anomaly = next(a for a in profile_quality(frame, "bronze").anomalies if a.code == "negative_money_value")

    assert (anomaly.n, anomaly.n_considered) == (1, 2)


def test_profile_quality_when_award_exceeds_tender_then_anomaly_ignores_non_uah() -> None:
    frame = profile_table(
        [
            profile_row(tender_id="a", tender_value=100, award_value=200),
            profile_row(tender_id="b", currency="EUR", tender_value=100, award_value=200),
            profile_row(tender_id="c"),
        ]
    )

    anomaly = next(a for a in profile_quality(frame, "bronze").anomalies if a.code == "award_value_gt_tender_value")

    # b у EUR не входить ані в чисельник, ані в знаменник; a і c - гривневі з непорожніми сумами
    assert (anomaly.n, anomaly.n_considered) == (1, 2)


def test_profile_quality_when_positive_award_without_award_count_then_anomaly() -> None:
    frame = profile_table(
        [
            profile_row(tender_id="a", award_value=500, number_of_awards=0),
            profile_row(tender_id="b", award_value=500, number_of_awards=1),
            profile_row(tender_id="c", award_value=None, number_of_awards=0),
        ]
    )

    anomaly = next(a for a in profile_quality(frame, "bronze").anomalies if a.code == "awarded_without_award_count")

    assert (anomaly.n, anomaly.n_considered) == (1, 2)


def test_profile_quality_as_metrics_when_built_then_numbers_are_numbers() -> None:
    metrics = profile_quality(profile_table([profile_row(tender_id="a")]), "bronze").as_metrics()

    assert metrics["layer"] == "bronze"
    assert isinstance(metrics["n_rows"], int)
    assert isinstance(metrics["anomalies"][0]["share"], float)
    assert isinstance(metrics["columns"]["tender_value"]["n_null"], int)


def test_render_quality_markdown_when_built_then_has_three_sections() -> None:
    markdown = render_quality_markdown(profile_quality(profile_table([profile_row(tender_id="a")]), "bronze"))

    assert "## Пропуски по колонках" in markdown
    assert "## Семантичні аномалії" in markdown
    assert "| tender_id |" in markdown


def test_thresholds_coverage_when_march_2022_then_salient_empty_but_resolve_covers(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    rows = [
        profile_row(tender_id="jan22", year=2022, month=1),
        profile_row(tender_id="mar22", year=2022, month=3),
        profile_row(tender_id="may23", year=2023, month=5),
    ]

    coverage = _references(rows, resolver, cpv_map, classifier, placeholders).thresholds

    assert coverage.n_eligible == 3
    assert coverage.salient.n == 2  # січень (закон 922) і травень 2023
    assert coverage.resolve.n == 2  # березень (deferred-підлога) і травень 2023
    assert coverage.empty_window == (date(2022, 2, 28), date(2022, 6, 28))
    assert coverage.coverage_outside_empty_window == 1.0
    assert coverage.coverage_inside_empty_window == 0.0


def test_thresholds_coverage_when_row_not_uah_or_valueless_then_excluded_from_denominator(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    rows = [
        profile_row(tender_id="uah", year=2023, month=5),
        profile_row(tender_id="eur", year=2023, month=5, currency="EUR"),
        profile_row(tender_id="nullv", year=2023, month=5, tender_value=None),
        profile_row(tender_id="svc", year=2023, month=5, main_procurement_category="services"),
        profile_row(tender_id="nocat", year=2023, month=5, main_procurement_category=None),
    ]

    coverage = _references(rows, resolver, cpv_map, classifier, placeholders).thresholds

    assert coverage.n_eligible == 2


def test_cpv_unmapped_share_when_division_missing_or_null_then_counted(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    rows = [
        profile_row(tender_id="a", main_cpv_2_digit="09"),
        profile_row(tender_id="b", main_cpv_2_digit="99"),
        profile_row(tender_id="c", main_cpv_2_digit=None),
    ]

    report = _references(rows, resolver, cpv_map, classifier, placeholders)

    assert (report.cpv_unmapped.n, report.cpv_unmapped.total) == (2, 3)
    assert report.cpv_null == 1


def test_disclosure_dropped_share_when_date_in_deferred_window_then_counted(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    rows = [
        profile_row(tender_id="mand", year=2022, month=1),
        profile_row(tender_id="def", year=2022, month=5),
        profile_row(tender_id="vol", year=2023, month=5),
    ]

    dropped = _references(rows, resolver, cpv_map, classifier, placeholders).disclosure_dropped

    assert (dropped.n, dropped.total) == (1, 3)


def test_identifier_forms_when_codes_have_known_shapes_then_distribution(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    rows = [
        profile_row(tender_id="a", buyer_id=VALID_COMPANY_CODE_1, supplier_id=VALID_COMPANY_CODE_2),
        profile_row(tender_id="b", buyer_id=None, supplier_id="32855961"),
    ]

    forms = _references(rows, resolver, cpv_map, classifier, placeholders).identifier_forms

    assert forms["buyer_id"]["legal_entity"] == 1
    assert forms["buyer_id"]["null"] == 1
    assert forms["supplier_id"]["natural_person"] == 1
    assert forms["supplier_id"]["legal_entity"] == 1


def _placeholder_frame(code: str, frequency: int, normal: int = 2000) -> pl.DataFrame:
    """Каркас із `normal` унікальних кодів по одному рядку і одним кодом `frequency` разів."""
    rows = [profile_row(tender_id=f"n{i}", buyer_id=str(21_000_000 + i)) for i in range(normal)]
    rows += [profile_row(tender_id=f"s{i}", buyer_id=code) for i in range(frequency)]
    return profile_table(rows)


def test_placeholder_findings_when_candidate_frequent_and_checksum_fails_then_exclude(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    frame = _placeholder_frame("11111111", frequency=40)

    findings = profile_references(frame, resolver, cpv_map, classifier, placeholders).placeholders

    assert len(findings) == 1
    finding = findings[0]
    assert (finding.column, finding.code) == ("buyer_id", "11111111")
    assert finding.checksum_fails is True
    assert finding.anomalous_frequency is True
    assert finding.decision == "exclude"


def test_placeholder_findings_when_candidate_checksum_valid_then_kept(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    # VALID_COMPANY_CODE_1 - літерал-кандидат, але контрольна сума сходиться, тож заглушкою не визнається
    frame = _placeholder_frame(VALID_COMPANY_CODE_1, frequency=40)

    finding = next(
        f
        for f in profile_references(frame, resolver, cpv_map, classifier, placeholders).placeholders
        if f.code == VALID_COMPANY_CODE_1
    )

    assert finding.checksum_fails is False
    assert finding.anomalous_frequency is True
    assert finding.decision == "keep"


def test_placeholder_findings_when_candidate_rare_then_kept(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    frame = _placeholder_frame("22222222", frequency=1, normal=100)

    finding = next(
        f
        for f in profile_references(frame, resolver, cpv_map, classifier, placeholders).placeholders
        if f.code == "22222222"
    )

    assert finding.checksum_fails is True
    assert finding.anomalous_frequency is False
    assert finding.decision == "keep"


def test_placeholder_findings_when_code_is_not_a_candidate_then_no_finding(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    # 13131313 провалює контрольну суму і трапляється часто, але не збігається з жодним кандидатом
    frame = _placeholder_frame("13131313", frequency=40)

    findings = profile_references(frame, resolver, cpv_map, classifier, placeholders).placeholders

    assert all(f.code != "13131313" for f in findings)


def test_placeholder_findings_when_code_already_matches_exclude_rule_then_not_evaluated_as_candidate(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    # 00000000 підпадає і під ^0{8}$ (exclude), і під ^(\d)\1{7}$ (candidate);
    # правило exclude сильніше - у подвійний критерій код не входить
    frame = _placeholder_frame("00000000", frequency=40)

    report = profile_references(frame, resolver, cpv_map, classifier, placeholders)

    assert all(f.code != "00000000" for f in report.placeholders)
    assert "^0{8}$" in report.outright_exclude


def test_placeholder_findings_when_frequent_ten_digit_candidate_then_review_not_exclude(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    # 1111111111 - десятизначний кандидат: контрольної суми для РНОКПП немає,
    # тож подвійний критерій незастосовний, навіть за аномальної частоти
    rows = [profile_row(tender_id=f"n{i}", supplier_id=str(21_000_000 + i)) for i in range(2000)]
    rows += [profile_row(tender_id=f"s{i}", supplier_id="1111111111") for i in range(40)]

    finding = next(
        f
        for f in profile_references(profile_table(rows), resolver, cpv_map, classifier, placeholders).placeholders
        if f.code == "1111111111"
    )

    assert finding.checksum_applicable is False
    assert (finding.anomalous_frequency, finding.decision) == (True, "review")


def test_form_distribution_when_code_is_a_known_placeholder_then_bucketed_separately(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    rows = [profile_row(tender_id=f"z{i}", supplier_id="0000000000") for i in range(5)]
    rows += [profile_row(tender_id="ok", supplier_id="87654321")]

    forms = profile_references(profile_table(rows), resolver, cpv_map, classifier, placeholders).identifier_forms

    assert forms["supplier_id"]["placeholder"] == 5
    assert forms["supplier_id"]["natural_person"] == 0
    assert forms["supplier_id"]["legal_entity"] == 1


def test_below_band_when_regimes_compared_then_only_mandatory_vs_voluntary(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    rows = [
        # mandatory (01.01-27.02.2022): 2 з 3 під порогом 50 тис. -> 2/3
        profile_row(tender_id="m1", year=2022, month=1, tender_value=1_000_000),
        profile_row(tender_id="m2", year=2022, month=2, tender_value=2_000_000),
        profile_row(tender_id="m3", year=2022, month=1, tender_value=9_000_000),
        # deferred (28.02-18.10.2022): порогів немає за законом -> смуги не існує
        profile_row(tender_id="d1", year=2022, month=5, tender_value=1_000_000),
        # voluntary (від 19.10.2022): 1 з 4 під порогом -> 1/4
        profile_row(tender_id="v1", year=2022, month=11, tender_value=1_000_000),
        profile_row(tender_id="v2", year=2022, month=11, tender_value=8_000_000),
        profile_row(tender_id="v3", year=2022, month=12, tender_value=9_000_000),
        profile_row(tender_id="v4", year=2023, month=1, tender_value=10_000_000),
    ]

    band = _references(rows, resolver, cpv_map, classifier, placeholders).below_band

    deferred = next(p for p in band["periods"] if p["regime"] == "deferred")
    assert deferred["band_max_kop"] is None and "share_below_band" not in deferred
    comparison = band["mandatory_to_voluntary"]
    assert comparison["band_max_kop"] == 5_000_000
    assert comparison["share_below_mandatory"] == 2 / 3
    assert comparison["share_below_voluntary"] == 0.25
    assert comparison["drop"] == 2 / 3 - 0.25


def test_profile_references_as_metrics_when_built_then_numbers_are_numbers(
    resolver: ThresholdResolver,
    cpv_map: Mapping[str, str],
    classifier: IdentifierClassifier,
    placeholders: list[PlaceholderRule],
) -> None:
    metrics = _references(
        [profile_row(tender_id="a", year=2023, month=5)], resolver, cpv_map, classifier, placeholders
    ).as_metrics()

    assert isinstance(metrics["thresholds_coverage"]["salient"]["share"], float)
    assert metrics["thresholds_coverage"]["by_month"][0]["month"] == "2023-05"
    assert isinstance(metrics["cpv_unmapped_share"]["n"], int)
    assert metrics["placeholders"]["percentile"] == 0.999
