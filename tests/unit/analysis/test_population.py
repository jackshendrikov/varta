import math
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.domain.segments import Segment
from varta.services.analysis.population import (
    UNIT_ITEM,
    UNIT_PROCEDURE,
    Estimate,
    PopulationReport,
    estimate_population,
    load_census_counts,
    load_disclosure_bands,
    load_segment_map,
    render_markdown,
    stratified_proportion,
    stratified_ratio,
)
from varta.services.analysis.verification import wilson_interval
from varta.services.prozorro.sampling import read_regimes

_ROOT = Path(__file__).resolve().parents[3]
_SEGMENTS_CSV = _ROOT / "data" / "external" / "procurement_segments.csv"
_THRESHOLDS_CSV = _ROOT / "data" / "external" / "thresholds.csv"

_STRATA = ("stratum",)

_SEGMENT_HEADER = "procurement_method_type,segment,title_uk,note\n"


def _weights(**populations: int) -> pl.DataFrame:
    """Обсяги страт у каркасі."""
    return pl.DataFrame(
        {"stratum": list(populations), "population": list(populations.values())},
        schema={"stratum": pl.String, "population": pl.Int64},
    )


def _binary_sample(**strata: tuple[int, int]) -> pl.DataFrame:
    """Вибірка з однією булевою ознакою: на страту задається (обсяг, кількість успіхів)."""
    names: list[str] = []
    flags: list[bool] = []
    for name, (size, successes) in strata.items():
        names.extend([name] * size)
        flags.extend([True] * successes + [False] * (size - successes))
    return pl.DataFrame({"stratum": names, "hit": flags}, schema={"stratum": pl.String, "hit": pl.Boolean})


def _ratio_sample(rows: dict[str, list[tuple[int, int]]]) -> pl.DataFrame:
    """Вибірка для відношення: на страту задається список пар (чисельник, знаменник)."""
    names = [name for name, pairs in rows.items() for _ in pairs]
    numerators = [pair[0] for pairs in rows.values() for pair in pairs]
    denominators = [pair[1] for pairs in rows.values() for pair in pairs]
    return pl.DataFrame(
        {"stratum": names, "num": numerators, "den": denominators},
        schema={"stratum": pl.String, "num": pl.Int64, "den": pl.Int64},
    )


def _proportion(sample: pl.DataFrame, weights: pl.DataFrame, label: str = "тест") -> Estimate:
    return stratified_proportion(sample, weights, success="hit", label=label, unit=UNIT_PROCEDURE, strata=_STRATA)


def _ratio(sample: pl.DataFrame, weights: pl.DataFrame, label: str = "тест") -> Estimate:
    return stratified_ratio(
        sample, weights, numerator="num", denominator="den", label=label, unit=UNIT_PROCEDURE, strata=_STRATA
    )


# ── happy path ──────────────────────────────────────────────────────────────


def test_stratified_proportion_when_strata_weights_differ_from_sample_then_point_equals_true_share() -> None:
    # Arrange: сукупність 10 000 одиниць, істинна частка 1400/10000 = 0.14;
    # вибірка непропорційна (по 100 з кожної страти), тому незважена частка дала б 0.30
    weights = _weights(big=9000, small=1000)
    sample = _binary_sample(big=(100, 10), small=(100, 50))

    # Act
    result = _proportion(sample, weights)

    # Assert
    assert result.point == pytest.approx(0.14)
    assert result.ci_low < 0.14 < result.ci_high
    assert result.n == 200
    assert result.sample_numerator == 60
    assert result.population == 10_000
    assert result.strata == 2
    assert result.n_eff == pytest.approx(0.14 * 0.86 / (0.81 * 0.1 * 0.9 / 100 + 0.01 * 0.5 * 0.5 / 100))


def test_stratified_proportion_when_single_stratum_then_matches_plain_wilson() -> None:
    # Arrange
    weights = _weights(only=1000)
    sample = _binary_sample(only=(200, 50))

    # Act
    result = _proportion(sample, weights)

    # Assert: одна страта означає W = 1, тож ефективний обсяг збігається з сирим
    assert result.point == pytest.approx(0.25)
    assert result.n_eff == pytest.approx(200.0)
    assert (result.ci_low, result.ci_high) == pytest.approx(wilson_interval(50, 200))


def test_stratified_proportion_when_one_stratum_has_no_successes_then_effective_n_is_capped() -> None:
    # Arrange: страта без жодного успіху дає нульовий внесок у дисперсію,
    # тому необмежений n_eff (266.7) перевищує фактичні 200 спостережень
    weights = _weights(empty=5000, full=5000)
    sample = _binary_sample(empty=(100, 0), full=(100, 40))

    # Act
    result = _proportion(sample, weights)

    # Assert
    assert result.point == pytest.approx(0.20)
    assert 0.0 < result.ci_low < 0.20 < result.ci_high < 1.0
    assert result.n_eff_unbounded == pytest.approx(0.2 * 0.8 / (0.25 * 0.4 * 0.6 / 100))
    assert result.n_eff == pytest.approx(200.0)
    assert result.variance == "linearized_capped"


def test_stratified_proportion_when_every_stratum_is_mixed_then_variance_is_linearized() -> None:
    # Arrange
    weights = _weights(big=9000, small=1000)
    sample = _binary_sample(big=(100, 10), small=(100, 50))

    # Act
    result = _proportion(sample, weights)

    # Assert
    assert result.variance == "linearized"
    assert result.design_effect > 1.0


def test_stratified_ratio_when_sums_are_known_then_point_equals_weighted_ratio() -> None:
    # Arrange: Wₐ = 0.8, ūₐ = 500, v̄ₐ = 1000; W_b = 0.2, ū_b = 3000, v̄_b = 3000
    weights = _weights(a=8000, b=2000)
    sample = _ratio_sample({"a": [(0, 1000), (1000, 1000), (0, 1000), (1000, 1000)], "b": [(3000, 3000), (3000, 3000)]})

    # Act
    result = _ratio(sample, weights)

    # Assert: лінеаризована дисперсія обіцяє n_eff = 7.5 при шести спостереженнях,
    # але виграш стратифікації понад сирий обсяг не зараховується
    assert result.point == pytest.approx(1000 / 1400)
    assert result.n == 6
    assert result.n_eff_unbounded == pytest.approx(7.5)
    assert result.n_eff == pytest.approx(6.0)
    assert result.variance == "linearized_capped"
    assert 0.0 < result.ci_low < result.point < result.ci_high < 1.0


def test_stratified_ratio_when_denominator_is_one_per_row_then_point_equals_proportion() -> None:
    # Arrange
    weights = _weights(big=9000, small=1000)
    sample = _ratio_sample({"big": [(1, 1)] * 10 + [(0, 1)] * 90, "small": [(1, 1)] * 50 + [(0, 1)] * 50})

    # Act
    result = _ratio(sample, weights)

    # Assert
    assert result.point == pytest.approx(0.14)


def test_stratified_ratio_when_numerator_equals_denominator_then_point_is_one() -> None:
    # Arrange
    weights = _weights(a=9000, b=1000)
    sample = _ratio_sample({"a": [(5, 5), (3, 3)], "b": [(7, 7), (2, 2)]})

    # Act
    result = _ratio(sample, weights)

    # Assert: залишки тотожно нульові, тому дисперсія вироджена й ефективний обсяг береться з ваг
    assert result.point == pytest.approx(1.0)
    assert result.ci_high == pytest.approx(1.0)
    assert 0.0 < result.ci_low < 1.0
    assert result.variance == "design_weights"
    assert result.n_eff == pytest.approx(1.0 / (0.81 / 2 + 0.01 / 2))


# Повний поділ за docs/PROJECT_SUMMARY.md §4.10; звіряється з реальним довідником, а не з 4 рядками
_SEGMENT_SPEC: dict[str, Segment] = {
    "reporting": Segment.A,
    "negotiation": Segment.A,
    "negotiation.quick": Segment.A,
    "belowThreshold": Segment.B,
    "priceQuotation": Segment.B,
    "competitiveOrdering": Segment.B,
    "requestForProposal": Segment.B,
    "simple.defense": Segment.B,
    "aboveThreshold": Segment.C,
    "aboveThresholdUA": Segment.C,
    "aboveThresholdEU": Segment.C,
    "aboveThresholdUA.defense": Segment.C,
    "esco": Segment.C,
    "closeFrameworkAgreementUA": Segment.C,
    "closeFrameworkAgreementSelectionUA": Segment.C,
    "competitiveDialogueUA": Segment.C,
    "competitiveDialogueEU": Segment.C,
    "competitiveDialogueUA.stage2": Segment.C,
    "complexAsset.arma": Segment.X,
}


def test_stratified_ratio_when_domain_covers_part_of_frame_then_metadata_describes_footprint() -> None:
    # Arrange: 3 страти в каркасі, знаменник ненульовий лише у двох із них
    weights = _weights(a=6000, b=3000, c=1000)
    sample = _ratio_sample({"a": [(1, 1), (0, 1)], "b": [(1, 1)], "c": [(0, 0), (0, 0)]})

    # Act
    result = _ratio(sample, weights)

    # Assert: метадані описують футпринт (страти a, b), а не весь каркас із трьох страт
    assert result.strata == 2
    assert result.population == 9000
    assert result.min_stratum_n == 1
    assert result.n == 3
    # Відношення зважується з усіх страт каркаса (covered = 10000): Wₐ·0.5 + W_b·1 ділити на Wₐ·1 + W_b·1
    assert result.point == pytest.approx((0.6 * 0.5 + 0.3 * 1.0) / (0.6 * 1.0 + 0.3 * 1.0))


def test_stratified_ratio_when_domain_is_sparse_in_a_stratum_then_effective_n_uses_domain_weight() -> None:
    # Arrange: страта `a` велика (N = 30000), але до домену потрапив 1 рядок із 30; `b` мала й уся в домені
    weights = _weights(a=30000, b=5000)
    sample = _ratio_sample({"a": [(3, 3), *([(0, 0)] * 29)], "b": [(2, 2)] * 5})

    # Act
    result = _ratio(sample, weights)

    # Assert: обсяг домену Ñ = N_h·n_hd/n_h = 30000·1/30 + 5000 = 6000, не Σ N_h = 35000;
    # кішівський ефективний обсяг рахується з тих самих доменних ваг, тому не падає до 1.35
    assert result.point == pytest.approx(1.0)
    assert result.variance == "design_weights"
    assert result.strata == 2
    assert result.min_stratum_n == 1
    assert result.population == 6000
    assert result.n == 6
    assert result.n_eff == pytest.approx(6.0)
    assert result.design_effect == pytest.approx(1.0)


def test_load_segment_map_when_reference_table_then_matches_project_summary_4_10() -> None:
    # Act
    result = load_segment_map(_SEGMENTS_CSV)

    # Assert: будь-яка правка procurement_segments.csv, що розходиться з §4.10, валить тест
    assert result.mapping == _SEGMENT_SPEC


def test_load_disclosure_bands_when_reference_table_then_bands_follow_chronology() -> None:
    # Act
    result = load_disclosure_bands(_THRESHOLDS_CSV)

    # Assert
    assert [band.below for band in result] == ["mandatory", "deferred", "deferred", "voluntary", "voluntary"]
    assert [band.limit_kop for band in result] == [5_000_000, None, 5_000_000, 5_000_000, 5_000_000]


def test_estimate_population_when_synthetic_sample_then_groups_are_filled() -> None:
    # Arrange
    frame, api, items = _synthetic_dataset()
    segments = load_segment_map(_SEGMENTS_CSV)
    census = {"reporting": 700, "aboveThreshold": 300}

    # Act
    report = estimate_population(
        frame=frame,
        api=api,
        items=items,
        segment_map=segments,
        regimes=read_regimes(_THRESHOLDS_CSV),
        bands=load_disclosure_bands(_THRESHOLDS_CSV),
        census=census,
    )

    # Assert
    assert report.design.strata == 2
    assert report.design.frame_population == 6
    assert report.design.sample_procedures == 4
    assert {check.method_type for check in report.method_types} == {"reporting", "aboveThreshold"}
    assert all(0.0 <= check.estimate.point <= 1.0 for check in report.method_types)
    assert {domain.domain for domain in report.domains} >= {"all_periods", "mandatory"}
    assert {estimate.unit for estimate in report.completeness} == {UNIT_ITEM, UNIT_PROCEDURE}


def test_as_metrics_when_report_built_then_every_number_is_numeric() -> None:
    # Arrange
    report = _synthetic_report()

    # Act
    metrics = report.as_metrics()

    # Assert: у reports/metrics числа мають лишатися числами, а не рядками
    estimate = metrics["method_type_distribution"]["types"][0]
    assert isinstance(estimate["point"], float)
    assert isinstance(estimate["n"], int)
    assert metrics["method_type_distribution"]["role"] == "cross_check_vs_census"
    assert metrics["segments"]["regime_date_field"] == "date_created"
    assert len(metrics["completeness"]) == 4


def test_as_table_when_report_built_then_every_estimate_has_a_row() -> None:
    # Arrange
    report = _synthetic_report()
    expected = (
        len(report.method_types)
        + sum(len(domain.by_count) + len(domain.by_value) + 1 for domain in report.domains)
        + len(report.completeness)
    )

    # Act
    table = report.as_table()

    # Assert
    assert table.height == expected
    assert set(table.columns) >= {"group", "label", "point_pct", "ci_low_pct", "ci_high_pct", "n_eff", "variance"}


def test_render_markdown_when_report_built_then_sections_and_notes_present() -> None:
    # Arrange
    report = _synthetic_report()

    # Act
    text = render_markdown(report)

    # Assert
    assert "## Розподіл `procurementMethodType` - перехресна перевірка перепису" in text
    assert "## Сегменти A / B / C за режимами розкриття" in text
    assert "## Заповненість полів первинного джерела" in text
    assert "Перепис у ДІ" in text
    assert "causeDetails" in text


# ── негативні ───────────────────────────────────────────────────────────────


def test_estimate_population_when_method_type_outside_reference_then_schema_error() -> None:
    # Arrange
    frame, api, items = _synthetic_dataset()
    api = api.with_columns(pl.lit("openTenderXX").alias("procurement_method_type"))
    segments = load_segment_map(_SEGMENTS_CSV)

    # Act / Assert
    with pytest.raises(SchemaError, match="openTenderXX"):
        estimate_population(
            frame=frame,
            api=api,
            items=items,
            segment_map=segments,
            regimes=read_regimes(_THRESHOLDS_CSV),
            bands=load_disclosure_bands(_THRESHOLDS_CSV),
            census={},
        )


def test_load_segment_map_when_segment_letter_unknown_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "procurement_segments.csv"
    path.write_text(_SEGMENT_HEADER + "reporting,D,Звіт,примітка\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="D"):
        load_segment_map(path)


def test_load_segment_map_when_method_type_duplicated_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "procurement_segments.csv"
    path.write_text(_SEGMENT_HEADER + "reporting,A,Звіт,-\nreporting,B,Звіт,-\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="reporting"):
        load_segment_map(path)


def test_stratified_proportion_when_sample_stratum_absent_from_frame_then_schema_error() -> None:
    # Arrange
    weights = _weights(known=1000)
    sample = _binary_sample(known=(50, 5), stray=(50, 5))

    # Act / Assert
    with pytest.raises(SchemaError, match="stray"):
        _proportion(sample, weights)


def test_stratified_ratio_when_denominator_sums_to_zero_then_schema_error() -> None:
    # Arrange
    weights = _weights(a=1000)
    sample = _ratio_sample({"a": [(0, 0), (0, 0)]})

    # Act / Assert
    with pytest.raises(SchemaError, match="знаменник"):
        _ratio(sample, weights)


def test_load_census_counts_when_years_absent_from_metrics_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "feed_census.json"
    path.write_text('{"distribution_by_year": {"2019": {"reporting": 5}}}', encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="2022"):
        load_census_counts(path, (2022, 2023))


# ── граничні ────────────────────────────────────────────────────────────────


def test_stratified_proportion_when_share_is_tiny_then_bounds_stay_inside_unit_interval() -> None:
    # Arrange: 2 успіхи на 2000 спостережень у страті вагою 0.99
    weights = _weights(bulk=990_000, tail=10_000)
    sample = _binary_sample(bulk=(2000, 2), tail=(500, 0))

    # Act
    result = _proportion(sample, weights)

    # Assert: негативний контроль - нормальне наближення на цій частці виходить за нуль
    normal_low = result.point - 1.96 * math.sqrt(result.point * (1 - result.point) / result.n_eff)
    assert normal_low < 0.0
    assert 0.0 < result.ci_low < result.point < result.ci_high < 1.0


def test_stratified_proportion_when_no_successes_anywhere_then_lower_bound_is_zero() -> None:
    # Arrange
    weights = _weights(big=9000, small=1000)
    sample = _binary_sample(big=(100, 0), small=(100, 0))

    # Act
    result = _proportion(sample, weights)

    # Assert
    assert result.point == 0.0
    assert result.ci_low == 0.0
    assert 0.0 < result.ci_high < 1.0
    assert result.variance == "design_weights"
    assert result.n_eff == pytest.approx(1.0 / (0.81 / 100 + 0.01 / 100))


# ── синтетичні дані для estimate_population ─────────────────────────────────


def _synthetic_report() -> PopulationReport:
    """Звіт на синтетичному наборі - спільна підготовка для перевірки артефактів."""
    frame, api, items = _synthetic_dataset()
    return estimate_population(
        frame=frame,
        api=api,
        items=items,
        segment_map=load_segment_map(_SEGMENTS_CSV),
        regimes=read_regimes(_THRESHOLDS_CSV),
        bands=load_disclosure_bands(_THRESHOLDS_CSV),
        census={"reporting": 700, "aboveThreshold": 300},
    )


def _synthetic_dataset() -> tuple[pl.LazyFrame, pl.DataFrame, pl.DataFrame]:
    """Каркас на 6 процедур у двох цінових страт 2023 року й вибірка на 4 з них."""
    values = [1_000_000, 1_000_000, 1_000_000, 6_000_000, 6_000_000, 6_000_000]
    frame_schema: dict[str, Any] = {
        "id": pl.String,
        "year": pl.Int64,
        "procurement_method": pl.String,
        "tender_value": pl.Int64,
        "currency": pl.String,
        "published_date": pl.Datetime("us", "Europe/Kyiv"),
    }
    frame = pl.DataFrame(
        {
            "id": [f"t{index}" for index in range(6)],
            "year": [2023] * 6,
            "procurement_method": ["limited"] * 6,
            "tender_value": values,
            "currency": ["UAH"] * 6,
            "published_date": [datetime(2023, 5, 1, 12, 0, tzinfo=UTC)] * 6,
        },
        schema=frame_schema,
    )
    api = pl.DataFrame(
        {
            "id": ["t0", "t1", "t3", "t4"],
            "procurement_method_type": ["reporting", "reporting", "aboveThreshold", "reporting"],
            "value_amount_kop": [1_000_000, 1_000_000, 6_000_000, 6_000_000],
            "date_created": [datetime(2023, 5, 1, 9, 0, tzinfo=UTC)] * 4,
            "cause_code": ["1", None, None, None],
        },
        schema={
            "id": pl.String,
            "procurement_method_type": pl.String,
            "value_amount_kop": pl.Int64,
            "date_created": pl.Datetime("us", "Europe/Kyiv"),
            "cause_code": pl.String,
        },
    )
    items = pl.DataFrame(
        {
            "id": ["t0", "t1", "t1", "t3", "t4"],
            "quantity": [Decimal("1"), Decimal("2"), Decimal("3"), Decimal("4"), None],
            "unit_code": ["H87", "H87", None, "H87", "H87"],
            "unit_value_amount_kop": [100, None, None, 300, None],
        },
        schema={
            "id": pl.String,
            "quantity": pl.Decimal(38, 10),
            "unit_code": pl.String,
            "unit_value_amount_kop": pl.Int64,
        },
    )
    return frame.lazy(), api, items
