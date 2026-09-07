import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from varta.core.config import PipelineSettings
from varta.core.exceptions import IngestError, SchemaError
from varta.services.prozorro import sampling
from varta.services.prozorro.crawler import read_plan
from varta.services.prozorro.sampling import (
    MIN_STRATUM_SIZE,
    PRIOR_NONCOMPETITIVE_SHARE,
    WORST_CASE_SHARE,
    Z_95,
    SamplingPlan,
    build_verification_plan,
    required_sample_size,
)

_ROOT = Path(__file__).resolve().parents[3]
_FIXTURES = _ROOT / "tests" / "fixtures"
_THRESHOLDS = _ROOT / "data" / "external" / "thresholds.csv"
_COLUMNS = ["tender_id", "year", "procurement_method", "tender_value", "currency", "published_date"]
_HEADER = ",".join(_COLUMNS)

# Усі поля рядками: CSV лишається текстом, а суми в тестових даних не проходять через float
Row = tuple[str, str, str, str, str, str]

# Контрольні суми навколо кожної з меж 50 000 / 100 000 / 200 000 / 1 500 000 грн
_EDGE_VALUES = ("49999.99", "50000.00", "99999.99", "100000.00", "199999.99", "200000.00", "1499999.99", "1500000.00")


def _pipeline(**overrides: object) -> PipelineSettings:
    values: dict[str, object] = {
        "verification_sample_size": 2000,
        "verification_margin_of_error": 0.003,
        "pipeline_seed": 42,
        "pii_hash_pepper": "test-pepper",
        "copy_batch_size": 100000,
        "pipeline_train_start": date(2022, 10, 19),
        "pipeline_train_end": date(2024, 12, 31),
        "pipeline_test_year": 2025,
    }
    values.update(overrides)
    return PipelineSettings(**values)  # type: ignore[arg-type]


def _fixture_frame() -> list[Path]:
    return sorted(_FIXTURES.glob("sample_tenders_*.csv"))


def _write_frame(path: Path, rows: Sequence[Row]) -> list[Path]:
    lines = [_HEADER, *(",".join(row) for row in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [path]


def _rows(
    prefix: str, count: int, *, year: int, method: str, value: str, currency: str = "UAH", published: str | None = None
) -> list[Row]:
    day = published if published is not None else f"{year}-05-05"
    return [
        (f"{prefix}{index:06d}", str(year), method, value, currency, f"{day}T10:00:00+03:00") for index in range(count)
    ]


def _dated_rows(values: Sequence[str], published: str, *, method: str = "limited") -> list[Row]:
    return [
        (f"t{index:06d}", published[:4], method, value, "UAH", f"{published}T10:00:00+03:00")
        for index, value in enumerate(values)
    ]


def _build(
    frame: Sequence[Path], tmp_path: Path, suffix: str = "", thresholds: Path | None = None, **overrides: object
) -> tuple[Path, Path, SamplingPlan]:
    plan_path = tmp_path / f"plan{suffix}.jsonl"
    design_path = tmp_path / f"design{suffix}.md"
    reference = thresholds if thresholds is not None else _THRESHOLDS
    plan = build_verification_plan(frame, reference, _pipeline(**overrides), plan_path, design_path)
    return plan_path, design_path, plan


def _populations(plan: SamplingPlan) -> dict[str, int]:
    return {stratum.price_bin: stratum.population for stratum in plan.strata}


def _kopiykas(tmp_path: Path, values: Sequence[str]) -> list[int | None]:
    path = tmp_path / "kopiykas.csv"
    path.write_text("tender_value\n" + "\n".join(values) + "\n", encoding="utf-8")
    frame = pl.read_csv(
        path, schema_overrides={"tender_value": sampling._FRAME_SCHEMA["tender_value"]}, infer_schema_length=0
    )
    return list(frame.select(sampling._value_kopiykas())["value_kop"].to_list())


def test_required_sample_size_when_prior_share_and_default_margin_then_matches_project_summary() -> None:
    # Arrange
    margin = 0.003

    # Act
    size = required_sample_size(margin, Z_95, PRIOR_NONCOMPETITIVE_SHARE)

    # Assert
    assert size == 34959


def test_required_sample_size_when_worst_case_share_then_exceeds_prior_estimate() -> None:
    # Arrange
    margin = 0.003

    # Act
    worst_case = required_sample_size(margin, Z_95, WORST_CASE_SHARE)
    prior = required_sample_size(margin, Z_95, PRIOR_NONCOMPETITIVE_SHARE)

    # Assert
    assert worst_case == 106712
    assert worst_case > prior


def test_required_sample_size_when_margin_halved_then_size_quadruples() -> None:
    # Arrange
    margin = 0.006

    # Act
    coarse = required_sample_size(margin, Z_95, WORST_CASE_SHARE)
    fine = required_sample_size(margin / 2, Z_95, WORST_CASE_SHARE)

    # Assert
    assert coarse == 26678
    assert fine == 4 * coarse


@pytest.mark.parametrize(
    ("margin", "z", "p"), [(0.0, 1.96, 0.5), (-0.003, 1.96, 0.5), (0.003, 0.0, 0.5), (0.003, 1.96, 1.5)]
)
def test_required_sample_size_when_argument_is_out_of_range_then_value_error(margin: float, z: float, p: float) -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="required_sample_size"):
        required_sample_size(margin, z, p)


def test_build_verification_plan_when_frame_is_fixtures_then_allocation_sums_to_requested_size(tmp_path: Path) -> None:
    # Arrange
    frame = _fixture_frame()

    # Act
    plan_path, _, plan = _build(frame, tmp_path)

    # Assert
    assert plan.frame_rows == 8000
    assert sum(stratum.allocated for stratum in plan.strata) == 2000
    assert len(plan.tender_ids) == 2000
    assert len(read_plan(plan_path)) == 2000


def test_build_verification_plan_when_frame_is_fixtures_then_strata_cover_whole_frame(tmp_path: Path) -> None:
    # Arrange
    frame = _fixture_frame()

    # Act
    _, _, plan = _build(frame, tmp_path)

    # Assert
    assert sum(stratum.population for stratum in plan.strata) == plan.frame_rows
    assert all(stratum.allocated <= stratum.population for stratum in plan.strata)
    assert len({(s.year, s.procurement_method, s.price_bin) for s in plan.strata}) == len(plan.strata)


def test_build_verification_plan_when_plan_written_then_lines_are_unique_and_readable_by_crawler(
    tmp_path: Path,
) -> None:
    # Arrange
    frame = _fixture_frame()

    # Act
    plan_path, _, plan = _build(frame, tmp_path)
    lines = plan_path.read_text(encoding="utf-8").splitlines()

    # Assert
    assert [json.loads(line)["tender_id"] for line in lines] == list(plan.tender_ids)
    assert len(set(plan.tender_ids)) == len(plan.tender_ids)
    assert read_plan(plan_path) == list(plan.tender_ids)


def test_build_verification_plan_when_seed_unchanged_then_plan_bytes_are_identical(tmp_path: Path) -> None:
    # Arrange
    frame = _fixture_frame()

    # Act
    first_path, _, _ = _build(frame, tmp_path, suffix="_a")
    second_path, _, _ = _build(frame, tmp_path, suffix="_b")

    # Assert
    assert first_path.read_bytes() == second_path.read_bytes()


def test_build_verification_plan_when_frame_is_copied_to_another_directory_then_plan_bytes_are_identical(
    tmp_path: Path,
) -> None:
    # Arrange
    directories = [tmp_path / "first", tmp_path / "second"]
    for directory in directories:
        directory.mkdir()
        for source in _fixture_frame():
            (directory / source.name).write_bytes(source.read_bytes())

    # Act
    plans = [
        build_verification_plan(
            sorted(directory.glob("sample_tenders_*.csv")),
            Path(str(_THRESHOLDS)),
            _pipeline(),
            directory / "plan.jsonl",
            directory / "design.md",
        )
        for directory in directories
    ]

    # Assert
    assert plans[0].tender_ids == plans[1].tender_ids
    assert (directories[0] / "plan.jsonl").read_bytes() == (directories[1] / "plan.jsonl").read_bytes()


def test_build_verification_plan_when_seed_differs_then_selection_differs(tmp_path: Path) -> None:
    # Arrange
    frame = _fixture_frame()

    # Act
    _, _, first = _build(frame, tmp_path, suffix="_a")
    _, _, second = _build(frame, tmp_path, suffix="_b", pipeline_seed=1337)

    # Assert
    assert set(first.tender_ids) != set(second.tender_ids)
    assert len(first.tender_ids) == len(second.tender_ids)


def test_build_verification_plan_when_report_written_then_every_stratum_has_a_row(tmp_path: Path) -> None:
    # Arrange
    frame = _fixture_frame()

    # Act
    _, design_path, plan = _build(frame, tmp_path)
    report = design_path.read_text(encoding="utf-8")

    # Assert
    for stratum in plan.strata:
        assert f"| {stratum.year} | {stratum.procurement_method} | {stratum.price_bin} |" in report
    assert "34959" in report
    assert "106712" in report


def test_build_verification_plan_when_report_written_then_price_bins_cite_the_reference(tmp_path: Path) -> None:
    # Arrange
    frame = _fixture_frame()

    # Act
    _, design_path, _ = _build(frame, tmp_path)
    report = design_path.read_text(encoding="utf-8")

    # Assert
    assert "thresholds.csv" in report
    assert "| 2022-01-01 – 2022-02-27 | 50000 · 200000 · 1500000 |" in report
    assert "| 2022-02-28 – 2022-06-28 | немає |" in report
    assert "| 2022-10-19 – 2026-08-31 | 50000 · 100000 · 200000 · 1500000 |" in report


def test_build_verification_plan_when_report_written_then_price_bins_warn_about_merged_disclosure(
    tmp_path: Path,
) -> None:
    # Arrange
    frame = _fixture_frame()

    # Act
    _, design_path, _ = _build(frame, tmp_path)
    report = design_path.read_text(encoding="utf-8")

    # Assert
    assert "disclosure" in report
    assert "резолвується окремо" in report


def test_build_verification_plan_when_requested_size_is_not_derived_from_margin_then_report_states_no_derivation(
    tmp_path: Path,
) -> None:
    # Arrange
    frame = _fixture_frame()

    # Act
    _, design_path, plan = _build(frame, tmp_path, verification_sample_size=2000)
    report = design_path.read_text(encoding="utf-8")

    # Assert
    assert plan.requested_size != required_sample_size(0.003, Z_95, PRIOR_NONCOMPETITIVE_SHARE)
    assert "Заявлений обсяг обчислено при" not in report
    assert f"`VERIFICATION_SAMPLE_SIZE` = {plan.requested_size} задається конфігурацією" in report


@pytest.mark.parametrize(
    ("published", "expected"),
    [
        ("2022-01-15", {"<50k": 1, "50k–200k": 4, "200k–1.5M": 2, "≥1.5M": 1}),
        ("2022-04-01", {"без порогів": 8}),
        ("2022-08-01", {"<50k": 1, "≥50k": 7}),
        ("2023-05-05", {"<50k": 1, "50k–100k": 2, "100k–200k": 2, "200k–1.5M": 2, "≥1.5M": 1}),
        ("2026-10-01", {"<50k": 1, "50k–200k": 4, "200k–1.5M": 2, "≥1.5M": 1}),
    ],
)
def test_build_verification_plan_when_period_changes_then_price_bins_follow_the_reference(
    tmp_path: Path, published: str, expected: dict[str, int]
) -> None:
    # Arrange
    frame = _write_frame(tmp_path / f"{published}.csv", _dated_rows(_EDGE_VALUES, published))

    # Act
    _, _, plan = _build(frame, tmp_path, verification_sample_size=100)

    # Assert
    assert _populations(plan) == expected


@pytest.mark.parametrize(
    ("published", "expected"),
    [
        ("2022-02-27", "50k–200k"),
        ("2022-02-28", "без порогів"),
        ("2022-06-28", "без порогів"),
        ("2022-06-29", "≥50k"),
        ("2022-10-18", "≥50k"),
        ("2022-10-19", "100k–200k"),
        ("2026-08-31", "100k–200k"),
        ("2026-09-01", "50k–200k"),
    ],
)
def test_build_verification_plan_when_date_is_on_a_period_boundary_then_bin_belongs_to_that_period(
    tmp_path: Path, published: str, expected: str
) -> None:
    # Arrange
    frame = _write_frame(tmp_path / f"{published}.csv", _dated_rows(("120000.00",), published))

    # Act
    _, _, plan = _build(frame, tmp_path, verification_sample_size=10)

    # Assert
    assert [stratum.price_bin for stratum in plan.strata] == [expected]


def test_build_verification_plan_when_same_year_holds_two_periods_then_bins_merge_only_on_equal_edges(
    tmp_path: Path,
) -> None:
    """Страта визначається межею й підписом інтервалу: 120k розводить періоди, 30k зводить їх в одну страту.

    Нижні смуги 2022-01-15 (`disclosure = mandatory`) і 2022-11-15 (`disclosure = voluntary`) навмисно
    зливаються - режим розкриття у ключ страти не входить.
    """
    # Arrange
    rows = _rows("before", 40, year=2022, method="limited", value="120000.00", published="2022-01-15")
    rows += _rows("after", 40, year=2022, method="limited", value="120000.00", published="2022-11-15")
    rows += _rows("low_mandatory", 25, year=2022, method="limited", value="30000.00", published="2022-01-15")
    rows += _rows("low_voluntary", 15, year=2022, method="limited", value="30000.00", published="2022-11-15")
    frame = _write_frame(tmp_path / "two_periods.csv", rows)

    # Act
    _, _, plan = _build(frame, tmp_path, verification_sample_size=120)

    # Assert
    assert _populations(plan) == {"50k–200k": 40, "100k–200k": 40, "<50k": 40}
    assert len(plan.strata) == 3


def test_build_verification_plan_when_currencies_are_mixed_then_only_uah_reaches_strata(tmp_path: Path) -> None:
    # Arrange
    rows = _rows("uah", 90, year=2023, method="limited", value="10000.00")
    rows += _rows("usd", 10, year=2023, method="limited", value="10000.00", currency="USD")
    frame = _write_frame(tmp_path / "mixed.csv", rows)

    # Act
    _, design_path, plan = _build(frame, tmp_path, verification_sample_size=50)

    # Assert
    assert plan.source_rows == 100
    assert plan.frame_rows == 90
    assert plan.excluded_non_uah == 10
    assert plan.non_uah_share == pytest.approx(10.0)
    assert all(tender_id.startswith("uah") for tender_id in plan.tender_ids)
    assert "10.00 %" in design_path.read_text(encoding="utf-8")


def test_build_verification_plan_when_value_is_not_positive_then_row_leaves_the_frame(tmp_path: Path) -> None:
    # Arrange
    rows = _rows("ok", 80, year=2023, method="limited", value="10000.00")
    rows += _rows("zero", 10, year=2023, method="limited", value="0.00")
    rows += _rows("neg", 10, year=2023, method="limited", value="-500.00")
    frame = _write_frame(tmp_path / "values.csv", rows)

    # Act
    _, _, plan = _build(frame, tmp_path, verification_sample_size=40)

    # Assert
    assert plan.frame_rows == 80
    assert plan.excluded_invalid_value == 20
    assert all(tender_id.startswith("ok") for tender_id in plan.tender_ids)


def test_build_verification_plan_when_tender_id_repeats_then_frame_keeps_one_row(tmp_path: Path) -> None:
    # Arrange
    rows = _rows("dup", 40, year=2023, method="limited", value="10000.00")
    frame = _write_frame(tmp_path / "duplicates.csv", [*rows, *rows[:10]])

    # Act
    plan_path, _, plan = _build(frame, tmp_path, verification_sample_size=100)

    # Assert
    assert plan.source_rows == 50
    assert plan.excluded_duplicate_id == 10
    assert plan.frame_rows == 40
    assert len(plan.tender_ids) == 40
    assert len(read_plan(plan_path)) == len(plan.tender_ids)


def test_build_verification_plan_when_published_date_precedes_the_reference_then_row_leaves_the_frame(
    tmp_path: Path,
) -> None:
    # Arrange
    rows = _rows("ok", 40, year=2023, method="limited", value="10000.00")
    rows += _rows("old", 5, year=2021, method="limited", value="10000.00", published="2021-12-31")
    frame = _write_frame(tmp_path / "old.csv", rows)

    # Act
    _, design_path, plan = _build(frame, tmp_path, verification_sample_size=100)

    # Assert
    assert plan.excluded_unknown_period == 5
    assert plan.frame_rows == 40
    assert all(tender_id.startswith("ok") for tender_id in plan.tender_ids)
    assert "дата поза довідником порогів" in design_path.read_text(encoding="utf-8").lower()


def test_build_verification_plan_when_published_date_is_empty_then_row_leaves_the_frame(tmp_path: Path) -> None:
    # Arrange
    rows = _rows("ok", 40, year=2023, method="limited", value="10000.00")
    rows += [("blank000001", "2023", "limited", "10000.00", "UAH", "")]
    frame = _write_frame(tmp_path / "blank_date.csv", rows)

    # Act
    _, _, plan = _build(frame, tmp_path, verification_sample_size=100)

    # Assert
    assert plan.excluded_unknown_period == 1
    assert plan.frame_rows == 40


def test_build_verification_plan_when_procurement_method_is_empty_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    rows = _rows("ok", 40, year=2023, method="limited", value="10000.00")
    rows += [("gap000001", "2023", "", "10000.00", "UAH", "2023-05-05T10:00:00+03:00")]
    frame = _write_frame(tmp_path / "no_method.csv", rows)

    # Act / Assert
    with pytest.raises(SchemaError, match="procurement_method"):
        _build(frame, tmp_path, verification_sample_size=100)


def test_build_verification_plan_when_year_is_empty_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    rows = _rows("ok", 40, year=2023, method="limited", value="10000.00")
    rows += [("gap000001", "", "limited", "10000.00", "UAH", "2023-05-05T10:00:00+03:00")]
    frame = _write_frame(tmp_path / "no_year.csv", rows)

    # Act / Assert
    with pytest.raises(SchemaError, match="year"):
        _build(frame, tmp_path, verification_sample_size=100)


def test_build_verification_plan_when_year_is_not_an_integer_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    rows = _rows("ok", 40, year=2023, method="limited", value="10000.00")
    rows += [("bad000001", "2023.0", "limited", "10000.00", "UAH", "2023-05-05T10:00:00+03:00")]
    frame = _write_frame(tmp_path / "bad_year.csv", rows)

    # Act / Assert
    with pytest.raises(SchemaError, match="year"):
        _build(frame, tmp_path, verification_sample_size=100)


def test_build_verification_plan_when_tender_value_is_not_a_number_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    rows = _rows("ok", 40, year=2023, method="limited", value="10000.00")
    rows += [("bad000001", "2023", "limited", "1 234.56", "UAH", "2023-05-05T10:00:00+03:00")]
    frame = _write_frame(tmp_path / "bad_value.csv", rows)

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_value"):
        _build(frame, tmp_path, verification_sample_size=100)


@pytest.mark.parametrize("value", ["10000000000000000000.00", "1000000000000000000000000000000.00"])
def test_build_verification_plan_when_tender_value_exceeds_the_kopiyka_range_then_schema_error(
    tmp_path: Path, value: str
) -> None:
    # Arrange
    rows = _rows("ok", 40, year=2023, method="limited", value="10000.00")
    rows += [("huge000001", "2023", "limited", value, "UAH", "2023-05-05T10:00:00+03:00")]
    frame = _write_frame(tmp_path / "huge_value.csv", rows)

    # Act / Assert
    with pytest.raises(SchemaError, match="вартість"):
        _build(frame, tmp_path, verification_sample_size=100)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0.01", 1),
        ("10000.00", 1_000_000),
        ("49999.99", 4_999_999),
        ("1099.994", 109_999),
        ("1099.995", 110_000),
        ("17847.899999", 1_784_790),
        ("1500000", 150_000_000),
    ],
)
def test_value_kopiykas_when_value_carries_excess_precision_then_result_is_exact_decimal(
    tmp_path: Path, value: str, expected: int
) -> None:
    # Arrange / Act
    kopiykas = _kopiykas(tmp_path, [value])

    # Assert
    assert kopiykas == [expected]


def test_value_kopiykas_when_value_is_empty_then_result_is_null(tmp_path: Path) -> None:
    # Arrange / Act
    kopiykas = _kopiykas(tmp_path, [""])

    # Assert
    assert kopiykas == [None]


@pytest.mark.parametrize(("value", "expected"), [("1099.994", "<1.1k"), ("1099.995", "≥1.1k")])
def test_build_verification_plan_when_value_is_half_a_kopiyka_from_the_edge_then_bin_follows_exact_decimal(
    tmp_path: Path, value: str, expected: str
) -> None:
    # Arrange
    reference = tmp_path / "thresholds.csv"
    reference.write_text("valid_from,valid_to,buyer_kind,threshold_uah\n2023-01-01,,general,1100\n", encoding="utf-8")
    frame = _write_frame(tmp_path / "half_kopiyka.csv", _rows("edge", 40, year=2023, method="limited", value=value))

    # Act
    _, _, plan = _build(frame, tmp_path, thresholds=reference, verification_sample_size=40)

    # Assert
    assert _populations(plan) == {expected: 40}


def test_build_verification_plan_when_frame_file_is_absent_then_ingest_error(tmp_path: Path) -> None:
    # Arrange
    frame = [tmp_path / "absent.csv"]

    # Act / Assert
    with pytest.raises(IngestError):
        _build(frame, tmp_path)


def test_build_verification_plan_when_frame_has_header_only_then_ingest_error(tmp_path: Path) -> None:
    # Arrange
    frame = _write_frame(tmp_path / "empty.csv", [])

    # Act / Assert
    with pytest.raises(IngestError):
        _build(frame, tmp_path)


def test_build_verification_plan_when_frame_file_is_byte_empty_then_ingest_error(tmp_path: Path) -> None:
    # Arrange
    frame = tmp_path / "blank.csv"
    frame.write_text("", encoding="utf-8")

    # Act / Assert
    with pytest.raises(IngestError):
        _build([frame], tmp_path)


def test_build_verification_plan_when_no_frame_file_is_given_then_ingest_error(tmp_path: Path) -> None:
    # Arrange
    frame: list[Path] = []

    # Act / Assert
    with pytest.raises(IngestError):
        _build(frame, tmp_path)


def test_build_verification_plan_when_every_row_is_foreign_currency_then_ingest_error(tmp_path: Path) -> None:
    # Arrange
    rows = _rows("eur", 50, year=2023, method="limited", value="10000.00", currency="EUR")
    frame = _write_frame(tmp_path / "foreign.csv", rows)

    # Act / Assert
    with pytest.raises(IngestError):
        _build(frame, tmp_path)


def test_build_verification_plan_when_required_column_is_missing_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    narrow = tmp_path / "narrow.csv"
    narrow.write_text("tender_id,year,procurement_method,tender_value\nabc,2023,limited,10000\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError):
        _build([narrow], tmp_path)


def test_build_verification_plan_when_thresholds_reference_is_absent_then_ingest_error(tmp_path: Path) -> None:
    # Arrange
    frame = _write_frame(tmp_path / "ok.csv", _rows("ok", 40, year=2023, method="limited", value="10000.00"))

    # Act / Assert
    with pytest.raises(IngestError):
        _build(frame, tmp_path, thresholds=tmp_path / "absent.csv")


def test_build_verification_plan_when_thresholds_reference_lacks_a_column_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    frame = _write_frame(tmp_path / "ok.csv", _rows("ok", 40, year=2023, method="limited", value="10000.00"))
    reference = tmp_path / "thresholds.csv"
    reference.write_text("valid_from,valid_to,buyer_kind\n2022-01-01,,general\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError):
        _build(frame, tmp_path, thresholds=reference)


def test_build_verification_plan_when_thresholds_reference_is_byte_empty_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    frame = _write_frame(tmp_path / "ok.csv", _rows("ok", 40, year=2023, method="limited", value="10000.00"))
    reference = tmp_path / "thresholds.csv"
    reference.write_text("", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError):
        _build(frame, tmp_path, thresholds=reference)


def test_build_verification_plan_when_thresholds_reference_has_empty_valid_from_then_schema_error(
    tmp_path: Path,
) -> None:
    # Arrange
    frame = _write_frame(tmp_path / "ok.csv", _rows("ok", 40, year=2023, method="limited", value="10000.00"))
    reference = tmp_path / "thresholds.csv"
    reference.write_text(
        "valid_from,valid_to,buyer_kind,threshold_uah\n,,general,50000\n2022-01-01,,general,50000\n", encoding="utf-8"
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="valid_from"):
        _build(frame, tmp_path, thresholds=reference)


@pytest.mark.parametrize(
    ("row", "column"), [("2022-01-01,,general,50 000", "threshold_uah"), ("2022-13-45,,general,50000", "valid_from")]
)
def test_build_verification_plan_when_thresholds_reference_holds_an_unreadable_cell_then_schema_error(
    tmp_path: Path, row: str, column: str
) -> None:
    # Arrange
    frame = _write_frame(tmp_path / "ok.csv", _rows("ok", 40, year=2023, method="limited", value="10000.00"))
    reference = tmp_path / "thresholds.csv"
    reference.write_text(f"valid_from,valid_to,buyer_kind,threshold_uah\n{row}\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match=column):
        _build(frame, tmp_path, thresholds=reference)


def test_build_verification_plan_when_thresholds_reference_has_a_gap_then_row_in_the_gap_leaves_the_frame(
    tmp_path: Path,
) -> None:
    # Arrange
    reference = tmp_path / "thresholds.csv"
    reference.write_text(
        "valid_from,valid_to,buyer_kind,threshold_uah\n"
        "2023-01-01,2023-06-30,general,50000\n"
        "2024-01-01,,general,50000\n",
        encoding="utf-8",
    )
    rows = _rows("inside", 40, year=2023, method="limited", value="10000.00", published="2023-03-01")
    rows += _rows("gap", 5, year=2023, method="limited", value="10000.00", published="2023-09-01")
    frame = _write_frame(tmp_path / "gap.csv", rows)

    # Act
    _, _, plan = _build(frame, tmp_path, thresholds=reference, verification_sample_size=100)

    # Assert
    assert plan.excluded_unknown_period == 5
    assert plan.frame_rows == 40
    assert all(tender_id.startswith("inside") for tender_id in plan.tender_ids)


def test_build_verification_plan_when_thresholds_reference_has_no_general_rows_then_schema_error(
    tmp_path: Path,
) -> None:
    # Arrange
    frame = _write_frame(tmp_path / "ok.csv", _rows("ok", 40, year=2023, method="limited", value="10000.00"))
    reference = tmp_path / "thresholds.csv"
    reference.write_text(
        "valid_from,valid_to,buyer_kind,threshold_uah\n2022-01-01,,utility,1000000\n", encoding="utf-8"
    )

    # Act / Assert
    with pytest.raises(SchemaError):
        _build(frame, tmp_path, thresholds=reference)


def test_build_verification_plan_when_one_of_several_files_is_absent_then_ingest_error(tmp_path: Path) -> None:
    # Arrange
    present = _write_frame(tmp_path / "part.csv", _rows("ok", 40, year=2023, method="limited", value="10000.00"))

    # Act / Assert
    with pytest.raises(IngestError):
        _build([*present, tmp_path / "absent.csv"], tmp_path)


def test_build_verification_plan_when_frame_is_split_by_year_then_years_are_merged(tmp_path: Path) -> None:
    # Arrange
    first = _write_frame(tmp_path / "part_2023.csv", _rows("a", 60, year=2023, method="limited", value="10000.00"))
    second = _write_frame(tmp_path / "part_2024.csv", _rows("b", 60, year=2024, method="limited", value="10000.00"))

    # Act
    _, _, plan = _build([*first, *second], tmp_path, verification_sample_size=80)

    # Assert
    assert plan.source_rows == 120
    assert {stratum.year for stratum in plan.strata} == {2023, 2024}
    assert sum(stratum.allocated for stratum in plan.strata) == 80


def test_build_verification_plan_when_failure_happens_then_plan_file_is_not_written(tmp_path: Path) -> None:
    # Arrange
    frame = _write_frame(
        tmp_path / "foreign.csv", _rows("eur", 20, year=2023, method="limited", value="1.00", currency="EUR")
    )
    plan_path = tmp_path / "plan.jsonl"

    # Act / Assert
    with pytest.raises(IngestError):
        build_verification_plan(frame, _THRESHOLDS, _pipeline(), plan_path, tmp_path / "design.md")
    assert not plan_path.exists()


def test_build_verification_plan_when_plan_write_fails_then_previous_plan_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    frame = _write_frame(tmp_path / "ok.csv", _rows("ok", 40, year=2023, method="limited", value="10000.00"))
    plan_path, design_path, _ = _build(frame, tmp_path, verification_sample_size=40)
    before = plan_path.read_bytes()

    class _FailingJson:
        @staticmethod
        def dumps(*_args: object, **_kwargs: object) -> str:
            raise OSError("запис перервано")

    monkeypatch.setattr(sampling, "json", _FailingJson)

    # Act / Assert
    with pytest.raises(OSError, match="запис перервано"):
        build_verification_plan(frame, _THRESHOLDS, _pipeline(verification_sample_size=20), plan_path, design_path)
    assert plan_path.read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []


def test_build_verification_plan_when_stratum_is_smaller_than_minimum_then_it_is_taken_whole(tmp_path: Path) -> None:
    # Arrange
    rows = _rows("big", 1000, year=2023, method="limited", value="10000.00")
    rows += _rows("tiny", 5, year=2023, method="open", value="10000.00")
    frame = _write_frame(tmp_path / "tiny.csv", rows)

    # Act
    _, _, plan = _build(frame, tmp_path, verification_sample_size=200)

    # Assert
    allocated = {stratum.procurement_method: stratum.allocated for stratum in plan.strata}
    assert allocated == {"open": 5, "limited": 195}


def test_build_verification_plan_when_stratum_is_exactly_at_the_minimum_then_all_of_it_is_selected(
    tmp_path: Path,
) -> None:
    # Arrange
    rows = _rows("big", 1000, year=2023, method="limited", value="10000.00")
    rows += _rows("edge", MIN_STRATUM_SIZE, year=2023, method="open", value="10000.00")
    frame = _write_frame(tmp_path / "edge.csv", rows)

    # Act
    _, _, plan = _build(frame, tmp_path, verification_sample_size=200)

    # Assert
    allocated = {stratum.procurement_method: stratum.allocated for stratum in plan.strata}
    assert allocated == {"open": MIN_STRATUM_SIZE, "limited": 170}


def test_build_verification_plan_when_requested_size_equals_sum_of_minimums_then_each_stratum_gets_minimum(
    tmp_path: Path,
) -> None:
    # Arrange
    rows = _rows("a", 50, year=2023, method="limited", value="10000.00")
    rows += _rows("b", 50, year=2024, method="limited", value="10000.00")
    frame = _write_frame(tmp_path / "equal.csv", rows)

    # Act
    _, _, plan = _build(frame, tmp_path, verification_sample_size=2 * MIN_STRATUM_SIZE)

    # Assert
    assert [stratum.allocated for stratum in plan.strata] == [MIN_STRATUM_SIZE, MIN_STRATUM_SIZE]
    assert len(plan.tender_ids) == 2 * MIN_STRATUM_SIZE


def test_build_verification_plan_when_requested_size_exceeds_population_then_whole_frame_is_selected(
    tmp_path: Path,
) -> None:
    # Arrange
    rows = _rows("all", 120, year=2023, method="limited", value="10000.00")
    frame = _write_frame(tmp_path / "small.csv", rows)

    # Act
    _, _, plan = _build(frame, tmp_path, verification_sample_size=5000)

    # Assert
    assert len(plan.tender_ids) == 120
    assert sum(stratum.allocated for stratum in plan.strata) == plan.frame_rows


def test_build_verification_plan_when_minimums_exceed_requested_size_then_total_still_matches(tmp_path: Path) -> None:
    # Arrange
    rows: list[Row] = []
    for index in range(10):
        rows += _rows(f"s{index}_", 50, year=2022 + index % 4, method="limited", value=f"{10_000 * (index + 1)}.00")
    frame = _write_frame(tmp_path / "many.csv", rows)

    # Act
    _, _, plan = _build(frame, tmp_path, verification_sample_size=100)

    # Assert
    assert len(plan.strata) > 3
    assert sum(stratum.allocated for stratum in plan.strata) == 100
    assert len(plan.tender_ids) == 100
