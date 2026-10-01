from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from tests.constants import VALID_COMPANY_CODE_1
from varta.core.exceptions import IngestError, SchemaError
from varta.core.money import to_kopiyky
from varta.services.etl.bronze import BronzeReport, build_bronze

pytestmark = pytest.mark.integration

_ROOT = Path(__file__).resolve().parents[2]
_FIXTURES = _ROOT / "tests" / "fixtures"

_HEADER = (
    "tender_id,ocid,published_date,tender_start_date,tender_end_date,award_period_start,award_period_end,"
    "award_date,year,month,quarter,day_of_week,is_q4,is_december,is_weekend,buyer_id,procuring_entity_id,"
    "locality,postal_code,supplier_id,procurement_method,main_procurement_category,award_criteria,"
    "main_cpv_code,main_cpv_2_digit,main_cpv_4_digit,tender_value,award_value,price_change_amount,"
    "price_change_pct,currency,number_of_items,number_of_tenderers,number_of_bids,number_of_awards,"
    "number_of_contracts,number_of_documents,is_single_bidder,is_competitive,is_cross_region,has_enquiries,"
    "is_buyer_masked,is_supplier_masked,has_multiple_awards,award_value_total,award_value_max,award_value_min,"
    "award_value_mean,award_value_std,award_concentration,discount_percentage_avg,discount_percentage_max,"
    "has_unsuccessful_awards,has_cancelled_awards,active_awards_count"
)

_DEFAULTS: dict[str, str] = {
    "tender_id": "aaaa0000000000000000000000000001",
    "ocid": "ocds-be6bcu-aaaa0000000000000000000000000001",
    "published_date": "2023-05-15T10:30:00+03:00",
    "tender_start_date": "",
    "tender_end_date": "",
    "award_period_start": "",
    "award_period_end": "",
    "award_date": "2023-06-10T14:00:00+03:00",
    "year": "2023",
    "month": "5",
    "quarter": "2",
    "day_of_week": "0",
    "is_q4": "0",
    "is_december": "0",
    "is_weekend": "0",
    "buyer_id": VALID_COMPANY_CODE_1,
    "procuring_entity_id": VALID_COMPANY_CODE_1,
    "locality": "Kyiv",
    "postal_code": "01001",
    "supplier_id": "87654321",
    "procurement_method": "open",
    "main_procurement_category": "goods",
    "award_criteria": "lowestCost",
    "main_cpv_code": "09130000-9",
    "main_cpv_2_digit": "9",
    "main_cpv_4_digit": "913",
    "tender_value": "50000.0",
    "award_value": "48000.0",
    "price_change_amount": "2000.0",
    "price_change_pct": "4.0",
    "currency": "UAH",
    "number_of_items": "1",
    "number_of_tenderers": "3",
    "number_of_bids": "3",
    "number_of_awards": "1",
    "number_of_contracts": "1",
    "number_of_documents": "5",
    "is_single_bidder": "0",
    "is_competitive": "1",
    "is_cross_region": "0",
    "has_enquiries": "0",
    "is_buyer_masked": "0",
    "is_supplier_masked": "0",
    "has_multiple_awards": "0",
    "award_value_total": "48000.0",
    "award_value_max": "48000.0",
    "award_value_min": "48000.0",
    "award_value_mean": "48000.0",
    "award_value_std": "0.0",
    "award_concentration": "1.0",
    "discount_percentage_avg": "4.0",
    "discount_percentage_max": "4.0",
    "has_unsuccessful_awards": "0",
    "has_cancelled_awards": "0",
    "active_awards_count": "1",
}

_COLUMNS = _HEADER.split(",")


def _row(**overrides: str) -> str:
    """Один рядок CSV із валідними дефолтами тендера 2023 р. і точковими замінами."""
    values = _DEFAULTS | overrides
    return ",".join(values[column] for column in _COLUMNS)


def _write_csv(path: Path, rows: Sequence[str], *, header: str = _HEADER) -> Path:
    """Пише CSV із заданим заголовком і рядками, повертає шлях."""
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def _run(tmp_path: Path, rows: Sequence[str], *, name: str = "tenders_2023.csv", header: str = _HEADER) -> pl.DataFrame:
    """Будує bronze із синтетичного CSV і повертає матеріалізований Parquet (малий, тестовий)."""
    source = _write_csv(tmp_path / name, rows, header=header)
    out_path = tmp_path / "bronze.parquet"
    build_bronze([source], out_path)
    return pl.read_parquet(out_path)


@pytest.fixture(scope="module")
def fixture_bronze(tmp_path_factory: pytest.TempPathFactory) -> tuple[BronzeReport, pl.DataFrame]:
    """Одноразова побудова bronze з чотирьох фікстур для happy-перевірок."""
    frame_paths = sorted(_FIXTURES.glob("sample_tenders_*.csv"))
    out_path = tmp_path_factory.mktemp("bronze") / "tenders.parquet"
    report = build_bronze(frame_paths, out_path)
    return report, pl.read_parquet(out_path)


def test_build_bronze_when_four_fixtures_then_parquet_and_counts(
    fixture_bronze: tuple[BronzeReport, pl.DataFrame],
) -> None:
    # Arrange
    report, frame = fixture_bronze
    fixture_paths = sorted(_FIXTURES.glob("sample_tenders_*.csv"))
    expected_total = sum(
        int(pl.scan_csv(path, infer_schema_length=0).select(pl.len()).collect().item()) for path in fixture_paths
    )

    # Act / Assert
    assert report.total_rows == expected_total
    assert report.rows_read == report.total_rows
    assert len(frame) == expected_total
    assert report.rows_by_year
    assert report.peak_memory_bytes > 0
    assert report.parquet_bytes > 0


def test_build_bronze_when_fixtures_then_dtypes_match_contract(
    fixture_bronze: tuple[BronzeReport, pl.DataFrame],
) -> None:
    # Arrange
    _, frame = fixture_bronze
    schema = frame.schema

    # Assert
    assert schema["id"] == pl.String
    assert schema["buyer_id"] == pl.String
    assert schema["supplier_id"] == pl.String
    assert schema["tender_value"] == pl.Int64
    assert schema["award_value_std"] == pl.Int64
    assert schema["year"] == pl.Int64
    assert isinstance(schema["published_date"], pl.Datetime)
    assert schema["published_date"].time_zone == "Europe/Kyiv"


def test_build_bronze_when_fixtures_then_id_equals_tender_id(fixture_bronze: tuple[BronzeReport, pl.DataFrame]) -> None:
    # Arrange
    _, frame = fixture_bronze

    # Assert
    assert frame.get_column("id").equals(frame.get_column("tender_id").rename("id"))


def test_build_bronze_when_leading_zero_buyer_then_padded_to_eight(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(buyer_id="2009867", procuring_entity_id="2009867")]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["buyer_id"].to_list() == ["02009867"]
    assert frame["procuring_entity_id"].to_list() == ["02009867"]


def test_build_bronze_when_empty_id_then_null_not_padded(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(buyer_id="", supplier_id="")]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["buyer_id"].to_list() == [None]
    assert frame["supplier_id"].to_list() == [None]


def test_build_bronze_when_cpv_digits_then_left_padded(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(main_cpv_2_digit="9", main_cpv_4_digit="913")]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["main_cpv_2_digit"].to_list() == ["09"]
    assert frame["main_cpv_4_digit"].to_list() == ["0913"]


def test_build_bronze_when_supplier_id_nine_digits_then_unchanged(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(supplier_id="123456789")]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["supplier_id"].to_list() == ["123456789"]


def test_build_bronze_when_supplier_id_ten_digits_then_unchanged(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(supplier_id="1234567890")]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["supplier_id"].to_list() == ["1234567890"]


def test_build_bronze_when_supplier_id_eight_digits_then_unchanged(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(supplier_id=VALID_COMPANY_CODE_1)]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["supplier_id"].to_list() == [VALID_COMPANY_CODE_1]


def test_build_bronze_when_supplier_id_seven_digits_then_padded_to_eight(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(supplier_id="1234567")]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["supplier_id"].to_list() == ["01234567"]


@pytest.mark.parametrize(
    "raw", ["0.01", "90.81", "1.05", "12940.00", "4911.27", "49999.99", "99999.99", "-2000.50", "48000.000000001"]
)
def test_build_bronze_when_realistic_amount_then_matches_money_to_kopiyky(tmp_path: Path, raw: str) -> None:
    # Arrange
    rows = [_row(tender_value=raw)]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["tender_value"].to_list() == [to_kopiyky(Decimal(raw))]


@pytest.mark.parametrize(("raw", "expected"), [("49999.99", 4999999), ("99999.99", 9999999), ("199999.99", 19999999)])
def test_build_bronze_when_amount_near_price_threshold_then_no_off_by_one(
    tmp_path: Path, raw: str, expected: int
) -> None:
    # Arrange
    rows = [_row(tender_value=raw)]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["tender_value"].to_list() == [expected]


def test_build_bronze_when_negative_half_kopiyka_then_rounds_away_from_zero(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(price_change_amount="-0.005")]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["price_change_amount"].to_list() == [-1]


def test_build_bronze_when_award_value_empty_then_null(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(award_value="")]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["award_value"].to_list() == [None]


def test_build_bronze_when_currency_usd_then_row_kept(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(currency="USD")]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame["currency"].to_list() == ["USD"]
    assert len(frame) == 1


def test_build_bronze_when_offset_timestamp_then_utc_instant(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(published_date="2022-03-24T12:25:49.363061+02:00")]

    # Act
    frame = _run(tmp_path, rows)
    as_utc = frame.select(pl.col("published_date").dt.convert_time_zone("UTC")).to_series()

    # Assert
    assert as_utc.dt.hour().to_list() == [10]
    assert as_utc.dt.minute().to_list() == [25]
    assert as_utc.dt.second().to_list() == [49]


def test_build_bronze_when_non_numeric_money_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    source = _write_csv(tmp_path / "tenders_2023.csv", [_row(tender_value="abc")])

    # Act / Assert
    with pytest.raises(SchemaError):
        build_bronze([source], tmp_path / "out.parquet")


def test_build_bronze_when_missing_file_then_ingest_error(tmp_path: Path) -> None:
    # Act / Assert
    with pytest.raises(IngestError):
        build_bronze([tmp_path / "absent.csv"], tmp_path / "out.parquet")


def test_build_bronze_when_empty_paths_then_ingest_error(tmp_path: Path) -> None:
    # Act / Assert
    with pytest.raises(IngestError):
        build_bronze([], tmp_path / "out.parquet")


def test_build_bronze_when_renamed_column_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    bad_header = _HEADER.replace("tender_id,", "tender,", 1)
    source = _write_csv(tmp_path / "tenders_2023.csv", [_row()], header=bad_header)

    # Act / Assert
    with pytest.raises(SchemaError, match="колонка 0"):
        build_bronze([source], tmp_path / "out.parquet")


def test_build_bronze_when_published_date_all_empty_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    source = _write_csv(tmp_path / "tenders_2023.csv", [_row(published_date="")])

    # Act / Assert
    with pytest.raises(SchemaError):
        build_bronze([source], tmp_path / "out.parquet")


def test_build_bronze_when_year_2021_then_passed_through_without_filter(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(year="2021"), _row(tender_id="bbbb0000000000000000000000000002", year="2023")]

    # Act
    frame = _run(tmp_path, rows)

    # Assert
    assert frame.filter(pl.col("year") == 2021).height == 1


def test_build_bronze_when_source_name_unknown_then_absent_from_mismatch(tmp_path: Path) -> None:
    # Arrange
    source = _write_csv(tmp_path / "sample_tenders_2023.csv", [_row()])

    # Act
    report = build_bronze([source], tmp_path / "out.parquet")

    # Assert
    assert report.expected_mismatch == {}
    assert report.rows_by_source_file == {"sample_tenders_2023.csv": 1}


def test_build_bronze_when_source_row_count_below_expected_then_reported_in_mismatch(tmp_path: Path) -> None:
    # Arrange
    source = _write_csv(tmp_path / "tenders_2022.csv", [_row(year="2022")], header=_HEADER)

    # Act
    report = build_bronze([source], tmp_path / "out.parquet")

    # Assert
    assert report.expected_mismatch == {"tenders_2022.csv": (2385398, 1)}
