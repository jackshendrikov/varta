import hashlib
import hmac
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from pydantic import SecretStr

from tests.constants import VALID_COMPANY_CODE_1, VALID_COMPANY_CODE_2
from varta.core.exceptions import IngestError, SchemaError
from varta.services.etl.silver import SilverReport, build_silver

_KYIV = ZoneInfo("Europe/Kyiv")
_ROOT = Path(__file__).resolve().parents[4]
_EXTERNAL = _ROOT / "data" / "external"
_SQL = _ROOT / "sql" / "silver_tenders.sql"
_TEST_PEPPER = "test-pepper"


def _expected_hash(code: str) -> str:
    return hmac.new(_TEST_PEPPER.encode(), code.encode(), hashlib.sha256).hexdigest()


_BRONZE_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.String,
    "main_cpv_code": pl.String,
    "main_cpv_2_digit": pl.String,
    "main_cpv_4_digit": pl.String,
    "published_date": pl.Datetime("us", "Europe/Kyiv"),
    "main_procurement_category": pl.String,
    "tender_value": pl.Int64,
    "award_value": pl.Int64,
    "currency": pl.String,
    "supplier_id": pl.String,
    "year": pl.Int64,
    "buyer_id": pl.String,
    "procuring_entity_id": pl.String,
}

_CENSUS_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {"id": pl.String, "procurement_method_type": pl.String}

_API_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.String,
    "date_created": pl.Datetime("us", "Europe/Kyiv"),
    "main_procurement_category": pl.String,
    "procuring_entity_region": pl.String,
    "procuring_entity_kind": pl.String,
    "procuring_entity_scheme": pl.String,
    "value_vat_included": pl.Boolean,
    "value_source": pl.String,
    "n_lots": pl.Int64,
    "contract_amount_net_kop": pl.Int64,
    "value_amount_kop": pl.Int64,
    "supplier_ids": pl.List(pl.String),
    "cause_code": pl.String,
    "cause_scheme": pl.String,
    "cause_title": pl.String,
    "contract_date_signed": pl.Datetime("us", "Europe/Kyiv"),
    "supplier_regions": pl.List(pl.String),
}


def _bronze_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "t1",
        "main_cpv_code": "09134000-7",
        "main_cpv_2_digit": "09",
        "main_cpv_4_digit": "0913",
        "published_date": datetime(2023, 6, 1, 12, tzinfo=_KYIV),
        "main_procurement_category": "goods",
        "tender_value": 9_900_000,
        "award_value": 9_800_000,
        "currency": "UAH",
        "supplier_id": VALID_COMPANY_CODE_1,
        "year": 2023,
        "buyer_id": "00012345",
        "procuring_entity_id": "00012345",
    }
    return base | overrides


def _api_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "t1",
        "date_created": datetime(2023, 6, 1, 9, tzinfo=_KYIV),
        "main_procurement_category": "goods",
        "procuring_entity_region": "м. Київ",
        "procuring_entity_kind": "general",
        "procuring_entity_scheme": "UA-EDR",
        "value_vat_included": True,
        "value_source": "tender",
        "n_lots": 0,
        "contract_amount_net_kop": None,
        "value_amount_kop": 9_900_000,
        "supplier_ids": [VALID_COMPANY_CODE_1],
        "cause_code": None,
        "cause_scheme": None,
        "cause_title": None,
        "contract_date_signed": None,
        "supplier_regions": ["Львівська область"],
    }
    return base | overrides


def _write_inputs(
    tmp_path: Path, bronze: list[dict[str, object]], census: list[dict[str, object]], api: list[dict[str, object]]
) -> tuple[Path, Path, Path]:
    bronze_path = tmp_path / "bronze.parquet"
    census_path = tmp_path / "census.parquet"
    api_path = tmp_path / "api.parquet"
    pl.DataFrame(bronze, schema=_BRONZE_SCHEMA).write_parquet(bronze_path)
    pl.DataFrame(census, schema=_CENSUS_SCHEMA).write_parquet(census_path)
    pl.DataFrame(api, schema=_API_SCHEMA).write_parquet(api_path)
    return bronze_path, census_path, api_path


def _build(
    tmp_path: Path,
    bronze: list[dict[str, object]],
    census: list[dict[str, object]],
    api: list[dict[str, object]],
    *,
    expected_enriched: int = 0,
) -> tuple[SilverReport, pl.DataFrame]:
    bronze_path, census_path, api_path = _write_inputs(tmp_path, bronze, census, api)
    out_path = tmp_path / "silver" / "tenders.parquet"
    report = build_silver(
        bronze_path,
        census_path,
        api_path,
        _EXTERNAL,
        out_path,
        _SQL,
        expected_enriched=expected_enriched,
        pii_hash_pepper=SecretStr(_TEST_PEPPER),
    )
    return report, pl.read_parquet(out_path)


# ── happy path ──────────────────────────────────────────────────────────────


def test_build_silver_when_all_rows_in_census_then_row_count_matches_bronze(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row(id=f"t{i}") for i in range(3)]
    census = [{"id": f"t{i}", "procurement_method_type": "aboveThreshold"} for i in range(3)]

    # Act
    report, silver = _build(tmp_path, bronze, census, [])

    # Assert
    assert report.total_rows == 3
    assert report.bronze_rows == 3
    assert silver.height == 3


def test_build_silver_when_method_types_vary_then_segments_assigned(tmp_path: Path) -> None:
    # Arrange
    types = {"t_a": "reporting", "t_b": "belowThreshold", "t_c": "aboveThreshold", "t_x": "complexAsset.arma"}
    bronze = [_bronze_row(id=key) for key in types]
    census = [{"id": key, "procurement_method_type": value} for key, value in types.items()]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    assert dict(zip(silver["id"], silver["segment"], strict=True)) == {"t_a": "A", "t_b": "B", "t_c": "C", "t_x": "X"}


def test_build_silver_when_category_absent_then_derived_from_cpv_division(tmp_path: Path) -> None:
    # Arrange: дивізіон 45 -> works у cpv_category_map
    bronze = [_bronze_row(main_procurement_category=None, main_cpv_code="45000000-7", main_cpv_2_digit="45")]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    assert silver["category"].to_list() == ["works"]


def test_build_silver_when_value_above_salient_then_flags_and_applied_threshold(tmp_path: Path) -> None:
    # Arrange: significant thresholds для 2023-06-01 = (5M, 10M, 20M, 150M) копійок
    bronze = [_bronze_row(id="hi", tender_value=9_900_000), _bronze_row(id="lo", tender_value=4_000_000)]
    census = [
        {"id": "hi", "procurement_method_type": "aboveThreshold"},
        {"id": "lo", "procurement_method_type": "aboveThreshold"},
    ]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    rows = {row["id"]: row for row in silver.iter_rows(named=True)}
    assert rows["hi"]["is_above_salient_threshold"] is True
    # категорійна сходинка goods на 2023-06-01: {0, 5M, 10M}; для 99 тис. грн - 5M
    assert rows["hi"]["threshold_applied_kop"] == 5_000_000
    assert rows["lo"]["is_above_salient_threshold"] is False


def test_build_silver_when_goods_value_in_open_tender_band_then_applied_is_category_threshold(tmp_path: Path) -> None:
    # Arrange: 250 тис. грн і 2 млн грн - обидва вище категорійного порога відкритих торгів goods (10M копійок)
    bronze = [_bronze_row(id="a", tender_value=25_000_000), _bronze_row(id="b", tender_value=200_000_000)]
    census = [
        {"id": "a", "procurement_method_type": "aboveThreshold"},
        {"id": "b", "procurement_method_type": "aboveThreshold"},
    ]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    rows = {row["id"]: row for row in silver.iter_rows(named=True)}
    assert rows["a"]["threshold_applied_kop"] == 10_000_000
    assert rows["a"]["is_above_salient_threshold"] is True
    assert rows["b"]["threshold_applied_kop"] == 10_000_000


def test_build_silver_when_category_is_works_then_applied_uses_works_ladder(tmp_path: Path) -> None:
    # Arrange: works на 2023-06-01 має сходинку {0, 5M, 150M}; 150 тис. грн потрапляє у смугу 5M
    bronze = [_bronze_row(main_procurement_category="works", tender_value=15_000_000)]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    assert silver.row(0, named=True)["threshold_applied_kop"] == 5_000_000


def test_build_silver_when_value_crosses_open_tender_then_is_above_category_threshold_set(tmp_path: Path) -> None:
    # Arrange: категорійний поріг відкритих торгів goods 2023-06-01 = 100 тис. грн (10M копійок)
    bronze = [_bronze_row(id="hi", tender_value=10_000_000), _bronze_row(id="lo", tender_value=9_990_000)]
    census = [
        {"id": "hi", "procurement_method_type": "aboveThreshold"},
        {"id": "lo", "procurement_method_type": "aboveThreshold"},
    ]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    rows = {row["id"]: row for row in silver.iter_rows(named=True)}
    assert rows["hi"]["is_above_category_threshold"] is True
    assert rows["lo"]["is_above_category_threshold"] is False


def test_build_silver_when_category_lacks_open_tender_obligation_then_is_above_category_null(tmp_path: Path) -> None:
    # Arrange: 2022-08-01 для goods діє лише спрощена смуга 50 тис., порога відкритих торгів немає
    bronze = [_bronze_row(published_date=datetime(2022, 8, 1, 12, tzinfo=_KYIV), year=2022, tender_value=6_000_000)]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    row = silver.row(0, named=True)
    assert row["is_above_category_threshold"] is None
    assert row["is_above_salient_threshold"] is True
    assert row["threshold_applied_kop"] == 5_000_000
    assert row["disclosure"] == "mandatory"


def test_build_silver_when_value_above_floor_band_then_disclosure_is_band_regime(tmp_path: Path) -> None:
    # Arrange: 250 тис. грн - у mandatory-смузі; 30 тис. грн - у смузі 0-50 тис. (voluntary з 19.10.2022)
    bronze = [_bronze_row(id="hi", tender_value=25_000_000), _bronze_row(id="lo", tender_value=3_000_000)]
    census = [
        {"id": "hi", "procurement_method_type": "aboveThreshold"},
        {"id": "lo", "procurement_method_type": "reporting"},
    ]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    rows = {row["id"]: row for row in silver.iter_rows(named=True)}
    assert rows["hi"]["disclosure"] == "mandatory"
    assert rows["lo"]["disclosure"] == "voluntary"


def test_build_silver_when_regime_date_in_deferred_window_then_thresholds_null(tmp_path: Path) -> None:
    # Arrange: 2022-05-01 - множина значущих порогів порожня (постанова 169), поріг незастосовний
    bronze = [_bronze_row(published_date=datetime(2022, 5, 1, 12, tzinfo=_KYIV), year=2022)]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    row = silver.row(0, named=True)
    assert row["threshold_ambiguous"] is False
    assert row["threshold_applied_kop"] is None
    assert row["is_above_salient_threshold"] is None
    assert row["is_above_category_threshold"] is None
    assert row["disclosure"] is None


def test_build_silver_when_category_unknown_then_applied_null_but_salient_flag_kept(tmp_path: Path) -> None:
    # Arrange: дивізіон CPV 99 не мапиться в категорію - категорійний поріг невизначений
    bronze = [
        _bronze_row(
            main_procurement_category=None,
            main_cpv_code="99000000-0",
            main_cpv_2_digit="99",
            main_cpv_4_digit="9999",
            tender_value=25_000_000,
        )
    ]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    row = silver.row(0, named=True)
    assert row["category"] is None
    assert row["threshold_applied_kop"] is None
    assert row["disclosure"] is None
    assert row["is_above_category_threshold"] is None
    # безкатегорійний прапорець значущого порога лишається - 250 тис. грн вище мінімального порога дати
    assert row["is_above_salient_threshold"] is True


def test_build_silver_when_currency_mixed_then_value_by_segment_is_uah_only(tmp_path: Path) -> None:
    # Arrange
    bronze = [
        _bronze_row(id="u1", tender_value=9_900_000, currency="UAH"),
        _bronze_row(id="u2", tender_value=9_900_000, currency="UAH"),
        _bronze_row(id="f1", tender_value=500_000_000, currency="USD"),
    ]
    census = [{"id": key, "procurement_method_type": "aboveThreshold"} for key in ("u1", "u2", "f1")]

    # Act
    report, _ = _build(tmp_path, bronze, census, [])

    # Assert
    assert report.rows_by_segment["C"] == 3
    assert report.value_by_segment["C"] == 19_800_000
    assert report.as_metrics()["value_by_segment_currency"] == "UAH"


def test_build_silver_when_category_unresolvable_then_resolve_coverage_below_one(tmp_path: Path) -> None:
    # Arrange: один рядок резолвиться, другий у вікні TIER0 - поріг не визначається
    bronze = [
        _bronze_row(id="ok", tender_value=9_900_000),
        _bronze_row(
            id="amb", published_date=datetime(2022, 1, 15, 12, tzinfo=_KYIV), year=2022, tender_value=9_900_000
        ),
    ]
    census = [
        {"id": "ok", "procurement_method_type": "aboveThreshold"},
        {"id": "amb", "procurement_method_type": "aboveThresholdUA"},
    ]

    # Act
    report, _ = _build(tmp_path, bronze, census, [])

    # Assert
    assert report.threshold_resolve_coverage == pytest.approx(0.5)


def test_build_silver_when_row_enriched_then_flag_and_share_reported(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row(id="e"), _bronze_row(id="n")]
    census = [
        {"id": "e", "procurement_method_type": "aboveThreshold"},
        {"id": "n", "procurement_method_type": "aboveThreshold"},
    ]
    api = [_api_row(id="e")]

    # Act
    report, silver = _build(tmp_path, bronze, census, api)

    # Assert
    rows = {row["id"]: row for row in silver.iter_rows(named=True)}
    assert rows["e"]["enriched"] is True
    assert rows["n"]["enriched"] is False
    assert report.enriched_rows == 1
    assert report.enriched_share == pytest.approx(0.5)


def test_build_silver_when_award_active_then_contract_date_and_region_projected(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row()]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]
    api = [
        _api_row(contract_date_signed=datetime(2023, 10, 6, 11, tzinfo=_KYIV), supplier_regions=["Львівська область"])
    ]

    # Act
    _, silver = _build(tmp_path, bronze, census, api)

    # Assert
    row = silver.row(0, named=True)
    assert row["contract_date_signed"] == date(2023, 10, 6)
    assert row["supplier_region"] == "Львівська область"
    assert silver.schema["contract_date_signed"] == pl.Date
    assert silver.schema["supplier_region"] == pl.String


def test_build_silver_when_contract_signed_after_midnight_kyiv_then_date_is_kyiv_civil(tmp_path: Path) -> None:
    # Arrange: 00:30 за київським 6 жовтня = 21:30 UTC 5 жовтня; бюджетний рік локальний, дата має бути київська
    bronze = [_bronze_row()]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]
    api = [_api_row(contract_date_signed=datetime(2023, 10, 6, 0, 30, tzinfo=_KYIV))]

    # Act
    _, silver = _build(tmp_path, bronze, census, api)

    # Assert
    assert silver.row(0, named=True)["contract_date_signed"] == date(2023, 10, 6)


def test_build_silver_when_row_not_enriched_then_contract_date_and_region_null(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row()]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    row = silver.row(0, named=True)
    assert row["contract_date_signed"] is None
    assert row["supplier_region"] is None


def test_build_silver_when_first_supplier_region_null_then_first_non_empty_kept(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row()]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]
    api = [_api_row(supplier_regions=[None, "Одеська область"])]

    # Act
    _, silver = _build(tmp_path, bronze, census, api)

    # Assert
    assert silver.row(0, named=True)["supplier_region"] == "Одеська область"


def test_build_silver_when_awards_active_then_report_shares_reflect_coverage(tmp_path: Path) -> None:
    # Arrange: два збагачені рядки з активним award; в одного дата підпису є, в іншого - ні
    bronze = [_bronze_row(id="a"), _bronze_row(id="b")]
    census = [
        {"id": "a", "procurement_method_type": "aboveThreshold"},
        {"id": "b", "procurement_method_type": "aboveThreshold"},
    ]
    api = [
        _api_row(
            id="a", contract_date_signed=datetime(2023, 10, 6, 11, tzinfo=_KYIV), supplier_regions=["Львівська область"]
        ),
        _api_row(id="b", contract_date_signed=None, supplier_regions=["Одеська область"]),
    ]

    # Act
    report, _ = _build(tmp_path, bronze, census, api)

    # Assert
    assert report.active_award_rows == 2
    assert report.contract_date_signed_share == pytest.approx(0.5)
    assert report.supplier_region_share == pytest.approx(1.0)


def test_build_silver_when_contract_net_present_then_value_net_uses_it(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row()]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]
    api = [_api_row(contract_amount_net_kop=7_000_000, value_vat_included=True)]

    # Act
    _, silver = _build(tmp_path, bronze, census, api)

    # Assert
    row = silver.row(0, named=True)
    assert row["value_net_kop"] == 7_000_000
    assert row["value_net_source"] == "contract_net"


def test_build_silver_when_vat_excluded_then_value_net_equals_gross(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row()]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]
    api = [_api_row(value_vat_included=False, value_amount_kop=8_000_000, contract_amount_net_kop=None)]

    # Act
    _, silver = _build(tmp_path, bronze, census, api)

    # Assert
    row = silver.row(0, named=True)
    assert row["value_net_kop"] == 8_000_000
    assert row["value_net_source"] == "tender_gross_vat_excluded"


def test_build_silver_when_vat_included_and_no_contract_net_then_value_net_source_null(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row()]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]
    api = [_api_row(value_vat_included=True, contract_amount_net_kop=None)]

    # Act
    _, silver = _build(tmp_path, bronze, census, api)

    # Assert
    row = silver.row(0, named=True)
    assert row["value_net_kop"] is None
    assert row["value_net_source"] is None


def test_build_silver_when_supplier_is_person_code_then_hashed_and_flagged(tmp_path: Path) -> None:
    # Arrange
    bronze = [
        _bronze_row(id="p", supplier_id=VALID_COMPANY_CODE_2),
        _bronze_row(id="c", supplier_id=VALID_COMPANY_CODE_1),
    ]
    census = [{"id": "p", "procurement_method_type": "reporting"}, {"id": "c", "procurement_method_type": "reporting"}]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    rows = {row["id"]: row for row in silver.iter_rows(named=True)}
    assert rows["p"]["supplier_id"] == _expected_hash(VALID_COMPANY_CODE_2)
    assert rows["p"]["supplier_is_natural_person"] is True
    assert rows["c"]["supplier_id"] == VALID_COMPANY_CODE_1
    assert rows["c"]["supplier_is_natural_person"] is False


def test_build_silver_when_supplier_is_passport_code_then_hashed_and_flagged(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row(id="pp", supplier_id="123456789")]
    census = [{"id": "pp", "procurement_method_type": "reporting"}]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    row = silver.row(0, named=True)
    assert row["supplier_id"] == _expected_hash("123456789")
    assert row["supplier_is_natural_person"] is True


def test_build_silver_when_supplier_id_is_free_text_pii_then_hashed_but_not_flagged_as_person(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row(id="ft", supplier_id="ІПН 2067003230")]
    census = [{"id": "ft", "procurement_method_type": "reporting"}]

    # Act
    _, silver = _build(tmp_path, bronze, census, [])

    # Assert
    row = silver.row(0, named=True)
    assert row["supplier_id"] == _expected_hash("ІПН 2067003230")
    # OTHER - не підтверджена форма фізособи, тому прапорець лишається консервативним
    assert row["supplier_is_natural_person"] is False


# ── негативні / граничні ────────────────────────────────────────────────────


def test_build_silver_when_method_type_unknown_then_schema_error_lists_it(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row()]
    census = [{"id": "t1", "procurement_method_type": "zzz"}]

    # Act / Assert
    with pytest.raises(SchemaError, match="zzz"):
        _build(tmp_path, bronze, census, [])


def test_build_silver_when_method_type_absent_from_census_then_schema_error(tmp_path: Path) -> None:
    # Arrange: перепис має покривати каркас на 100 %, брак типу процедури - стоп, а не попередження
    bronze = [_bronze_row()]

    # Act / Assert
    with pytest.raises(SchemaError, match="сегмент не визначений"):
        _build(tmp_path, bronze, [], [])


def test_build_silver_when_currency_not_uah_then_threshold_columns_null(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row(currency="EUR")]
    census = [{"id": "t1", "procurement_method_type": "aboveThreshold"}]

    # Act
    report, silver = _build(tmp_path, bronze, census, [])

    # Assert
    row = silver.row(0, named=True)
    assert row["threshold_applied_kop"] is None
    assert row["is_above_salient_threshold"] is None
    assert row["is_above_category_threshold"] is None
    assert report.non_uah_rows == 1


def test_build_silver_when_regime_date_in_tier0_window_then_ambiguous_and_thresholds_null(tmp_path: Path) -> None:
    # Arrange
    bronze = [_bronze_row(published_date=datetime(2022, 1, 15, 12, tzinfo=_KYIV), year=2022)]
    census = [{"id": "t1", "procurement_method_type": "aboveThresholdUA"}]

    # Act
    report, silver = _build(tmp_path, bronze, census, [])

    # Assert
    row = silver.row(0, named=True)
    assert row["threshold_ambiguous"] is True
    assert row["threshold_applied_kop"] is None
    assert row["is_above_salient_threshold"] is None
    assert report.ambiguous_window_rows == 1


def test_build_silver_when_census_duplicates_id_then_schema_error_and_no_output(tmp_path: Path) -> None:
    # Arrange: дубль id у переписі розмножив би рядки при LEFT join
    bronze = [_bronze_row()]
    census = [
        {"id": "t1", "procurement_method_type": "aboveThreshold"},
        {"id": "t1", "procurement_method_type": "reporting"},
    ]
    bronze_path, census_path, api_path = _write_inputs(tmp_path, bronze, census, [])
    out_path = tmp_path / "silver" / "tenders.parquet"

    # Act / Assert
    with pytest.raises(SchemaError, match="bronze"):
        build_silver(
            bronze_path,
            census_path,
            api_path,
            _EXTERNAL,
            out_path,
            _SQL,
            expected_enriched=0,
            pii_hash_pepper=SecretStr(_TEST_PEPPER),
        )

    assert not out_path.exists()
    assert not (out_path.parent / "_stage_tenders.parquet").exists()
    assert not out_path.with_name("tenders.parquet.tmp").exists()


def test_build_silver_when_bronze_missing_then_ingest_error(tmp_path: Path) -> None:
    # Act / Assert
    with pytest.raises(IngestError):
        build_silver(
            tmp_path / "absent.parquet",
            tmp_path / "c.parquet",
            tmp_path / "a.parquet",
            _EXTERNAL,
            tmp_path / "out.parquet",
            _SQL,
            expected_enriched=0,
            pii_hash_pepper=SecretStr(_TEST_PEPPER),
        )
