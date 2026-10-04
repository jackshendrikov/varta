from datetime import UTC, date, datetime
from decimal import Decimal

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.domain.identifiers import MASKED_SUPPLIER_NAME
from varta.services.etl.bronze import BRONZE_SCHEMA
from varta.services.etl.contracts import (
    BRONZE_CONTRACT,
    GOLD_CONTRACT,
    SILVER_CONTRACT,
    ColumnRule,
    LayerContract,
    validate_layer,
)

_VALID_ROW: dict[str, object] = {
    "tender_id": "aaaa0000000000000000000000000001",
    "ocid": "ocds-be6bcu-aaaa0000000000000000000000000001",
    "published_date": datetime(2023, 5, 15, tzinfo=UTC),
    "year": 2023,
    "procurement_method": "open",
    "main_procurement_category": "goods",
    "currency": "UAH",
    "main_cpv_2_digit": "09",
    "main_cpv_4_digit": "0913",
    "buyer_id": "12345678",
    "procuring_entity_id": "12345678",
    "supplier_id": "0123456789",
    "tender_value": 5_000_000,
    "award_value": 4_800_000,
    "award_value_total": 4_800_000,
    "award_value_max": 4_800_000,
    "award_value_min": 4_800_000,
    "award_value_mean": 4_800_000,
    "award_value_std": 0,
}


_SCHEMA_OVERRIDES: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "ocid": pl.String,
    "procurement_method": pl.String,
    "main_procurement_category": pl.String,
    "currency": pl.String,
    "main_cpv_2_digit": pl.String,
    "main_cpv_4_digit": pl.String,
    "buyer_id": pl.String,
    "procuring_entity_id": pl.String,
    "supplier_id": pl.String,
    "year": pl.Int64,
    "tender_value": pl.Int64,
    "award_value": pl.Int64,
    "award_value_total": pl.Int64,
    "award_value_max": pl.Int64,
    "award_value_min": pl.Int64,
    "award_value_mean": pl.Int64,
    "award_value_std": pl.Int64,
}


def _frame(**overrides: object) -> pl.DataFrame:
    """Один валідний рядок bronze із точковими замінами для перевірки конкретного правила."""
    row = _VALID_ROW | overrides
    return pl.DataFrame([row], schema_overrides=_SCHEMA_OVERRIDES)


def test_bronze_contract_when_columns_checked_then_subset_of_bronze_schema() -> None:
    # Assert: контракт не повинен розійтися з реальною схемою bronze (перейменована колонка тут - падає одразу)
    assert {rule.column for rule in BRONZE_CONTRACT.rules} <= set(BRONZE_SCHEMA) | {"id"}


def test_validate_layer_when_all_rules_satisfied_then_no_violations() -> None:
    # Arrange
    frame = _frame()

    # Act
    report = validate_layer(BRONZE_CONTRACT, frame)

    # Assert
    assert report.violations == ()
    assert report.total_rows == 1
    assert len(report.rules_checked) > 0
    assert report.as_metrics()["passed"] is True


def test_validate_layer_when_required_column_null_then_schema_error() -> None:
    # Arrange
    frame = _frame(tender_id=None)

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_id"):
        validate_layer(BRONZE_CONTRACT, frame)


def test_validate_layer_when_column_missing_then_schema_error() -> None:
    # Arrange
    contract = LayerContract(name="test", rules=(ColumnRule("nope"),))
    frame = pl.DataFrame({"tender_value": [1]})

    # Act / Assert
    with pytest.raises(SchemaError, match="nope"):
        validate_layer(contract, frame)


def test_validate_layer_when_dtype_mismatch_then_schema_error() -> None:
    # Arrange
    contract = LayerContract(name="test", rules=(ColumnRule("tender_value", dtype=pl.Int64),))
    frame = pl.DataFrame({"tender_value": [1.5]})

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_value"):
        validate_layer(contract, frame)


def test_validate_layer_when_cpv2_not_two_digits_then_schema_error() -> None:
    # Arrange
    frame = _frame(main_cpv_2_digit="9")

    # Act / Assert
    with pytest.raises(SchemaError, match="main_cpv_2_digit"):
        validate_layer(BRONZE_CONTRACT, frame)


def test_validate_layer_when_cpv4_non_numeric_then_schema_error() -> None:
    # Arrange
    frame = _frame(main_cpv_4_digit="09AB")

    # Act / Assert
    with pytest.raises(SchemaError, match="main_cpv_4_digit"):
        validate_layer(BRONZE_CONTRACT, frame)


def test_validate_layer_when_cpv_column_null_then_regex_not_checked() -> None:
    # Arrange
    frame = _frame(main_cpv_2_digit=None)

    # Act
    report = validate_layer(BRONZE_CONTRACT, frame)

    # Assert
    assert report.violations == ()


def test_validate_layer_when_supplier_id_foreign_scheme_then_allowed() -> None:
    # Arrange: реальні дані містять недокументовані іноземні схеми ("GB-COH ..."), формат не обмежується
    frame = _frame(buyer_id="GB-COH 26522204", procuring_entity_id="GB-COH 26522204", supplier_id="UA-FIN 3144924")

    # Act
    report = validate_layer(BRONZE_CONTRACT, frame)

    # Assert
    assert report.violations == ()


def test_validate_layer_when_tender_value_negative_then_schema_error() -> None:
    # Arrange
    frame = _frame(tender_value=-1)

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_value"):
        validate_layer(BRONZE_CONTRACT, frame)


def test_validate_layer_when_tender_value_zero_then_allowed() -> None:
    # Arrange
    frame = _frame(tender_value=0)

    # Act
    report = validate_layer(BRONZE_CONTRACT, frame)

    # Assert
    assert report.violations == ()


def test_validate_layer_when_published_date_year_below_2022_then_schema_error() -> None:
    # Arrange
    frame = _frame(published_date=datetime(2021, 12, 31, tzinfo=UTC))

    # Act / Assert
    with pytest.raises(SchemaError, match="published_date"):
        validate_layer(BRONZE_CONTRACT, frame)


def test_validate_layer_when_published_date_year_above_2025_then_schema_error() -> None:
    # Arrange
    frame = _frame(published_date=datetime(2026, 1, 1, tzinfo=UTC))

    # Act / Assert
    with pytest.raises(SchemaError, match="published_date"):
        validate_layer(BRONZE_CONTRACT, frame)


def test_validate_layer_when_year_column_diverges_from_published_date_then_range_uses_date() -> None:
    # Arrange: колонка year і фактична дата можуть розходитись у сирих даних (незалежні поля CSV)
    frame = _frame(year=2021, published_date=datetime(2023, 5, 15, tzinfo=UTC))

    # Act
    report = validate_layer(BRONZE_CONTRACT, frame)

    # Assert: рядок не фатальний саме тому, що діапазон перевіряється по published_date, а не по year
    assert report.violations == ()


def test_validate_layer_when_price_change_amount_negative_then_allowed() -> None:
    # Arrange: знак ціни delta ("price_change_amount") - легітимна знижка, контрактом не обмежується
    frame = _frame().with_columns(pl.lit(-2000).alias("price_change_amount"))

    # Act
    report = validate_layer(BRONZE_CONTRACT, frame)

    # Assert
    assert report.violations == ()


def test_validate_layer_when_two_rules_violated_then_both_reported() -> None:
    # Arrange: одночасне порушення двох різних правил має накопичуватись у звіті, а не гасити одне одне
    frame = _frame(tender_id=None, tender_value=-1)

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_id.*tender_value|tender_value.*tender_id"):
        validate_layer(BRONZE_CONTRACT, frame)


def test_validate_layer_when_violation_within_tolerance_then_reported_not_raised() -> None:
    # Arrange: 1 зіпсований рядок із 10 при допуску 20% - не фатально, але видно у звіті
    contract = LayerContract(name="test", rules=(ColumnRule("tender_value", min_value=0, max_violation_fraction=0.2),))
    frame = pl.DataFrame({"tender_value": [1, 2, 3, 4, 5, 6, 7, 8, 9, -1]})

    # Act
    report = validate_layer(contract, frame)

    # Assert
    assert len(report.violations) == 1
    assert report.violations[0].count == 1
    assert report.violations[0].fraction == pytest.approx(0.1)
    assert report.as_metrics()["passed"] is True


def test_validate_layer_when_violation_exceeds_tolerance_then_schema_error() -> None:
    # Arrange
    contract = LayerContract(name="test", rules=(ColumnRule("tender_value", min_value=0, max_violation_fraction=0.05),))
    frame = pl.DataFrame({"tender_value": [1, 2, 3, 4, 5, 6, 7, 8, 9, -1]})

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_value"):
        validate_layer(contract, frame)


def test_validate_layer_when_null_violation_within_tolerance_then_reported_not_raised() -> None:
    # Arrange
    contract = LayerContract(
        name="test", rules=(ColumnRule("tender_value", nullable=False, max_violation_fraction=0.5),)
    )
    frame = pl.DataFrame({"tender_value": [1, None, 3, 4]})

    # Act
    report = validate_layer(contract, frame)

    # Assert
    assert report.violations[0].kind == "null"
    assert report.as_metrics()["passed"] is True


def test_validate_layer_when_regex_violation_within_tolerance_then_reported_not_raised() -> None:
    # Arrange
    contract = LayerContract(name="test", rules=(ColumnRule("code", regex=r"^\d{2}$", max_violation_fraction=0.5),))
    frame = pl.DataFrame({"code": ["09", "9", "12", "13"]})

    # Act
    report = validate_layer(contract, frame)

    # Assert
    assert report.violations[0].kind == "regex"
    assert report.as_metrics()["passed"] is True


def test_column_rule_when_regex_and_range_combined_then_value_error() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="regex"):
        ColumnRule("x", regex=r"^\d+$", min_value=0)


_VALID_SILVER: dict[str, object] = {
    "id": "a" * 32,
    "cpv5": "09134",
    "cpv2": "09",
    "cpv4": "0913",
    "segment": "B",
    "tender_value_kop": 5_000_000,
    "threshold_applied_kop": 5_000_000,
    "is_above_salient_threshold": True,
    "threshold_applicable": True,
    "regime_date": date(2023, 6, 1),
    "contract_date_signed": date(2023, 6, 1),
    "supplier_region": "Київська область",
}

_SILVER_OVERRIDES: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.String,
    "cpv5": pl.String,
    "cpv2": pl.String,
    "cpv4": pl.String,
    "segment": pl.String,
    "tender_value_kop": pl.Int64,
    "threshold_applied_kop": pl.Int64,
    "is_above_salient_threshold": pl.Boolean,
    "threshold_applicable": pl.Boolean,
    "regime_date": pl.Date,
    "contract_date_signed": pl.Date,
    "supplier_region": pl.String,
}


def _silver_frame(**overrides: object) -> pl.DataFrame:
    """Один валідний рядок silver із точковими замінами."""
    return pl.DataFrame([_VALID_SILVER | overrides], schema_overrides=_SILVER_OVERRIDES)


def test_validate_layer_when_silver_row_valid_then_passes() -> None:
    # Act
    report = validate_layer(SILVER_CONTRACT, _silver_frame())

    # Assert
    assert report.violations == ()
    assert report.as_metrics()["passed"] is True


def test_validate_layer_when_cpv5_not_five_digits_then_schema_error() -> None:
    # Act / Assert
    with pytest.raises(SchemaError, match="cpv5"):
        validate_layer(SILVER_CONTRACT, _silver_frame(cpv5="123"))


def test_validate_layer_when_segment_outside_letters_then_schema_error() -> None:
    # Act / Assert
    with pytest.raises(SchemaError, match="segment"):
        validate_layer(SILVER_CONTRACT, _silver_frame(segment="Z"))


def test_validate_layer_when_threshold_applicable_but_applied_null_then_schema_error() -> None:
    # Act / Assert
    with pytest.raises(SchemaError, match="threshold_applied_kop"):
        validate_layer(SILVER_CONTRACT, _silver_frame(threshold_applied_kop=None))


def test_validate_layer_when_threshold_not_applicable_and_applied_null_then_allowed() -> None:
    # Arrange: поза застосовністю порогові колонки навмисно порожні
    frame = _silver_frame(threshold_applicable=False, threshold_applied_kop=None, is_above_salient_threshold=None)

    # Act
    report = validate_layer(SILVER_CONTRACT, frame)

    # Assert
    assert report.violations == ()


def test_validate_layer_when_silver_contract_date_and_region_null_then_allowed() -> None:
    # Arrange: обидві нові колонки nullable - незбагачені рядки проходять без fatal
    frame = _silver_frame(contract_date_signed=None, supplier_region=None)

    # Act
    report = validate_layer(SILVER_CONTRACT, frame)

    # Assert
    assert not report.fatal


def test_validate_layer_when_contract_date_year_outside_period_then_fatal() -> None:
    # Arrange: рік поза 2022-2025 у єдиному рядку - частка 100% далеко за толерантністю 0.1%
    frame = _silver_frame(contract_date_signed=date(2019, 1, 1))

    # Act / Assert
    with pytest.raises(SchemaError, match="contract_date_signed"):
        validate_layer(SILVER_CONTRACT, frame)


def test_column_rule_when_allowed_and_regex_combined_then_value_error() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="allowed"):
        ColumnRule("x", allowed=frozenset({"A"}), regex=r"^A$")


def test_validate_layer_when_empty_frame_then_no_violations() -> None:
    # Arrange
    contract = LayerContract(name="test", rules=(ColumnRule("tender_value", nullable=False, min_value=0),))
    frame = pl.DataFrame({"tender_value": pl.Series([], dtype=pl.Int64)})

    # Act
    report = validate_layer(contract, frame)

    # Assert
    assert report.total_rows == 0
    assert report.violations == ()


def test_column_rule_when_unique_and_regex_combined_then_value_error() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="unique"):
        ColumnRule("x", unique=True, regex=r"^\d+$")


def test_validate_layer_when_unique_column_has_duplicate_then_schema_error() -> None:
    # Arrange
    contract = LayerContract(name="test", rules=(ColumnRule("id", nullable=False, unique=True),))
    frame = pl.DataFrame({"id": ["a", "b", "a"]})

    # Act / Assert
    with pytest.raises(SchemaError, match="id"):
        validate_layer(contract, frame)


def test_validate_layer_when_unique_column_all_distinct_then_no_violations() -> None:
    # Arrange
    contract = LayerContract(name="test", rules=(ColumnRule("id", nullable=False, unique=True),))
    frame = pl.DataFrame({"id": ["a", "b", "c"]})

    # Act
    report = validate_layer(contract, frame)

    # Assert
    assert report.violations == ()


def test_validate_layer_when_unique_column_has_null_then_null_not_counted_as_duplicate() -> None:
    # Arrange: null перевіряється окремим правилом nullable, не duplicate
    contract = LayerContract(name="test", rules=(ColumnRule("id", unique=True),))
    frame = pl.DataFrame({"id": [None, None, "a"]}, schema={"id": pl.String})

    # Act
    report = validate_layer(contract, frame)

    # Assert
    assert report.violations == ()


_VALID_MART_TENDER: dict[str, object] = {
    "tender_id": "a" * 32,
    "tender_code": "UA-2023-06-01-000001",
    "year": 2023,
    "regime_date": date(2023, 6, 1),
    "procurement_method_type": "reporting",
    "segment": "A",
    "cpv2": "09",
    "cpv4": "0913",
    "cpv5": "09134",
    "enriched": True,
    "supplier_name": "ТОВ «Приклад»",
    "supplier_name_masked": False,
    "score_final": None,
    "indicators": "{}",
    "tender_value": Decimal("5000000.00"),
    "award_value": Decimal("4800000.00"),
    "contract_amount_net": Decimal("4000000.00"),
    "threshold_applied": Decimal("200000.00"),
    "disclosure": "mandatory",
}

_MART_TENDER_OVERRIDES: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "tender_code": pl.String,
    "year": pl.Int64,
    "regime_date": pl.Date,
    "procurement_method_type": pl.String,
    "segment": pl.String,
    "cpv2": pl.String,
    "cpv4": pl.String,
    "cpv5": pl.String,
    "enriched": pl.Boolean,
    "supplier_name": pl.String,
    "supplier_name_masked": pl.Boolean,
    "score_final": pl.Float64,
    "indicators": pl.String,
    "tender_value": pl.Decimal(18, 2),
    "award_value": pl.Decimal(18, 2),
    "contract_amount_net": pl.Decimal(18, 2),
    "threshold_applied": pl.Decimal(18, 2),
    "disclosure": pl.String,
}


def _mart_tender_frame(**overrides: object) -> pl.DataFrame:
    """Два валідні рядки mart_tender (для перевірки unique потрібно мінімум два) з точковими замінами."""
    first = _VALID_MART_TENDER | overrides
    second = _VALID_MART_TENDER | {"tender_id": "b" * 32} | overrides
    return pl.DataFrame([first, second], schema_overrides=_MART_TENDER_OVERRIDES)


def test_gold_contract_when_mart_tender_valid_then_no_violations() -> None:
    # Act
    report = validate_layer(GOLD_CONTRACT["mart_tender"], _mart_tender_frame())

    # Assert
    assert report.violations == ()


def test_gold_contract_when_mart_tender_id_duplicated_then_schema_error() -> None:
    # Arrange
    frame = _mart_tender_frame(tender_id="a" * 32)

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_id"):
        validate_layer(GOLD_CONTRACT["mart_tender"], frame)


def test_gold_contract_when_score_final_at_probability_bounds_then_no_violations() -> None:
    # Arrange: 0,0 і 1,0 - досяжні значення сигмоїди, самі межі діапазону належать йому
    frame = pl.DataFrame(
        [_VALID_MART_TENDER | {"score_final": 0.0}, _VALID_MART_TENDER | {"tender_id": "b" * 32, "score_final": 1.0}],
        schema_overrides=_MART_TENDER_OVERRIDES,
    )

    # Act
    report = validate_layer(GOLD_CONTRACT["mart_tender"], frame)

    # Assert
    assert report.violations == ()


def test_gold_contract_when_score_final_above_max_then_schema_error() -> None:
    # Arrange: бал поза ймовірністю - одразу за верхньою межею, а не на порядок більший
    frame = _mart_tender_frame(score_final=1.0001)

    # Act / Assert
    with pytest.raises(SchemaError, match="score_final"):
        validate_layer(GOLD_CONTRACT["mart_tender"], frame)


def test_gold_contract_when_score_final_is_raw_log_odds_then_schema_error() -> None:
    # Arrange: від'ємний бал означає, що у вітрину потрапив сирий log-odds замість сигмоїди -
    # у старому діапазоні NUMERIC(6,3) така підміна проходила мовчки й лише зсувала всі ранги
    frame = _mart_tender_frame(score_final=-2.5)

    # Act / Assert
    with pytest.raises(SchemaError, match="score_final"):
        validate_layer(GOLD_CONTRACT["mart_tender"], frame)


def test_gold_contract_when_tender_value_is_int64_kopecks_then_schema_error() -> None:
    # Arrange: silver-копійки (Int64) замість gold-Decimal(18,2) - тихе завищення суми в 100 разів при COPY
    frame = _mart_tender_frame().with_columns(pl.lit(500_000_000).cast(pl.Int64).alias("tender_value"))

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_value"):
        validate_layer(GOLD_CONTRACT["mart_tender"], frame)


def test_gold_contract_when_award_value_is_float64_then_schema_error() -> None:
    # Arrange: Float64 замість Decimal(18,2) - заборонений тип для грошей (CLAUDE.md §4)
    frame = _mart_tender_frame().with_columns(pl.lit(4_800_000.0).cast(pl.Float64).alias("award_value"))

    # Act / Assert
    with pytest.raises(SchemaError, match="award_value"):
        validate_layer(GOLD_CONTRACT["mart_tender"], frame)


def test_gold_contract_when_disclosure_outside_allowed_then_schema_error() -> None:
    # Arrange
    frame = _mart_tender_frame(disclosure="unknown")

    # Act / Assert
    with pytest.raises(SchemaError, match="disclosure"):
        validate_layer(GOLD_CONTRACT["mart_tender"], frame)


def test_gold_contract_when_masked_flag_set_and_name_not_replaced_then_schema_error() -> None:
    # Arrange: предикат маскування спрацював за вихідним 10-значним кодом, але ПІБ лишився у вітрині
    frame = _mart_tender_frame(supplier_name_masked=True, supplier_name="Іваненко Іван Іванович")

    # Act / Assert
    with pytest.raises(SchemaError, match="supplier_name"):
        validate_layer(GOLD_CONTRACT["mart_tender"], frame)


def test_gold_contract_when_masked_flag_set_and_name_replaced_then_no_violations() -> None:
    # Arrange: та сама пара рядків із застосованою заміною
    frame = _mart_tender_frame(supplier_name_masked=True, supplier_name=MASKED_SUPPLIER_NAME)

    # Act
    report = validate_layer(GOLD_CONTRACT["mart_tender"], frame)

    # Assert
    assert report.violations == ()


def test_gold_contract_when_masked_flag_unset_then_any_supplier_name_allowed() -> None:
    # Arrange: 8-значний ЄДРПОУ з чинною контрольною сумою - правило маскування на рядок не діє
    frame = _mart_tender_frame(supplier_name_masked=False, supplier_name="ФОП Іваненко І. І.")

    # Act
    report = validate_layer(GOLD_CONTRACT["mart_tender"], frame)

    # Assert
    assert report.violations == ()


def test_gold_contract_when_masked_flag_set_and_name_null_then_allowed() -> None:
    # Arrange: довідник імен не має запису - порожнє значення ПІБ не розкриває, замінювати нічого
    frame = _mart_tender_frame(supplier_name_masked=True, supplier_name=None)

    # Act
    report = validate_layer(GOLD_CONTRACT["mart_tender"], frame)

    # Assert
    assert report.violations == ()


def test_gold_contract_when_masked_flag_null_then_schema_error() -> None:
    # Arrange: невідомий стан маскування означає непораховану гілку в gold.py, а не «не маскували»
    frame = _mart_tender_frame(supplier_name_masked=None)

    # Act / Assert
    with pytest.raises(SchemaError, match="supplier_name_masked"):
        validate_layer(GOLD_CONTRACT["mart_tender"], frame)


def test_gold_contract_when_dim_cpv_valid_then_no_violations() -> None:
    # Arrange
    frame = pl.DataFrame(
        {
            "cpv5": ["09134", "03111"],
            "cpv4": ["0913", "0311"],
            "cpv2": ["09", "03"],
            "name_uk": ["Газойлі", "Насіння"],
            "category": ["goods", "goods"],
        }
    )

    # Act
    report = validate_layer(GOLD_CONTRACT["dim_cpv"], frame)

    # Assert
    assert report.violations == ()


def test_gold_contract_when_dim_region_duplicated_then_schema_error() -> None:
    # Arrange
    frame = pl.DataFrame({"region": ["м. Київ", "м. Київ"], "name_uk": ["Київ", "Київ"]})

    # Act / Assert
    with pytest.raises(SchemaError, match="region"):
        validate_layer(GOLD_CONTRACT["dim_region"], frame)
