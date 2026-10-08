import pytest

from varta.core.exceptions import SchemaError, ScoringError
from varta.domain.scoring.support import (
    ModelSupport,
    support_design_columns,
    support_exclusion,
    threshold_band,
    threshold_band_indicators,
    winsorize_value_kop,
    winsorized_log_amount,
)

_OUTSIDE = "outside_model_support"
# Поріг 200 000,00 грн; межі смуг, коп.: 0,9 -> 18 000 000, 1,1 -> 22 000 000, 1,25 -> 25 000 000, 1,5 -> 30 000 000.
_THRESHOLD_KOP = 20_000_000
_NO_BAND = {
    "threshold_band_lt_0_90": 0,
    "threshold_band_0_90_1_00": 0,
    "threshold_band_1_00_1_10": 0,
    "threshold_band_1_10_1_25": 0,
    "threshold_band_1_25_1_50": 0,
    "threshold_band_ge_1_50": 0,
}


def _support() -> ModelSupport:
    """Підтримка від 50 000,00 до 20 000 000,00 грн: p1 і p99 умовного навчального вікна."""
    return ModelSupport(min_value_kop=5_000_000, max_value_kop=2_000_000_000)


def test_support_exclusion_when_mandatory_uah_inside_bounds_then_in_support():
    # Arrange: 1 600 000,00 грн - типова сума навчальних процедур
    value_kop = 160_000_000

    # Act
    reason = support_exclusion(value_kop, "UAH", "mandatory", _support())

    # Assert
    assert reason is None


def test_support_exclusion_when_amount_equals_lower_bound_then_in_support():
    # Arrange
    value_kop = 5_000_000

    # Act
    reason = support_exclusion(value_kop, "UAH", "mandatory", _support())

    # Assert
    assert reason is None


def test_support_exclusion_when_amount_equals_upper_bound_then_in_support():
    # Arrange
    value_kop = 2_000_000_000

    # Act
    reason = support_exclusion(value_kop, "UAH", "mandatory", _support())

    # Assert
    assert reason is None


def test_support_exclusion_when_bounds_coincide_and_amount_equal_then_in_support():
    # Arrange
    support = ModelSupport(min_value_kop=5_000_000, max_value_kop=5_000_000)

    # Act
    reason = support_exclusion(5_000_000, "UAH", "mandatory", support)

    # Assert
    assert reason is None


def test_support_exclusion_when_amount_one_kopiyka_below_lower_bound_then_outside_model_support():
    # Arrange
    value_kop = 4_999_999

    # Act
    reason = support_exclusion(value_kop, "UAH", "mandatory", _support())

    # Assert
    assert reason == _OUTSIDE


def test_support_exclusion_when_amount_one_kopiyka_above_upper_bound_then_outside_model_support():
    # Arrange
    value_kop = 2_000_000_001

    # Act
    reason = support_exclusion(value_kop, "UAH", "mandatory", _support())

    # Assert
    assert reason == _OUTSIDE


def test_support_exclusion_when_voluntary_amount_inside_bounds_then_outside_model_support():
    # Arrange: сума в межах, але добровільне розкриття дає самовідібрану сукупність
    value_kop = 160_000_000

    # Act
    reason = support_exclusion(value_kop, "UAH", "voluntary", _support())

    # Assert
    assert reason == _OUTSIDE


def test_support_exclusion_when_deferred_disclosure_then_outside_model_support():
    # Arrange
    value_kop = 160_000_000

    # Act
    reason = support_exclusion(value_kop, "UAH", "deferred", _support())

    # Assert
    assert reason == _OUTSIDE


def test_support_exclusion_when_disclosure_unknown_then_outside_model_support():
    # Arrange: у вікні без порогів режим розкриття не визначений
    value_kop = 160_000_000

    # Act
    reason = support_exclusion(value_kop, "UAH", None, _support())

    # Assert
    assert reason == _OUTSIDE


def test_support_exclusion_when_amount_missing_then_outside_model_support():
    # Arrange
    value_kop = None

    # Act
    reason = support_exclusion(value_kop, "UAH", "mandatory", _support())

    # Assert
    assert reason == _OUTSIDE


def test_support_exclusion_when_currency_not_uah_then_outside_model_support():
    # Arrange: межі в гривні, сума в доларах з ними непорівнянна
    value_kop = 160_000_000

    # Act
    reason = support_exclusion(value_kop, "USD", "mandatory", _support())

    # Assert
    assert reason == _OUTSIDE


def test_support_exclusion_when_amount_negative_then_schema_error():
    # Arrange
    value_kop = -1

    # Act / Assert
    with pytest.raises(SchemaError):
        support_exclusion(value_kop, "UAH", "mandatory", _support())


def test_model_support_when_lower_bound_above_upper_then_scoring_error():
    # Arrange
    lower, upper = 2_000_000_001, 2_000_000_000

    # Act / Assert
    with pytest.raises(ScoringError):
        ModelSupport(min_value_kop=lower, max_value_kop=upper)


def test_model_support_when_lower_bound_negative_then_scoring_error():
    # Arrange
    lower, upper = -1, 2_000_000_000

    # Act / Assert
    with pytest.raises(ScoringError):
        ModelSupport(min_value_kop=lower, max_value_kop=upper)


def test_winsorize_value_kop_when_inside_bounds_then_unchanged():
    # Arrange
    value_kop = 160_000_000

    # Act
    clipped = winsorize_value_kop(value_kop, _support())

    # Assert
    assert clipped == 160_000_000


def test_winsorize_value_kop_when_below_lower_bound_then_lower_bound():
    # Arrange: 4 480,00 грн - медіана продуктової сукупності
    value_kop = 448_000

    # Act
    clipped = winsorize_value_kop(value_kop, _support())

    # Assert
    assert clipped == 5_000_000


def test_winsorize_value_kop_when_above_upper_bound_then_upper_bound():
    # Arrange
    value_kop = 90_000_000_000

    # Act
    clipped = winsorize_value_kop(value_kop, _support())

    # Assert
    assert clipped == 2_000_000_000


def test_winsorize_value_kop_when_equals_lower_bound_then_unchanged():
    # Arrange
    value_kop = 5_000_000

    # Act
    clipped = winsorize_value_kop(value_kop, _support())

    # Assert
    assert clipped == 5_000_000


def test_winsorize_value_kop_when_negative_then_schema_error():
    # Arrange
    value_kop = -100

    # Act / Assert
    with pytest.raises(SchemaError):
        winsorize_value_kop(value_kop, _support())


def test_winsorized_log_amount_when_below_lower_bound_then_log_of_lower_bound():
    # Arrange: нижня межа 50 000,00 грн, log1p(50 000) = ln(50 001)
    value_kop = 20_000

    # Act
    value = winsorized_log_amount(value_kop, "UAH", _support())

    # Assert
    assert value == pytest.approx(10.819798284210286, abs=1e-12)


def test_winsorized_log_amount_when_above_upper_bound_then_log_of_upper_bound():
    # Arrange: верхня межа 20 000 000,00 грн, log1p(2e7) = ln(20 000 001)
    value_kop = 90_000_000_000

    # Act
    value = winsorized_log_amount(value_kop, "UAH", _support())

    # Assert
    assert value == pytest.approx(16.811242881518265, abs=1e-12)


def test_winsorized_log_amount_when_amount_missing_then_none():
    # Arrange
    value_kop = None

    # Act
    value = winsorized_log_amount(value_kop, "UAH", _support())

    # Assert
    assert value is None


def test_winsorized_log_amount_when_currency_not_uah_then_none():
    # Arrange
    value_kop = 160_000_000

    # Act
    value = winsorized_log_amount(value_kop, "EUR", _support())

    # Assert
    assert value is None


@pytest.mark.parametrize(
    ("value_kop", "expected"),
    [
        (18_000_000, "threshold_band_0_90_1_00"),
        (20_000_000, "threshold_band_1_00_1_10"),
        (22_000_000, "threshold_band_1_10_1_25"),
        (25_000_000, "threshold_band_1_25_1_50"),
        (30_000_000, "threshold_band_ge_1_50"),
    ],
)
def test_threshold_band_when_amount_on_edge_then_edge_opens_upper_band(value_kop, expected):
    # Arrange
    threshold_kop = _THRESHOLD_KOP

    # Act
    band = threshold_band(value_kop, threshold_kop, applicable=True)

    # Assert
    assert band == expected


@pytest.mark.parametrize(
    ("value_kop", "expected"),
    [
        (17_999_999, "threshold_band_lt_0_90"),
        (19_999_999, "threshold_band_0_90_1_00"),
        (21_999_999, "threshold_band_1_00_1_10"),
        (24_999_999, "threshold_band_1_10_1_25"),
        (29_999_999, "threshold_band_1_25_1_50"),
    ],
)
def test_threshold_band_when_amount_one_kopiyka_below_edge_then_lower_band(value_kop, expected):
    # Arrange
    threshold_kop = _THRESHOLD_KOP

    # Act
    band = threshold_band(value_kop, threshold_kop, applicable=True)

    # Assert
    assert band == expected


def test_threshold_band_when_amount_zero_then_lowest_band():
    # Arrange
    value_kop = 0

    # Act
    band = threshold_band(value_kop, _THRESHOLD_KOP, applicable=True)

    # Assert
    assert band == "threshold_band_lt_0_90"


def test_threshold_band_when_threshold_unknown_then_no_band():
    # Arrange
    threshold_kop = None

    # Act
    band = threshold_band(20_000_000, threshold_kop, applicable=True)

    # Assert
    assert band is None


def test_threshold_band_when_threshold_not_applicable_then_no_band():
    # Arrange
    applicable = False

    # Act
    band = threshold_band(20_000_000, _THRESHOLD_KOP, applicable=applicable)

    # Assert
    assert band is None


def test_threshold_band_when_threshold_zero_then_no_band():
    # Arrange: нульовий поріг не задає відношення
    threshold_kop = 0

    # Act
    band = threshold_band(20_000_000, threshold_kop, applicable=True)

    # Assert
    assert band is None


def test_threshold_band_when_amount_missing_then_no_band():
    # Arrange
    value_kop = None

    # Act
    band = threshold_band(value_kop, _THRESHOLD_KOP, applicable=True)

    # Assert
    assert band is None


def test_threshold_band_when_amount_negative_then_schema_error():
    # Arrange
    value_kop = -1

    # Act / Assert
    with pytest.raises(SchemaError):
        threshold_band(value_kop, _THRESHOLD_KOP, applicable=True)


def test_threshold_band_indicators_when_amount_at_threshold_then_single_band_set():
    # Arrange
    value_kop = 20_000_000

    # Act
    indicators = threshold_band_indicators(value_kop, _THRESHOLD_KOP, applicable=True)

    # Assert
    assert indicators == {
        "threshold_band_lt_0_90": 0,
        "threshold_band_0_90_1_00": 0,
        "threshold_band_1_00_1_10": 1,
        "threshold_band_1_10_1_25": 0,
        "threshold_band_1_25_1_50": 0,
        "threshold_band_ge_1_50": 0,
    }


def test_threshold_band_indicators_when_threshold_unknown_then_all_bands_zero():
    # Arrange: невідомий поріг - відсутність смуги, а не окрема категорія з власним коефіцієнтом
    threshold_kop = None

    # Act
    indicators = threshold_band_indicators(20_000_000, threshold_kop, applicable=True)

    # Assert
    assert indicators == _NO_BAND


def test_threshold_band_indicators_when_threshold_not_applicable_then_all_bands_zero():
    # Arrange
    applicable = False

    # Act
    indicators = threshold_band_indicators(20_000_000, _THRESHOLD_KOP, applicable=applicable)

    # Assert
    assert indicators == _NO_BAND


def test_support_design_columns_when_reserved_codes_fitted_then_only_dictionary_levels_get_columns():
    # Arrange: коди 0/1/2 - невідомо, не збагачено, відсутнє; вони не стають колонками
    levels = {
        "category_code": (0, 1, 2, 3),
        "cpv2_code": (4, 3),
        "cpv4_code": (5,),
        "method_code": (2, 3),
        "entity_kind_code": (0, 1, 3),
        "buyer_region_code": (1,),
    }

    # Act
    columns = support_design_columns(levels)

    # Assert
    assert columns == (
        "log_amount",
        "threshold_band_lt_0_90",
        "threshold_band_0_90_1_00",
        "threshold_band_1_00_1_10",
        "threshold_band_1_10_1_25",
        "threshold_band_1_25_1_50",
        "threshold_band_ge_1_50",
        "audit_known_outcomes_365d",
        "audit_positive_outcomes_365d",
        "audit_laplace_rate_365d",
        "audit_published_conclusions_365d",
        "audit_days_since_last_conclusion",
        "in_salient_band_1pct",
        "distance_to_salient_threshold",
        "series_length",
        "series_sum_crosses_threshold",
        "buyer_hhi_window",
        "top_supplier_share_window",
        "pair_first_time",
        "pair_prior_count_365d",
        "category_code==3",
        "cpv2_code==3",
        "cpv2_code==4",
        "cpv4_code==5",
        "method_code==3",
        "entity_kind_code==3",
    )


def test_support_design_columns_when_categorical_feature_missing_then_scoring_error():
    # Arrange
    levels = {"category_code": (3,), "cpv2_code": (3,), "cpv4_code": (3,), "method_code": (3,)}

    # Act / Assert
    with pytest.raises(ScoringError):
        support_design_columns(levels)


def test_support_design_columns_when_levels_name_feature_outside_model_then_scoring_error():
    # Arrange: місяць вилучено з моделі, тож словник для нього - ознака розбіжності препроцесора
    levels = {
        "category_code": (3,),
        "cpv2_code": (3,),
        "cpv4_code": (3,),
        "method_code": (3,),
        "entity_kind_code": (3,),
        "buyer_region_code": (3,),
        "month": (3,),
    }

    # Act / Assert
    with pytest.raises(ScoringError):
        support_design_columns(levels)
