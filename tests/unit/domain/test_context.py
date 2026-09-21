from datetime import date

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.indicators.context import amount_to_threshold_ratio, log_amount, threshold_period_id
from varta.domain.thresholds import ThresholdResolver, ThresholdRow


def _floor(valid_from: date, valid_to: date | None, disclosure: str) -> ThresholdRow:
    """Рядок підлоги all/general: саме він задає покриття довідника й режим розкриття на дату."""
    return ThresholdRow(
        valid_from=valid_from,
        valid_to=valid_to,
        category="all",
        buyer_kind="general",
        threshold_uah=0,
        obligation="none",
        disclosure=disclosure,
        legal_source="test",
    )


def _resolver() -> ThresholdResolver:
    """Довідник із трьох періодів правил: межі 2022-02-28 і 2022-10-19."""
    return ThresholdResolver(
        [
            _floor(date(2022, 1, 1), date(2022, 2, 27), "mandatory"),
            _floor(date(2022, 2, 28), date(2022, 10, 18), "deferred"),
            _floor(date(2022, 10, 19), None, "voluntary"),
        ]
    )


def test_log_amount_when_uah_then_log1p_of_hryvnia_sum():
    # Arrange: 10 000 копійок = 100,00 грн, log1p(100) = ln(101)
    value_kop = 10_000

    # Act
    value = log_amount(value_kop, "UAH")

    # Assert
    assert value == pytest.approx(4.615120516841261, abs=1e-12)


def test_log_amount_when_large_uah_sum_then_log1p_of_hryvnia_sum():
    # Arrange: 100 000 копійок = 1000,00 грн, log1p(1000) = ln(1001)
    value_kop = 100_000

    # Act
    value = log_amount(value_kop, "UAH")

    # Assert
    assert value == pytest.approx(6.908754779315221, abs=1e-12)


def test_log_amount_when_zero_then_zero():
    # Arrange
    value_kop = 0

    # Act
    value = log_amount(value_kop, "UAH")

    # Assert
    assert value == 0.0


def test_log_amount_when_currency_not_uah_then_none():
    # Arrange
    value_kop = 10_000

    # Act
    value = log_amount(value_kop, "EUR")

    # Assert
    assert value is None


def test_log_amount_when_currency_unknown_then_none():
    # Arrange
    value_kop = 10_000

    # Act
    value = log_amount(value_kop, None)

    # Assert
    assert value is None


def test_log_amount_when_value_missing_then_none():
    # Arrange
    value_kop = None

    # Act
    value = log_amount(value_kop, "UAH")

    # Assert
    assert value is None


def test_log_amount_when_value_negative_then_schema_error():
    # Arrange
    value_kop = -1

    # Act / Assert
    with pytest.raises(SchemaError, match="невід'ємною"):
        log_amount(value_kop, "UAH")


def test_amount_to_threshold_ratio_when_threshold_applicable_then_ratio():
    # Arrange: 150 000,00 грн проти порога 100 000,00 грн
    value_kop, threshold_kop = 15_000_000, 10_000_000

    # Act
    ratio = amount_to_threshold_ratio(value_kop, threshold_kop, applicable=True)

    # Assert
    assert ratio == 1.5


def test_amount_to_threshold_ratio_when_value_equals_threshold_then_one():
    # Arrange
    value_kop = threshold_kop = 5_000_000

    # Act
    ratio = amount_to_threshold_ratio(value_kop, threshold_kop, applicable=True)

    # Assert
    assert ratio == 1.0


def test_amount_to_threshold_ratio_when_value_below_threshold_then_less_than_one():
    # Arrange: 99 000,00 грн проти порога 100 000,00 грн
    value_kop, threshold_kop = 9_900_000, 10_000_000

    # Act
    ratio = amount_to_threshold_ratio(value_kop, threshold_kop, applicable=True)

    # Assert
    assert ratio == 0.99


def test_amount_to_threshold_ratio_when_threshold_not_applicable_then_none():
    # Arrange
    value_kop, threshold_kop = 15_000_000, 10_000_000

    # Act
    ratio = amount_to_threshold_ratio(value_kop, threshold_kop, applicable=False)

    # Assert
    assert ratio is None


def test_amount_to_threshold_ratio_when_threshold_missing_then_none():
    # Arrange
    value_kop = 15_000_000

    # Act
    ratio = amount_to_threshold_ratio(value_kop, None, applicable=True)

    # Assert
    assert ratio is None


def test_amount_to_threshold_ratio_when_threshold_zero_then_none():
    # Arrange: підлога драбини з нульовим порогом - відношення не визначене, а не нескінченне
    value_kop, threshold_kop = 15_000_000, 0

    # Act
    ratio = amount_to_threshold_ratio(value_kop, threshold_kop, applicable=True)

    # Assert
    assert ratio is None


def test_amount_to_threshold_ratio_when_value_missing_then_none():
    # Arrange
    threshold_kop = 10_000_000

    # Act
    ratio = amount_to_threshold_ratio(None, threshold_kop, applicable=True)

    # Assert
    assert ratio is None


def test_amount_to_threshold_ratio_when_value_negative_then_schema_error():
    # Arrange
    value_kop, threshold_kop = -1, 10_000_000

    # Act / Assert
    with pytest.raises(SchemaError, match="невід'ємною"):
        amount_to_threshold_ratio(value_kop, threshold_kop, applicable=True)


def test_threshold_period_id_when_date_in_first_period_then_zero():
    # Arrange
    resolver = _resolver()

    # Act
    period = threshold_period_id(date(2022, 1, 15), resolver)

    # Assert
    assert period == 0


def test_threshold_period_id_when_date_in_second_period_then_one():
    # Arrange
    resolver = _resolver()

    # Act
    period = threshold_period_id(date(2022, 5, 1), resolver)

    # Assert
    assert period == 1


def test_threshold_period_id_when_date_on_boundary_then_new_period():
    # Arrange: межа - це valid_from нового періоду, тому день межі належить уже йому
    resolver = _resolver()

    # Act
    period = threshold_period_id(date(2022, 10, 19), resolver)

    # Assert
    assert period == 2


def test_threshold_period_id_when_date_before_boundary_then_previous_period():
    # Arrange
    resolver = _resolver()

    # Act
    period = threshold_period_id(date(2022, 10, 18), resolver)

    # Assert
    assert period == 1


def test_threshold_period_id_when_date_in_open_ended_period_then_last_period():
    # Arrange
    resolver = _resolver()

    # Act
    period = threshold_period_id(date(2025, 7, 1), resolver)

    # Assert
    assert period == 2


def test_threshold_period_id_when_date_outside_reference_coverage_then_none():
    # Arrange: довідник покриває лише 2022 рік
    resolver = ThresholdResolver([_floor(date(2022, 1, 1), date(2022, 12, 31), "mandatory")])

    # Act
    period = threshold_period_id(date(2021, 12, 31), resolver)

    # Assert
    assert period is None
