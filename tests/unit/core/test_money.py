from decimal import Decimal

import pytest

from varta.core.exceptions import SchemaError
from varta.core.money import from_kopiyky, net_from_gross, parse_amount, to_kopiyky


@pytest.mark.parametrize(
    ("hryvnia", "expected"),
    [
        (Decimal("0"), 0),
        (Decimal("0.01"), 1),
        (Decimal("1"), 100),
        (Decimal("1234.56"), 123456),
        (Decimal("-1234.56"), -123456),
    ],
)
def test_to_kopiyky_when_two_decimal_places_then_exact_integer(hryvnia: Decimal, expected: int) -> None:
    result = to_kopiyky(hryvnia)

    assert result == expected


@pytest.mark.parametrize(
    ("hryvnia", "expected"),
    [
        (Decimal("0.004"), 0),
        (Decimal("0.005"), 1),
        (Decimal("0.006"), 1),
        (Decimal("1.005"), 101),
        (Decimal("1.004"), 100),
    ],
)
def test_to_kopiyky_when_third_decimal_place_then_half_up(hryvnia: Decimal, expected: int) -> None:
    result = to_kopiyky(hryvnia)

    assert result == expected


@pytest.mark.parametrize(
    ("hryvnia", "expected"),
    [
        (Decimal("-0.004"), 0),
        (Decimal("-0.005"), -1),
        (Decimal("-1.005"), -101),
    ],
)
def test_to_kopiyky_when_negative_tie_then_rounds_away_from_zero(hryvnia: Decimal, expected: int) -> None:
    result = to_kopiyky(hryvnia)

    assert result == expected


@pytest.mark.parametrize(
    ("hryvnia", "expected"),
    [
        (Decimal("1000000000000000"), 100000000000000000),
        (Decimal("1000000000000000.01"), 100000000000000001),
        (Decimal("-1000000000000000.01"), -100000000000000001),
    ],
)
def test_to_kopiyky_when_amount_above_10e15_then_no_precision_loss(hryvnia: Decimal, expected: int) -> None:
    result = to_kopiyky(hryvnia)

    assert result == expected


@pytest.mark.parametrize(
    ("kopiyky", "expected"),
    [
        (0, Decimal("0.00")),
        (1, Decimal("0.01")),
        (100, Decimal("1.00")),
        (123456, Decimal("1234.56")),
        (-123456, Decimal("-1234.56")),
        (100000000000000001, Decimal("1000000000000000.01")),
    ],
)
def test_from_kopiyky_when_integer_kopiyky_then_hryvnia_with_two_places(kopiyky: int, expected: Decimal) -> None:
    result = from_kopiyky(kopiyky)

    assert result == expected


def test_from_kopiyky_when_value_exceeds_context_precision_then_schema_error() -> None:
    kopiyky = 10**30

    with pytest.raises(SchemaError):
        from_kopiyky(kopiyky)


def test_from_kopiyky_when_whole_hryvnia_then_scale_is_two() -> None:
    kopiyky = 100

    result = from_kopiyky(kopiyky)

    assert result.as_tuple().exponent == -2


@pytest.mark.parametrize(
    ("hryvnia"),
    [
        Decimal("0.00"),
        Decimal("0.01"),
        Decimal("-0.01"),
        Decimal("1234.56"),
        Decimal("-1234.56"),
        Decimal("1000000000000000.01"),
    ],
)
def test_from_kopiyky_when_applied_to_to_kopiyky_then_round_trip_is_identity(hryvnia: Decimal) -> None:
    result = from_kopiyky(to_kopiyky(hryvnia))

    assert result == hryvnia


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", 0),
        ("1234.56", 123456),
        ("1234,56", 123456),
        ("-1234.56", -123456),
        ("1000000000000000,01", 100000000000000001),
    ],
)
def test_parse_amount_when_plain_string_then_kopiyky(raw: str, expected: int) -> None:
    result = parse_amount(raw)

    assert result == expected


@pytest.mark.parametrize(
    "raw",
    [
        " 1 234,56 ",
        "1\xa0234,56",
        "1\u202f234,56",
        "1\u2009234,56",
        "\t1234,56\n",
    ],
)
def test_parse_amount_when_string_has_separators_then_kopiyky(raw: str) -> None:
    result = parse_amount(raw)

    assert result == 123456


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Decimal("1234.56"), 123456),
        (Decimal("0"), 0),
        (Decimal("0.005"), 1),
    ],
)
def test_parse_amount_when_decimal_input_then_kopiyky(value: Decimal, expected: int) -> None:
    result = parse_amount(value)

    assert result == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1234.56, 123456),
        (0.0, 0),
        (-1234.56, -123456),
    ],
)
def test_parse_amount_when_float_input_then_kopiyky_without_binary_drift(value: float, expected: int) -> None:
    result = parse_amount(value)

    assert result == expected


def test_parse_amount_when_float_is_not_representable_then_decimal_form_of_literal_used() -> None:
    # 1.115 у двійковому поданні трохи менше за 1.115, тож Decimal(float) дав би 111 замість 112
    value = 1.115

    result = parse_amount(value)

    assert result == 112


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "\xa0",
    ],
)
def test_parse_amount_when_string_is_empty_then_schema_error(raw: str) -> None:
    with pytest.raises(SchemaError):
        parse_amount(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "abc",
        "12,34,56",
        "1.2.3",
        "12 грн",
        "--1",
    ],
)
def test_parse_amount_when_string_is_not_a_number_then_schema_error(raw: str) -> None:
    with pytest.raises(SchemaError):
        parse_amount(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "NaN",
        "Infinity",
        "-Infinity",
    ],
)
def test_parse_amount_when_string_is_not_finite_then_schema_error(raw: str) -> None:
    with pytest.raises(SchemaError):
        parse_amount(raw)


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_parse_amount_when_float_is_not_finite_then_schema_error(value: float) -> None:
    with pytest.raises(SchemaError):
        parse_amount(value)


@pytest.mark.parametrize(
    "value",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_parse_amount_when_decimal_is_not_finite_then_schema_error(value: Decimal) -> None:
    with pytest.raises(SchemaError):
        parse_amount(value)


def test_to_kopiyky_when_value_is_not_finite_then_schema_error() -> None:
    value = Decimal("NaN")

    with pytest.raises(SchemaError):
        to_kopiyky(value)


@pytest.mark.parametrize(
    "raw",
    [
        "1e30",
        "1E999",
    ],
)
def test_parse_amount_when_value_exceeds_context_precision_then_schema_error(raw: str) -> None:
    with pytest.raises(SchemaError):
        parse_amount(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "1,500",
        "12,345",
        "-1,500",
        "123,456",
    ],
)
def test_parse_amount_when_comma_is_followed_by_three_trailing_digits_then_schema_error(raw: str) -> None:
    with pytest.raises(SchemaError):
        parse_amount(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1,5", 150),
        ("1,50", 150),
        ("1 234,56", 123456),
        ("1,5000", 150),
        (" 1 234,500 ", 123450),
        ("1234,500", 123450),
    ],
)
def test_parse_amount_when_comma_is_unambiguous_separator_then_kopiyky(raw: str, expected: int) -> None:
    result = parse_amount(raw)

    assert result == expected


def test_parse_amount_when_string_is_malformed_then_error_message_contains_raw_value() -> None:
    raw = "abc"

    with pytest.raises(SchemaError) as excinfo:
        parse_amount(raw)

    assert "abc" in str(excinfo.value)


@pytest.mark.parametrize(
    ("gross", "vat_included", "amount_net", "expected"),
    [
        (120000, True, 100000, 100000),
        (120000, False, 100000, 100000),
        (120000, False, None, 120000),
        (120000, True, None, None),
    ],
)
def test_net_from_gross_when_vat_flag_and_net_vary_then_expected_net(
    gross: int, vat_included: bool, amount_net: int | None, expected: int | None
) -> None:
    result = net_from_gross(gross, vat_included, amount_net)

    assert result == expected


def test_net_from_gross_when_vat_included_and_net_missing_then_none_not_exception() -> None:
    gross = 120000

    result = net_from_gross(gross, vat_included=True, amount_net=None)

    assert result is None


def test_net_from_gross_when_net_is_zero_then_zero_not_treated_as_missing() -> None:
    gross = 120000

    result = net_from_gross(gross, vat_included=True, amount_net=0)

    assert result == 0
