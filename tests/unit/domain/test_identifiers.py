import csv
from pathlib import Path

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.identifiers import IdentifierClassifier, IdentifierForm, ValidationRule, should_mask_supplier_name

_VALIDATION_CSV = Path(__file__).parents[3] / "data" / "external" / "edrpou_validation.csv"


def _load_rules() -> list[ValidationRule]:
    with _VALIDATION_CSV.open(encoding="utf-8", newline="") as handle:
        return [
            ValidationRule(
                rule_id=record["rule_id"],
                kind=record["kind"],
                pattern_or_rule=record["pattern_or_rule"],
                applies_to=record["applies_to"],
            )
            for record in csv.DictReader(handle)
        ]


@pytest.fixture
def classifier() -> IdentifierClassifier:
    return IdentifierClassifier(_load_rules())


# ── form: happy path ────────────────────────────────────────────────────────


def test_form_when_code_has_eight_digits_then_legal_entity(classifier: IdentifierClassifier) -> None:
    code = "32855961"

    result = classifier.form(code)

    assert result is IdentifierForm.LEGAL_ENTITY


def test_form_when_eight_digit_code_has_leading_zero_then_legal_entity(classifier: IdentifierClassifier) -> None:
    code = "00013480"

    result = classifier.form(code)

    assert result is IdentifierForm.LEGAL_ENTITY


def test_form_when_code_has_ten_digits_then_natural_person(classifier: IdentifierClassifier) -> None:
    code = "1234567890"

    result = classifier.form(code)

    assert result is IdentifierForm.NATURAL_PERSON


def test_form_when_code_is_cyrillic_series_with_six_digits_then_passport(classifier: IdentifierClassifier) -> None:
    code = "АА123456"  # серія кирилицею + шість цифр

    result = classifier.form(code)

    assert result is IdentifierForm.PASSPORT


def test_form_when_code_is_nine_digits_then_passport(classifier: IdentifierClassifier) -> None:
    code = "123456789"

    result = classifier.form(code)

    assert result is IdentifierForm.PASSPORT


# ── form: некоректний вхід ──────────────────────────────────────────────────


def test_form_when_code_is_none_then_other(classifier: IdentifierClassifier) -> None:
    code = None

    result = classifier.form(code)

    assert result is IdentifierForm.OTHER


def test_form_when_code_is_empty_then_other(classifier: IdentifierClassifier) -> None:
    code = ""

    result = classifier.form(code)

    assert result is IdentifierForm.OTHER


def test_form_when_code_is_non_numeric_then_other(classifier: IdentifierClassifier) -> None:
    code = "abc"

    result = classifier.form(code)

    assert result is IdentifierForm.OTHER


def test_form_when_code_has_seven_digits_then_other(classifier: IdentifierClassifier) -> None:
    code = "1234567"

    result = classifier.form(code)

    assert result is IdentifierForm.OTHER


def test_form_when_code_has_eleven_digits_then_other(classifier: IdentifierClassifier) -> None:
    code = "12345678901"

    result = classifier.form(code)

    assert result is IdentifierForm.OTHER


def test_form_when_passport_series_is_lowercase_then_other(classifier: IdentifierClassifier) -> None:
    code = "аа123456"  # серія у нижньому регістрі не відповідає шаблону

    result = classifier.form(code)

    assert result is IdentifierForm.OTHER


# ── edrpou_checksum_ok: сума сходиться ──────────────────────────────────────


def test_edrpou_checksum_ok_when_reference_test_vector_then_true(classifier: IdentifierClassifier) -> None:
    code = "32855961"

    result = classifier.edrpou_checksum_ok(code)

    assert result is True


def test_edrpou_checksum_ok_when_base_range_code_matches_then_true(classifier: IdentifierClassifier) -> None:
    code = "10000001"

    result = classifier.edrpou_checksum_ok(code)

    assert result is True


def test_edrpou_checksum_ok_when_base_range_first_pass_remainder_ten_then_retry_weights_used(
    classifier: IdentifierClassifier,
) -> None:
    code = "99999994"

    result = classifier.edrpou_checksum_ok(code)

    assert result is True


def test_edrpou_checksum_ok_when_special_range_first_pass_remainder_ten_then_retry_weights_used(
    classifier: IdentifierClassifier,
) -> None:
    code = "30000005"

    result = classifier.edrpou_checksum_ok(code)

    assert result is True


def test_edrpou_checksum_ok_when_remainder_ten_on_both_passes_then_control_digit_zero(
    classifier: IdentifierClassifier,
) -> None:
    code = "99040000"

    result = classifier.edrpou_checksum_ok(code)

    assert result is True


def test_edrpou_checksum_ok_when_code_is_none_then_true(classifier: IdentifierClassifier) -> None:
    code = None

    result = classifier.edrpou_checksum_ok(code)

    assert result is True


def test_edrpou_checksum_ok_when_code_is_empty_then_true(classifier: IdentifierClassifier) -> None:
    code = ""

    result = classifier.edrpou_checksum_ok(code)

    assert result is True


def test_edrpou_checksum_ok_when_code_is_ten_digit_rnokpp_then_true(classifier: IdentifierClassifier) -> None:
    code = "1234567890"

    result = classifier.edrpou_checksum_ok(code)

    assert result is True


def test_edrpou_checksum_ok_when_code_is_nine_digit_passport_then_true(classifier: IdentifierClassifier) -> None:
    code = "123456789"

    result = classifier.edrpou_checksum_ok(code)

    assert result is True


def test_edrpou_checksum_ok_when_code_has_seven_digits_then_true(classifier: IdentifierClassifier) -> None:
    code = "1234567"

    result = classifier.edrpou_checksum_ok(code)

    assert result is True


# ── edrpou_checksum_ok: сума не сходиться ───────────────────────────────────


def test_edrpou_checksum_ok_when_base_range_control_digit_wrong_then_false(classifier: IdentifierClassifier) -> None:
    code = "10000009"

    result = classifier.edrpou_checksum_ok(code)

    assert result is False


def test_edrpou_checksum_ok_when_special_range_control_digit_wrong_then_false(classifier: IdentifierClassifier) -> None:
    code = "32855960"

    result = classifier.edrpou_checksum_ok(code)

    assert result is False


def test_edrpou_checksum_ok_when_retry_branch_control_digit_wrong_then_false(classifier: IdentifierClassifier) -> None:
    code = "99999990"

    result = classifier.edrpou_checksum_ok(code)

    assert result is False


def test_edrpou_checksum_ok_when_double_remainder_ten_control_not_zero_then_false(
    classifier: IdentifierClassifier,
) -> None:
    code = "99040005"

    result = classifier.edrpou_checksum_ok(code)

    assert result is False


# ── побудова класифікатора: дефект довідника ────────────────────────────────


def test_init_when_pattern_rule_missing_then_schema_error() -> None:
    rules = [rule for rule in _load_rules() if rule.rule_id != "legal_entity_format"]

    with pytest.raises(SchemaError):
        IdentifierClassifier(rules)


def test_init_when_checksum_rule_missing_then_schema_error() -> None:
    rules = [rule for rule in _load_rules() if rule.rule_id != "edrpou_checksum"]

    with pytest.raises(SchemaError):
        IdentifierClassifier(rules)


def test_init_when_checksum_token_unexpected_then_schema_error() -> None:
    rules = [
        rule
        if rule.rule_id != "edrpou_checksum"
        else ValidationRule(rule.rule_id, rule.kind, "OTHER_ALGO", rule.applies_to)
        for rule in _load_rules()
    ]

    with pytest.raises(SchemaError):
        IdentifierClassifier(rules)


# ── предикат маскування назви постачальника (логіка маскування ПІБ) ────────────────────────


def test_should_mask_supplier_name_when_code_is_ten_digit_rnokpp_then_true(classifier: IdentifierClassifier) -> None:
    code = "1234567890"

    result = should_mask_supplier_name(code, classifier)

    assert result is True


def test_should_mask_supplier_name_when_code_is_valid_legal_entity_then_false(classifier: IdentifierClassifier) -> None:
    code = "32855961"  # контрольна сума сходиться - юрособа, назва не маскується

    result = should_mask_supplier_name(code, classifier)

    assert result is False


def test_should_mask_supplier_name_when_eight_digit_checksum_fails_then_false(classifier: IdentifierClassifier) -> None:
    # Контрольна сума тут навмисно не перевіряється (узгоджено з silver._with_pii): форма LEGAL_ENTITY
    # визначається чистою структурою рядка (8 цифр), провал контрольної суми на неї не впливає.
    code = "10000009"  # вісім цифр, контрольна сума не сходиться, але форма лишається LEGAL_ENTITY

    result = should_mask_supplier_name(code, classifier)

    assert result is False


def test_should_mask_supplier_name_when_code_is_none_then_false(classifier: IdentifierClassifier) -> None:
    code = None

    result = should_mask_supplier_name(code, classifier)

    assert result is False


def test_should_mask_supplier_name_when_code_is_empty_then_false(classifier: IdentifierClassifier) -> None:
    code = ""

    result = should_mask_supplier_name(code, classifier)

    assert result is False


def test_should_mask_supplier_name_when_code_is_passport_then_true(classifier: IdentifierClassifier) -> None:
    # Паспорт замість РНОКПП (перевірка валідності) - фізособа за формою коду, тож назва організації є ПІБ
    code = "123456789"

    result = should_mask_supplier_name(code, classifier)

    assert result is True


def test_should_mask_supplier_name_when_code_is_foreign_scheme_then_true(classifier: IdentifierClassifier) -> None:
    # Іноземна схема ("GB-COH ...") не підтверджена формою LEGAL_ENTITY (OTHER за класифікатором) -
    # silver._with_pii хешує такий supplier_id так само, gold маскує ім'я узгоджено з нею.
    code = "GB-COH 26522204"

    result = should_mask_supplier_name(code, classifier)

    assert result is True


# ── звірка з довідником ─────────────────────────────────────────────────────


def test_reference_when_loaded_from_csv_then_rules_match_expected_forms() -> None:
    by_id = {rule.rule_id: rule.pattern_or_rule for rule in _load_rules()}

    result = (
        by_id.get("legal_entity_format"),
        by_id.get("natural_person_format"),
        by_id.get("passport_instead_of_rnokpp"),
        by_id.get("edrpou_checksum"),
    )

    assert result == (r"^\d{8}$", r"^\d{10}$", r"^([А-ЯІЇЄ]{2}\d{6}|\d{9})$", "EDRPOU_CHECKSUM")
