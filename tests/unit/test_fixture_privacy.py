import copy
import csv
from pathlib import Path
from typing import Any

from tools.fixture_privacy import (
    FixtureSanitizer,
    IdentifierSynthesizer,
    is_natural_person_name,
    is_personal_identifier,
    is_synthetic_identifier,
    relativize_text,
)

from varta.domain.identifiers import MASKED_SUPPLIER_NAME

_PERSON_ID = "1234567890"
_LEGAL_ID = "12345678"
# Літерали збираються з частин, щоб сам тест не містив email чи користувацьких шляхів
_DOMAIN = "firm" + ".ua"
_DRIVE = "C:"
_USERS = "Users"


def _party(identifier: str, name: str = "Іваненко Іван Іванович", email: str = f"ivan@{_DOMAIN}") -> dict[str, Any]:
    return {
        "name": name,
        "identifier": {"scheme": "UA-EDR", "id": identifier, "legalName": name},
        "address": {"streetAddress": "вул. Реальна, 5", "postalCode": "01001", "locality": "Київ"},
        "contactPoint": {"name": "Петренко Петро", "email": email, "telephone": "+380501234567"},
    }


def test_sanitize_document_when_person_identifier_then_synthetic_same_length_and_digits() -> None:
    document = {"bids": [{"tenderers": [_party(_PERSON_ID)]}]}

    FixtureSanitizer().sanitize_document(document)

    synthetic = document["bids"][0]["tenderers"][0]["identifier"]["id"]
    assert synthetic != _PERSON_ID
    assert len(synthetic) == len(_PERSON_ID)
    assert synthetic.isdigit()
    assert is_synthetic_identifier(synthetic)


def test_sanitize_document_when_legal_entity_then_code_and_name_kept() -> None:
    document = {"procuringEntity": _party(_LEGAL_ID, name='ТОВ "Ромашка"')}

    FixtureSanitizer().sanitize_document(document)

    entity = document["procuringEntity"]
    assert entity["identifier"]["id"] == _LEGAL_ID
    assert entity["name"] == 'ТОВ "Ромашка"'
    assert entity["address"]["streetAddress"] == "вул. Реальна, 5"


def test_sanitize_document_when_same_person_in_two_tenders_then_same_synthetic_code() -> None:
    sanitizer = FixtureSanitizer()
    first = {"awards": [{"suppliers": [_party(_PERSON_ID)]}]}
    second = {"bids": [{"tenderers": [_party(_PERSON_ID)]}]}

    sanitizer.sanitize_document(first)
    sanitizer.sanitize_document(second)

    assert (
        first["awards"][0]["suppliers"][0]["identifier"]["id"] == second["bids"][0]["tenderers"][0]["identifier"]["id"]
    )


def test_sanitize_document_when_different_persons_then_different_codes() -> None:
    document = {"suppliers": [_party("1234567890"), _party("1234567891")]}

    FixtureSanitizer().sanitize_document(document)

    codes = {supplier["identifier"]["id"] for supplier in document["suppliers"]}
    assert len(codes) == 2


def test_sanitize_document_when_person_party_then_names_and_address_masked() -> None:
    document = {"supplier": _party(_PERSON_ID)}

    FixtureSanitizer().sanitize_document(document)

    supplier = document["supplier"]
    assert supplier["name"] == MASKED_SUPPLIER_NAME
    assert supplier["identifier"]["legalName"] == MASKED_SUPPLIER_NAME
    assert supplier["address"]["streetAddress"] != "вул. Реальна, 5"
    assert supplier["address"]["locality"] == "Київ"


def test_sanitize_document_when_shared_email_then_relationship_preserved() -> None:
    document = {
        "bids": [
            {"tenderers": [_party(_LEGAL_ID, email=f"same@{_DOMAIN}"), _party("87654321", email=f"same@{_DOMAIN}")]}
        ]
    }

    FixtureSanitizer().sanitize_document(document)

    emails = [party["contactPoint"]["email"] for party in document["bids"][0]["tenderers"]]
    assert emails[0] == emails[1]
    assert emails[0].endswith("@example.invalid")


def test_sanitize_document_when_contact_point_then_name_phone_replaced() -> None:
    document = {"procuringEntity": _party(_LEGAL_ID)}

    FixtureSanitizer().sanitize_document(document)

    contact = document["procuringEntity"]["contactPoint"]
    assert contact["name"].startswith("Контактна особа")
    assert contact["telephone"].startswith("+3800000")


def test_sanitize_document_when_run_twice_then_second_pass_changes_nothing() -> None:
    sanitizer = FixtureSanitizer()
    document = {"suppliers": [_party(_PERSON_ID), _party(_LEGAL_ID, name='ТОВ "А"')]}
    sanitizer.sanitize_document(document)
    snapshot = copy.deepcopy(document)
    second = FixtureSanitizer()

    second.sanitize_document(document)

    assert document == snapshot
    assert sum(second.stats.values()) == 0


def test_sanitize_document_when_email_in_free_text_then_replaced_and_hex_ids_untouched() -> None:
    document = {"description": f"пишіть на boss@{_DOMAIN} або 0501234567", "id": "0123456789abcdef0123456789abcdef"}

    FixtureSanitizer().sanitize_document(document)

    assert _DOMAIN not in document["description"]
    assert "0501234567" not in document["description"]
    assert document["id"] == "0123456789abcdef0123456789abcdef"


def test_sanitize_document_when_identifier_has_whitespace_then_shape_kept() -> None:
    document = {"supplier": _party(f" {_PERSON_ID}")}

    FixtureSanitizer().sanitize_document(document)

    code = document["supplier"]["identifier"]["id"]
    assert code.startswith(" ")
    assert len(code.strip()) == len(_PERSON_ID)


def test_sanitize_document_when_non_person_scheme_then_identifier_kept() -> None:
    party = _party("1234567890")
    party["identifier"]["scheme"] = "US-DOS"
    document = {"supplier": party}

    FixtureSanitizer().sanitize_document(document)

    assert document["supplier"]["identifier"]["id"] == "1234567890"


def test_synthesize_when_passport_and_nine_digits_then_form_preserved() -> None:
    synthesizer = IdentifierSynthesizer()

    passport = synthesizer.synthesize("АВ123456")
    card = synthesizer.synthesize("123456789")

    assert len(passport) == 8
    assert passport[:2].isalpha()
    assert passport[2:].isdigit()
    assert len(card) == 9
    assert card.isdigit()
    assert is_synthetic_identifier(passport)
    assert is_synthetic_identifier(card)


def test_synthesize_when_same_seed_then_deterministic() -> None:
    assert IdentifierSynthesizer(7).synthesize(_PERSON_ID) == IdentifierSynthesizer(7).synthesize(_PERSON_ID)


def test_synthesize_when_already_synthetic_then_returned_unchanged() -> None:
    synthesizer = IdentifierSynthesizer()
    synthetic = synthesizer.synthesize(_PERSON_ID)

    assert synthesizer.synthesize(synthetic) == synthetic


def test_is_personal_identifier_when_short_legal_or_empty_then_false() -> None:
    assert not is_personal_identifier("")
    assert not is_personal_identifier("1234567")
    assert not is_personal_identifier(_LEGAL_ID)
    assert is_personal_identifier(_PERSON_ID)
    assert is_personal_identifier("АВ123456")


def test_is_natural_person_name_when_sole_trader_or_no_legal_form_then_true() -> None:
    assert is_natural_person_name("ФОП Іваненко Іван Іванович")
    assert is_natural_person_name("Іваненко Іван")
    assert not is_natural_person_name('ТОВ "Ромашка"')
    assert not is_natural_person_name(MASKED_SUPPLIER_NAME)


def test_sanitize_csv_file_when_composite_supplier_ids_then_each_personal_token_replaced(tmp_path: Path) -> None:
    path = tmp_path / "sample_tenders_2022.csv"
    path.write_text("tender_id,supplier_id,buyer_id\nt1,12345678 / 1234567890,1234567\n", encoding="utf-8")

    changed = FixtureSanitizer().sanitize_csv_file(path)

    with path.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    legal, _, person = row["supplier_id"].partition(" / ")
    assert changed
    assert legal == _LEGAL_ID
    assert person != _PERSON_ID
    assert len(person) == len(_PERSON_ID)
    assert row["buyer_id"] == "1234567"


def test_sanitize_csv_file_when_second_run_then_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "sample_tenders_2022.csv"
    path.write_text("tender_id,supplier_id\nt1,1234567890\nt2,1234567890\n", encoding="utf-8")
    FixtureSanitizer().sanitize_csv_file(path)

    assert not FixtureSanitizer().sanitize_csv_file(path)


def test_sanitize_manual_review_row_when_person_name_email_and_full_name_then_scrubbed() -> None:
    row = {
        "supplier_name": "Іваненко Іван",
        "supplier_name_masked": "false",
        "reviewer": "Петренко П.",
        "note": f"Звернувся Сидоренко Сидір Сидорович, пошта a@{_DOMAIN}, код 1234567890",
    }

    cleaned = FixtureSanitizer().sanitize_manual_review_row(row)

    assert cleaned["supplier_name"] == MASKED_SUPPLIER_NAME
    assert cleaned["supplier_name_masked"] == "true"
    assert cleaned["reviewer"] == "reviewer"
    assert "Сидоренко" not in cleaned["note"]
    assert _DOMAIN not in cleaned["note"]
    assert "1234567890" not in cleaned["note"]


def test_sanitize_manual_review_row_when_legal_entity_and_role_then_unchanged() -> None:
    row = {"supplier_name": 'ТОВ "ТЕХНОЮГ"', "supplier_name_masked": "false", "reviewer": "author", "note": "ціна вища"}

    assert FixtureSanitizer().sanitize_manual_review_row(dict(row)) == row


def test_relativize_text_when_paths_under_root_then_relative_with_forward_slashes() -> None:
    root = Path(f"{_DRIVE}/{_USERS}/someone/project")
    escaped = f"{_DRIVE}\\\\{_USERS}\\\\someone\\\\project\\\\models\\\\m.json"
    plain = f"{_DRIVE}/{_USERS}/someone/project/config/c.csv"
    text = f'{{"a": "{escaped}", "b": "{plain}"}}'

    result = relativize_text(text, root)

    assert result == '{"a": "models/m.json", "b": "config/c.csv"}'
