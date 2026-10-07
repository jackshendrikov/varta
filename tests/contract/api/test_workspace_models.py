from uuid import uuid4

import pytest
from pydantic import ValidationError

from varta.models.api.workspace import CaseParams, CaseUpdate, EvidenceRef, Review, ReviewInput, SavedSearchInput

FIELD_EVIDENCE = {"kind": "field", "reference": "/tender/tender_value/amount", "description": "Сума"}


def review_input(**changes):
    return {
        "verdict": "risk_confirmed",
        "reason": "Один учасник за наявності ринку",
        "category": "competition",
        "evidence": [FIELD_EVIDENCE],
        "rubric_version": "varta-expert-review-v1",
        "supersedes_id": None,
        "expected_revision": 0,
        **changes,
    }


@pytest.mark.parametrize(
    "filters",
    [{"cursor": "private"}, {"note": "private"}, {"unknown": "x"}, {"population": "catalog", "score_min": "0.8"}],
)
def test_saved_search_when_filters_invalid_then_rejected(filters):
    with pytest.raises(ValidationError):
        SavedSearchInput(name="Запит", filters=filters)


@pytest.mark.parametrize(
    "reference",
    [
        "javascript:alert(1)",
        "data:text/plain,x",
        "https://user:pass@example.test/x",
        "https://example.test\\evil/x",
        "https://example.test/\nprivate",
    ],
)
def test_evidence_when_url_unsafe_then_rejected(reference):
    with pytest.raises(ValidationError):
        EvidenceRef(kind="url", reference=reference, description="Доказ")


@pytest.mark.parametrize("reason,evidence", [("  ", [FIELD_EVIDENCE]), ("Підстава", [])])
def test_review_when_confirmed_without_reason_or_evidence_then_rejected(reason, evidence):
    payload = review_input(reason=reason, evidence=evidence)

    with pytest.raises(ValidationError) as error:
        ReviewInput.model_validate(payload)

    assert {item["loc"] for item in error.value.errors()} <= {("reason",), ()}


def test_review_when_vocabulary_valid_then_accepted():
    payload = review_input(reason="  Один учасник за наявності ринку  ")

    review = ReviewInput.model_validate(payload)

    assert (review.category, review.rubric_version, review.reason) == (
        "competition",
        "varta-expert-review-v1",
        "Один учасник за наявності ринку",
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("category", "risk"),
        ("category", "Competition"),
        ("category", " competition"),
        ("rubric_version", "v1"),
        ("rubric_version", "varta-expert-review-v2"),
    ],
)
def test_review_input_when_vocabulary_outside_rubric_then_left_for_write_check(field, value):
    payload = review_input(**{field: value})

    review = ReviewInput.model_validate(payload)

    assert getattr(review, field) == value


@pytest.mark.parametrize("field,value", [("category", ""), ("rubric_version", ""), ("category", "x" * 257)])
def test_review_input_when_vocabulary_empty_or_oversized_then_rejected(field, value):
    payload = review_input(**{field: value})

    with pytest.raises(ValidationError) as error:
        ReviewInput.model_validate(payload)

    assert [item["loc"] for item in error.value.errors()] == [(field,)]


def test_review_input_schema_when_generated_then_advertises_current_vocabulary():
    schema = ReviewInput.model_json_schema()

    assert schema["properties"]["category"] == {"$ref": "#/$defs/ReviewCategory"}
    assert schema["properties"]["rubric_version"] == {"$ref": "#/$defs/RubricVersion"}
    assert schema["$defs"]["ReviewCategory"]["enum"] == [
        "competition",
        "procedure_splitting",
        "supplier_concentration",
        "other",
    ]
    assert schema["$defs"]["RubricVersion"]["const"] == "varta-expert-review-v1"


def test_review_schema_when_generated_then_vocabulary_stays_plain_text():
    schema = Review.model_json_schema(mode="serialization")

    assert schema["properties"]["category"] == {"$ref": "#/$defs/ShortText"}
    assert schema["properties"]["rubric_version"] == {"$ref": "#/$defs/ShortText"}
    assert schema["$defs"]["ShortText"] == {"maxLength": 256, "minLength": 1, "type": "string"}


def test_review_response_when_legacy_free_text_vocabulary_then_accepted():
    row = {
        **review_input(category="procedure", rubric_version="rubric-v1"),
        "id": str(uuid4()),
        "author_id": str(uuid4()),
        "created_at": "2026-09-30T10:00:00+00:00",
        "dataset_id": "synthetic-dataset",
        "model_id": "synthetic-model",
        "model_artifact_sha256": "a" * 64,
        "label_origin": "expert_review",
        "score_visible": True,
    }

    review = Review.model_validate(row)

    assert (review.category, review.rubric_version) == ("procedure", "rubric-v1")


@pytest.mark.parametrize("lookup", [{"tender_id": "synthetic-tender"}, {"dataset_id": "synthetic-dataset"}])
def test_case_params_when_only_one_lookup_key_then_rejected(lookup):
    with pytest.raises(ValidationError) as error:
        CaseParams.model_validate(lookup)

    assert [(item["loc"], item["type"]) for item in error.value.errors()] == [((), "value_error")]


@pytest.mark.parametrize(
    "lookup,expected",
    [
        ({}, (None, None)),
        (
            {"tender_id": "synthetic-tender", "dataset_id": "synthetic-dataset"},
            ("synthetic-tender", "synthetic-dataset"),
        ),
    ],
)
def test_case_params_when_both_or_neither_lookup_keys_then_accepted(lookup, expected):
    params = CaseParams.model_validate(lookup)

    assert (params.tender_id, params.dataset_id) == expected


def test_case_patch_when_empty_or_null_then_rejected():
    for payload in ({"expected_revision": 0}, {"expected_revision": 0, "note": None}):
        with pytest.raises(ValidationError):
            CaseUpdate.model_validate(payload)


def test_saved_search_when_valid_then_preserves_decimal_strings_and_boolean_filters():
    saved = SavedSearchInput(name="  Запит  ", filters={"amount_min": "1234567890123.45", "enriched": True})
    assert saved.name == "Запит"
    assert saved.filters == {"amount_min": "1234567890123.45", "enriched": True}
