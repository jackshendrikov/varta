import pytest
from pydantic import ValidationError

from varta.models.api.workspace import CaseUpdate, EvidenceRef, ReviewInput, SavedSearchInput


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


@pytest.mark.parametrize("reason,evidence", [("  ", []), ("Підстава", [])])
def test_review_when_confirmed_without_reason_or_evidence_then_rejected(reason, evidence):
    with pytest.raises(ValidationError):
        ReviewInput(
            verdict="risk_confirmed",
            reason=reason,
            category="risk",
            evidence=evidence,
            rubric_version="v1",
            supersedes_id=None,
            expected_revision=0,
        )


def test_case_patch_when_empty_or_null_then_rejected():
    for payload in ({"expected_revision": 0}, {"expected_revision": 0, "note": None}):
        with pytest.raises(ValidationError):
            CaseUpdate.model_validate(payload)


def test_saved_search_when_valid_then_preserves_decimal_strings_and_boolean_filters():
    saved = SavedSearchInput(name="  Запит  ", filters={"amount_min": "1234567890123.45", "enriched": True})
    assert saved.name == "Запит"
    assert saved.filters == {"amount_min": "1234567890123.45", "enriched": True}
