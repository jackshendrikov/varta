from decimal import Decimal

import pytest
from pydantic import SecretStr, ValidationError
from starlette.requests import Request

from varta.api.app import create_app
from varta.api.dependencies import get_cursor_codec
from varta.api.pagination import HmacCursorCodec
from varta.api.settings import ApiSettings
from varta.core.exceptions import ApiError
from varta.repository.models import TenderQuery


def test_cursor_when_round_trip_then_exact_keys_and_context_preserved():
    codec = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")
    query = TenderQuery()
    token = codec.encode("dataset-a", "tenders:score", query.filters(), ("0.500000001", "00001234"))
    assert codec.decode(token, "dataset-a", "tenders:score", query.filters()) == ("0.500000001", "00001234")


@pytest.mark.parametrize("change", ["signature", "filters", "sort", "dataset", "malformed"])
def test_cursor_when_context_or_signature_changes_then_rejected(change):
    codec = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")
    filters = TenderQuery().filters()
    token = codec.encode("dataset-a", "tenders:score", filters, ("0.5", "id"))
    if change == "signature":
        body, signature = token.split(".")
        token = body + "." + ("A" if signature[0] != "A" else "B") + signature[1:]
    if change == "malformed":
        token = "not-a-cursor"
    with pytest.raises(ApiError) as error:
        codec.decode(
            token,
            "dataset-b" if change == "dataset" else "dataset-a",
            "buyers:priority" if change == "sort" else "tenders:score",
            TenderQuery(buyer_id="00001234").filters() if change == "filters" else filters,
        )
    assert error.value.status_code == (409 if change == "dataset" else 422)


def test_cursor_when_score_revision_changes_then_same_dataset_changed_error():
    codec = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")
    filters = TenderQuery().filters()
    token = codec.encode("dataset-a", "tenders:score", filters, ("0.8", "0.7", "t1"), score_revision="rev-1")

    assert codec.decode(token, "dataset-a", "tenders:score", filters, score_revision="rev-1") == ("0.8", "0.7", "t1")
    with pytest.raises(ApiError) as error:
        codec.decode(token, "dataset-a", "tenders:score", filters, score_revision="rev-2")
    assert (error.value.status_code, error.value.code) == (409, "dataset_changed")


@pytest.mark.parametrize(("issued", "current"), [(None, "rev-1"), ("rev-1", None)])
def test_cursor_when_refresh_appears_or_disappears_then_rejected(issued, current):
    codec = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")
    filters = TenderQuery().filters()
    token = codec.encode("dataset-a", "tenders:score", filters, ("0.5", "id"), score_revision=issued)

    with pytest.raises(ApiError) as error:
        codec.decode(token, "dataset-a", "tenders:score", filters, score_revision=current)
    assert error.value.code == "dataset_changed"


def test_cursor_when_revision_omitted_both_sides_then_legacy_behaviour_kept():
    codec = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")
    filters = TenderQuery().filters()
    token = codec.encode("dataset-a", "tenders:score", filters, ("0.5", "id"))

    assert codec.decode(token, "dataset-a", "tenders:score", filters) == ("0.5", "id")


@pytest.mark.parametrize(
    "options",
    [
        {"limit": 101},
        {"limit": 0},
        {"sort": "invented"},
        {"invented": True},
        {"population": "catalog", "score_min": Decimal("0.1")},
        {"population": "catalog", "diversify": "buyer"},
        {"amount_min": "1.00"},
        {"from_date": "2025-01-02", "to_date": "2025-01-01"},
        {"indicator": "invented", "indicator_state": "observed"},
        {"indicator": "competitive_rate", "indicator_state": "missing"},
        {"indicator": "in_salient_band_1pct"},
        {"indicator_state": "missing"},
        {"indicator": "distance_to_salient_threshold", "indicator_state": "signal"},
    ],
)
def test_query_when_invalid_or_incompatible_then_rejected(options):
    with pytest.raises(ValidationError):
        TenderQuery.model_validate(options)


def test_filters_when_page_size_changes_then_binding_stays_equal():
    assert TenderQuery(limit=1).filters() == TenderQuery(limit=100).filters()


def test_codec_when_secret_short_then_configuration_rejected():
    with pytest.raises(ValueError):
        HmacCursorCodec(b"short")


def test_settings_when_cursor_secret_short_then_configuration_rejected():
    with pytest.raises(ValidationError):
        ApiSettings(_env_file=None, cursor_secret=SecretStr("short"))


def test_dependency_when_cursor_key_configured_then_codec_available_and_secret_hidden():
    settings = ApiSettings(_env_file=None, cursor_secret=SecretStr("synthetic-secret-for-cursors-32-bytes"))
    app = create_app(settings)
    request = Request({"type": "http", "app": app})
    assert get_cursor_codec(request) is app.state.cursor_codec
    assert "synthetic-secret" not in repr(settings)


def test_dependency_when_cursor_key_missing_then_safe_unavailable_error():
    app = create_app(ApiSettings(_env_file=None, cursor_secret=None))
    with pytest.raises(ApiError) as error:
        get_cursor_codec(Request({"type": "http", "app": app}))
    assert error.value.code == "pagination_unavailable"
