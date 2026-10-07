import pytest

from varta.api.pagination import HmacCursorCodec
from varta.core.exceptions import ApiError
from varta.repository.workspace_models import WorkspaceQuery

_CODEC = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")


def test_filters_when_case_lookup_given_then_cursor_context_binds_tender_and_dataset():
    query = WorkspaceQuery(limit=1, cursor="opaque", tender_id="synthetic-tender", dataset_id="synthetic-dataset")

    filters = query.filters()

    assert filters == {"status": None, "tender_id": "synthetic-tender", "dataset_id": "synthetic-dataset"}


def test_filters_when_lookup_absent_then_lookup_keys_are_null():
    query = WorkspaceQuery(status="saved")

    filters = query.filters()

    assert filters == {"status": "saved", "tender_id": None, "dataset_id": None}


def test_cursor_when_issued_without_lookup_and_replayed_with_lookup_then_rejected():
    unfiltered = WorkspaceQuery().filters()
    cursor = _CODEC.encode("workspace", "review_case:recent", unfiltered, ("2026-09-30T10:00:00+00:00", "id"))
    filtered = WorkspaceQuery(tender_id="synthetic-tender", dataset_id="synthetic-dataset").filters()

    with pytest.raises(ApiError) as error:
        _CODEC.decode(cursor, "workspace", "review_case:recent", filtered)

    assert (error.value.status_code, error.value.code) == (422, "invalid_cursor")
