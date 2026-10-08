import pytest

from varta.api.presenters import metadata
from varta.api.routes.tenders import publication_query
from varta.core.exceptions import ApiError
from varta.repository.models import DatasetSnapshot, TenderQuery

_STRATIFICATION = {"support_amount_min": "50000", "support_amount_max": "1000000"}


def _manifest(**overrides: object) -> dict[str, object]:
    return {
        "model_id": "synthetic_model",
        "model_sha256": "0" * 64,
        "period_from": "2023-01-01",
        "period_to": "2023-12-31",
        "built_at": "2024-01-01T00:00:00+00:00",
        "coverage": {"scored": 200, "catalog": 800},
        **overrides,
    }


def _snapshot(**overrides: object) -> DatasetSnapshot:
    return DatasetSnapshot("synthetic", _manifest(**overrides), {}, {})


def test_metadata_when_stratified_publication_then_ranking_reports_strata_and_scored_share() -> None:
    ranking = metadata(_snapshot(stratification=_STRATIFICATION)).ranking

    assert (ranking.stratified, ranking.score_revision, ranking.scored_share) == (True, None, 0.25)


@pytest.mark.parametrize("overrides", [{}, {"stratification": None}])
def test_metadata_when_publication_without_strata_then_ranking_not_stratified(overrides: dict[str, object]) -> None:
    assert metadata(_snapshot(**overrides)).ranking.stratified is False


def test_metadata_when_refresh_applied_then_revision_exposed() -> None:
    ranking = metadata(
        _snapshot(stratification=_STRATIFICATION, score_refresh={"state": "done", "revision": "delta-7"})
    ).ranking

    assert ranking.score_revision == "delta-7"


def test_metadata_when_catalog_count_zero_then_scored_share_unknown_not_invented() -> None:
    ranking = metadata(_snapshot(coverage={"scored": 0, "catalog": 0})).ranking

    assert ranking.scored_share is None


def test_publication_query_when_not_stratified_and_percentile_sort_then_degrades_to_score() -> None:
    meta = metadata(_snapshot())

    query, applied = publication_query(TenderQuery(sort="percentile"), meta)

    assert (query.ordering, applied) == ("score", "score_desc")


@pytest.mark.parametrize(
    ("query", "applied"),
    [
        (TenderQuery(), "score_desc"),
        (TenderQuery(sort="score"), "score_desc"),
        (TenderQuery(sort="percentile"), "percentile_desc"),
        (TenderQuery(population="catalog"), "date_desc"),
    ],
)
def test_publication_query_when_stratified_then_requested_sort_kept(query: TenderQuery, applied: str) -> None:
    meta = metadata(_snapshot(stratification=_STRATIFICATION))

    result, sort_applied = publication_query(query, meta)

    assert (result, sort_applied) == (query, applied)


def test_publication_query_when_not_stratified_and_priority_band_then_explicit_unavailable_error() -> None:
    meta = metadata(_snapshot())

    with pytest.raises(ApiError) as error:
        publication_query(TenderQuery(priority_band="A"), meta)

    assert (error.value.status_code, error.value.code) == (422, "unavailable_in_publication")


def test_publication_query_when_not_stratified_and_plain_score_sort_then_unchanged() -> None:
    meta = metadata(_snapshot())
    query = TenderQuery(cpv5="22222")

    assert publication_query(query, meta) == (query, "score_desc")
