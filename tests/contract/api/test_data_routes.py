import pytest
from httpx import ASGITransport, AsyncClient

from varta.api.app import create_app
from varta.api.dependencies import (
    get_detail_repository,
    get_read_context,
    get_stats_repository,
    get_tender_repository,
    require_session,
)
from varta.api.settings import ApiSettings


@pytest.mark.parametrize(
    "path",
    [
        "/tenders",
        "/tenders/synthetic",
        "/tenders/synthetic/explanation",
        "/tenders/synthetic/monitorings",
        "/tenders/synthetic/related",
        "/search?q=synthetic",
        "/stats/overview",
        "/stats/monthly",
        "/stats/disclosure",
        "/stats/cpv",
        "/meta/dataset",
        "/meta/model",
        "/filters",
    ],
)
async def test_data_route_when_anonymous_then_session_required(path):
    app = create_app(ApiSettings(_env_file=None))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(f"/api/v1{path}")
    assert response.status_code == 401
    assert response.json()["code"] == "session_required"


def test_tenders_when_openapi_generated_then_filter_parameters_documented():
    schema = create_app(ApiSettings(_env_file=None)).openapi()
    parameters = schema["paths"]["/api/v1/tenders"]["get"]["parameters"]
    assert {item["name"] for item in parameters} >= {
        "population",
        "date_from",
        "date_to",
        "cpv",
        "sort",
        "dataset_id",
        "limit",
        "cursor",
        "indicator_state",
        "priority_band",
        "per_buyer",
        "diversify",
    }


@pytest.mark.parametrize(
    "path",
    [
        "/tenders?unsupported=true",
        "/tenders?population=catalog&score_min=0.1",
        "/tenders?indicator=imaginary&indicator_state=signal",
        "/tenders?population=catalog&sort=score_desc",
        "/stats/monthly?segment=A",
        "/stats/cpv?population=scored",
        "/meta/model?coefficients=true",
        "/search?q=x",
        "/tenders?limit=101",
        "/tenders?amount_min=NaN",
        "/tenders?cpv=1234",
    ],
)
async def test_query_when_unsupported_then_422_before_repository_read(path):
    app = create_app(ApiSettings(_env_file=None))
    app.dependency_overrides[require_session] = lambda: None
    app.dependency_overrides[get_read_context] = lambda: (None, None)
    app.dependency_overrides[get_detail_repository] = lambda: None
    app.dependency_overrides[get_tender_repository] = lambda: None
    app.dependency_overrides[get_stats_repository] = lambda: None
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(f"/api/v1{path}")
    assert response.status_code == 422
    assert "imaginary" not in response.text
