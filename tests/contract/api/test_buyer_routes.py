import pytest
from httpx import ASGITransport, AsyncClient

from varta.api.app import create_app
from varta.api.settings import ApiSettings
from varta.models.api.buyers import BuyerSummary


@pytest.mark.parametrize(
    "path",
    [
        "/buyers",
        "/buyers/synthetic",
        "/buyers/synthetic/activity",
        "/buyers/synthetic/concentration",
        "/buyers/synthetic/suppliers",
        "/buyers/synthetic/series",
        "/buyers/synthetic/monitorings",
        "/series/synthetic/members",
    ],
)
async def test_buyer_routes_when_anonymous_then_session_required(path):
    app = create_app(ApiSettings(_env_file=None))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1" + path)
    assert response.status_code == 401
    assert response.json()["code"] == "session_required"


def test_buyer_schema_when_exported_then_filters_and_nullable_denominators_explicit():
    schema = create_app(ApiSettings(_env_file=None)).openapi()
    for example in schema["components"]["schemas"]["BuyerSummary"]["examples"]:
        assert BuyerSummary.model_validate(example).top_share is None
    paths = schema["paths"]
    assert {p["name"] for p in paths["/api/v1/buyers/{id}/series"]["get"]["parameters"]} >= {
        "view_days",
        "as_of",
        "cpv",
        "currency",
        "limit",
        "cursor",
        "dataset_id",
    }
    assert {p["name"] for p in paths["/api/v1/buyers/{id}"]["get"]["parameters"]} >= {
        "date_from",
        "date_to",
        "cpv",
        "currency",
    }
    assert {p["name"] for p in paths["/api/v1/buyers/{id}/concentration"]["get"]["parameters"]} >= {
        "date_from",
        "date_to",
        "currency",
    }
    assert schema["components"]["schemas"]["BuyerSummary"]["properties"]["top_share"]["anyOf"][-1] == {"type": "null"}
