from asyncio import gather, sleep
from uuid import UUID

import pytest
import structlog
from fastapi import Depends
from httpx import ASGITransport, AsyncClient
from starlette.exceptions import HTTPException
from structlog.testing import capture_logs

from varta.api.app import create_app
from varta.api.dependencies import require_session
from varta.api.settings import ApiSettings
from varta.core.logger import correlation_id


@pytest.fixture
def application():
    return create_app(ApiSettings(_env_file=None))


def _client(application, **kwargs):
    return AsyncClient(transport=ASGITransport(app=application, **kwargs), base_url="http://test")


async def test_health_when_database_not_started_then_process_is_alive(application):
    async with _client(application) as client:
        response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert UUID(response.headers["X-Correlation-ID"])
    assert correlation_id.get() == ""


async def test_readiness_when_lifespan_not_started_then_service_unavailable(application):
    async with _client(application) as client:
        response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["code"] == "database_unavailable"


@pytest.mark.parametrize("cookie", [None, "unverified-session"])
async def test_protected_route_when_session_not_verified_then_access_denied(application, cookie):
    @application.get("/api/v1/private", dependencies=[Depends(require_session)])
    async def private():
        return {"private": True}

    async with _client(application) as client:
        if cookie:
            client.cookies.set("varta_session", cookie)
        response = await client.get("/api/v1/private")

    assert response.status_code == 401
    assert response.json()["code"] == "session_required"
    assert response.headers["Cache-Control"] == "no-store"


async def test_validation_when_sensitive_input_then_values_not_echoed(application):
    @application.get("/validate")
    async def validate(count: int):
        return {"count": count}

    async with _client(application) as client:
        response = await client.get("/validate", params={"count": "private-secret"})

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert response.json()["details"] == [{"field": "query.count", "reason": "int_parsing"}]
    assert "private-secret" not in response.text


async def test_exception_when_unexpected_then_sanitized_response_with_correlation(application):
    @application.get("/failure")
    async def failure():
        raise RuntimeError("password=private-secret")

    async with _client(application) as client:
        response = await client.get("/failure")

    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert response.json()["correlation_id"] == response.headers["X-Correlation-ID"]
    assert "private-secret" not in response.text


async def test_unknown_route_when_requested_then_error_contract(application):
    async with _client(application) as client:
        response = await client.get("/missing")

    assert response.status_code == 404
    assert response.json()["code"] == "resource_not_found"


async def test_docs_when_production_defaults_then_not_public(application):
    async with _client(application) as client:
        assert (await client.get("/openapi.json")).status_code == 404
        assert (await client.get("/docs")).status_code == 404
    assert application.openapi()["info"]["title"] == "Varta"


async def test_cors_when_development_origin_allowed_then_credentials_are_explicit():
    application = create_app(
        ApiSettings(_env_file=None, environment="development", cors_origins=["http://localhost:5173"])
    )
    async with _client(application) as client:
        response = await client.options(
            "/healthz", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"}
        )

    assert response.status_code == 200
    assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
    assert response.headers["Access-Control-Allow-Credentials"] == "true"


async def test_correlation_when_requests_overlap_then_context_is_isolated(application):
    @application.get("/context")
    async def context():
        before = correlation_id.get()
        await sleep(0)
        return {"before": before, "after": correlation_id.get()}

    async with _client(application) as client:
        responses = await gather(*(client.get("/context", headers={"X-Correlation-ID": "untrusted"}) for _ in range(5)))

    ids = {response.headers["X-Correlation-ID"] for response in responses}
    assert len(ids) == 5
    assert "untrusted" not in ids
    for response in responses:
        assert response.json() == dict.fromkeys(("before", "after"), response.headers["X-Correlation-ID"])
    assert correlation_id.get() == ""


async def test_rate_limit_when_exceeded_then_retry_header_preserved(application):
    @application.get("/limited")
    async def limited():
        raise HTTPException(429, "private-secret", headers={"Retry-After": "60"})

    async with _client(application) as client:
        response = await client.get("/limited")

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "60"
    assert response.json()["code"] == "rate_limited"
    assert "private-secret" not in response.text


async def test_cors_when_origin_disallowed_then_no_credentials_granted(application):
    async with _client(application) as client:
        response = await client.get("/healthz", headers={"Origin": "https://untrusted.example"})

    assert "Access-Control-Allow-Origin" not in response.headers


async def test_cors_when_unexpected_error_then_browser_can_read_safe_response():
    application = create_app(
        ApiSettings(_env_file=None, environment="development", cors_origins=["http://localhost:5173"])
    )

    @application.get("/failure")
    async def failure():
        raise RuntimeError("password=private-secret")

    async with _client(application) as client:
        response = await client.get("/failure", headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 500
    assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
    assert response.headers["Access-Control-Allow-Credentials"] == "true"
    assert response.json()["correlation_id"] == response.headers["X-Correlation-ID"]
    assert "private-secret" not in response.text


async def test_logs_when_private_query_and_exception_then_sensitive_values_absent(application, monkeypatch):
    # capture_logs потребує свіжого logger: CLI може раніше закешувати інший processor chain.
    monkeypatch.setattr("varta.api.middleware._log", structlog.wrap_logger(None, cache_logger_on_first_use=False))
    monkeypatch.setattr("varta.api.errors._log", structlog.wrap_logger(None, cache_logger_on_first_use=False))

    @application.get("/failure/{record_id}")
    async def failure(record_id: str):
        raise RuntimeError(f"password={record_id}")

    with capture_logs() as logs:
        async with _client(application) as client:
            response = await client.get("/failure/private-secret", params={"q": "private-query"})

    assert response.status_code == 500
    assert {item["event"] for item in logs} == {"request_failed", "request_completed"}
    assert "private-secret" not in str(logs)
    assert "private-query" not in str(logs)
    assert "exc_info" not in str(logs)
    completed = next(item for item in logs if item["event"] == "request_completed")
    assert completed["route"] == "/failure/{record_id}"
    assert completed["status"] == 500
