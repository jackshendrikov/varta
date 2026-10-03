import logging
from asyncio import sleep
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient
from psycopg import OperationalError
from psycopg.errors import UndefinedTable

from varta.api.app import create_app
from varta.api.dependencies import get_readiness_repository
from varta.api.settings import ApiSettings
from varta.repository.health import PostgresReadinessRepository, ReadinessStatus


class Pool:
    def __init__(self, connection):
        self._connection = connection

    @asynccontextmanager
    async def connection(self):
        yield self._connection


@pytest.mark.parametrize(
    "heads,datasets,expected",
    [
        ([("head",)], [("dataset",)], ReadinessStatus.READY),
        ([("old",)], [("dataset",)], ReadinessStatus.MIGRATIONS_PENDING),
        ([], [("dataset",)], ReadinessStatus.MIGRATIONS_PENDING),
        ([("head",)], [], ReadinessStatus.DATASET_UNAVAILABLE),
        ([("head",)], [("a",), ("b",)], ReadinessStatus.DATASET_UNAVAILABLE),
        ([("head",)], [("",)], ReadinessStatus.DATASET_UNAVAILABLE),
    ],
)
async def test_readiness_when_database_state_checked_then_reason_distinguished(heads, datasets, expected):
    connection = AsyncMock()
    connection.execute.return_value.fetchall.side_effect = [heads, datasets]
    repository = PostgresReadinessRepository(Pool(connection), frozenset({"head"}))

    result = await repository.check()

    assert result is expected


@pytest.mark.parametrize(
    "failure,expected",
    [
        (OperationalError("password=secret"), ReadinessStatus.DATABASE_UNAVAILABLE),
        (UndefinedTable("missing migration table"), ReadinessStatus.MIGRATIONS_PENDING),
    ],
)
async def test_readiness_when_database_query_fails_then_no_details_leak(failure, expected):
    connection = AsyncMock()
    connection.execute.side_effect = failure
    repository = PostgresReadinessRepository(Pool(connection), frozenset({"head"}))

    assert await repository.check() is expected


async def test_readiness_when_publication_view_absent_then_dataset_unavailable():
    connection = AsyncMock()
    cursor = AsyncMock()
    cursor.fetchall.return_value = [("head",)]
    connection.execute.side_effect = [cursor, UndefinedTable("missing publication view")]
    repository = PostgresReadinessRepository(Pool(connection), frozenset({"head"}))

    assert await repository.check() is ReadinessStatus.DATASET_UNAVAILABLE


@pytest.mark.parametrize("status", list(ReadinessStatus))
async def test_ready_route_when_repository_reports_state_then_http_contract(status):
    application = create_app(ApiSettings(_env_file=None))
    repository = AsyncMock()
    repository.check.return_value = status
    application.dependency_overrides[get_readiness_repository] = lambda: repository

    async with AsyncClient(transport=ASGITransport(application), base_url="http://test") as client:
        response = await client.get("/readyz")

    assert response.status_code == (200 if status is ReadinessStatus.READY else 503)
    if status is ReadinessStatus.READY:
        assert response.json() == {"status": "ok"}
    else:
        assert response.json()["code"] == status.value


async def test_lifespan_when_started_and_stopped_then_pool_opened_once_and_closed(monkeypatch):
    pool = AsyncMock()
    monkeypatch.setattr("varta.api.app.create_pool", lambda settings: pool)
    application = create_app(ApiSettings(_env_file=None))
    access_logger = logging.getLogger("uvicorn.access")
    monkeypatch.setattr(access_logger, "disabled", False)

    async with application.router.lifespan_context(application):
        pool.open.assert_awaited_once_with()
        pool.close.assert_not_awaited()
        assert application.state.pool is pool
        assert access_logger.disabled

    pool.close.assert_awaited_once_with()
    assert application.state.pool is None


async def test_lifespan_when_startup_fails_then_pool_still_closed(monkeypatch):
    pool = AsyncMock()
    pool.open.side_effect = RuntimeError("startup failed")
    monkeypatch.setattr("varta.api.app.create_pool", lambda settings: pool)
    application = create_app(ApiSettings(_env_file=None))

    with pytest.raises(RuntimeError, match="startup failed"):
        async with application.router.lifespan_context(application):
            pytest.fail("Startup must fail")

    pool.close.assert_awaited_once_with()


async def test_readiness_when_repository_stalls_then_deadline_returns_unavailable():
    application = create_app(ApiSettings(_env_file=None, readiness_timeout_s=0.01))
    repository = AsyncMock()

    async def stall():
        await sleep(60)

    repository.check.side_effect = stall
    application.dependency_overrides[get_readiness_repository] = lambda: repository

    async with AsyncClient(transport=ASGITransport(application), base_url="http://test") as client:
        response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["code"] == "database_unavailable"
