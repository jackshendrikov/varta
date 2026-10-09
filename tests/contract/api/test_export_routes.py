import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from varta.api.app import create_app
from varta.api.dependencies import get_export_sessions, require_session
from varta.api.export import ExportLimits
from varta.api.settings import ApiSettings
from varta.core.exceptions import ApiError
from varta.repository.models import DatasetSnapshot, ReadPage, Record, TenderQuery

_MANIFEST = {
    "model_id": "synthetic-model",
    "model_sha256": "0" * 64,
    "coverage": {"scored": 200, "catalog": 202},
    "period_from": "2022-03-01",
    "period_to": "2025-06-30",
    "built_at": "2026-10-02T08:00:00Z",
}


def _row(index: int) -> Record:
    return {
        "tender_id": f"t{index:05d}",
        "tender_code": f"UA-{index:05d}",
        "regime_date": date(2023, 11, 1),
        "segment": "A",
        "procurement_method_type": "reporting",
        "enriched": True,
        "buyer_id": "11111111",
        "buyer_name": "=Синтетичний замовник",
        "tender_value": "60000.00",
        "currency": "UAH",
        "disclosure": "mandatory",
        "score_final": None,
        "score_unavailable_reason": "insufficient_inputs",
    }


class _Reader:
    """Підміняє читання БД: сторінки по 100 рядків із курсорами, запити записуються."""

    def __init__(self, total: int, *, fail_on_page: int | None = None, dataset: str = "synthetic") -> None:
        self.queries: list[TenderQuery] = []
        self._total, self._fail_on_page, self._dataset = total, fail_on_page, dataset

    async def list(self, query: TenderQuery, *, signals: bool = True) -> ReadPage:
        self.queries.append(query)
        if self._fail_on_page == len(self.queries):
            raise ApiError(503, "database_unavailable", "Сховище тимчасово недоступне")
        start = int(query.cursor or 0)
        end = min(start + query.limit, self._total)
        return ReadPage(
            [_row(index) for index in range(start, end)], str(end) if end < self._total else None, self._dataset
        )

    def sessions(self):
        @asynccontextmanager
        async def session() -> AsyncIterator[tuple[_Reader, DatasetSnapshot]]:
            yield self, DatasetSnapshot(self._dataset, _MANIFEST, {}, {})

        return session


def _app(reader: _Reader | None, **settings: int):
    app = create_app(ApiSettings(_env_file=None, **settings))
    if reader is not None:
        app.dependency_overrides[require_session] = lambda: None
        app.dependency_overrides[get_export_sessions] = reader.sessions
    return app


async def _get(app, path: str):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.get(f"/api/v1{path}")


async def test_export_when_anonymous_then_session_required():
    response = await _get(_app(None), "/tenders/export")

    assert response.status_code == 401
    assert response.json()["code"] == "session_required"


async def test_export_when_filters_valid_then_csv_attachment_with_bom_and_all_pages():
    reader = _Reader(230)

    response = await _get(_app(reader), "/tenders/export?population=catalog&cpv=09130")

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/csv; charset=utf-8"
    assert re.fullmatch(
        r'attachment; filename="varta-procedures-\d{4}-\d{2}-\d{2}\.csv"', response.headers["content-disposition"]
    )
    assert response.headers["cache-control"] == "no-store"
    assert response.content.startswith(b"\xef\xbb\xbf")
    lines = response.content.decode("utf-8-sig").strip().split("\r\n")
    assert len(lines) == 1 + 230
    assert lines[1].split(";")[2] == "'=Синтетичний замовник"
    assert [query.cursor for query in reader.queries] == [None, "100", "200"]
    assert all(query.cpv5 == "09130" and query.population == "catalog" for query in reader.queries)


async def test_export_when_result_exceeds_limit_then_truncated_note_and_pages_not_overread():
    reader = _Reader(1000)

    response = await _get(_app(reader, export_max_rows=150), "/tenders/export?population=catalog")

    text = response.content.decode("utf-8-sig")
    assert text.strip().split("\r\n")[-1].startswith("Експорт усічено: показано перші 150")
    assert len(reader.queries) == 2


async def test_export_when_per_buyer_limit_unaffordable_then_header_reports_it():
    reader = _Reader(5)

    response = await _get(_app(reader), "/tenders/export?q=газ&diversify=buyer")

    assert response.headers["x-export-per-buyer-dropped"] == "true"
    assert reader.queries[0].diversify == "none"


@pytest.mark.parametrize(
    "path",
    [
        "/tenders/export?cursor=abc",
        "/tenders/export?limit=10",
        "/tenders/export?unsupported=1",
        "/tenders/export?population=catalog&score_min=0.1",
        "/tenders/export?cpv=1234",
        "/tenders/export?population=catalog&population=scored",
        "/tenders/export?date_from=2020-01-01",
    ],
)
async def test_export_when_query_unsupported_then_422_before_any_read(path):
    reader = _Reader(5)

    response = await _get(_app(reader), path)

    assert response.status_code == 422
    assert reader.queries == []


async def test_export_when_all_slots_busy_then_429_with_retry_after_and_slot_freed_afterwards():
    reader = _Reader(5)
    app = _app(reader, export_max_concurrent=1, export_retry_after_s=7)
    busy = await app.state.export_limits.acquire()

    rejected = await _get(app, "/tenders/export?population=catalog")
    busy.release()
    accepted = await _get(app, "/tenders/export?population=catalog")
    freed = await app.state.export_limits.acquire()

    assert rejected.status_code == 429
    assert rejected.headers["retry-after"] == "7"
    assert rejected.json()["code"] == "rate_limited"
    assert accepted.status_code == 200
    assert freed is not None


async def test_export_when_dataset_pin_is_stale_then_409():
    response = await _get(_app(_Reader(5)), "/tenders/export?population=catalog&dataset_id=old")

    assert response.status_code == 409
    assert response.json()["code"] == "dataset_changed"


async def test_export_when_first_page_fails_then_json_error_not_partial_file():
    app = _app(_Reader(500, fail_on_page=1))

    response = await _get(app, "/tenders/export?population=catalog")

    assert response.status_code == 503
    assert response.json()["code"] == "database_unavailable"
    assert await app.state.export_limits.acquire() is not None


async def test_export_when_later_page_fails_then_stream_aborted_and_slot_freed():
    app = _app(_Reader(500, fail_on_page=2), export_max_concurrent=1)

    with pytest.raises(RuntimeError):
        await _get(app, "/tenders/export?population=catalog")

    assert await app.state.export_limits.acquire() is not None


def test_export_when_openapi_generated_then_csv_response_and_filters_documented_without_paging():
    operation = create_app(ApiSettings(_env_file=None)).openapi()["paths"]["/api/v1/tenders/export"]["get"]

    names = {item["name"] for item in operation["parameters"]}
    assert {"population", "date_from", "cpv", "diversify", "dataset_id"} <= names
    assert not names & {"cursor", "limit"}
    assert "text/csv" in operation["responses"]["200"]["content"]


async def test_export_when_deadline_hit_after_first_page_then_complete_response_with_time_note():
    app = _app(_Reader(1000))
    app.state.export_limits = ExportLimits(slots=1, max_rows=5000, deadline_s=0, retry_after_s=5)

    response = await _get(app, "/tenders/export?population=catalog")

    assert response.status_code == 200
    lines = response.content.decode("utf-8-sig").strip().split("\r\n")
    assert lines[-1].startswith("Експорт неповний: за ліміт часу")
    assert len(lines) == 1 + 100 + 1


def test_export_limit_when_defaults_then_matches_interface_constant():
    ui = Path("src/ui/src/features/tenders/export-csv.ts").read_text(encoding="utf-8")
    declared = re.search(r"EXPORT_MAX_ROWS = ([\d_]+)", ui)

    assert declared is not None
    assert int(declared.group(1).replace("_", "")) == ApiSettings(_env_file=None).export_max_rows
