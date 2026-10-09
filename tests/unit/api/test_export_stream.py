from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date

import pytest
from fastapi import HTTPException

from varta.api.export import EXPORT_HEADERS, ExportLimits, TenderExport, csv_safe, export_row
from varta.core.exceptions import ApiError, ExportInterruptedError
from varta.models.api.data import TenderSummary
from varta.repository.models import DatasetSnapshot, ReadPage, Record, TenderQuery

_MANIFEST = {
    "model_id": "synthetic-model",
    "model_sha256": "0" * 64,
    "coverage": {"scored": 200, "catalog": 202},
    "period_from": "2022-03-01",
    "period_to": "2025-06-30",
    "built_at": "2026-10-02T08:00:00Z",
}


def _snapshot(dataset_id: str = "synthetic") -> DatasetSnapshot:
    return DatasetSnapshot(dataset_id, _MANIFEST, {}, {})


def _row(index: int, **changes: object) -> Record:
    row: Record = {
        "tender_id": f"t{index:05d}",
        "tender_code": f"UA-{index:05d}",
        "regime_date": date(2023, 11, 1),
        "segment": "A",
        "procurement_method_type": "reporting",
        "enriched": True,
        "buyer_id": "11111111",
        "buyer_name": "Синтетичний замовник",
        "region": "Київ",
        "cpv5": "09130",
        "category": "goods",
        "tender_value": "60000.00",
        "currency": "UAH",
        "disclosure": "mandatory",
        "score_final": None,
        "score_unavailable_reason": "outside_model_support",
    }
    return {**row, **changes}


def _page(count: int, start: int = 0, cursor: str | None = None, dataset: str = "synthetic") -> ReadPage:
    return ReadPage([_row(start + offset) for offset in range(count)], cursor, dataset)


class _Repository:
    def __init__(self, pages: list[ReadPage | ApiError], sessions: "_Sessions") -> None:
        self._pages, self._sessions = pages, sessions

    async def list(self, query: TenderQuery, *, signals: bool = True) -> ReadPage:
        self._sessions.queries.append(query)
        self._sessions.signals.append(signals)
        answer = self._pages[len(self._sessions.queries) - 1]
        if isinstance(answer, ApiError):
            raise answer
        return answer


class _Sessions:
    """Фабрика сторінкових сесій читання, що рахує одночасно відкриті сесії."""

    def __init__(self, pages: list[ReadPage | ApiError], dataset: str = "synthetic") -> None:
        self.queries: list[TenderQuery] = []
        self.signals: list[bool] = []
        self.opened = 0
        self.active = 0
        self.max_active = 0
        self.dataset = dataset
        self._pages = pages

    @asynccontextmanager
    async def __call__(self) -> AsyncIterator[tuple[_Repository, DatasetSnapshot]]:
        self.opened += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            yield _Repository(self._pages, self), _snapshot(self.dataset)
        finally:
            self.active -= 1


def _export(
    sessions: _Sessions,
    query: TenderQuery | None = None,
    *,
    max_rows: int = 5000,
    deadline_s: float = 30,
    requested_dataset: str | None = None,
) -> TenderExport:
    limits = ExportLimits(slots=1, max_rows=max_rows, deadline_s=deadline_s, retry_after_s=5)
    return TenderExport(
        sessions,  # type: ignore[arg-type]
        lambda _meta: query or TenderQuery(diversify="none"),
        limits,
        requested_dataset=requested_dataset,
    )


async def _body(export: TenderExport, sessions: _Sessions | None = None) -> str:
    chunks: list[bytes] = []
    async for chunk in export.chunks():
        if sessions is not None:
            assert sessions.active == 0
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8")


def _summary(**changes: object) -> TenderSummary:
    base: dict[str, object] = {
        "id": "00000000000000000000000000000001",
        "code": "SYNTHETIC-1",
        "title": None,
        "buyer": {"id": "11111111", "name": "Синтетичний замовник"},
        "regime_date": "2023-11-01",
        "cpv": "09130",
        "region": "Київ",
        "category": "goods",
        "segment": "A",
        "procurement_method_type": "reporting",
        "tender_value": {"amount": "60000.00", "currency": "UAH"},
        "disclosure": "mandatory",
        "enriched": True,
        "score": "0.500000000",
        "score_unavailable_reason": None,
        "tail_count": 3,
        "reference_n": 3,
        "tail_share": 1.0,
        "top_1pct": False,
    }
    return TenderSummary.model_validate({**base, **changes})


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@", "\t", "\r"])
def test_csv_safe_when_text_starts_with_formula_char_then_apostrophe_prefix(prefix):
    assert csv_safe(f"{prefix}HYPERLINK(1)") == f"'{prefix}HYPERLINK(1)"


@pytest.mark.parametrize("text", ["Звичайний замовник", "09130", "a=b", "", "60000.00", "'=already"])
def test_csv_safe_when_text_is_plain_then_unchanged(text):
    assert csv_safe(text) == text


def test_export_row_when_scored_then_decimal_dot_iso_date_and_human_labels():
    row = export_row(
        _summary(
            stratum="A:50k_100k",
            stratum_n=10,
            stratum_percentile=0.294,
            priority_band="B",
            tail_count=3,
            tail_share=0.3,
        )
    )

    cells = dict(zip(EXPORT_HEADERS, row, strict=True))
    assert cells["Очікувана вартість"] == "60000.00"
    assert cells["Валюта"] == "UAH"
    assert cells["Дата процедури"] == "2023-11-01"
    assert cells["Бал моделі"] == "0.500000000"
    assert cells["Категорія"] == "Товари"
    assert cells["Режим розкриття"] == "Розкриття обов’язкове"
    assert cells["Група пріоритету"] == "B"
    assert cells["Процентиль у групі схожих закупівель, 0-100"] == "29"
    assert cells["Причина відсутності оцінки"] == ""


def test_export_row_when_unscored_then_reason_is_human_text_and_score_empty():
    row = export_row(
        _summary(
            score=None,
            score_unavailable_reason="insufficient_inputs",
            tail_count=None,
            tail_share=None,
            top_1pct=None,
            buyer=None,
            tender_value=None,
        )
    )

    cells = dict(zip(EXPORT_HEADERS, row, strict=True))
    assert cells["Бал моделі"] == ""
    assert cells["Причина відсутності оцінки"] == "Недостатньо вхідних даних для оцінки"
    assert cells["Замовник"] == "" and cells["Код замовника"] == ""
    assert cells["Очікувана вартість"] == "" and cells["Валюта"] == ""


def test_export_row_when_buyer_name_is_formula_then_cell_is_escaped():
    row = export_row(_summary(buyer={"id": "11111111", "name": '=HYPERLINK("http://x")'}))

    assert dict(zip(EXPORT_HEADERS, row, strict=True))["Замовник"].startswith("'=")


def test_export_headers_when_listed_then_ukrainian_without_internal_identifiers():
    joined = " ".join(EXPORT_HEADERS).lower()

    assert len(EXPORT_HEADERS) == len(export_row(_summary()))
    assert "hash" not in joined and "supplier" not in joined and "tender_id" not in joined
    assert EXPORT_HEADERS[0] == "Код процедури"


async def test_chunks_when_pages_chain_then_cursor_keyset_and_session_released_between_pages():
    sessions = _Sessions([_page(100, 0, "c1"), _page(100, 100, "c2"), _page(50, 200, None)])
    export = _export(sessions)
    await export.open()

    text = await _body(export, sessions)

    assert [query.cursor for query in sessions.queries] == [None, "c1", "c2"]
    assert {query.limit for query in sessions.queries} == {100}
    assert sessions.opened == 3 and sessions.max_active == 1
    assert len(text.strip().split("\r\n")) == 1 + 250
    assert "Експорт усічено" not in text


async def test_chunks_when_output_written_then_utf8_bom_first_and_crlf_lines():
    sessions = _Sessions([_page(2)])
    export = _export(sessions)
    await export.open()

    raw = b"".join([chunk async for chunk in export.chunks()])

    assert raw.startswith(b"\xef\xbb\xbf")
    assert raw.decode("utf-8-sig").split("\r\n")[0].split(";")[0] == EXPORT_HEADERS[0]
    assert raw.endswith(b"\r\n")


async def test_chunks_when_more_rows_than_limit_then_truncated_and_further_pages_not_read():
    sessions = _Sessions([_page(100, 0, "c1"), _page(100, 100, "c2"), _page(100, 200, "c3")])
    export = _export(sessions, max_rows=150)
    await export.open()

    text = await _body(export, sessions)

    lines = text.strip().split("\r\n")
    assert len(lines) == 1 + 150 + 1
    assert lines[-1].startswith("Експорт усічено: показано перші 150")
    assert len(sessions.queries) == 2


async def test_chunks_when_rows_equal_limit_and_no_more_then_not_truncated():
    sessions = _Sessions([_page(100, 0, None)])
    export = _export(sessions, max_rows=100)
    await export.open()

    text = await _body(export, sessions)

    assert "Експорт усічено" not in text
    assert len(text.strip().split("\r\n")) == 101


async def test_chunks_when_limit_reached_but_source_has_more_then_truncated_note():
    sessions = _Sessions([_page(100, 0, "c1")])
    export = _export(sessions, max_rows=100)
    await export.open()

    text = await _body(export, sessions)

    assert text.strip().split("\r\n")[-1].startswith("Експорт усічено")
    assert len(sessions.queries) == 1


async def test_chunks_when_dataset_replaced_between_pages_then_aborted():
    sessions = _Sessions([_page(100, 0, "c1"), _page(100, 100, None)])
    export = _export(sessions)
    await export.open()
    sessions.dataset = "other"

    with pytest.raises(ExportInterruptedError):
        await _body(export)


async def test_chunks_when_page_fails_midway_then_aborted_and_slot_released():
    sessions = _Sessions([_page(100, 0, "c1"), ApiError(503, "database_unavailable", "Сховище недоступне")])
    export = _export(sessions)
    await export.open()

    with pytest.raises(ExportInterruptedError):
        await _body(export)

    assert await export.limits.acquire() is not None


async def test_chunks_when_deadline_exceeded_then_file_ends_with_time_note_and_no_more_pages():
    sessions = _Sessions([_page(100, 0, "c1"), _page(100, 100, None)])
    export = _export(sessions, deadline_s=0)
    await export.open()

    text = await _body(export)

    lines = text.strip().split("\r\n")
    assert len(lines) == 1 + 100 + 1
    assert lines[-1].startswith("Експорт неповний: за ліміт часу")
    assert "Експорт усічено" not in text
    assert len(sessions.queries) == 1
    assert await export.limits.acquire() is not None


async def test_open_when_requested_dataset_is_stale_then_conflict_and_slot_released():
    sessions = _Sessions([_page(1)])
    export = _export(sessions, requested_dataset="old")

    with pytest.raises(ApiError) as caught:
        await export.open()

    assert caught.value.status_code == 409 and caught.value.code == "dataset_changed"
    assert await export.limits.acquire() is not None


async def test_open_when_first_page_fails_then_error_propagates_before_streaming():
    sessions = _Sessions([ApiError(503, "database_unavailable", "Сховище недоступне")])
    export = _export(sessions)

    with pytest.raises(ApiError):
        await export.open()


async def test_open_when_filter_needs_window_then_per_buyer_limit_dropped_and_reported():
    sessions = _Sessions([_page(1)])
    export = _export(sessions, TenderQuery(diversify="buyer", q="газ"))

    await export.open()

    assert sessions.queries[0].diversify == "none"
    assert export.per_buyer_dropped


async def test_open_when_default_percentile_view_then_per_buyer_limit_kept():
    sessions = _Sessions([_page(1)])
    export = _export(sessions, TenderQuery(diversify="buyer", sort="percentile"))

    await export.open()

    assert sessions.queries[0].diversify == "buyer"
    assert not export.per_buyer_dropped


async def test_limits_when_slots_exhausted_then_acquire_refused_until_release():
    limits = ExportLimits(slots=1, max_rows=10, deadline_s=1, retry_after_s=5)

    first = await limits.acquire()
    second = await limits.acquire()
    assert first is not None and second is None
    first.release()
    first.release()
    third = await limits.acquire()
    fourth = await limits.acquire()

    assert third is not None and fourth is None


async def test_open_when_all_slots_busy_then_429_with_retry_after_and_no_database_read():
    sessions = _Sessions([_page(1)])
    export = _export(sessions)
    busy = await export.limits.acquire()
    assert busy is not None

    with pytest.raises(HTTPException) as caught:
        await export.open()

    assert caught.value.status_code == 429
    assert caught.value.headers == {"Retry-After": "5"}
    assert sessions.opened == 0


async def test_chunks_when_stream_finishes_then_slot_released():
    sessions = _Sessions([_page(2)])
    export = _export(sessions)
    await export.open()
    assert await export.limits.acquire() is None

    await _body(export)

    assert await export.limits.acquire() is not None


async def test_chunks_when_pages_read_then_subject_signals_not_requested_from_repository():
    sessions = _Sessions([_page(100, 0, "c1"), _page(5, 100, None)])
    export = _export(sessions)
    await export.open()

    await _body(export)

    assert sessions.signals == [False, False]
