import pytest

from varta.api.pagination import HmacCursorCodec
from varta.repository import tender_repo
from varta.repository.models import DatasetSnapshot, ReadPage, Record, TenderQuery
from varta.repository.tender_repo import INITIAL_PREFIX, MAX_PREFIX, PREFIX_GROWTH, PostgresTenderRepository

_SNAPSHOT = DatasetSnapshot("synthetic", {}, {}, {})
_CODEC = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")


class _ScriptedReader:
    """Підміняє SQL-виконавця: віддає заздалегідь задані рядки й запам'ятовує розмір префікса кожного звернення."""

    def __init__(self, answers: list[list[Record]]) -> None:
        self._answers = answers
        self.prefixes: list[object] = []

    async def __call__(self, _connection: object, _statement: object, params: list[object]) -> list[Record]:
        self.prefixes.append(params[1])
        return [dict(row) for row in self._answers[min(len(self.prefixes), len(self._answers)) - 1]]


def _rows(count: int, prefix_size: int) -> list[Record]:
    return [
        {"tender_id": f"t{index:03d}", "score_final": "0.5", "prefix_size": prefix_size, "buyer_id": f"b{index}"}
        for index in range(count)
    ]


async def _list(monkeypatch: pytest.MonkeyPatch, reader: _ScriptedReader, query: TenderQuery) -> ReadPage:
    async def no_signals(_self: PostgresTenderRepository, _rows: list[Record]) -> None:
        return None

    monkeypatch.setattr(tender_repo, "fetch_records", reader)
    monkeypatch.setattr(PostgresTenderRepository, "_attach_signals", no_signals)
    repository = PostgresTenderRepository(None, _SNAPSHOT, _CODEC)  # type: ignore[arg-type]
    return await repository.list(query)


async def test_list_when_first_prefix_fills_page_then_single_query_and_size_column_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = _ScriptedReader([_rows(4, INITIAL_PREFIX)])

    page = await _list(monkeypatch, reader, TenderQuery(limit=3))

    assert reader.prefixes == [INITIAL_PREFIX]
    assert page.has_more and len(page.items) == 3
    assert all("prefix_size" not in item for item in page.items)


async def test_list_when_prefix_too_short_for_page_then_prefix_grows_until_page_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = _ScriptedReader([_rows(2, INITIAL_PREFIX), _rows(4, INITIAL_PREFIX * PREFIX_GROWTH)])

    page = await _list(monkeypatch, reader, TenderQuery(limit=3))

    assert reader.prefixes == [INITIAL_PREFIX, INITIAL_PREFIX * PREFIX_GROWTH]
    assert page.has_more and len(page.items) == 3


async def test_list_when_selection_exhausted_inside_prefix_then_short_page_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = _ScriptedReader([_rows(2, INITIAL_PREFIX - 1)])

    page = await _list(monkeypatch, reader, TenderQuery(limit=3))

    assert reader.prefixes == [INITIAL_PREFIX]
    assert not page.has_more and len(page.items) == 2


async def test_list_when_nothing_matches_and_no_cursor_then_empty_page_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = _ScriptedReader([[]])

    page = await _list(monkeypatch, reader, TenderQuery(limit=3))

    assert reader.prefixes == [INITIAL_PREFIX]
    assert page.items == [] and not page.has_more


async def test_list_when_cursor_beyond_prefix_and_empty_then_prefix_grows_up_to_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = TenderQuery(limit=3)
    token = _CODEC.encode(_SNAPSHOT.dataset_id, "tenders:score", query.filters(), ("0.1", "t000"))
    reader = _ScriptedReader([[]])

    page = await _list(monkeypatch, reader, query.model_copy(update={"cursor": token}))

    assert reader.prefixes[0] == INITIAL_PREFIX and reader.prefixes[-1] == MAX_PREFIX
    assert all(later > earlier for earlier, later in zip(reader.prefixes, reader.prefixes[1:], strict=False))
    assert page.items == []


async def test_list_when_no_buyer_limit_then_single_plain_query(monkeypatch: pytest.MonkeyPatch) -> None:
    rows: list[Record] = [{"tender_id": f"t{i}", "score_final": "0.5", "buyer_id": "b"} for i in range(2)]
    reader = _ScriptedReader([rows])

    page = await _list(monkeypatch, reader, TenderQuery(diversify="none", limit=5))

    assert len(reader.prefixes) == 1 and len(page.items) == 2


async def test_list_when_signals_disabled_then_attachment_query_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    reader = _ScriptedReader([_rows(2, INITIAL_PREFIX - 1)])
    calls: list[int] = []

    async def spy(_self: PostgresTenderRepository, rows: list[Record]) -> None:
        calls.append(len(rows))

    monkeypatch.setattr(tender_repo, "fetch_records", reader)
    monkeypatch.setattr(PostgresTenderRepository, "_attach_signals", spy)
    repository = PostgresTenderRepository(None, _SNAPSHOT, _CODEC)  # type: ignore[arg-type]

    await repository.list(TenderQuery(limit=3), signals=False)
    await repository.list(TenderQuery(limit=3))

    assert calls == [2]
