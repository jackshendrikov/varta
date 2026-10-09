import asyncio

import pytest

from varta.repository import detail_repo
from varta.repository.detail_repo import PostgresDetailRepository
from varta.repository.models import DatasetSnapshot


def _repository() -> PostgresDetailRepository:
    snapshot = DatasetSnapshot("ds", {}, {}, {})
    return PostgresDetailRepository(object(), snapshot, object())  # type: ignore[arg-type]


def test_search_when_full_text_used_then_hits_bounded_before_sorting(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, list[object]]] = []

    async def fake_fetch(connection: object, statement: object, params: list[object]) -> list[dict[str, object]]:
        seen.append((statement.as_string(), params))  # type: ignore[attr-defined]
        return []

    monkeypatch.setattr(detail_repo, "fetch_records", fake_fetch)

    asyncio.run(_repository().search("ремонт"))

    full_text = [item for item in seen if "websearch_to_tsquery" in item[0] and "fact_tender" in item[0]]
    assert len(full_text) == 1
    statement, params = full_text[0]
    assert "AS MATERIALIZED" in statement
    assert statement.index("LIMIT %s") < statement.index("ORDER BY regime_date")
    assert params == ["ds", "ремонт", 5000]
