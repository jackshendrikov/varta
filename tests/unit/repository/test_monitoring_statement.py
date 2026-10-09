import asyncio
from typing import Literal

import pytest

from varta.repository import detail_repo
from varta.repository.detail_repo import PostgresDetailRepository
from varta.repository.models import DatasetSnapshot, NestedQuery


def _repository() -> PostgresDetailRepository:
    snapshot = DatasetSnapshot("ds", {}, {}, {})
    return PostgresDetailRepository(object(), snapshot, object())  # type: ignore[arg-type]


@pytest.mark.parametrize("scope", ["tender", "buyer_history"])
def test_monitorings_when_listed_then_public_tender_code_read_from_same_publication(
    monkeypatch: pytest.MonkeyPatch, scope: Literal["tender", "buyer_history"]
) -> None:
    seen: list[str] = []

    async def fake_fetch(connection: object, statement: object, params: list[object]) -> list[dict[str, object]]:
        seen.append(statement.as_string())  # type: ignore[attr-defined]
        return []

    monkeypatch.setattr(detail_repo, "fetch_records", fake_fetch)
    query = NestedQuery(tender_id="a" * 32, scope=scope, limit=10, cursor=None)

    asyncio.run(_repository().monitorings(query, "00012345"))

    statement = seen[0]
    assert "f.tender_code" in statement
    assert "f.regime_date AS focal_date" in statement
    assert "f.dataset_id = m.dataset_id AND f.tender_id = m.tender_id" in statement
