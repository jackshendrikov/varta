"""Перевіряє опубліковані buyer-маршрути та їхні обмежені SQL-плани без запису даних."""

import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from httpx import ASGITransport, AsyncClient
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from varta.api.app import create_app
from varta.api.dependencies import require_session
from varta.api.pagination import HmacCursorCodec
from varta.api.settings import ApiSettings
from varta.core.config import get_settings
from varta.db.bulk_copy import build_conninfo
from varta.repository import buyer_repo, detail_repo
from varta.repository._read import ReadConnection, read_dataset
from varta.repository.models import BuyerQuery, Record

PROBE_PAGE_SIZE: Final = 2
PROBE_POOL_SIZE: Final = 2
PROBE_CPV: Final = "09130"
DIAGNOSTIC_CURSOR_SECRET: Final = b"diagnostic-diagnostic-diagnostic-diagnostic"


async def main() -> None:
    """Зберігає тільки результати перевірок і плани без параметрів та приватних записів."""
    output = Path("reports/metrics/buyer_api_live.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    settings = ApiSettings()
    app = create_app(settings)
    # Діагностика читання не перевіряє OTP та не змінює production-залежність.
    app.dependency_overrides[require_session] = lambda: None
    report = {
        "captured_at": datetime.now(UTC).isoformat(),
        "statement_timeout_ms": settings.statement_timeout_ms,
        "auth_override": True,
        "checks": [],
        "plans": [],
    }
    original = buyer_repo.fetch_records

    async def measured(
        connection: ReadConnection, statement: sql.SQL | sql.Composed, params: Sequence[object]
    ) -> list[Record]:
        async with connection.transaction():
            cursor = await connection.execute(
                sql.SQL("EXPLAIN (ANALYZE, BUFFERS, SETTINGS, FORMAT JSON) ") + statement, params
            )
            plan = (await cursor.fetchone())[0]
            report["plans"].append({"sql": statement.as_string(), "plan": plan})
        return await original(connection, statement, params)

    async with AsyncConnectionPool(
        build_conninfo(get_settings().db), kwargs={"autocommit": True}, min_size=0, max_size=PROBE_POOL_SIZE
    ) as pool:
        app.state.pool = pool
        async with read_dataset(pool) as (connection, snapshot):
            await connection.execute(
                "SELECT set_config('statement_timeout', %s, true)", [str(settings.statement_timeout_ms)]
            )
            buyers = await buyer_repo.PostgresBuyerRepository(
                connection, snapshot, HmacCursorCodec(DIAGNOSTIC_CURSOR_SECRET)
            ).list(BuyerQuery(limit=1))
            buyer = buyers.items[0]["buyer_id"]
            report["dataset_id"] = snapshot.dataset_id
        buyer_repo.fetch_records = detail_repo.fetch_records = measured
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                for name, path in (
                    ("list_scored", f"/buyers?limit={PROBE_PAGE_SIZE}"),
                    ("list_catalog", f"/buyers?population=catalog&limit={PROBE_PAGE_SIZE}"),
                    ("list_search", f"/buyers?q={buyer}&limit={PROBE_PAGE_SIZE}"),
                    ("profile", f"/buyers/{buyer}"),
                    ("profile_filtered", f"/buyers/{buyer}?currency=UAH&cpv={PROBE_CPV}"),
                    ("activity", f"/buyers/{buyer}/activity"),
                    ("concentration", f"/buyers/{buyer}/concentration"),
                    ("suppliers", f"/buyers/{buyer}/suppliers?limit={PROBE_PAGE_SIZE}"),
                    ("series", f"/buyers/{buyer}/series?limit={PROBE_PAGE_SIZE}"),
                    ("monitorings", f"/buyers/{buyer}/monitorings?limit={PROBE_PAGE_SIZE}"),
                ):
                    response = await client.get("/api/v1" + path)
                    report["checks"].append({"name": name, "status": response.status_code})
                    if response.status_code != 200:
                        continue
                    payload = response.json()
                    cursor = payload.get("next_cursor")
                    if cursor:
                        separator = "&" if "?" in path else "?"
                        next_response = await client.get("/api/v1" + path + separator + "cursor=" + cursor)
                        report["checks"].append({"name": name + "_next", "status": next_response.status_code})
                    if name == "series" and payload["items"]:
                        series_id = payload["items"][0]["id"]
                        members = await client.get(f"/api/v1/series/{series_id}/members?limit={PROBE_PAGE_SIZE}")
                        report["checks"].append({"name": "members", "status": members.status_code})
        finally:
            buyer_repo.fetch_records = detail_repo.fetch_records = original
            await asyncio.to_thread(
                output.write_text, json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    print(json.dumps({"checks": report["checks"], "plans": len(report["plans"])}))
    if any(check["status"] != 200 for check in report["checks"]):
        raise SystemExit(1)


if __name__ == "__main__":
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(main())
