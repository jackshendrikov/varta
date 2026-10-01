from collections.abc import AsyncIterator
from typing import Any

from varta.core.exceptions import SchemaError
from varta.services.prozorro.client import ProzorroClient

_FEED_PATH = "/monitorings"
_FEED_PARAMS: dict[str, str] = {"limit": "1000", "opt_fields": "tender_id,status"}


class AuditClient:
    """Виконує запити до Monitoring API ДАСУ через транспорт `ProzorroClient`."""

    def __init__(self, client: ProzorroClient) -> None:
        self._client = client

    async def feed_page(self, offset: str | None = None) -> dict[str, Any]:
        """Завантажує одну сторінку стрічки `/monitorings` та валідує наявність списку 'data'."""
        params = dict(_FEED_PARAMS)
        if offset:
            params["offset"] = offset

        payload = await self._client.get_feed_page(params, path=_FEED_PATH)
        if not isinstance(payload.get("data"), list):
            raise SchemaError("стрічка моніторингів: 'data' не є списком")
        return payload

    async def iter_feed(self, *, offset: str | None = None) -> AsyncIterator[dict[str, Any]]:
        """Ітерує сторінки стрічки `/monitorings` до порожнього списку або відсутності `next_page.offset`."""
        current = offset
        while True:
            payload = await self.feed_page(current)
            yield payload

            if not payload["data"]:
                return

            next_page = payload.get("next_page")
            if not isinstance(next_page, dict):
                return

            next_offset = next_page.get("offset")
            if not next_offset:
                return

            current = str(next_offset)

    async def get_monitoring(self, monitoring_id: str) -> dict[str, Any]:
        """Отримує та валідує дані окремого моніторингу за його ідентифікатором."""
        payload = await self._client.get_feed_page({}, path=f"{_FEED_PATH}/{monitoring_id}")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise SchemaError(f"моніторинг {monitoring_id}: 'data' не є об'єктом")
        return data
