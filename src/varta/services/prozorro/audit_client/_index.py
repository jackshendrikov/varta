import asyncio
import json
import shutil
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.prozorro._checkpoint import _checkpoint_path, _load_last_checkpoint, _parts_dir, _tmp_path
from varta.services.prozorro.audit_client._client import AuditClient

_FEED_START_OFFSET = "0"
_EMPTY_PAGE_RETRY_SLEEP_S = 2.0
_SCHEMA = pl.Schema({"monitoring_id": pl.String(), "tender_id": pl.String(), "status": pl.String()})


class MonitoringIndex:
    """Керує суцільним обходом стрічки моніторингів та побудовою дедуплікованого індексу."""

    def __init__(
        self, client: AuditClient, index_path: Path, *, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    ) -> None:
        self._client = client
        self._index_path = index_path
        self._sleep = sleep
        self._checkpoint_path = _checkpoint_path(index_path)
        self._parts_dir = _parts_dir(index_path)
        self._tmp_path = _tmp_path(index_path)

    async def run(self) -> dict[str, Any]:
        """Виконує повний обхід стрічки моніторингів із підтримкою відновлення за чекпойнтом."""
        checkpoint = _load_last_checkpoint(self._checkpoint_path)
        if checkpoint is not None and checkpoint.get("done"):
            shutil.rmtree(self._parts_dir, ignore_errors=True)
            return self._metrics()

        if checkpoint is None:
            offset = _FEED_START_OFFSET
            pages_done = 0
            raw_elements = 0
            page_size = 0
            prev_active = 0.0
            started_at = datetime.now(UTC).isoformat()
        else:
            cp_offset = checkpoint.get("next_offset")
            if not cp_offset:
                raise SchemaError("чекпойнт стрічки моніторингів без next_offset")
            offset = str(cp_offset)
            pages_done = int(checkpoint["pages_done"])
            raw_elements = int(checkpoint["raw_elements"])
            page_size = int(checkpoint["page_size"])
            prev_active = float(checkpoint["active_seconds"])
            started_at = str(checkpoint.get("crawl_started_at") or datetime.now(UTC).isoformat())

        segment_start = monotonic()

        while True:
            payload = await self._client.feed_page(offset)
            data: list[dict[str, Any]] = payload["data"]
            next_offset = (payload.get("next_page") or {}).get("offset")

            if not data:
                if pages_done == 0:
                    raise SchemaError(
                        "стрічка моніторингів: порожня перша сторінка - імовірно транзієнтна відповідь, повторити"
                    )
                # Повторний запит для обробки транзієнтної порожньої сторінки edge-кешу
                await self._sleep(_EMPTY_PAGE_RETRY_SLEEP_S)
                payload = await self._client.feed_page(offset)
                data = payload["data"]
                next_offset = (payload.get("next_page") or {}).get("offset")
                if not data:
                    return self._finish(
                        next_offset=None if next_offset is None else str(next_offset),
                        pages_done=pages_done,
                        raw_elements=raw_elements,
                        page_size=page_size,
                        active_seconds=prev_active + (monotonic() - segment_start),
                        started_at=started_at,
                    )

            if not next_offset:
                raise SchemaError("стрічка моніторингів: непорожня сторінка без next_page.offset")

            if page_size == 0:
                page_size = len(data)
            raw_elements += len(data)
            pages_done += 1
            self._flush(data, pages_done)
            offset = str(next_offset)
            self._append_checkpoint(
                next_offset=offset,
                pages_done=pages_done,
                raw_elements=raw_elements,
                page_size=page_size,
                active_seconds=prev_active + (monotonic() - segment_start),
                started_at=started_at,
                done=False,
            )

    def _finish(
        self,
        *,
        next_offset: str | None,
        pages_done: int,
        raw_elements: int,
        page_size: int,
        active_seconds: float,
        started_at: str,
    ) -> dict[str, Any]:
        """Фіксує завершення обходу, консолідує Parquet-файли та очищує тимчасові ресурси."""
        self._consolidate()
        self._append_checkpoint(
            next_offset=next_offset,
            pages_done=pages_done,
            raw_elements=raw_elements,
            page_size=page_size,
            active_seconds=active_seconds,
            started_at=started_at,
            done=True,
            finished_at=datetime.now(UTC).isoformat(),
        )
        shutil.rmtree(self._parts_dir, ignore_errors=True)
        return self._metrics()

    def _flush(self, data: list[dict[str, Any]], pages_done: int) -> None:
        """Зберігає елементи поточної сторінки як окрему Parquet-частину."""
        self._parts_dir.mkdir(parents=True, exist_ok=True)
        part = self._parts_dir / f"part_{pages_done:06d}.parquet"
        rows = [
            {
                "monitoring_id": str(element.get("id") or ""),
                "tender_id": str(element.get("tender_id") or ""),
                "status": str(element.get("status") or ""),
            }
            for element in data
        ]
        pl.DataFrame(rows, schema=_SCHEMA).write_parquet(part, compression="zstd")

    def _append_checkpoint(
        self,
        *,
        next_offset: str | None,
        pages_done: int,
        raw_elements: int,
        page_size: int,
        active_seconds: float,
        started_at: str,
        done: bool,
        finished_at: str | None = None,
    ) -> None:
        """Додає новий запис поточного прогресу у файл чекпойнта."""
        line: dict[str, Any] = {
            "next_offset": next_offset,
            "pages_done": pages_done,
            "raw_elements": raw_elements,
            "page_size": page_size,
            "active_seconds": active_seconds,
            "crawl_started_at": started_at,
            "crawl_finished_at": finished_at,
            "done": done,
            "ts": time.time(),
        }
        self._checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with self._checkpoint_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{json.dumps(line, ensure_ascii=False)}\n")

    def _sorted_parts(self) -> list[Path]:
        """Повертає список файлів проміжних частин, відсортованих за зростанням номера."""
        if not self._parts_dir.exists():
            return []
        return sorted(self._parts_dir.glob("*.parquet"))

    def _consolidate(self) -> None:
        """Об'єднує проміжні Parquet-частини в підсумковий файл із дедуплікацією за ідентифікатором."""
        parts = self._sorted_parts()
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        if not parts:
            if not self._index_path.exists():
                pl.DataFrame(schema=_SCHEMA).write_parquet(self._index_path, compression="zstd")
            return

        # keep="last": пізніша сторінка містить найактуальніший стан моніторингу
        pl.scan_parquet(parts).unique(subset="monitoring_id", keep="last", maintain_order=True).sink_parquet(
            self._tmp_path, compression="zstd"
        )
        self._tmp_path.replace(self._index_path)

    def _metrics(self) -> dict[str, Any]:
        """Формує підсумковий словник метрик за результатами роботи індексатора."""
        last = _load_last_checkpoint(self._checkpoint_path) or {}
        records = int(pl.scan_parquet(self._index_path).select(pl.len()).collect().item())
        active = float(last.get("active_seconds", 0.0))
        raw_elements = int(last.get("raw_elements", 0))
        return {
            "monitorings": records,
            "pages_done": int(last.get("pages_done", 0)),
            "page_size": int(last.get("page_size", 0)),
            "crawl_started_at": last.get("crawl_started_at"),
            "crawl_finished_at": last.get("crawl_finished_at"),
            "duration_s": active,
            "actual_rps": raw_elements / active if active > 0 else 0.0,
        }
