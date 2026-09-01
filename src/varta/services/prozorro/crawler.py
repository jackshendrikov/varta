import asyncio
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from time import perf_counter
from typing import Any

import zstandard

from varta.core.exceptions import IngestError, ProzorroRequestError, SchemaError
from varta.services.prozorro.client import ProzorroClient
from varta.services.prozorro.progress import ProgressStore


@dataclass(slots=True, frozen=True)
class CrawlResult:
    """Підсумок виконання краулера за планом."""

    total: int
    skipped: int
    fetched: int
    not_found: int
    failed: int
    duration_s: float
    actual_rps: float
    bytes_on_disk: int
    interrupted: bool

    def as_metrics(self) -> dict[str, Any]:
        """Повертає метрики у форматі звіту `crawl_*.json`."""
        return {
            "total": self.total,
            "fetched": self.fetched,
            "not_found": self.not_found,
            "failed": self.failed,
            "duration_s": self.duration_s,
            "actual_rps": self.actual_rps,
            "bytes_on_disk": self.bytes_on_disk,
            "interrupted": self.interrupted,
        }


def read_plan(path: Path) -> list[str]:
    """Читає JSONL-план, зберігаючи порядок і вилучаючи дублікати."""
    if not path.exists():
        raise IngestError(f"План не знайдено: {path}")

    seen: set[str] = set()
    tender_ids: list[str] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        try:
            row: object = json.loads(stripped)
        except ValueError as exc:
            raise SchemaError(f"План: рядок не є JSON: {stripped!r}") from exc

        if not isinstance(row, dict):
            raise SchemaError(f"План: рядок не є об'єктом: {stripped!r}")

        tender_id = row.get("tender_id")
        if not isinstance(tender_id, str) or not tender_id:
            raise SchemaError(f"План: рядок не містить tender_id: {stripped!r}")

        if tender_id not in seen:
            seen.add(tender_id)
            tender_ids.append(tender_id)

    return tender_ids


class TenderCrawler:
    """Відновлювано завантажує процедури за планом ідентифікаторів."""

    def __init__(
        self,
        client: ProzorroClient,
        plan_dir: Path,
        *,
        workers: int,
        shutdown: asyncio.Event | None = None,
        on_advance: Callable[[], None] | None = None,
    ) -> None:
        self._client = client
        self._plan_dir = plan_dir
        self._plan_path = plan_dir / "plan.jsonl"
        self._progress_path = plan_dir / "progress.db"
        self._workers = workers
        self._shutdown = shutdown or asyncio.Event()
        self._on_advance = on_advance

    async def run(self) -> CrawlResult:
        """Завантажує процедури та повертає накопичені метрики виконання."""
        if self._workers < 1:
            raise IngestError(f"Кількість воркерів має бути не меншою за 1, отримано {self._workers}")

        plan = read_plan(self._plan_path)
        fingerprint = hashlib.sha256(self._plan_path.read_bytes()).hexdigest()

        with ProgressStore(self._progress_path) as store:
            recorded = store.plan_fingerprint()
            if recorded is None:
                store.set_plan_fingerprint(fingerprint)
            elif recorded != fingerprint:
                raise SchemaError(
                    "План змінено між сесіями: progress.db відповідає іншому "
                    "plan.jsonl. Для нового плану створіть окремий каталог."
                )

            settled = store.settled_ids()
            pending = [tender_id for tender_id in plan if tender_id not in settled]
            skipped = len(plan) - len(pending)

            queue: asyncio.Queue[str] = asyncio.Queue()
            for tender_id in pending:
                queue.put_nowait(tender_id)

            started = perf_counter()
            requests_before = self._client.request_count
            try:
                if pending and not self._shutdown.is_set():
                    async with asyncio.TaskGroup() as group:
                        for _ in range(self._workers):
                            group.create_task(self._worker(queue, store))
            finally:
                store.add_session(
                    perf_counter() - started,
                    self._client.request_count - requests_before,
                )

            counts = store.counts()
            active_seconds = store.active_seconds
            requests = store.requests

        bytes_on_disk = sum(item.stat().st_size for item in self._plan_dir.rglob("*.json.zst"))
        return CrawlResult(
            total=len(plan),
            skipped=skipped,
            fetched=counts.fetched,
            not_found=counts.not_found,
            failed=counts.failed,
            duration_s=active_seconds,
            actual_rps=requests / active_seconds if active_seconds > 0 else 0.0,
            bytes_on_disk=bytes_on_disk,
            interrupted=self._shutdown.is_set(),
        )

    async def _worker(
        self,
        queue: asyncio.Queue[str],
        store: ProgressStore,
    ) -> None:
        """Обробляє елементи черги до її спорожнення або завершення роботи."""
        while not self._shutdown.is_set():
            try:
                tender_id = queue.get_nowait()
            except asyncio.QueueEmpty:
                return

            await self._fetch(tender_id, store)
            if self._on_advance is not None:
                self._on_advance()

    async def _fetch(self, tender_id: str, store: ProgressStore) -> None:
        """Виконує один запит, не перериваючи весь прогін через локальну помилку."""
        try:
            response = await self._client.get_tender(tender_id)
        except (ProzorroRequestError, SchemaError) as exc:
            store.record(tender_id, status_code=None, attempts=1, error=str(exc))
            return

        if response.status_code == HTTPStatus.NOT_FOUND:
            store.record(tender_id, status_code=int(HTTPStatus.NOT_FOUND), attempts=1, error=None)
            return

        await asyncio.to_thread(self._write_body, tender_id, response.body)
        store.record(tender_id, status_code=int(HTTPStatus.OK), attempts=1, error=None)

    def _write_body(self, tender_id: str, body: Any) -> None:
        """Стискає тіло відповіді zstd і атомарно записує його у відповідний шард."""
        shard = self._plan_dir / tender_id[:2]
        shard.mkdir(parents=True, exist_ok=True)

        target = shard / f"{tender_id}.json.zst"
        temporary = shard / f"{tender_id}.json.zst.tmp"
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        compressed = zstandard.ZstdCompressor().compress(payload)
        temporary.write_bytes(compressed)
        temporary.replace(target)
