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

_COMPRESSOR = zstandard.ZstdCompressor()


@dataclass(slots=True, frozen=True)
class CrawlResult:
    """Містить підсумкові метрики та стан виконання краулера за планом."""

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
        """Конвертує метрики виконання у словник формату звіту crawl."""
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
    """Зчитує JSONL-файл плану та повертає впорядкований список унікальних tender_id."""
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


def procedures_per_second(metrics_path: Path) -> float:
    """Обчислює темп збору процедур на секунду на основі звіту метрик."""
    if not metrics_path.exists():
        raise SchemaError(f"Метрики збору верифікації не знайдено: {metrics_path}")
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaError(f"{metrics_path.name}: не читається як JSON ({exc})") from exc

    fetched = payload.get("fetched") if isinstance(payload, dict) else None
    duration = payload.get("duration_s") if isinstance(payload, dict) else None
    if isinstance(fetched, bool) or not isinstance(fetched, int | float):
        raise SchemaError(f"{metrics_path.name}: немає числового поля 'fetched'")
    if isinstance(duration, bool) or not isinstance(duration, int | float) or duration <= 0:
        raise SchemaError(f"{metrics_path.name}: 'duration_s' має бути додатним числом")
    return float(fetched) / float(duration)


class TenderCrawler:
    """Керує паралельним відновлюваним завантаженням та збереженням тендерів Prozorro."""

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
        """Виконує цикл завантаження тендерів за планом та повертає підсумкові метрики."""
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
                store.add_session(perf_counter() - started, self._client.request_count - requests_before)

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

    async def _worker(self, queue: asyncio.Queue[str], store: ProgressStore) -> None:
        """Зчитує тендери з черги для завантаження до настання сигналу зупинки."""
        while not self._shutdown.is_set():
            try:
                tender_id = queue.get_nowait()
            except asyncio.QueueEmpty:
                return

            await self._fetch(tender_id, store)
            if self._on_advance is not None:
                self._on_advance()

    async def _fetch(self, tender_id: str, store: ProgressStore) -> None:
        """Завантажує окрему процедуру та фіксує статус обробки в сховищі прогресу."""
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
        """Стискає тіло відповіді алгоритмом zstd та атомарно зберігає у шардований файл."""
        shard = self._plan_dir / tender_id[:2]
        shard.mkdir(parents=True, exist_ok=True)

        target = shard / f"{tender_id}.json.zst"
        temporary = shard / f"{tender_id}.json.zst.tmp"
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        compressed = _COMPRESSOR.compress(payload)
        temporary.write_bytes(compressed)
        temporary.replace(target)
