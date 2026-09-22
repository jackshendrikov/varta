import asyncio
import json
import shutil
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any

import polars as pl

from varta.core.exceptions import SchemaError, VartaError
from varta.services.prozorro.client import ProzorroClient

_FEED_PATH = "/monitorings"
_FEED_PARAMS: dict[str, str] = {"limit": "1000", "opt_fields": "tender_id,status"}
_FEED_START_OFFSET = "0"

# Транзієнтна порожня сторінка edge-кешу трапляється в середині обходу; один повтор того самого запиту.
_EMPTY_PAGE_RETRY_SLEEP_S = 2.0

_NONCOMPETITIVE: tuple[str, ...] = ("reporting", "negotiation", "negotiation.quick")

# Суворість статусу для дедупу процедури з кількома моніторингами: порушення було при addressed і completed,
# не було при declined; closed/active/stopped - без вироку.
_STATUS_RANK: dict[str, int] = {"addressed": 5, "completed": 4, "declined": 3, "closed": 2, "active": 1, "stopped": 1}

_SCHEMA = pl.Schema({"monitoring_id": pl.String(), "tender_id": pl.String(), "status": pl.String()})

_DETAIL_SCHEMA = pl.Schema(
    {
        "monitoring_id": pl.String(),
        "tender_id": pl.String(),
        "status": pl.String(),
        "violation_occurred": pl.Boolean(),
        "violation_types": pl.List(pl.String()),
        "conclusion_published_at": pl.Datetime("us", "UTC"),
        "api_date_modified": pl.Datetime("us", "UTC"),
        "api_observed_at": pl.Datetime("us", "UTC"),
        "exclusion_reason": pl.String(),
    }
)

_FRAME_COLUMNS: tuple[str, ...] = ("id", "tender_code", "procurement_method_type")

_YEAR_NOTE = (
    "вікно disclosure=deferred (28.02–18.10.2022): прямі договори не публікувалися, "
    "моніторингів на них немає за побудовою - розріз 2022 непорівнюваний з 2023–2025"
)


@dataclass(slots=True, frozen=True)
class MonitoringRow:
    """Мітка ДАСУ; вміст висновку не використовується (ADR-014, ING-7)."""

    monitoring_id: str
    tender_id: str
    status: str


@dataclass(slots=True, frozen=True)
class MonitoringConclusion:
    """Мінімальний leakage-safe контракт висновку ДАСУ без текстів і riskIndicators."""

    monitoring_id: str
    tender_id: str
    status: str
    violation_occurred: bool | None
    violation_types: tuple[str, ...]
    conclusion_published_at: datetime | None
    api_date_modified: datetime | None
    api_observed_at: datetime
    exclusion_reason: str | None


def parse_monitoring(body: dict[str, Any]) -> MonitoringRow:
    """Будує рядок індексу з тіла `GET /monitorings/{id}`; ключ моніторингу - 32-hex `id`."""
    if not isinstance(body, dict):
        raise SchemaError(f"моніторинг: тіло відповіді не є об'єктом ({type(body).__name__})")
    return MonitoringRow(
        monitoring_id=str(body.get("id") or ""),
        tender_id=str(body.get("tender_id") or ""),
        status=str(body.get("status") or ""),
    )


def _api_datetime(value: object) -> datetime | None:
    """Перетворює ISO-8601 API timestamp на aware UTC datetime; некоректне значення лишає unknown."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def parse_monitoring_conclusion(body: dict[str, Any], *, observed_at: datetime | None = None) -> MonitoringConclusion:
    """Парсить лише target/provenance поля conclusion; невідома форма стає explicit unknown.

    Документація називає ``violationType`` рядком, тоді як реальні відповіді 2026 року
    містять список. Обидві форми підтримуються; невідомі коди зберігаються дослівно.
    """
    row = parse_monitoring(body)
    observed = observed_at or datetime.now(UTC)
    if observed.tzinfo is None:
        raise SchemaError("моніторинг: api_observed_at має містити часовий пояс")
    observed = observed.astimezone(UTC)

    conclusion = body.get("conclusion")
    outcome: bool | None = None
    violation_types: tuple[str, ...] = ()
    published_at: datetime | None = None
    reason: str | None = None
    if not isinstance(conclusion, dict):
        reason = "missing_conclusion" if conclusion is None else "invalid_conclusion"
    else:
        raw_outcome = conclusion.get("violationOccurred")
        if isinstance(raw_outcome, bool):
            outcome = raw_outcome
        else:
            reason = "missing_or_invalid_outcome"

        raw_types = conclusion.get("violationType")
        if isinstance(raw_types, str):
            violation_types = (raw_types,) if raw_types else ()
        elif isinstance(raw_types, list) and all(isinstance(item, str) for item in raw_types):
            violation_types = tuple(dict.fromkeys(item for item in raw_types if item))
        elif raw_types is not None:
            outcome = None
            reason = "invalid_violation_type"

        if outcome is True and not violation_types:
            outcome = None
            reason = "positive_without_violation_type"

        published_at = _api_datetime(conclusion.get("datePublished"))
        if outcome is not None and published_at is None:
            outcome = None
            reason = "missing_or_invalid_availability"

    return MonitoringConclusion(
        monitoring_id=row.monitoring_id,
        tender_id=row.tender_id,
        status=row.status,
        violation_occurred=outcome,
        violation_types=violation_types,
        conclusion_published_at=published_at,
        api_date_modified=_api_datetime(body.get("dateModified")),
        api_observed_at=observed,
        exclusion_reason=reason,
    )


def _conclusion_dict(value: MonitoringConclusion) -> dict[str, Any]:
    return {
        "monitoring_id": value.monitoring_id,
        "tender_id": value.tender_id,
        "status": value.status,
        "violation_occurred": value.violation_occurred,
        "violation_types": list(value.violation_types),
        "conclusion_published_at": value.conclusion_published_at,
        "api_date_modified": value.api_date_modified,
        "api_observed_at": value.api_observed_at,
        "exclusion_reason": value.exclusion_reason,
    }


def _monitorings_for_cohort(
    index_path: Path, cohort_path: Path, *, segments: Sequence[str] = ("A",)
) -> list[tuple[str, str, str]]:
    """Вибирає локально рядки моніторингів accepted cohort у заданих сегментах до виконання запитів."""
    cohort = pl.scan_parquet(cohort_path)
    names = set(cohort.collect_schema().names())
    if "id" not in names or "segment" not in names:
        raise SchemaError(f"{cohort_path}: потрібні колонки id, segment")
    index = pl.scan_parquet(index_path).select("monitoring_id", "tender_id", "status")
    selected = (
        index.join(cohort.select(pl.col("id").alias("tender_id"), "segment"), on="tender_id", how="inner")
        .filter(pl.col("segment").is_in(list(segments)))
        .select("monitoring_id", "tender_id", "status")
        .unique(subset="monitoring_id")
        .sort("monitoring_id")
        .collect()
    )
    return [(str(mid), str(tender_id), str(status)) for mid, tender_id, status in selected.iter_rows()]


# Сегменти audit-history pilot (A/B/C, без X) і hard cap нових HTTP-запитів.
AUDIT_HISTORY_SEGMENTS: tuple[str, ...] = ("A", "B", "C")
AUDIT_HISTORY_REQUEST_CAP = 35_000


@dataclass(slots=True, frozen=True)
class AuditHistoryPlan:
    """Локально обчислений обсяг адресного дозбору conclusions ДАСУ, без жодного HTTP-запиту."""

    segments: tuple[str, ...]
    total: int
    cached: int
    to_fetch: int
    cap: int
    status: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "segments": list(self.segments),
            "total": self.total,
            "cached": self.cached,
            "to_fetch": self.to_fetch,
            "cap": self.cap,
            "status": self.status,
        }


def plan_audit_history_collection(
    index_path: Path,
    cohort_path: Path,
    cache_dir: Path,
    *,
    segments: Sequence[str] = AUDIT_HISTORY_SEGMENTS,
    cap: int = AUDIT_HISTORY_REQUEST_CAP,
) -> AuditHistoryPlan:
    """Рахує total/cached/to_fetch для перетину сегментів локально; `to_fetch > cap` -> `collection_not_feasible`.

    Кешованість перевіряється на диску за сирим JSON (`cache_dir/<monitoring_id>.json`),
    а не за вже консолідованим details Parquet: кеш спільний між сегментами й прогонами.
    """
    monitorings = _monitorings_for_cohort(index_path, cohort_path, segments=segments)
    total = len(monitorings)
    cached = sum(
        1 for monitoring_id, _tender_id, _status in monitorings if (cache_dir / f"{monitoring_id}.json").exists()
    )
    to_fetch = total - cached
    status = "collection_not_feasible" if to_fetch > cap else "ready"
    return AuditHistoryPlan(
        segments=tuple(segments), total=total, cached=cached, to_fetch=to_fetch, cap=cap, status=status
    )


def _read_conclusion_cache(path: Path) -> tuple[dict[str, Any], datetime] | None:
    if not path.exists():
        return None
    wrapper = json.loads(path.read_text(encoding="utf-8"))
    body = wrapper.get("data") if isinstance(wrapper, dict) and "data" in wrapper else wrapper
    if not isinstance(body, dict):
        raise SchemaError(f"monitoring cache {path.name}: data не є об'єктом")
    observed = _api_datetime(wrapper.get("api_observed_at")) or datetime.fromtimestamp(path.stat().st_mtime, UTC)
    return body, observed


def _write_conclusion_cache(path: Path, body: dict[str, Any], observed_at: datetime) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = {"api_observed_at": observed_at.isoformat(), "data": body}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(wrapper, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _write_conclusion_details(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    pl.DataFrame(rows, schema=_DETAIL_SCHEMA).sort("monitoring_id").write_parquet(tmp, compression="zstd")
    tmp.replace(path)


async def collect_monitoring_conclusions(
    client: "AuditClient",
    index_path: Path,
    cohort_path: Path,
    cache_dir: Path,
    output_path: Path,
    *,
    concurrency: int,
    segments: Sequence[str] = ("A",),
) -> dict[str, int]:
    """Виконує відновлюваний адресний збір деталей і будує мінімізований Parquet.

    Повний JSON лишається в ignored raw cache. Похідний файл не містить тексту висновку,
    parties, documents, riskIndicators та інших полів, які можуть потрапити до predictors.
    """
    monitorings = _monitorings_for_cohort(index_path, cohort_path, segments=segments)
    rows: list[dict[str, Any]] = []
    fetched = 0
    cached = 0
    failed = 0
    lock = asyncio.Lock()
    queue: asyncio.Queue[tuple[str, str, str]] = asyncio.Queue()
    for monitoring in monitorings:
        queue.put_nowait(monitoring)

    async def worker() -> None:
        nonlocal fetched, cached, failed
        while True:
            try:
                monitoring_id, indexed_tender_id, indexed_status = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            cache_path = cache_dir / f"{monitoring_id}.json"
            observed_at: datetime
            try:
                cache = _read_conclusion_cache(cache_path)
                if cache is not None:
                    body, observed_at = cache
                    cached += 1
                else:
                    body = await client.get_monitoring(monitoring_id)
                    observed_at = datetime.now(UTC)
                    _write_conclusion_cache(cache_path, body, observed_at)
                    fetched += 1
                parsed = parse_monitoring_conclusion(body, observed_at=observed_at)
                if parsed.monitoring_id != monitoring_id or parsed.tender_id != indexed_tender_id:
                    raise SchemaError(
                        f"моніторинг {monitoring_id}: API повернув id/tender_id, що не відповідають індексу"
                    )
                row = _conclusion_dict(parsed)
            except (OSError, ValueError, TypeError, VartaError):
                failed += 1
                row = {
                    "monitoring_id": monitoring_id,
                    "tender_id": indexed_tender_id,
                    "status": indexed_status,
                    "violation_occurred": None,
                    "violation_types": [],
                    "conclusion_published_at": None,
                    "api_date_modified": None,
                    "api_observed_at": datetime.now(UTC),
                    "exclusion_reason": "fetch_or_parse_failed",
                }
            async with lock:
                rows.append(row)
            queue.task_done()

    await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
    _write_conclusion_details(output_path, rows)
    return {"selected": len(monitorings), "fetched": fetched, "cached": cached, "failed": failed, "written": len(rows)}


class AuditClient:
    """Клієнт Monitoring API ДАСУ поверх готового транспорту `ProzorroClient`."""

    def __init__(self, client: ProzorroClient) -> None:
        self._client = client

    async def feed_page(self, offset: str | None = None) -> dict[str, Any]:
        """Одна сторінка стрічки `/monitorings` з перевіркою форми відповіді."""
        params = dict(_FEED_PARAMS)
        if offset:
            params["offset"] = offset
        payload = await self._client.get_feed_page(params, path=_FEED_PATH)
        if not isinstance(payload.get("data"), list):
            raise SchemaError("стрічка моніторингів: 'data' не є списком")
        return payload

    async def iter_feed(self, *, offset: str | None = None) -> AsyncIterator[dict[str, Any]]:
        """Ітерує сторінки стрічки `/monitorings` до порожньої або без `next_page.offset`."""
        current = offset
        while True:
            payload = await self.feed_page(current)
            yield payload
            data = payload["data"]
            if not data:
                return
            next_offset = (payload.get("next_page") or {}).get("offset")
            if not next_offset:
                return
            current = str(next_offset)

    async def get_monitoring(self, monitoring_id: str) -> dict[str, Any]:
        """Повертає тіло окремого моніторингу з `GET /monitorings/{id}`."""
        payload = await self._client.get_feed_page({}, path=f"{_FEED_PATH}/{monitoring_id}")
        data = payload["data"]
        if not isinstance(data, dict):
            raise SchemaError(f"моніторинг {monitoring_id}: 'data' не є об'єктом")
        return data


def _checkpoint_path(index_path: Path) -> Path:
    """Шлях до файлу чекпойнта поруч з індексом."""
    return index_path.parent / f"{index_path.stem}.checkpoint.jsonl"


def _parts_dir(index_path: Path) -> Path:
    """Каталог для тимчасових частин Parquet до злиття."""
    return index_path.parent / f"{index_path.stem}.parts"


def _tmp_path(index_path: Path) -> Path:
    """Тимчасовий файл для атомарної заміни підсумкового Parquet."""
    return index_path.parent / f"{index_path.stem}.tmp.parquet"


def _load_last_checkpoint(path: Path) -> dict[str, Any] | None:
    """Останній рядок чекпойнта як поточний стан обходу."""
    if not path.exists():
        return None
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return None
    state: dict[str, Any] = json.loads(lines[-1])
    return state


class MonitoringIndex:
    """Суцільний індекс `процедура -> статус моніторингу` зі стрічки `/monitorings`."""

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
        """Обходить стрічку до стійко порожньої `data` і зводить частини в Parquet із дедупом."""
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
                # Один повтор того самого запиту: порожня сторінка edge-кешу - не кінець стрічки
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
        """Завершення обходу: злиття частин, чекпойнт `done=True`, прибирання тимчасових файлів."""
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
        """Записує сторінку як окремий Parquet-файл без дедуплікації."""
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
        """Дописує поточний стан обходу рядком JSONL."""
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
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    def _sorted_parts(self) -> list[Path]:
        """Частини за зростанням номера сторінки (за зростанням offset обходу)."""
        if not self._parts_dir.exists():
            return []
        return sorted(self._parts_dir.glob("*.parquet"))

    def _consolidate(self) -> None:
        """Атомарно зливає частини в підсумковий Parquet, лишаючи останню появу `monitoring_id`."""
        parts = self._sorted_parts()
        if not parts:
            if not self._index_path.exists():
                self._index_path.parent.mkdir(parents=True, exist_ok=True)
                pl.DataFrame(schema=_SCHEMA).write_parquet(self._index_path, compression="zstd")
            return
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        # keep="last": висхідний обхід віддає оновлений під час прогону запис пізніше, з новішим статусом
        pl.scan_parquet(parts).unique(subset="monitoring_id", keep="last", maintain_order=True).sink_parquet(
            self._tmp_path, compression="zstd"
        )
        self._tmp_path.replace(self._index_path)

    def _metrics(self) -> dict[str, Any]:
        """Повертає підсумкові метрики прогону обходу."""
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


def _count_dict(frame: pl.DataFrame, key: str) -> dict[str, int]:
    """Двоколонковий агрегат (`key`, `n`) у словник."""
    return {str(row[key]): int(row["n"]) for row in frame.iter_rows(named=True)}


def audit_coverage(index_path: Path, census_path: Path) -> dict[str, Any]:
    """Зводить індекс моніторингів проти перепису: покриття по типах, роках і неконкурентному сегменті."""
    if not census_path.exists():
        raise SchemaError(f"audit_coverage: перепис не знайдено ({census_path})")
    census_schema = pl.scan_parquet(census_path).collect_schema()
    for column in _FRAME_COLUMNS:
        if column not in census_schema:
            raise SchemaError(f"audit_coverage: у переписі {census_path} немає колонки '{column}'")

    index = pl.scan_parquet(index_path).select("monitoring_id", "tender_id", "status")
    census = pl.scan_parquet(census_path).select(
        pl.col("id"),
        pl.col("tender_code").str.extract(r"UA-(\d{4})", 1).alias("year"),
        pl.col("procurement_method_type").alias("method_type"),
    )

    rank = pl.col("status").replace_strict(_STATUS_RANK, default=0, return_dtype=pl.Int32)
    joined = index.join(census, left_on="tender_id", right_on="id", how="left").with_columns(
        pl.col("year").fill_null("unknown"), rank.alias("status_rank")
    )

    # Зведення на рівні процедури: стрічка ДАСУ - десятки тисяч рядків, це і є малий агрегат
    per_proc = (
        joined.group_by("tender_id")
        .agg(
            pl.col("method_type").drop_nulls().first().alias("method_type"),
            pl.col("year").first().alias("year"),
            pl.col("status_rank").max().alias("status_rank"),
        )
        .collect()
    )
    status_dist = index.group_by("status").agg(pl.len().alias("n")).collect()
    monitorings_total = int(index.select(pl.len()).collect().item())

    matched_proc = per_proc.filter(pl.col("method_type").is_not_null())
    procedures_total = per_proc.height
    matched = matched_proc.height

    by_method_type_year: dict[str, dict[str, int]] = {}
    for row in matched_proc.group_by("method_type", "year").agg(pl.len().alias("n")).iter_rows(named=True):
        by_method_type_year.setdefault(str(row["method_type"]), {})[str(row["year"])] = int(row["n"])

    nc = matched_proc.filter(pl.col("method_type").is_in(_NONCOMPETITIVE))
    nc_addressed = nc.filter(pl.col("status_rank") == _STATUS_RANK["addressed"]).height
    nc_completed = nc.filter(pl.col("status_rank") == _STATUS_RANK["completed"]).height
    nc_declined = nc.filter(pl.col("status_rank") == _STATUS_RANK["declined"]).height
    nc_closed = nc.filter(pl.col("status_rank") == _STATUS_RANK["closed"]).height
    nc_total = nc.height

    last = _load_last_checkpoint(_checkpoint_path(index_path)) or {}

    return {
        "crawl_started_at": str(last.get("crawl_started_at") or datetime.now(UTC).isoformat()),
        "crawl_finished_at": last.get("crawl_finished_at"),
        "monitorings_total": monitorings_total,
        "procedures_total": procedures_total,
        "status_distribution": _count_dict(status_dist, "status"),
        "matched": matched,
        "unmatched": procedures_total - matched,
        "by_method_type": _count_dict(matched_proc.group_by("method_type").agg(pl.len().alias("n")), "method_type"),
        "by_year": _count_dict(matched_proc.group_by("year").agg(pl.len().alias("n")), "year"),
        "by_method_type_year": by_method_type_year,
        "noncompetitive": {
            "total": nc_total,
            "addressed": nc_addressed,
            "declined": nc_declined,
            "completed": nc_completed,
            "closed": nc_closed,
            "other": nc_total - nc_addressed - nc_completed - nc_declined - nc_closed,
        },
        "binary_label_pairs": nc_addressed + nc_declined,
        "notes": [_YEAR_NOTE],
    }
