import asyncio
import json
import shutil
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any

import polars as pl

from varta.core.exceptions import SchemaError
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


def parse_monitoring(body: dict[str, Any]) -> MonitoringRow:
    """Будує рядок індексу з тіла `GET /monitorings/{id}`; ключ моніторингу - 32-hex `id`."""
    if not isinstance(body, dict):
        raise SchemaError(f"моніторинг: тіло відповіді не є об'єктом ({type(body).__name__})")
    return MonitoringRow(
        monitoring_id=str(body.get("id") or ""),
        tender_id=str(body.get("tender_id") or ""),
        status=str(body.get("status") or ""),
    )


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
