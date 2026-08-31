import json
import shutil
import time
from datetime import date, datetime
from pathlib import Path
from time import monotonic
from typing import Any

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.prozorro.client import ProzorroClient

_FEED_PARAMS: dict[str, str] = {
    "descending": "1",
    "limit": "1000",
    "opt_fields": "procurementMethodType,tenderID,status",
}

_SCHEMA = pl.Schema(
    {
        "id": pl.String(),
        "tender_code": pl.String(),
        "procurement_method_type": pl.String(),
        "status": pl.String(),
        "date_modified": pl.String(),
    }
)


def _checkpoint_path(census_path: Path) -> Path:
    """Шлях до файлу чекпойнта поруч із переписом."""
    return census_path.parent / f"{census_path.stem}.checkpoint.jsonl"


def _parts_dir(census_path: Path) -> Path:
    """Каталог для тимчасових частин Parquet до злиття."""
    return census_path.parent / f"{census_path.stem}.parts"


def _tmp_path(census_path: Path) -> Path:
    """Тимчасовий файл для атомарної заміни підсумкового Parquet."""
    return census_path.parent / f"{census_path.stem}.tmp.parquet"


def _load_last_checkpoint(path: Path) -> dict[str, Any] | None:
    """Останній рядок чекпойнта як поточний стан обходу."""
    if not path.exists():
        return None
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return None
    state: dict[str, Any] = json.loads(lines[-1])
    return state


def _before_since(date_modified: str, since: date) -> bool:
    """Чи `dateModified` елемента раніший за нижню межу `since`."""
    if not date_modified:
        return False
    return datetime.fromisoformat(date_modified).date() < since


class FeedCensus:
    """Суцільний перепис `procurementMethodType` зі стрічки змін Prozorro."""

    def __init__(self, client: ProzorroClient, census_path: Path, since: date) -> None:
        self._client = client
        self._census_path = census_path
        self._since = since
        self._checkpoint_path = _checkpoint_path(census_path)
        self._parts_dir = _parts_dir(census_path)
        self._tmp_path = _tmp_path(census_path)

    async def run(self) -> dict[str, Any]:
        """Обходить стрічку до порожнього `data` і зводить частини в Parquet."""
        checkpoint = _load_last_checkpoint(self._checkpoint_path)
        if checkpoint is not None:
            recorded = checkpoint.get("since")
            if recorded is not None and recorded != self._since.isoformat():
                raise SchemaError(
                    f"перепис зібрано з межею census_since={recorded}, "
                    f"а конфіг задає {self._since.isoformat()}: різні межі не змішуються"
                )
        if checkpoint is not None and checkpoint.get("done"):
            shutil.rmtree(self._parts_dir, ignore_errors=True)
            return self._metrics()

        if checkpoint is None:
            params = dict(_FEED_PARAMS)
            pages_done = 0
            raw_elements = 0
            page_size = 0
            prev_active = 0.0
            last_tender_code = ""
            last_date_modified = ""
        else:
            offset = checkpoint.get("next_offset")
            if not offset:
                raise SchemaError("чекпойнт стрічки без next_offset")
            params = {**_FEED_PARAMS, "offset": str(offset)}
            pages_done = int(checkpoint["pages_done"])
            raw_elements = int(checkpoint["raw_elements"])
            page_size = int(checkpoint["page_size"])
            prev_active = float(checkpoint["active_seconds"])
            last_tender_code = str(checkpoint.get("last_tender_code") or "")
            last_date_modified = str(checkpoint.get("last_date_modified") or "")

        segment_start = monotonic()

        while True:
            payload = await self._client.get_feed_page(params)
            data: list[dict[str, Any]] = payload["data"]
            next_offset = (payload.get("next_page") or {}).get("offset")

            if not data:
                if pages_done == 0:
                    raise SchemaError(
                        "стрічка: порожня перша сторінка - імовірно транзієнтна відповідь, повторити прогін"
                    )
                return self._finish(
                    next_offset=next_offset,
                    pages_done=pages_done,
                    raw_elements=raw_elements,
                    page_size=page_size,
                    active_seconds=prev_active + (monotonic() - segment_start),
                    last_tender_code=last_tender_code,
                    last_date_modified=last_date_modified,
                )

            if not next_offset:
                raise SchemaError("стрічка: непорожня сторінка без next_page.offset")

            if page_size == 0:
                page_size = len(data)
            raw_elements += len(data)
            pages_done += 1
            self._flush(data, pages_done)
            tail = data[-1]
            last_tender_code = str(tail.get("tenderID") or "")
            last_date_modified = str(tail.get("dateModified") or "")
            active_seconds = prev_active + (monotonic() - segment_start)

            if _before_since(last_date_modified, self._since):
                return self._finish(
                    next_offset=str(next_offset),
                    pages_done=pages_done,
                    raw_elements=raw_elements,
                    page_size=page_size,
                    active_seconds=active_seconds,
                    last_tender_code=last_tender_code,
                    last_date_modified=last_date_modified,
                )

            self._append_checkpoint(
                next_offset=str(next_offset),
                pages_done=pages_done,
                raw_elements=raw_elements,
                page_size=page_size,
                active_seconds=active_seconds,
                last_tender_code=last_tender_code,
                last_date_modified=last_date_modified,
                done=False,
            )
            params = {**_FEED_PARAMS, "offset": str(next_offset)}

    def _finish(
        self,
        *,
        next_offset: str | None,
        pages_done: int,
        raw_elements: int,
        page_size: int,
        active_seconds: float,
        last_tender_code: str,
        last_date_modified: str,
    ) -> dict[str, Any]:
        """Завершення обходу: злиття частин, чекпойнт `done=True`, прибирання тимчасових файлів."""
        self._consolidate()
        self._append_checkpoint(
            next_offset=next_offset,
            pages_done=pages_done,
            raw_elements=raw_elements,
            page_size=page_size,
            active_seconds=active_seconds,
            last_tender_code=last_tender_code,
            last_date_modified=last_date_modified,
            done=True,
        )
        shutil.rmtree(self._parts_dir, ignore_errors=True)
        return self._metrics()

    def _flush(self, data: list[dict[str, Any]], pages_done: int) -> None:
        """Записує сторінку як окремий Parquet-файл без дедуплікації."""
        self._parts_dir.mkdir(parents=True, exist_ok=True)
        part = self._parts_dir / f"part_{pages_done:06d}.parquet"
        rows = [
            {
                "id": str(element.get("id") or ""),
                "tender_code": str(element.get("tenderID") or ""),
                "procurement_method_type": str(element.get("procurementMethodType") or ""),
                "status": str(element.get("status") or ""),
                "date_modified": str(element.get("dateModified") or ""),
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
        last_tender_code: str,
        last_date_modified: str,
        done: bool,
    ) -> None:
        """Дописує поточний стан обходу рядком JSONL."""
        line: dict[str, Any] = {
            "next_offset": next_offset,
            "pages_done": pages_done,
            "raw_elements": raw_elements,
            "page_size": page_size,
            "active_seconds": active_seconds,
            "last_tender_code": last_tender_code,
            "last_date_modified": last_date_modified,
            "since": self._since.isoformat(),
            "done": done,
            "ts": time.time(),
        }
        self._checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with self._checkpoint_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    def _sorted_parts(self) -> list[Path]:
        """Частини за зростанням номера сторінки (спадання `dateModified`)."""
        if not self._parts_dir.exists():
            return []
        return sorted(self._parts_dir.glob("*.parquet"))

    def _consolidate(self) -> None:
        """Атомарно зливає частини в підсумковий Parquet із дедуплікацією за `id`."""
        parts = self._sorted_parts()
        if not parts:
            if not self._census_path.exists():
                self._census_path.parent.mkdir(parents=True, exist_ok=True)
                pl.DataFrame(schema=_SCHEMA).write_parquet(self._census_path, compression="zstd")
            return
        self._census_path.parent.mkdir(parents=True, exist_ok=True)
        pl.scan_parquet(parts).unique(subset="id", keep="first", maintain_order=True).sink_parquet(
            self._tmp_path, compression="zstd"
        )
        self._tmp_path.replace(self._census_path)

    def _metrics(self) -> dict[str, Any]:
        """Повертає підсумкові метрики прогону."""
        return _summarise(self._census_path, self._checkpoint_path, None)


def summarise(census_path: Path, frame_path: Path | None = None) -> dict[str, Any]:
    """Зводить перепис до артефакту: розподіл типів по роках і метрики прогону."""
    return _summarise(census_path, _checkpoint_path(census_path), frame_path)


def _summarise(census_path: Path, checkpoint_path: Path, frame_path: Path | None) -> dict[str, Any]:
    """Спільна реалізація `summarise` та обліку прогону."""
    lazy = pl.scan_parquet(census_path)
    year = pl.col("tender_code").str.extract(r"UA-(\d{4})", 1).fill_null("unknown").alias("year")
    grouped = (
        lazy.select(year, pl.col("procurement_method_type"))
        .group_by("year", "procurement_method_type")
        .agg(pl.len().alias("n"))
        .collect()
    )
    distribution: dict[str, dict[str, int]] = {}
    for row in grouped.iter_rows(named=True):
        distribution.setdefault(str(row["year"]), {})[str(row["procurement_method_type"])] = int(row["n"])

    records = int(pl.scan_parquet(census_path).select(pl.len()).collect().item())
    last = _load_last_checkpoint(checkpoint_path) or {}
    active = float(last.get("active_seconds", 0.0))
    raw_elements = int(last.get("raw_elements", 0))

    result: dict[str, Any] = {
        "distribution_by_year": distribution,
        "records": records,
        "pages_done": int(last.get("pages_done", 0)),
        "page_size": int(last.get("page_size", 0)),
        "since": last.get("since"),
        "duration_s": active,
        "actual_rps": raw_elements / active if active > 0 else 0.0,
    }

    if frame_path is not None:
        if not frame_path.exists() or "id" not in pl.scan_parquet(frame_path).collect_schema():
            raise SchemaError("frame_path: очікується bronze-Parquet з колонкою 'id'")
        frame_ids = pl.scan_parquet(frame_path).select("id")
        census_ids = pl.scan_parquet(census_path).select("id").unique()
        total = int(frame_ids.select(pl.len()).collect().item())
        missing = int(frame_ids.join(census_ids, on="id", how="anti").select(pl.len()).collect().item())
        result["frame_missing_share"] = missing / total if total else 0.0

    return result
