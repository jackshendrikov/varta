import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from varta.core.exceptions import SchemaError, VartaError
from varta.services.prozorro.audit_client._client import AuditClient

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

AUDIT_HISTORY_SEGMENTS: tuple[str, ...] = ("A", "B", "C")
AUDIT_HISTORY_REQUEST_CAP = 35_000
_REQUIRED_COHORT_COLUMNS: frozenset[str] = frozenset({"id", "segment"})


@dataclass(slots=True, frozen=True)
class MonitoringRow:
    """Зберігає ідентифікатори та статус моніторингу ДАСУ з індексу."""

    monitoring_id: str
    tender_id: str
    status: str


@dataclass(slots=True, frozen=True)
class MonitoringConclusion:
    """Зберігає верифіковані дані висновку моніторингу ДАСУ без текстових полів."""

    monitoring_id: str
    tender_id: str
    status: str
    violation_occurred: bool | None
    violation_types: tuple[str, ...]
    conclusion_published_at: datetime | None
    api_date_modified: datetime | None
    api_observed_at: datetime
    exclusion_reason: str | None


@dataclass(slots=True, frozen=True)
class AuditHistoryPlan:
    """Містить розрахований план адресного збору висновків моніторингів."""

    segments: tuple[str, ...]
    total: int
    cached: int
    to_fetch: int
    cap: int
    status: str

    def as_dict(self) -> dict[str, Any]:
        """Конвертує атрибути плану збору у словник."""
        return {
            "segments": list(self.segments),
            "total": self.total,
            "cached": self.cached,
            "to_fetch": self.to_fetch,
            "cap": self.cap,
            "status": self.status,
        }


def parse_monitoring(body: dict[str, Any]) -> MonitoringRow:
    """Створює об'єкт `MonitoringRow` із тіла відповіді API моніторингу."""
    if not isinstance(body, dict):
        raise SchemaError(f"моніторинг: тіло відповіді не є об'єктом ({type(body).__name__})")
    return MonitoringRow(
        monitoring_id=str(body.get("id") or ""),
        tender_id=str(body.get("tender_id") or ""),
        status=str(body.get("status") or ""),
    )


def _api_datetime(value: object) -> datetime | None:
    """Перетворює ISO-8601 рядок на aware UTC datetime або повертає `None`."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def _parse_violation_types(raw_types: object) -> tuple[tuple[str, ...], bool]:
    """Нормалізує типи порушень у кортеж унікальних рядків."""
    if isinstance(raw_types, str):
        return ((raw_types,) if raw_types else ()), True
    if isinstance(raw_types, list) and all(isinstance(item, str) for item in raw_types):
        return tuple(dict.fromkeys(item for item in raw_types if item)), True
    if raw_types is None:
        return (), True
    return (), False


def parse_monitoring_conclusion(body: dict[str, Any], *, observed_at: datetime | None = None) -> MonitoringConclusion:
    """Парсить та валідує статус порушення й атрибути висновку моніторингу."""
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

        types, is_valid_types = _parse_violation_types(conclusion.get("violationType"))
        if is_valid_types:
            violation_types = types
        else:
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
    """Серіалізує об'єкт `MonitoringConclusion` у словник схеми датасету."""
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
    """Фільтрує та вибирає рядки моніторингів індексу, що входять до заданих сегментів когорти."""
    cohort = pl.scan_parquet(cohort_path)
    missing_columns = _REQUIRED_COHORT_COLUMNS - set(cohort.collect_schema().names())
    if missing_columns:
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


def plan_audit_history_collection(
    index_path: Path,
    cohort_path: Path,
    cache_dir: Path,
    *,
    segments: Sequence[str] = AUDIT_HISTORY_SEGMENTS,
    cap: int = AUDIT_HISTORY_REQUEST_CAP,
) -> AuditHistoryPlan:
    """Обчислює обсяг завантаження висновків для сегментів когорти та перевіряє ліміт запитів."""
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
    """Зчитує сирі дані висновку та позначку спостереження з файлу кешу."""
    if not path.exists():
        return None
    wrapper = json.loads(path.read_text(encoding="utf-8"))
    body = wrapper.get("data") if isinstance(wrapper, dict) and "data" in wrapper else wrapper
    if not isinstance(body, dict):
        raise SchemaError(f"monitoring cache {path.name}: data не є об'єктом")
    observed = _api_datetime(wrapper.get("api_observed_at")) or datetime.fromtimestamp(path.stat().st_mtime, UTC)
    return body, observed


def _write_conclusion_cache(path: Path, body: dict[str, Any], observed_at: datetime) -> None:
    """Атомарно зберігає тіло відповіді API та час спостереження у локальний JSON-кеш."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = {"api_observed_at": observed_at.isoformat(), "data": body}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(wrapper, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _write_conclusion_details(path: Path, rows: list[dict[str, Any]]) -> None:
    """Атомарно зберігає список записів висновків моніторингу у Parquet-файл."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    pl.DataFrame(rows, schema=_DETAIL_SCHEMA).sort("monitoring_id").write_parquet(tmp, compression="zstd")
    tmp.replace(path)


async def collect_monitoring_conclusions(
    client: AuditClient,
    index_path: Path,
    cohort_path: Path,
    cache_dir: Path,
    output_path: Path,
    *,
    concurrency: int,
    segments: Sequence[str] = ("A",),
) -> dict[str, int]:
    """Збирає деталі висновків моніторингів у заданих сегментах та зберігає зведений Parquet-файл."""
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
