import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
import zstandard

from varta.core.config import ProzorroSettings
from varta.core.exceptions import IngestError, SchemaError
from varta.services.prozorro import crawler as crawler_mod
from varta.services.prozorro.client import ProzorroClient
from varta.services.prozorro.crawler import CrawlResult, TenderCrawler, read_plan
from varta.services.prozorro.progress import ProgressStore

_BASE_URL = "https://api.test"
_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "tenders"


def _settings(**overrides: object) -> ProzorroSettings:
    values: dict[str, object] = {
        "base_url": _BASE_URL,
        "audit_base_url": "https://audit.test",
        "user_agent": "varta/test",
        "rps": 500,
        "concurrency": 8,
        "timeout_s": 5,
        "connect_timeout_s": 5,
        "max_retries": 3,
    }
    values.update(overrides)
    return ProzorroSettings(**values)  # type: ignore[arg-type]


async def _noop_sleep(_seconds: float) -> None:
    return None


def _client(*, fast_retry: bool = False, **overrides: object) -> ProzorroClient:
    if fast_retry:
        return ProzorroClient(_settings(**overrides), sleep=_noop_sleep)
    return ProzorroClient(_settings(**overrides))


def _body(stem: str | None = None) -> dict[str, Any]:
    path = sorted(_FIXTURES.glob("*.json"))[0] if stem is None else _FIXTURES / f"{stem}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _write_plan(plan_dir: Path, tender_ids: list[str]) -> None:
    plan_dir.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(json.dumps({"tender_id": tid}) for tid in tender_ids)
    (plan_dir / "plan.jsonl").write_text(lines + "\n", encoding="utf-8")


def _decompress(path: Path) -> Any:
    return json.loads(zstandard.ZstdDecompressor().decompress(path.read_bytes()))


def _zst_files(root: Path) -> list[Path]:
    return list(root.rglob("*.json.zst"))


def _write_raw_plan(plan_dir: Path, content: str) -> None:
    plan_dir.mkdir(parents=True, exist_ok=True)
    (plan_dir / "plan.jsonl").write_text(content, encoding="utf-8")


# ── Happy path ─────────────────────────────────────────────────────────────


@respx.mock
async def test_crawler_when_tender_fetched_then_body_stored_compressed_in_shard(tmp_path: Path) -> None:
    tender_id = "01236cd2cf8d4e5cb4c3b58968846999"
    body = _body(tender_id)
    _write_plan(tmp_path, [tender_id])
    respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(200, json={"data": body}))

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=2).run()

    stored = tmp_path / tender_id[:2] / f"{tender_id}.json.zst"
    assert stored.exists()
    assert _decompress(stored) == body
    assert not (tmp_path / tender_id[:2] / f"{tender_id}.json.zst.tmp").exists()
    assert result.fetched == 1
    assert result.total == 1


@respx.mock
async def test_crawler_when_tender_returns_404_then_no_file_and_counted_separately(tmp_path: Path) -> None:
    tender_id = "a" * 32
    _write_plan(tmp_path, [tender_id])
    respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(404))

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=1).run()

    assert result.not_found == 1
    assert result.fetched == 0
    assert _zst_files(tmp_path) == []
    with ProgressStore(tmp_path / "progress.db") as store:
        assert store.counts().not_found == 1
        assert store.settled_ids() == {tender_id}


@respx.mock
async def test_crawler_when_plan_has_duplicates_then_one_request_per_id(tmp_path: Path) -> None:
    tender_id = "b" * 32
    _write_plan(tmp_path, [tender_id, tender_id, tender_id])
    route = respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(200, json={"data": _body()}))

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=4).run()

    assert route.call_count == 1
    assert result.total == 1
    assert result.fetched == 1


@respx.mock
async def test_crawler_when_many_workers_then_each_id_fetched_exactly_once(tmp_path: Path) -> None:
    tender_ids = [f"{i:032x}" for i in range(20)]
    _write_plan(tmp_path, tender_ids)
    route = respx.get(url__regex=rf"{_BASE_URL}/tenders/\w+").mock(
        return_value=httpx.Response(200, json={"data": _body()})
    )

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=5).run()

    assert route.call_count == 20
    assert result.fetched == 20
    assert len(_zst_files(tmp_path)) == 20


@respx.mock
async def test_crawler_when_run_completes_then_metrics_shape_and_disk_usage_reported(tmp_path: Path) -> None:
    tender_ids = [f"{i:032x}" for i in range(5)]
    _write_plan(tmp_path, tender_ids)
    respx.get(url__regex=rf"{_BASE_URL}/tenders/\w+").mock(return_value=httpx.Response(200, json={"data": _body()}))

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=3).run()

    metrics = result.as_metrics()
    assert set(metrics) == {
        "total",
        "fetched",
        "not_found",
        "failed",
        "duration_s",
        "actual_rps",
        "bytes_on_disk",
        "interrupted",
    }
    assert "skipped" not in metrics
    assert metrics["total"] == 5
    assert metrics["bytes_on_disk"] > 0
    assert metrics["interrupted"] is False


@respx.mock
async def test_crawler_when_advance_callback_given_then_called_once_per_processed_id(tmp_path: Path) -> None:
    tender_ids = [f"{i:032x}" for i in range(8)]
    _write_plan(tmp_path, tender_ids)
    respx.get(url__regex=rf"{_BASE_URL}/tenders/\w+").mock(return_value=httpx.Response(200, json={"data": _body()}))
    advanced = {"n": 0}

    def _on_advance() -> None:
        advanced["n"] += 1

    async with _client() as client:
        await TenderCrawler(client, tmp_path, workers=2, on_advance=_on_advance).run()

    assert advanced["n"] == 8


@respx.mock
async def test_crawler_when_some_ids_already_settled_then_only_missing_fetched(tmp_path: Path) -> None:
    tender_ids = [f"{i:032x}" for i in range(6)]
    _write_plan(tmp_path, tender_ids)
    with ProgressStore(tmp_path / "progress.db") as store:
        for tid in tender_ids[:4]:
            store.record(tid, status_code=200, attempts=1, error=None)
    route = respx.get(url__regex=rf"{_BASE_URL}/tenders/\w+").mock(
        return_value=httpx.Response(200, json={"data": _body()})
    )

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=3).run()

    assert route.call_count == 2
    assert result.skipped == 4
    assert result.fetched == 6


def test_progress_store_when_row_has_error_then_not_settled(tmp_path: Path) -> None:
    with ProgressStore(tmp_path / "p.db") as store:
        store.record("ok", status_code=200, attempts=1, error=None)
        store.record("bad", status_code=None, attempts=1, error="boom")

        assert store.settled_ids() == {"ok"}
        counts = store.counts()
        assert (counts.total, counts.fetched, counts.failed) == (2, 1, 1)


def test_progress_store_when_sessions_added_then_time_and_requests_accumulate(tmp_path: Path) -> None:
    with ProgressStore(tmp_path / "p.db") as store:
        store.add_session(5.0, 3)
        store.add_session(2.5, 4)

        assert store.active_seconds == pytest.approx(7.5)
        assert store.requests == 7


# ── Негативні ──────────────────────────────────────────────────────────────


@respx.mock
async def test_crawler_when_retries_exhausted_then_row_marked_failed_and_run_survives(tmp_path: Path) -> None:
    tender_id = "c" * 32
    _write_plan(tmp_path, [tender_id])
    respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(503))

    async with _client(fast_retry=True, max_retries=2) as client:
        result = await TenderCrawler(client, tmp_path, workers=1).run()

    assert result.failed == 1
    assert result.fetched == 0
    assert _zst_files(tmp_path) == []
    with ProgressStore(tmp_path / "progress.db") as store:
        assert store.counts().failed == 1
        assert store.settled_ids() == set()


@respx.mock
async def test_crawler_when_retries_exhausted_then_session_requests_count_real_http_attempts(
    tmp_path: Path,
) -> None:
    tender_id = "c" * 32
    _write_plan(tmp_path, [tender_id])
    respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(503))

    async with _client(fast_retry=True, max_retries=3) as client:
        await TenderCrawler(client, tmp_path, workers=1).run()

    with ProgressStore(tmp_path / "progress.db") as store:
        assert store.requests == 3


async def test_crawler_when_workers_below_one_then_raises_ingest_error(tmp_path: Path) -> None:
    _write_plan(tmp_path, [f"{i:032x}" for i in range(2)])

    async with _client() as client:
        with pytest.raises(IngestError):
            await TenderCrawler(client, tmp_path, workers=0).run()


@respx.mock
async def test_crawler_when_worker_crashes_then_session_time_still_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # add_session має відпрацювати у finally навіть коли воркер кинув невловлений виняток
    ticks = iter([10.0, 17.0, 100.0])
    monkeypatch.setattr(crawler_mod, "perf_counter", lambda: next(ticks))
    _write_plan(tmp_path, [f"{i:032x}" for i in range(3)])

    async def _boom(_self: TenderCrawler, _tender_id: str, _store: ProgressStore) -> None:
        raise RuntimeError("worker bug")

    monkeypatch.setattr(TenderCrawler, "_fetch", _boom)

    async with _client() as client:
        with pytest.raises(BaseExceptionGroup):
            await TenderCrawler(client, tmp_path, workers=2).run()

    with ProgressStore(tmp_path / "progress.db") as store:
        assert store.active_seconds == pytest.approx(7.0)


@respx.mock
async def test_crawler_when_unexpected_status_then_failed_and_no_file(tmp_path: Path) -> None:
    tender_id = "d" * 32
    _write_plan(tmp_path, [tender_id])
    respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(418))

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=1).run()

    assert result.failed == 1
    assert _zst_files(tmp_path) == []


@respx.mock
async def test_crawler_when_response_is_broken_json_then_failed_not_schema_error(tmp_path: Path) -> None:
    tender_id = "e" * 32
    _write_plan(tmp_path, [tender_id])
    respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(
        return_value=httpx.Response(200, content=b"{broken", headers={"content-type": "application/json"})
    )

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=1).run()

    assert result.failed == 1


async def test_crawler_when_plan_file_missing_then_raises_ingest_error(tmp_path: Path) -> None:
    async with _client() as client:
        with pytest.raises(IngestError):
            await TenderCrawler(client, tmp_path, workers=1).run()


async def test_crawler_when_plan_line_without_tender_id_then_raises_schema_error(tmp_path: Path) -> None:
    _write_raw_plan(tmp_path, json.dumps({"foo": "bar"}) + "\n")

    async with _client() as client:
        with pytest.raises(SchemaError):
            await TenderCrawler(client, tmp_path, workers=1).run()


def test_read_plan_when_line_is_not_json_then_raises_schema_error(tmp_path: Path) -> None:
    (tmp_path / "plan.jsonl").write_text("not json at all\n", encoding="utf-8")

    with pytest.raises(SchemaError):
        read_plan(tmp_path / "plan.jsonl")


def test_read_plan_when_line_is_json_scalar_then_raises_schema_error(tmp_path: Path) -> None:
    (tmp_path / "plan.jsonl").write_text("123\n", encoding="utf-8")

    with pytest.raises(SchemaError):
        read_plan(tmp_path / "plan.jsonl")


@respx.mock
async def test_crawler_when_plan_changed_between_sessions_then_raises_schema_error(tmp_path: Path) -> None:
    _write_plan(tmp_path, [f"{i:032x}" for i in range(3)])
    route = respx.get(url__regex=rf"{_BASE_URL}/tenders/\w+").mock(
        return_value=httpx.Response(200, json={"data": _body()})
    )

    async with _client() as client:
        await TenderCrawler(client, tmp_path, workers=2).run()
    after_first = route.call_count

    _write_plan(tmp_path, [f"{i:032x}" for i in range(5)])  # інші байти plan.jsonl

    async with _client() as client:
        with pytest.raises(SchemaError):
            await TenderCrawler(client, tmp_path, workers=2).run()

    assert route.call_count == after_first  # жодного запиту за зміненим планом


# ── Граничні ──────────────────────────────────────────────────────────────


@respx.mock
async def test_crawler_when_shutdown_mid_run_then_resumes_without_extra_requests(tmp_path: Path) -> None:
    tender_ids = [f"{i:032x}" for i in range(100)]
    _write_plan(tmp_path, tender_ids)
    route = respx.get(url__regex=rf"{_BASE_URL}/tenders/\w+").mock(
        return_value=httpx.Response(200, json={"data": _body()})
    )
    shutdown = asyncio.Event()
    advanced = {"n": 0}

    def _on_advance() -> None:
        advanced["n"] += 1
        if advanced["n"] == 40:
            shutdown.set()

    async with _client() as client:
        first = await TenderCrawler(client, tmp_path, workers=4, shutdown=shutdown, on_advance=_on_advance).run()

    assert first.interrupted is True
    assert advanced["n"] < 100
    assert route.call_count <= 40 + 4
    after_first = route.call_count
    with ProgressStore(tmp_path / "progress.db") as store:
        settled_after_first = len(store.settled_ids())

    async with _client() as client:
        second = await TenderCrawler(client, tmp_path, workers=4).run()

    assert second.interrupted is False
    assert second.fetched == 100
    assert route.call_count - after_first == len(tender_ids) - settled_after_first

    async with _client() as client:
        third = await TenderCrawler(client, tmp_path, workers=4).run()

    assert route.call_count == 100
    assert third.fetched == 100
    assert third.skipped == 100


@respx.mock
async def test_crawler_when_plan_already_complete_then_rerun_makes_no_requests(tmp_path: Path) -> None:
    tender_ids = [f"{i:032x}" for i in range(5)]
    _write_plan(tmp_path, tender_ids)
    route = respx.get(url__regex=rf"{_BASE_URL}/tenders/\w+").mock(
        return_value=httpx.Response(200, json={"data": _body()})
    )

    async with _client() as client:
        await TenderCrawler(client, tmp_path, workers=2).run()
    after_first = route.call_count

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=2).run()

    assert route.call_count == after_first
    assert result.skipped == 5


@respx.mock
async def test_crawler_when_plan_empty_then_zero_total_and_no_requests(tmp_path: Path) -> None:
    _write_plan(tmp_path, [])
    route = respx.get(url__regex=rf"{_BASE_URL}/tenders/\w+").mock(
        return_value=httpx.Response(200, json={"data": _body()})
    )

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=3).run()

    assert route.call_count == 0
    assert result.total == 0
    assert isinstance(result, CrawlResult)
    assert result.as_metrics()["total"] == 0


@respx.mock
async def test_crawler_when_resumed_after_pause_then_duration_sums_active_intervals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Активні інтервали 5 c + 3 c = 8 c; розрив 105->2000 (пауза) у duration_s не входить.
    ticks = iter([100.0, 105.0, 2000.0, 2003.0, 9e9])
    monkeypatch.setattr(crawler_mod, "perf_counter", lambda: next(ticks))
    tender_ids = [f"{i:032x}" for i in range(4)]
    _write_plan(tmp_path, tender_ids)
    respx.get(url__regex=rf"{_BASE_URL}/tenders/\w+").mock(return_value=httpx.Response(200, json={"data": _body()}))
    shutdown = asyncio.Event()
    advanced = {"n": 0}

    def _on_advance() -> None:
        advanced["n"] += 1
        if advanced["n"] == 2:
            shutdown.set()

    async with _client() as client:
        await TenderCrawler(client, tmp_path, workers=1, shutdown=shutdown, on_advance=_on_advance).run()

    async with _client() as client:
        result = await TenderCrawler(client, tmp_path, workers=1).run()

    assert result.duration_s == pytest.approx(8.0)
    assert result.actual_rps == pytest.approx(0.5)
