import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import polars as pl
import pytest
import respx
import structlog
import zstandard
from typer.testing import CliRunner

from varta.cli.main import app
from varta.core.config import ProzorroSettings, get_settings
from varta.core.pipeline import _git_state
from varta.services.prozorro.crawler import CrawlResult, read_plan

_BASE_URL = "https://api.test"
_ENV_EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"


def _parse_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip()
    return values


@pytest.fixture
def cli_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    env = _parse_env(_ENV_EXAMPLE)
    env["PROZORRO_BASE_URL"] = _BASE_URL
    env["PROZORRO_RPS"] = "500"
    env["PROZORRO_MAX_RETRIES"] = "1"  # без реальних sleep між спробами в тестах
    env["DATA_DIR"] = str(tmp_path / "data")
    env["KAGGLE_DIR"] = str(tmp_path / "data" / "kaggle")
    env["RAW_API_DIR"] = str(tmp_path / "data" / "raw" / "api")
    env["BRONZE_DIR"] = str(tmp_path / "data" / "bronze")
    env["REPORTS_DIR"] = str(tmp_path / "reports")

    for key, value in env.items():
        monkeypatch.setenv(key, value)

    monkeypatch.setattr("varta.cli.main.configure_logging", lambda: None)
    structlog.configure(logger_factory=structlog.ReturnLoggerFactory(), cache_logger_on_first_use=False)
    get_settings.cache_clear()
    _git_state.cache_clear()
    yield tmp_path
    structlog.reset_defaults()
    get_settings.cache_clear()
    _git_state.cache_clear()


def _element(el_id: str, *, pmt: str = "belowThreshold", tender_id: str = "UA-2024-01-01-000001") -> dict[str, str]:
    return {
        "id": el_id,
        "dateModified": "2024-01-01T00:00:00+02:00",
        "tenderID": tender_id,
        "procurementMethodType": pmt,
        "status": "complete",
    }


def _page(elements: list[dict[str, str]], *, offset: str) -> dict[str, object]:
    return {"data": elements, "next_page": {"offset": offset, "path": f"/api/2.5/tenders?offset={offset}"}}


def _census_path(home: Path) -> Path:
    return home / "data" / "bronze" / "census" / "feed_census.parquet"


def _metrics_path(home: Path) -> Path:
    return home / "reports" / "metrics" / "feed_census.json"


def _runs(home: Path) -> list[dict[str, object]]:
    path = home / "data" / "meta" / "pipeline_runs.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ── Happy path ─────────────────────────────────────────────────────────────


@respx.mock
def test_crawl_census_when_feed_ends_then_parquet_and_metrics_written(cli_home: Path) -> None:
    respx.get(f"{_BASE_URL}/tenders").mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a"), _element("b")], offset="OFF2")),
            httpx.Response(200, json=_page([_element("c")], offset="OFF3")),
            httpx.Response(200, json=_page([], offset="OFF4")),
        ]
    )

    result = CliRunner().invoke(app, ["crawl", "census"])

    assert result.exit_code == 0, result.output
    assert _census_path(cli_home).exists()
    metrics = json.loads(_metrics_path(cli_home).read_text(encoding="utf-8"))
    assert set(metrics) >= {"distribution_by_year", "records", "duration_s", "actual_rps", "page_size"}
    assert metrics["records"] == 3
    assert "frame_missing_share" not in metrics


@respx.mock
def test_crawl_census_when_run_then_both_steps_journaled_ok(cli_home: Path) -> None:
    respx.get(f"{_BASE_URL}/tenders").mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )

    result = CliRunner().invoke(app, ["crawl", "census"])

    assert result.exit_code == 0, result.output
    steps = {(rec["step"], rec["status"]) for rec in _runs(cli_home)}
    assert ("crawl-census", "ok") in steps
    assert ("census-summarise", "ok") in steps


@respx.mock
def test_crawl_census_when_frame_given_then_metrics_have_missing_share(cli_home: Path) -> None:
    respx.get(f"{_BASE_URL}/tenders").mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a"), _element("b")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    frame_path = cli_home / "frame.parquet"
    pl.DataFrame({"id": ["a", "b", "c", "d"]}).write_parquet(frame_path)

    result = CliRunner().invoke(app, ["crawl", "census", "--frame", str(frame_path)])

    assert result.exit_code == 0, result.output
    metrics = json.loads(_metrics_path(cli_home).read_text(encoding="utf-8"))
    assert metrics["frame_missing_share"] == pytest.approx(0.5)


@respx.mock
def test_crawl_census_when_no_since_then_default_taken_from_env(cli_home: Path) -> None:
    respx.get(f"{_BASE_URL}/tenders").mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )

    result = CliRunner().invoke(app, ["crawl", "census"])

    assert result.exit_code == 0, result.output
    metrics = json.loads(_metrics_path(cli_home).read_text(encoding="utf-8"))
    assert metrics["since"] == "2022-01-01"


@respx.mock
def test_crawl_census_when_since_given_then_walk_stops_at_boundary(cli_home: Path) -> None:
    # Елементи datovані 2024-01-01; --since 2025-01-01 обриває обхід на першій сторінці.
    route = respx.get(f"{_BASE_URL}/tenders").mock(
        side_effect=[httpx.Response(200, json=_page([_element("a"), _element("b")], offset="OFF2"))]
    )

    result = CliRunner().invoke(app, ["crawl", "census", "--since", "2025-01-01"])

    assert result.exit_code == 0, result.output
    assert route.call_count == 1
    metrics = json.loads(_metrics_path(cli_home).read_text(encoding="utf-8"))
    assert metrics["since"] == "2025-01-01"
    assert metrics["records"] == 2


@respx.mock
def test_crawl_census_when_already_complete_then_rerun_makes_no_requests(cli_home: Path) -> None:
    route = respx.get(f"{_BASE_URL}/tenders").mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )

    assert CliRunner().invoke(app, ["crawl", "census"]).exit_code == 0
    calls_after_first = route.call_count

    assert CliRunner().invoke(app, ["crawl", "census"]).exit_code == 0

    assert route.call_count == calls_after_first


# ── Негативні ──────────────────────────────────────────────────────────────


@respx.mock
def test_crawl_census_when_feed_request_fails_then_exit_1_and_step_failed(cli_home: Path) -> None:
    respx.get(f"{_BASE_URL}/tenders").mock(return_value=httpx.Response(500))

    result = CliRunner().invoke(app, ["crawl", "census"])

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert not _metrics_path(cli_home).exists()
    steps = {(rec["step"], rec["status"]) for rec in _runs(cli_home)}
    assert ("crawl-census", "failed") in steps


@respx.mock
def test_crawl_census_when_first_page_empty_then_exit_1_with_message(cli_home: Path) -> None:
    respx.get(f"{_BASE_URL}/tenders").mock(return_value=httpx.Response(200, json=_page([], offset="OFF2")))

    result = CliRunner().invoke(app, ["crawl", "census"])

    assert result.exit_code == 1
    assert "порожня перша сторінка" in result.output
    assert "Traceback" not in result.output
    assert not _census_path(cli_home).exists()


@respx.mock
def test_crawl_census_when_frame_lacks_id_column_then_only_summarise_step_fails(cli_home: Path) -> None:
    respx.get(f"{_BASE_URL}/tenders").mock(
        side_effect=[
            httpx.Response(200, json=_page([_element("a")], offset="OFF2")),
            httpx.Response(200, json=_page([], offset="OFF3")),
        ]
    )
    bad_frame = cli_home / "bad_frame.parquet"
    pl.DataFrame({"tender_id": ["x", "y"]}).write_parquet(bad_frame)

    result = CliRunner().invoke(app, ["crawl", "census", "--frame", str(bad_frame)])

    assert result.exit_code == 1
    assert "id" in result.output
    assert "Traceback" not in result.output
    assert not _metrics_path(cli_home).exists()
    steps = {(rec["step"], rec["status"]) for rec in _runs(cli_home)}
    assert ("crawl-census", "ok") in steps
    assert ("census-summarise", "failed") in steps


# ── crawl run / status ─────────────────────────────────────────────────────

_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "tenders"


def _fixture_tender() -> tuple[str, dict[str, object]]:
    path = sorted(_FIXTURES.glob("*.json"))[0]
    return path.stem, json.loads(path.read_text(encoding="utf-8"))


def _write_plan(home: Path, plan: str, tender_ids: list[str]) -> Path:
    plan_dir = home / "data" / "raw" / "api" / plan
    plan_dir.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(json.dumps({"tender_id": tid}) for tid in tender_ids)
    (plan_dir / "plan.jsonl").write_text(lines + "\n", encoding="utf-8")
    return plan_dir


def _crawl_metrics_path(home: Path, plan: str) -> Path:
    return home / "reports" / "metrics" / f"crawl_{plan}.json"


@respx.mock
def test_crawl_run_when_plan_collected_then_metrics_and_shard_written(cli_home: Path) -> None:
    tender_id, body = _fixture_tender()
    plan_dir = _write_plan(cli_home, "verification", [tender_id])
    respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(200, json={"data": body}))

    result = CliRunner().invoke(app, ["crawl", "run", "--plan", "verification"])

    assert result.exit_code == 0, result.output
    stored = plan_dir / tender_id[:2] / f"{tender_id}.json.zst"
    assert stored.exists()
    assert json.loads(zstandard.ZstdDecompressor().decompress(stored.read_bytes())) == body
    metrics = json.loads(_crawl_metrics_path(cli_home, "verification").read_text(encoding="utf-8"))
    assert set(metrics) == {
        "rps",
        "workers",
        "total",
        "fetched",
        "not_found",
        "failed",
        "duration_s",
        "actual_rps",
        "bytes_on_disk",
        "interrupted",
    }
    assert metrics["total"] == 1
    assert metrics["fetched"] == 1
    assert metrics["bytes_on_disk"] > 0
    assert metrics["interrupted"] is False


@respx.mock
def test_crawl_run_when_run_then_both_steps_journaled_ok(cli_home: Path) -> None:
    tender_id, body = _fixture_tender()
    _write_plan(cli_home, "verification", [tender_id])
    respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(200, json={"data": body}))

    result = CliRunner().invoke(app, ["crawl", "run", "--plan", "verification"])

    assert result.exit_code == 0, result.output
    steps = {(rec["step"], rec["status"]) for rec in _runs(cli_home)}
    assert ("crawl-run", "ok") in steps
    assert ("crawl-summarise", "ok") in steps


@respx.mock
def test_crawl_run_when_rerun_after_completion_then_no_requests(cli_home: Path) -> None:
    tender_id, body = _fixture_tender()
    _write_plan(cli_home, "verification", [tender_id])
    route = respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(200, json={"data": body}))

    assert CliRunner().invoke(app, ["crawl", "run", "--plan", "verification"]).exit_code == 0
    after_first = route.call_count

    assert CliRunner().invoke(app, ["crawl", "run", "--plan", "verification"]).exit_code == 0

    assert route.call_count == after_first


@respx.mock
def test_crawl_status_when_progress_exists_then_counts_printed(cli_home: Path) -> None:
    tender_id, body = _fixture_tender()
    missing_id = "f" * 32
    _write_plan(cli_home, "verification", [tender_id, missing_id])
    respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(200, json={"data": body}))
    respx.get(f"{_BASE_URL}/tenders/{missing_id}").mock(return_value=httpx.Response(404))

    assert CliRunner().invoke(app, ["crawl", "run", "--plan", "verification"]).exit_code == 0
    result = CliRunner().invoke(app, ["crawl", "status"])

    assert result.exit_code == 0, result.output
    assert "verification" in result.output
    assert "1 отримано" in result.output
    assert "1 відсутні" in result.output


@respx.mock
def test_crawl_status_when_plan_regenerated_then_flags_stale_counts(cli_home: Path) -> None:
    tender_id, body = _fixture_tender()
    _write_plan(cli_home, "verification", [tender_id])
    respx.get(f"{_BASE_URL}/tenders/{tender_id}").mock(return_value=httpx.Response(200, json={"data": body}))
    assert CliRunner().invoke(app, ["crawl", "run", "--plan", "verification"]).exit_code == 0

    _write_plan(cli_home, "verification", [tender_id, "9" * 32])  # інша вибірка в тому самому каталозі
    result = CliRunner().invoke(app, ["crawl", "status"])

    assert result.exit_code == 0, result.output
    assert "план змінено" in result.output


def test_crawl_status_when_no_plan_then_reports_empty(cli_home: Path) -> None:
    result = CliRunner().invoke(app, ["crawl", "status"])

    assert result.exit_code == 0
    assert "немає жодного плану" in result.output


@respx.mock
def test_crawl_run_when_interrupted_then_partial_metrics_written_and_exit_0(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    partial = CrawlResult(
        total=10,
        skipped=0,
        fetched=4,
        not_found=1,
        failed=0,
        duration_s=2.0,
        actual_rps=2.5,
        bytes_on_disk=123,
        interrupted=True,
    )

    async def _fake_run(*_args: object, **_kwargs: object) -> CrawlResult:
        return partial

    monkeypatch.setattr("varta.cli.crawl._run_crawler", _fake_run)
    _write_plan(cli_home, "verification", ["a" * 32])

    result = CliRunner().invoke(app, ["crawl", "run", "--plan", "verification"])

    assert result.exit_code == 0, result.output
    assert "перервано" in result.output
    metrics = json.loads(_crawl_metrics_path(cli_home, "verification").read_text(encoding="utf-8"))
    assert metrics["interrupted"] is True
    assert metrics["fetched"] == 4
    steps = {(rec["step"], rec["status"]) for rec in _runs(cli_home)}
    assert ("crawl-run", "ok") in steps
    assert ("crawl-summarise", "ok") in steps


def test_crawl_run_when_workers_zero_then_rejected(cli_home: Path) -> None:
    _write_plan(cli_home, "verification", ["a" * 32])

    result = CliRunner().invoke(app, ["crawl", "run", "--plan", "verification", "--workers", "0"])

    assert result.exit_code != 0


def test_crawl_run_overrides_are_used_and_recorded_without_mutating_settings(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = get_settings().prozorro
    before = original.model_dump()
    seen: dict[str, int] = {}

    async def fake_run(prozorro: ProzorroSettings, plan_dir: Path, workers: int, *, show_progress: bool) -> CrawlResult:
        seen.update(rps=prozorro.rps, concurrency=prozorro.concurrency, workers=workers)
        assert plan_dir.name == "enrichment_full"
        return CrawlResult(
            total=1,
            skipped=0,
            fetched=1,
            not_found=0,
            failed=0,
            duration_s=1.0,
            actual_rps=1.0,
            bytes_on_disk=100,
            interrupted=False,
        )

    monkeypatch.setattr("varta.cli.crawl._run_crawler", fake_run)
    _write_plan(cli_home, "enrichment_full", ["a" * 32])
    result = CliRunner().invoke(app, ["crawl", "run", "--plan", "enrichment_full", "--rps", "73", "--workers", "19"])

    assert result.exit_code == 0, result.output
    assert seen == {"rps": 73, "concurrency": 19, "workers": 19}
    metrics = json.loads(_crawl_metrics_path(cli_home, "enrichment_full").read_text(encoding="utf-8"))
    assert metrics["rps"] == 73
    assert metrics["workers"] == 19
    assert metrics["actual_rps"] == 1.0
    assert original.model_dump() == before


def test_crawl_run_when_rps_zero_then_rejected(cli_home: Path) -> None:
    _write_plan(cli_home, "enrichment_full", ["a" * 32])
    result = CliRunner().invoke(app, ["crawl", "run", "--plan", "enrichment_full", "--rps", "0"])
    assert result.exit_code != 0


# ── crawl plan-enrichment ──────────────────────────────────────────────────

_SCOPE_SILVER_SCHEMA: dict[str, object] = {
    "id": pl.String,
    "cpv5": pl.String,
    "segment": pl.String,
    "is_above_salient_threshold": pl.Boolean,
    "currency": pl.String,
    "threshold_ambiguous": pl.Boolean,
}
_SCOPE_ITEMS_SCHEMA: dict[str, object] = {"id": pl.String, "quantity": pl.Float64, "unit_code": pl.String}


def _write_scope_inputs(home: Path, groups: list[tuple[str, str, int, int]], actual_rps: float) -> list[str]:
    """Готує silver, позиції ярусу 1 і метрики збору; повертає id аналітичної сукупності."""
    rows = [
        {
            "id": f"{cpv5}-{segment}-{index:04d}",
            "cpv5": cpv5,
            "segment": segment,
            "is_above_salient_threshold": index < above,
            "currency": "UAH",
            "threshold_ambiguous": False,
        }
        for cpv5, segment, total, above in groups
        for index in range(total)
    ]
    silver_dir = home / "data" / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=_SCOPE_SILVER_SCHEMA).write_parquet(silver_dir / "tenders.parquet")

    items_dir = home / "data" / "bronze" / "api" / "verification"
    items_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [{"id": rows[0]["id"], "quantity": 1.0, "unit_code": "LTR"}], schema=_SCOPE_ITEMS_SCHEMA
    ).write_parquet(items_dir / "items.parquet")

    metrics_dir = home / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fetched = 40000
    (metrics_dir / "crawl_verification.json").write_text(
        json.dumps({"total": fetched, "fetched": fetched, "duration_s": fetched / actual_rps}), encoding="utf-8"
    )
    return sorted(str(row["id"]) for row in rows if row["segment"] == "A" and row["is_above_salient_threshold"])


def test_crawl_plan_enrichment_when_inputs_ready_then_metrics_table_and_plan_written(cli_home: Path) -> None:
    expected = _write_scope_inputs(
        cli_home, [("09130", "A", 5, 4), ("09130", "B", 2, 2), ("09310", "A", 1, 1)], actual_rps=100.0
    )

    result = CliRunner().invoke(app, ["crawl", "plan-enrichment"])

    assert result.exit_code == 0, result.output
    plan_path = cli_home / "data" / "raw" / "api" / "enrichment" / "plan.jsonl"
    assert read_plan(plan_path) == expected
    metrics = json.loads((cli_home / "reports" / "metrics" / "scope.json").read_text(encoding="utf-8"))
    assert metrics["step"] == "plan-enrichment"
    assert set(metrics) >= {"git_sha", "params", "input_rows", "output_rows", "duration_s", "candidates"}
    assert metrics["input_rows"] == 8
    assert metrics["output_rows"] == len(expected)
    assert metrics["actual_rps"] == 100.0
    assert metrics["chosen"]["cpv5"] == ["09130", "09310"]
    table = (cli_home / "reports" / "tables" / "enrichment_scope.md").read_text(encoding="utf-8")
    assert "Ворота обсягу збагачення" in table
    assert ("plan-enrichment", "ok") in {(rec["step"], rec["status"]) for rec in _runs(cli_home)}


def test_crawl_full_plan_is_separate_and_does_not_require_items_or_crawl_metrics(cli_home: Path) -> None:
    expected = _write_scope_inputs(
        cli_home, [("09130", "A", 2, 1), ("99999", "A", 3, 2), ("09130", "B", 2, 2)], actual_rps=10.0
    )
    old_plan = cli_home / "data/raw/api/enrichment/plan.jsonl"
    old_plan.parent.mkdir(parents=True, exist_ok=True)
    old_plan.write_text('{"tender_id":"old-plan"}\n', encoding="utf-8")
    old_metrics = cli_home / "reports/metrics/scope.json"
    old_metrics.write_text('{"historical":true}\n', encoding="utf-8")
    (cli_home / "data/bronze/api/verification/items.parquet").unlink()
    (cli_home / "reports/metrics/crawl_verification.json").unlink()

    result = CliRunner().invoke(app, ["crawl", "plan-enrichment", "--full"])

    assert result.exit_code == 0, result.output
    assert read_plan(cli_home / "data/raw/api/enrichment_full/plan.jsonl") == expected
    assert old_plan.read_text(encoding="utf-8") == '{"tender_id":"old-plan"}\n'
    assert old_metrics.read_text(encoding="utf-8") == '{"historical":true}\n'
    metrics = json.loads((cli_home / "reports/metrics/scope_full.json").read_text(encoding="utf-8"))
    assert metrics["step"] == "plan-enrichment-full"
    assert metrics["output_rows"] == len(expected)
    assert ("plan-enrichment-full", "ok") in {(rec["step"], rec["status"]) for rec in _runs(cli_home)}


def test_crawl_plan_enrichment_when_basket_over_budget_then_warning_printed(cli_home: Path) -> None:
    # 100 процедур при 0,001 запиту/с - 27,8 год проти бюджету 16 год
    _write_scope_inputs(cli_home, [("09130", "A", 100, 100)], actual_rps=0.001)

    result = CliRunner().invoke(app, ["crawl", "plan-enrichment"])

    assert result.exit_code == 0, result.output
    assert "перевищує бюджет" in result.output


def test_crawl_plan_enrichment_when_crawl_metrics_absent_then_exit_1(cli_home: Path) -> None:
    _write_scope_inputs(cli_home, [("09130", "A", 2, 2)], actual_rps=10.0)
    (cli_home / "reports" / "metrics" / "crawl_verification.json").unlink()

    result = CliRunner().invoke(app, ["crawl", "plan-enrichment"])

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert not (cli_home / "reports" / "metrics" / "scope.json").exists()


def test_crawl_plan_enrichment_when_silver_absent_then_exit_1_and_step_failed(cli_home: Path) -> None:
    _write_scope_inputs(cli_home, [("09130", "A", 2, 2)], actual_rps=10.0)
    (cli_home / "data" / "silver" / "tenders.parquet").unlink()

    result = CliRunner().invoke(app, ["crawl", "plan-enrichment"])

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert ("plan-enrichment", "failed") in {(rec["step"], rec["status"]) for rec in _runs(cli_home)}


# ── crawl plan-benchmark ───────────────────────────────────────────────────

_BENCHMARK_SILVER_SCHEMA: dict[str, object] = {
    "id": pl.String,
    "cpv5": pl.String,
    "segment": pl.String,
    "is_above_salient_threshold": pl.Boolean,
    "currency": pl.String,
    "threshold_ambiguous": pl.Boolean,
}


def _write_scope_metrics(home: Path, chosen_cpv5: list[str]) -> None:
    """Готує reports/metrics/scope.json так, як його лишає завершена ING-5, - тут лише читається."""
    metrics_dir = home / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "scope.json").write_text(json.dumps({"chosen": {"cpv5": chosen_cpv5}}), encoding="utf-8")


def _write_benchmark_silver(home: Path, groups: list[tuple[str, str, int, int]]) -> list[str]:
    """Синтетичний silver для плану бенчмарку; повертає id конкурентних процедур (сегмент C)."""
    rows = [
        {
            "id": f"{cpv5}-{segment}-{index:04d}",
            "cpv5": cpv5,
            "segment": segment,
            "is_above_salient_threshold": index < above,
            "currency": "UAH",
            "threshold_ambiguous": False,
        }
        for cpv5, segment, total, above in groups
        for index in range(total)
    ]
    silver_dir = home / "data" / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=_BENCHMARK_SILVER_SCHEMA).write_parquet(silver_dir / "tenders.parquet")
    return sorted(str(row["id"]) for row in rows if row["segment"] == "C")


def test_crawl_run_when_plan_benchmark_then_accepted_by_enum(cli_home: Path) -> None:
    _write_plan(cli_home, "benchmark", [])

    result = CliRunner().invoke(app, ["crawl", "run", "--plan", "benchmark"])

    assert result.exit_code == 0, result.output
    assert "невідоме значення" not in result.output.lower()


def test_crawl_plan_benchmark_when_scope_metrics_ready_then_plan_written(cli_home: Path) -> None:
    expected = _write_benchmark_silver(cli_home, [("09130", "C", 3, 1), ("09130", "A", 2, 2), ("09310", "C", 1, 1)])
    _write_scope_metrics(cli_home, ["09130", "09310"])

    result = CliRunner().invoke(app, ["crawl", "plan-benchmark"])

    assert result.exit_code == 0, result.output
    plan_path = cli_home / "data" / "raw" / "api" / "benchmark" / "plan.jsonl"
    assert read_plan(plan_path) == expected
    assert str(len(expected)) in result.output
    assert ("plan-benchmark", "ok") in {(rec["step"], rec["status"]) for rec in _runs(cli_home)}


def test_crawl_plan_benchmark_when_scope_metrics_missing_then_exit_1(cli_home: Path) -> None:
    _write_benchmark_silver(cli_home, [("09130", "C", 2, 2)])

    result = CliRunner().invoke(app, ["crawl", "plan-benchmark"])

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert "ING-5" in result.output


def test_crawl_plan_benchmark_when_chosen_cpv5_key_missing_then_exit_1(cli_home: Path) -> None:
    _write_benchmark_silver(cli_home, [("09130", "C", 2, 2)])
    metrics_dir = cli_home / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "scope.json").write_text(json.dumps({"chosen": {}}), encoding="utf-8")

    result = CliRunner().invoke(app, ["crawl", "plan-benchmark"])

    assert result.exit_code == 1
    assert "Traceback" not in result.output
