import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import polars as pl
import pytest
import respx
import structlog
from typer.testing import CliRunner

from varta.cli.main import app
from varta.core.config import get_settings
from varta.core.pipeline import _git_state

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
