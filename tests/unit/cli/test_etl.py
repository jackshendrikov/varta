import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import structlog
import zstandard
from typer.testing import CliRunner

from varta.cli.main import app
from varta.core.config import get_settings
from varta.core.pipeline import _git_state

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


def _tender(tender_id: str) -> dict[str, Any]:
    return {
        "id": tender_id,
        "tenderID": "UA-2024-01-01-000001",
        "procurementMethod": "limited",
        "procurementMethodType": "reporting",
        "date": "2024-01-01T10:00:00+02:00",
        "value": {"amount": 1000.0, "currency": "UAH", "valueAddedTaxIncluded": True},
        "procuringEntity": {"identifier": {"id": "02142891"}, "kind": "general"},
        "items": [{"id": "item-1", "quantity": 2.0, "unit": {"code": "H87"}}],
        "awards": [],
        "contracts": [],
    }


def _seed_raw(home: Path, plan: str, tender_ids: list[str]) -> None:
    compressor = zstandard.ZstdCompressor()
    for tender_id in tender_ids:
        shard = home / "data" / "raw" / "api" / plan / tender_id[:2]
        shard.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(_tender(tender_id), ensure_ascii=False).encode("utf-8")
        (shard / f"{tender_id}.json.zst").write_bytes(compressor.compress(payload))


def test_parse_when_plan_given_then_outputs_are_routed_into_plan_subdirectory(cli_home: Path):
    _seed_raw(cli_home, "enrichment", ["1" * 32, "2" * 32])

    result = CliRunner().invoke(app, ["etl", "parse", "--plan", "enrichment"])

    assert result.exit_code == 0
    assert pl.read_parquet(cli_home / "data" / "bronze" / "api" / "enrichment" / "tenders.parquet").height == 2
    assert pl.read_parquet(cli_home / "data" / "bronze" / "api" / "enrichment" / "items.parquet").height == 2
    assert (cli_home / "reports" / "metrics" / "parse_enrichment.json").exists()
    assert (cli_home / "reports" / "metrics" / "cause_details_enrichment.json").exists()


def test_parse_when_two_plans_run_then_outputs_do_not_overwrite_each_other(cli_home: Path):
    _seed_raw(cli_home, "verification", ["1" * 32, "2" * 32, "3" * 32])
    _seed_raw(cli_home, "enrichment", ["4" * 32])
    runner = CliRunner()

    runner.invoke(app, ["etl", "parse"])
    runner.invoke(app, ["etl", "parse", "--plan", "enrichment"])

    bronze = cli_home / "data" / "bronze" / "api"
    assert pl.read_parquet(bronze / "verification" / "tenders.parquet").height == 3
    assert pl.read_parquet(bronze / "enrichment" / "tenders.parquet").height == 1


def test_parse_when_metrics_written_then_report_holds_real_counts(cli_home: Path):
    _seed_raw(cli_home, "verification", ["1" * 32, "2" * 32])

    CliRunner().invoke(app, ["etl", "parse"])

    metrics = json.loads((cli_home / "reports" / "metrics" / "parse_verification.json").read_text(encoding="utf-8"))
    assert metrics["files"] == 2
    assert metrics["tenders"] == 2
    assert metrics["items"] == 2


def test_parse_when_raw_plan_directory_missing_then_exit_code_is_one(cli_home: Path):
    result = CliRunner().invoke(app, ["etl", "parse", "--plan", "absent"])

    assert result.exit_code == 1
