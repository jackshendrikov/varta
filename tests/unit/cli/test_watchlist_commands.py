import json
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.watchlist_fixtures import THRESHOLDS_CSV, Series, Tender, write_base
from varta.cli.main import app
from varta.core.exceptions import SchemaError
from varta.services.etl._watchlist_models import WatchlistManifest

_FEATURES = {
    "series_sum_crosses_threshold": 0.0,
    "in_salient_band_1pct": 1.0,
    "buyer_hhi_window": 0.1,
    "buyer_history_support_365d": 10.0,
    "pair_prior_count_365d": 0.0,
}


def _base(directory: Path, *, orphan: bool = False) -> Path:
    tenders = [Tender(1, features=_FEATURES), Tender(2, buyer="22222222", day=date(2024, 3, 5), features=_FEATURES)]
    if orphan:
        tenders.append(Tender(3, features={**_FEATURES, "series_sum_crosses_threshold": 1.0}))
    return write_base(directory, tenders, [Series("S1", date(2024, 3, 5), [2, 20])])


def _invoke(cli_home: Path, base: Path, *extra: str) -> tuple[int, str]:
    result = CliRunner().invoke(
        app,
        [
            "etl",
            "indicator-watchlist",
            str(base),
            "--output-dir",
            str(cli_home / "products"),
            "--thresholds",
            str(THRESHOLDS_CSV),
            "--memory-limit-mb",
            "256",
            *extra,
        ],
    )
    return result.exit_code, result.output


def test_indicator_watchlist_when_built_then_metrics_and_pipeline_record_written(cli_home: Path) -> None:
    # Arrange
    base = _base(cli_home / "base")

    # Act
    code, output = _invoke(cli_home, base)

    # Assert
    assert code == 0, output
    metrics = json.loads((cli_home / "reports" / "metrics" / "indicator_watchlist.json").read_text(encoding="utf-8"))
    assert metrics["output_rows"] == 2
    assert metrics["input_rows"]["fact_tender"] == 2
    assert metrics["duration_s"] > 0
    assert metrics["peak_memory_bytes"] > 0
    assert metrics["rules_version"] == "rules_v1"
    assert metrics["coverage"]["candidates"]["n"] == 2
    assert "git_sha" in metrics
    runs = (cli_home / "data" / "meta" / "pipeline_runs.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(runs[-1])
    assert record["step"] == "indicator-watchlist"
    assert record["status"] == "ok"
    assert "git_sha" in record


def test_indicator_watchlist_when_rerun_then_reuses_bundle_and_keeps_metrics(cli_home: Path) -> None:
    # Arrange
    base = _base(cli_home / "base")
    _invoke(cli_home, base)
    path = cli_home / "reports" / "metrics" / "indicator_watchlist.json"
    before = path.read_text(encoding="utf-8")

    # Act
    code, output = _invoke(cli_home, base)

    # Assert
    assert code == 0, output
    assert "вже зібрано" in output
    assert path.read_text(encoding="utf-8") == before
    assert len([p for p in (cli_home / "products").iterdir() if p.name.startswith("watchlist_")]) == 1


def test_indicator_watchlist_when_i1_without_series_above_limit_then_refuses_publication(cli_home: Path) -> None:
    # Arrange
    base = _base(cli_home / "base", orphan=True)

    # Act
    code, output = _invoke(cli_home, base)

    # Assert
    assert code == 1, output
    assert "публікацію зупинено" in output
    assert not list((cli_home / "products").glob("watchlist_*"))


def test_indicator_watchlist_when_rule_has_no_known_values_then_warns(cli_home: Path) -> None:
    # Arrange: ознаки I1 відсутні в JSON
    base = write_base(cli_home / "base", [Tender(1, features={"in_salient_band_1pct": 1.0})], [])

    # Act
    code, output = _invoke(cli_home, base)

    # Assert
    assert code == 0, output
    assert "правило I1 не має жодного відомого значення" in output


def test_indicator_watchlist_when_base_directory_missing_then_cli_rejects(cli_home: Path) -> None:
    result = CliRunner().invoke(app, ["etl", "indicator-watchlist", str(cli_home / "absent")])

    assert result.exit_code == 2


def test_indicator_watchlist_when_base_invalid_then_domain_error_exit_one(cli_home: Path) -> None:
    # Arrange
    (cli_home / "empty").mkdir()

    # Act
    code, output = _invoke(cli_home, cli_home / "empty")

    # Assert
    assert code == 1
    assert "manifest" in output


def test_load_watchlist_when_directory_given_then_loader_receives_default_thresholds(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    received: list[tuple[Path, Path, int]] = []
    manifest = WatchlistManifest.model_construct(watchlist_id="f" * 64)

    def publish(conninfo: str, directory: Path, thresholds: Path, *, batch_size: int) -> WatchlistManifest:
        received.append((directory, thresholds, batch_size))
        return manifest

    monkeypatch.setattr("varta.cli.etl.publish_watchlist", publish)
    directory = cli_home / "bundle"
    directory.mkdir()

    # Act
    result = CliRunner().invoke(app, ["etl", "load-watchlist", str(directory)])

    # Assert
    assert result.exit_code == 0, result.output
    assert "f" * 64 in result.output
    assert received[0][0] == directory
    assert received[0][1] == cli_home / "data" / "external" / "thresholds.csv"


def test_load_watchlist_when_loader_raises_domain_error_then_exit_one(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    def publish(*_args: object, **_kwargs: object) -> WatchlistManifest:
        raise SchemaError("Базовий набір вітрини не опубліковано в базі")

    monkeypatch.setattr("varta.cli.etl.publish_watchlist", publish)
    (cli_home / "bundle").mkdir()

    # Act
    result = CliRunner().invoke(app, ["etl", "load-watchlist", str(cli_home / "bundle")])

    # Assert
    assert result.exit_code == 1
    assert "не опубліковано" in result.output


def test_load_watchlist_when_directory_missing_then_cli_rejects(cli_home: Path) -> None:
    result = CliRunner().invoke(app, ["etl", "load-watchlist", str(cli_home / "absent")])

    assert result.exit_code == 2
