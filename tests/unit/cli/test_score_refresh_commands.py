import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from varta.cli.main import app
from varta.core.exceptions import SchemaError
from varta.db.score_refresh import RefreshReport
from varta.services.etl._product_strata import Stratification


def _report(status: str = "applied") -> RefreshReport:
    return RefreshReport("a" * 64, "b" * 64, status, {"fact_tender": 3}, lines=["перевірено диск"])  # type: ignore[arg-type]


def test_refresh_scores_when_options_given_then_step_receives_them_and_metrics_are_written(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    delta = cli_home / "delta"
    delta.mkdir()
    received: list[tuple[Any, ...]] = []

    def step(*args: Any) -> RefreshReport:
        received.append(args)
        return _report()

    monkeypatch.setattr("varta.cli.score_refresh._refresh_scores", step)

    # Act
    result = CliRunner().invoke(
        app,
        [
            "etl",
            "refresh-scores",
            str(delta),
            "--batch-size",
            "500",
            "--min-free-gb",
            "30",
            "--api-stopped",
            "--resume",
        ],
    )

    # Assert
    assert result.exit_code == 0, result.output
    directory, batch, _copy, vacuum, min_free, growth, disk, resume, api_stopped, dry_run, report_path, bypass = (
        received[0]
    )
    assert (directory, batch, vacuum, min_free, growth, disk) == (delta, 500, 10, 30.0, 20.0, None)
    assert resume and api_stopped and not dry_run and not bypass
    assert report_path == cli_home / "reports" / "metrics" / "top_k_acceptance.json"
    metrics = json.loads((cli_home / "reports" / "metrics" / "score_refresh_load.json").read_text(encoding="utf-8"))
    assert metrics["rows"] == {"fact_tender": 3} and "duration_s" in metrics


def test_refresh_scores_when_dry_run_then_no_metrics_file(cli_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    delta = cli_home / "delta"
    delta.mkdir()
    monkeypatch.setattr("varta.cli.score_refresh._refresh_scores", lambda *args: _report("dry_run"))

    result = CliRunner().invoke(app, ["etl", "refresh-scores", str(delta), "--dry-run"])

    assert result.exit_code == 0 and "перевірено диск" in result.output
    assert not (cli_home / "reports" / "metrics" / "score_refresh_load.json").exists()


def test_refresh_scores_when_domain_error_then_exit_code_one(cli_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    delta = cli_home / "delta"
    delta.mkdir()

    def fail(*args: Any) -> RefreshReport:
        raise SchemaError("--api-stopped")

    monkeypatch.setattr("varta.cli.score_refresh._refresh_scores", fail)

    result = CliRunner().invoke(app, ["etl", "refresh-scores", str(delta)])

    assert result.exit_code == 1


def test_refresh_scores_when_free_space_negative_then_cli_rejects(cli_home: Path) -> None:
    delta = cli_home / "delta"
    delta.mkdir()

    result = CliRunner().invoke(app, ["etl", "refresh-scores", str(delta), "--min-free-gb", "-1"])

    assert result.exit_code == 2


_MODEL = "c" * 64
_DATASET = "e" * 64


def _delta_manifest(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "delta_id": "a" * 64,
        "base_dataset_id": "b" * 64,
        "target_dataset_id": _DATASET,
        "model_id": "m",
        "model_sha256": _MODEL,
        "stratification": Stratification(),
        "per_buyer": 3,
        "files": {},
    }
    return SimpleNamespace(**(values | overrides))


class _Capture:
    """Підміна db-шару: фіксує параметри запуску, не торкаючись бази."""

    def __init__(self) -> None:
        self.options: Any = None
        self.calls = 0

    def __call__(self, conninfo: str, directory: Path, options: Any) -> RefreshReport:
        self.calls += 1
        self.options = options
        report = _report("dry_run" if options.dry_run else "applied")
        report.acceptance = options.acceptance
        return report


@pytest.fixture
def gate(cli_home: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, _Capture]:
    delta = cli_home / "delta"
    delta.mkdir()
    capture = _Capture()
    monkeypatch.setattr("varta.cli.score_refresh.refresh_scores", capture)
    monkeypatch.setattr("varta.cli.score_refresh.read_refresh_manifest", lambda _: _delta_manifest())
    return delta, capture


def _acceptance(path: Path, status: str = "pass", sha: str = _MODEL, **params: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "model_artifact_sha256": sha,
        "dataset_id": _DATASET,
        "stratification": Stratification().model_dump(mode="json"),
        "per_buyer": 3,
    } | params
    path.write_text(json.dumps({"summary": {"status": status}, "params": body}))
    return path


def _default_report(cli_home: Path) -> Path:
    return cli_home / "reports" / "metrics" / "top_k_acceptance.json"


def test_refresh_scores_when_acceptance_passes_for_delta_model_then_applied_and_recorded(
    cli_home: Path, gate: tuple[Path, _Capture]
) -> None:
    delta, capture = gate
    _acceptance(_default_report(cli_home))

    result = CliRunner().invoke(app, ["etl", "refresh-scores", str(delta), "--api-stopped"])

    assert result.exit_code == 0, result.output
    assert capture.options.acceptance["bypassed"] is False
    metrics = json.loads((cli_home / "reports" / "metrics" / "score_refresh_load.json").read_text(encoding="utf-8"))
    assert metrics["acceptance"]["report_status"] == "pass"


def test_refresh_scores_when_acceptance_report_missing_then_refused_before_database(
    cli_home: Path, gate: tuple[Path, _Capture]
) -> None:
    delta, capture = gate

    result = CliRunner().invoke(app, ["etl", "refresh-scores", str(delta), "--api-stopped"])

    assert result.exit_code == 1
    assert capture.calls == 0
    assert not (cli_home / "reports" / "metrics" / "score_refresh_load.json").exists()


@pytest.mark.parametrize("status", ["fail", "incomplete"])
def test_refresh_scores_when_acceptance_not_pass_then_refused(
    cli_home: Path, gate: tuple[Path, _Capture], status: str
) -> None:
    delta, capture = gate
    _acceptance(_default_report(cli_home), status=status)

    result = CliRunner().invoke(app, ["etl", "refresh-scores", str(delta), "--api-stopped"])

    assert result.exit_code == 1 and capture.calls == 0


def test_refresh_scores_when_acceptance_is_for_another_model_then_refused(
    cli_home: Path, gate: tuple[Path, _Capture]
) -> None:
    delta, capture = gate
    _acceptance(_default_report(cli_home), sha="d" * 64)

    result = CliRunner().invoke(app, ["etl", "refresh-scores", str(delta), "--api-stopped"])

    assert result.exit_code == 1 and capture.calls == 0


@pytest.mark.parametrize(
    "params", [{"dataset_id": "other_population"}, {"per_buyer": 10}, {"stratification": {"band_a_edge_bp": 50}}]
)
def test_refresh_scores_when_report_is_for_other_population_or_parameters_then_refused(
    cli_home: Path, gate: tuple[Path, _Capture], params: dict[str, Any]
) -> None:
    delta, capture = gate
    _acceptance(_default_report(cli_home), **params)

    result = CliRunner().invoke(app, ["etl", "refresh-scores", str(delta), "--api-stopped"])

    assert result.exit_code == 1 and capture.calls == 0


def test_refresh_scores_when_custom_report_given_then_it_is_used_instead_of_default(
    cli_home: Path, gate: tuple[Path, _Capture]
) -> None:
    delta, capture = gate
    custom = _acceptance(cli_home / "elsewhere" / "report.json")

    result = CliRunner().invoke(
        app, ["etl", "refresh-scores", str(delta), "--api-stopped", "--acceptance-report", str(custom)]
    )

    assert result.exit_code == 0, result.output
    assert capture.options.acceptance["report_path"] == str(custom)


def test_refresh_scores_when_override_then_warning_printed_and_bypass_recorded(
    cli_home: Path, gate: tuple[Path, _Capture]
) -> None:
    delta, capture = gate

    result = CliRunner().invoke(app, ["etl", "refresh-scores", str(delta), "--api-stopped", "--allow-unaccepted"])

    assert result.exit_code == 0, result.output
    assert "ОБХІД ПРИЙМАННЯ" in result.output
    assert capture.options.acceptance["bypassed"] is True
    metrics = json.loads((cli_home / "reports" / "metrics" / "score_refresh_load.json").read_text(encoding="utf-8"))
    assert metrics["acceptance"]["bypassed"] is True and metrics["acceptance"]["reason"]


def test_refresh_scores_when_dry_run_without_acceptance_then_only_warns(
    cli_home: Path, gate: tuple[Path, _Capture]
) -> None:
    delta, capture = gate

    result = CliRunner().invoke(app, ["etl", "refresh-scores", str(delta), "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "УВАГА" in result.output and capture.options.dry_run and capture.options.acceptance is None


def _expect_build(target: Path, previous: Path, output: Path, built: Path) -> Callable[[Path, Path, Path, int], Path]:
    """Підміна збірки дельти, що перевіряє порядок і значення аргументів виклику."""

    def fake(got_target: Path, got_previous: Path, got_output: Path, memory_limit_mb: int) -> Path:
        assert (got_target, got_previous, got_output, memory_limit_mb) == (target, previous, output, 4096)
        return built

    return fake


def test_product_scores_when_acceptance_missing_then_warns_without_blocking(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = cli_home / "previous"
    previous.mkdir()
    target = cli_home / "target"
    target.mkdir()
    built = cli_home / "built"
    built.mkdir()
    output = cli_home / "out"
    monkeypatch.setattr("varta.cli.score_refresh._product_scores", _expect_build(target, previous, output, built))
    monkeypatch.setattr("varta.cli.score_refresh.verify_refresh_bundle", lambda _: _delta_manifest())

    result = CliRunner().invoke(
        app, ["etl", "product-scores", str(target), "--previous", str(previous), "--output-dir", str(output)]
    )

    assert result.exit_code == 0, result.output
    assert "УВАГА" in result.output and "не знайдено" in result.output


def test_product_scores_when_acceptance_passes_then_no_warning(cli_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    previous = cli_home / "previous"
    previous.mkdir()
    target = cli_home / "target"
    target.mkdir()
    built = cli_home / "built"
    built.mkdir()
    output = cli_home / "out"
    _acceptance(_default_report(cli_home))
    monkeypatch.setattr("varta.cli.score_refresh._product_scores", _expect_build(target, previous, output, built))
    monkeypatch.setattr("varta.cli.score_refresh.verify_refresh_bundle", lambda _: _delta_manifest())

    result = CliRunner().invoke(
        app, ["etl", "product-scores", str(target), "--previous", str(previous), "--output-dir", str(output)]
    )

    assert result.exit_code == 0, result.output
    assert "УВАГА" not in result.output
