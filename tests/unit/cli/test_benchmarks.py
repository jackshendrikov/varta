import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from pytest import MonkeyPatch
from typer.testing import CliRunner

from varta.cli.main import app


def _settings(root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        paths=SimpleNamespace(bronze_dir=root / "bronze", data_dir=root / "data", reports_dir=root / "reports"),
        db=SimpleNamespace(dsn="postgresql://unused"),
        pipeline=SimpleNamespace(pipeline_seed=7),
    )


def test_benchmark_cli_when_pilot_completes_then_writes_artifacts_and_journal(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    settings.paths.bronze_dir.mkdir()
    (settings.paths.bronze_dir / "tenders.parquet").write_bytes(b"fixture")
    monkeypatch.setattr("varta.cli.main.get_settings", lambda: settings)
    monkeypatch.setattr("varta.cli.main.configure_logging", lambda: None)
    monkeypatch.setattr("varta.cli.analysis.git_state", lambda: ("abc", False, "def"))
    monkeypatch.setattr("varta.core.pipeline.get_settings", lambda: settings)
    monkeypatch.setattr("varta.core.pipeline._git_state", lambda: ("abc", False, "def"))
    engine = {"median_seconds": 1.0, "min_seconds": 0.9, "max_seconds": 1.1, "median_client_rss_mb": 100}
    report = {
        "n_rows": 3,
        "repeats": 1,
        "workload": "test",
        "scope_note": "test",
        "memory_note": "test",
        "sample_rule": "test",
        "comparison": {"median_ratio_slowest_to_fastest": 1.0, "ratio_range": [1.0, 1.0]},
        "engines": {"pandas_insert": engine, "postgres_sql": engine, "polars_duckdb": engine},
    }
    monkeypatch.setattr("varta.services.analysis.benchmarks.compute_engine_benchmark", lambda *_args, **_kwargs: report)

    result = CliRunner().invoke(app, ["analysis", "benchmark", "--rows", "3", "--repeats", "1"])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "reports" / "tables" / "benchmark_engines_pilot.md").is_file()
    assert (tmp_path / "reports" / "figures" / "рисунок_3_х_benchmark_pilot.png").is_file()
    assert not (tmp_path / "reports" / "metrics" / "benchmark_engines.json").exists()
    payload = json.loads(
        (tmp_path / "reports" / "metrics" / "benchmark_engines_pilot.json").read_text(encoding="utf-8")
    )
    assert payload["engines"]["postgres_sql"]["median_seconds"] == 1.0
    journal = (tmp_path / "data" / "meta" / "pipeline_runs.jsonl").read_text(encoding="utf-8")
    assert json.loads(journal.splitlines()[-1])["step"] == "benchmark_engines"


def test_baseline_cli_when_run_completes_then_writes_artifact_and_journal(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    paths = [
        tmp_path / "data" / "silver" / "tenders.parquet",
        tmp_path / "bronze" / "tenders.parquet",
        tmp_path / "data" / "gold" / "scores.parquet",
        tmp_path / "data" / "silver" / "audit_labels_v1.parquet",
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    monkeypatch.setattr("varta.cli.main.get_settings", lambda: settings)
    monkeypatch.setattr("varta.cli.main.configure_logging", lambda: None)
    monkeypatch.setattr("varta.cli.analysis.git_state", lambda: ("abc", False, "def"))
    monkeypatch.setattr("varta.core.pipeline.get_settings", lambda: settings)
    monkeypatch.setattr("varta.core.pipeline._git_state", lambda: ("abc", False, "def"))
    monkeypatch.setattr(
        "varta.cli.analysis._accepted_scorer_train_window", lambda: (date(2022, 10, 19), date(2024, 12, 31))
    )
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "scorer_synthetic_v1.json").write_bytes(b"fixture")
    monkeypatch.setattr("varta.cli.analysis._MODELS_DIR", model_dir)
    monkeypatch.setattr(
        "varta.cli.analysis._accepted_scorer_spec", lambda: SimpleNamespace(candidate="synthetic", version="v1")
    )
    monkeypatch.setattr(
        "varta.cli.analysis.compute_baseline_comparison",
        lambda *_args, **_kwargs: {"n_labeled_scored": 2, "n_labeled_common": 1},
    )
    monkeypatch.setattr("varta.cli.analysis.render_baseline_markdown", lambda _report: "# Порівняння\n")

    result = CliRunner().invoke(app, ["analysis", "baseline-comparison", "--bootstrap-repeats", "2"])

    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "reports" / "metrics" / "baseline_comparison.json").read_text(encoding="utf-8"))
    assert payload["n_labeled_common"] == 1
    assert payload["params"]["bootstrap_repeats"] == 2
    assert payload["params"]["train_start"] == "2022-10-19"
    journal = (tmp_path / "data" / "meta" / "pipeline_runs.jsonl").read_text(encoding="utf-8")
    assert json.loads(journal.splitlines()[-1])["step"] == "baseline_comparison"
