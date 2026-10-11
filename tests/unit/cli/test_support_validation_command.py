import json
from datetime import date, datetime
from pathlib import Path

from typer.testing import CliRunner

from tests.support_validation_fixtures import (
    MAPPING,
    THRESHOLDS,
    procedure,
    publish,
    support_artifact,
    write_facts,
    write_monitorings,
)
from varta.cli.main import app
from varta.services.analysis.support_scorer import persist_support_artifact


def _arguments(tmp_path: Path, output: Path) -> list[str]:
    artifact = support_artifact()
    persist_support_artifact(artifact, tmp_path / "model.json")
    rows = [
        procedure(
            f"t{index}",
            buyer_id=f"0000000{index % 2}",
            regime_date=date(2025, 2, 1 + index),
            category=("services", "works")[index % 2],
            tender_value_kop=(11_000_000, 170_000_000)[index % 2],
        )
        for index in range(6)
    ]
    facts, features = publish(rows, artifact)
    write_facts(tmp_path / "facts.parquet", facts)
    features.write_parquet(tmp_path / "features.parquet")
    write_monitorings(tmp_path / "monitorings.parquet", ["t0", "t1"], [True, False])
    return [
        "analysis",
        "validate-support",
        "--facts",
        str(tmp_path / "facts.parquet"),
        "--features",
        str(tmp_path / "features.parquet"),
        "--monitorings",
        str(tmp_path / "monitorings.parquet"),
        "--artifact",
        str(tmp_path / "model.json"),
        "--thresholds",
        str(THRESHOLDS),
        "--violation-mapping",
        str(MAPPING),
        "--output",
        str(output),
        "--scope",
        "sample",
        "--bootstrap-repeats",
        "20",
        "--cases",
        "3",
        "--memory-limit-mb",
        "128",
    ]


def test_command_when_sample_run_then_writes_metrics_with_required_fields(cli_home: Path) -> None:
    output = cli_home / "reports" / "support_validation_sample.json"

    result = CliRunner().invoke(app, _arguments(cli_home, output))
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert result.exit_code == 0, result.output
    assert payload["step"] == "validate_support"
    assert payload["input_rows"] == 6
    assert payload["output_rows"] == 6
    assert isinstance(payload["duration_s"], float)
    assert datetime.fromisoformat(payload["generated_at"]).tzinfo is not None
    assert {"git_sha", "params", "peak_memory_bytes", "source_sha256"} <= payload.keys()


def test_command_when_sample_targets_population_report_then_rejected(cli_home: Path) -> None:
    output = cli_home / "reports" / "support_validation.json"

    result = CliRunner().invoke(app, _arguments(cli_home, output))

    assert result.exit_code != 0
    assert not output.exists()


def test_command_when_scope_unknown_then_rejected(cli_home: Path) -> None:
    output = cli_home / "reports" / "other.json"
    arguments = _arguments(cli_home, output)
    arguments[arguments.index("sample")] = "census"

    result = CliRunner().invoke(app, arguments)

    assert result.exit_code != 0
    assert not output.exists()
