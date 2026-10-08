import json
from pathlib import Path

from typer.testing import CliRunner

from varta.cli.main import app

_COMMAND = ("model", "develop-support")


def _outputs(root: Path) -> list[str]:
    reports = root / "reports"
    return sorted(path.name for path in reports.rglob("*") if path.is_file()) if reports.exists() else []


def test_develop_support_when_inputs_absent_then_exit_1_and_no_outputs(cli_home: Path) -> None:
    # Arrange
    runner = CliRunner()

    # Act
    result = runner.invoke(app, list(_COMMAND))

    # Assert
    assert result.exit_code == 1
    assert "не знайдено вхідних файлів" in result.output
    assert _outputs(cli_home) == []


def test_develop_support_when_failed_then_run_journaled_with_parameters(cli_home: Path) -> None:
    # Arrange
    runner = CliRunner()

    # Act
    runner.invoke(app, list(_COMMAND))

    # Assert: невдалий прогін теж лишає запис журналу з git SHA і параметрами
    journal = cli_home / "data" / "meta" / "pipeline_runs.jsonl"
    record = json.loads(journal.read_text(encoding="utf-8").splitlines()[-1])
    assert record["step"] == "develop_support"
    assert record["status"] == "failed"
    assert record["params"]["candidates_config"].endswith("support_candidates_v1.json")
    assert "git_sha" in record


def test_develop_support_when_reused_already_evaluated_then_reselection_refused(cli_home: Path) -> None:
    # Arrange
    reused = cli_home / "reports" / "metrics" / "support_reused_2025.json"
    reused.parent.mkdir(parents=True)
    reused.write_text("{}", encoding="utf-8")

    # Act
    result = CliRunner().invoke(app, list(_COMMAND))

    # Assert
    assert result.exit_code == 1
    assert "reused_2025 уже оцінено" in result.output
    assert _outputs(cli_home) == ["support_reused_2025.json"]


def test_develop_support_when_reused_flag_without_development_report_then_refused(cli_home: Path) -> None:
    # Arrange
    runner = CliRunner()

    # Act
    result = runner.invoke(app, [*_COMMAND, "--evaluate-selected-on-reused"])

    # Assert
    assert result.exit_code == 1
    assert "dev-звіт не знайдено" in result.output
    assert _outputs(cli_home) == []
