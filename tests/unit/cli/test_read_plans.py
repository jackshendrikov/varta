from unittest.mock import AsyncMock

from typer.testing import CliRunner

from varta.cli.main import app
from varta.core.exceptions import ApiError


def test_read_plans_when_collected_then_report_written(cli_home, monkeypatch):
    report = {"dataset_id": "synthetic", "analyze": False, "plans": []}
    collect = AsyncMock(return_value=report)
    monkeypatch.setattr("varta.cli.db.collect_query_plans", collect)
    output = cli_home / "plans.json"
    result = CliRunner().invoke(app, ["db", "read-plans", "--output", str(output)])
    assert result.exit_code == 0, result.output
    assert '"dataset_id": "synthetic"' in output.read_text(encoding="utf-8")


def test_read_plans_when_dataset_missing_then_no_report_written(cli_home, monkeypatch):
    collect = AsyncMock(side_effect=ApiError(503, "dataset_unavailable", "Набір даних ще не опубліковано"))
    monkeypatch.setattr("varta.cli.db.collect_query_plans", collect)
    output = cli_home / "plans.json"
    result = CliRunner().invoke(app, ["db", "read-plans", "--output", str(output)])
    assert result.exit_code == 1
    assert not output.exists()


def test_read_plans_when_query_times_out_then_partial_report_written_and_failure_named(cli_home, monkeypatch):
    report = {
        "dataset_id": "synthetic",
        "plans": [
            {"name": "scored_first", "plan": [{"Plan": {}}]},
            {"name": "scored_distinct_buyers", "error": {"type": "QueryCanceled", "message": "statement timeout"}},
        ],
    }
    monkeypatch.setattr("varta.cli.db.collect_query_plans", AsyncMock(return_value=report))
    output = cli_home / "plans.json"
    result = CliRunner().invoke(app, ["db", "read-plans", "--output", str(output)])

    assert result.exit_code == 1
    assert "scored_distinct_buyers" in result.output
    assert "statement timeout" in result.output
    assert output.is_file()
