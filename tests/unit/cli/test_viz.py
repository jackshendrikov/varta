import json
from pathlib import Path

from typer.testing import CliRunner

from varta.cli.main import app

_STEM = "рис_3_01_api_agreement"


def _write_verification(root: Path) -> None:
    fields = [
        {"field": "tender_value", "agreement": {"share": 0.99765, "ci_low": 0.99712, "ci_high": 0.99808}},
        {"field": "supplier_id", "agreement": {"share": 0.99420, "ci_low": 0.99340, "ci_high": 0.99490}},
    ]
    metrics = root / "reports" / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    (metrics / "verification.json").write_text(json.dumps({"fields": fields}), encoding="utf-8")


def test_figures_when_only_selected_then_writes_single_png(cli_home: Path) -> None:
    _write_verification(cli_home)

    result = CliRunner().invoke(app, ["viz", "figures", "--only", _STEM])

    assert result.exit_code == 0, result.output
    assert [path.name for path in (cli_home / "reports" / "figures").iterdir()] == [f"{_STEM}.png"]


def test_figures_when_metrics_missing_then_exits_without_traceback(cli_home: Path) -> None:
    result = CliRunner().invoke(app, ["viz", "figures", "--only", _STEM])

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert "verification.json" in result.stderr


def test_figures_when_name_unknown_then_exits_with_message(cli_home: Path) -> None:
    result = CliRunner().invoke(app, ["viz", "figures", "--only", "рис_3_99_none"])

    assert result.exit_code == 1
    assert "рис_3_99_none" in result.stderr
