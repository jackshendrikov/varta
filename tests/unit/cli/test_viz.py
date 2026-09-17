import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import structlog
from typer.testing import CliRunner

from varta.cli.main import app
from varta.core.config import get_settings
from varta.core.pipeline import _git_state

_ENV_EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"

_FIGURE_STEMS = ("рисунок_3_1_uzhodzhenist", "рисунок_3_2_rozpodil_procedur", "рисунок_3_3_kryva_povnoty")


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


def _verification_payload(
    git_sha: str = "1" * 40, generated_at: str = "2026-09-02T19:33:02.129966+00:00"
) -> dict[str, Any]:
    return {
        "step": "verify",
        "git_sha": git_sha,
        "generated_at": generated_at,
        "fields": [
            {
                "field": "tender_value",
                "total": 40000,
                "counts": {"exact": 39906, "mismatch": 94, "missing_in_api": 0, "incomparable": 0},
                "agreement": {"n": 39906, "total": 40000, "share": 0.99765, "ci_low": 0.99712, "ci_high": 0.99808},
            },
            {
                "field": "supplier_id",
                "total": 40000,
                "counts": {"exact": 39855, "mismatch": 0, "missing_in_api": 0, "incomparable": 145},
                "agreement": {"n": 39855, "total": 40000, "share": 0.996375, "ci_low": 0.99586, "ci_high": 0.99682},
            },
        ],
    }


def _population_payload(
    git_sha: str = "1" * 40, generated_at: str = "2026-09-03T11:50:07.882093+00:00"
) -> dict[str, Any]:
    return {
        "step": "population",
        "git_sha": git_sha,
        "generated_at": generated_at,
        "method_type_distribution": {
            "role": "cross_check_vs_census",
            "census_years": [2022, 2023, 2024, 2025],
            "census_total": 14213766,
            "types": [
                {"method_type": "reporting", "census_count": 12354445, "census_share": 0.8691887146587329},
                {"method_type": "aboveThreshold", "census_count": 911157, "census_share": 0.06410560016254664},
                {"method_type": "competitiveOrdering", "census_count": 732, "census_share": 5.149937039909057e-05},
            ],
        },
    }


def _injection_payload(
    git_sha: str = "1" * 40, generated_at: str = "2026-09-16T09:12:44.501287+00:00"
) -> dict[str, Any]:
    return {
        "step": "injection",
        "git_sha": git_sha,
        "generated_at": generated_at,
        "patterns": [
            {
                "pattern": pattern,
                "intensity_unit": unit,
                "detector": "test",
                "note": "test",
                "points": [
                    {"intensity": 1.0, "recall_mean": 1.0, "recall_min": 1.0, "recall_max": 1.0},
                    {"intensity": 2.0, "recall_mean": 0.5, "recall_min": 0.4, "recall_max": 0.6},
                ],
            }
            for pattern, unit in (
                ("splitting", "кількість частин серії"),
                ("threshold_shift", "зсув під поріг, %"),
                ("price_markup", "завищення ціни, %"),
            )
        ],
    }


def _write_metrics(
    root: Path, verification: dict[str, Any], population: dict[str, Any], injection: dict[str, Any] | None = None
) -> Path:
    """Кладе метрики верифікації, популяційних оцінок і ін'єкції туди, звідки їх читає команда figures."""
    metrics_dir = root / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "verification.json").write_text(json.dumps(verification, ensure_ascii=False), encoding="utf-8")
    (metrics_dir / "population_estimates.json").write_text(json.dumps(population, ensure_ascii=False), encoding="utf-8")
    payload = injection if injection is not None else _injection_payload()
    (metrics_dir / "injection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return metrics_dir


def test_figures_when_metrics_present_then_writes_png_and_svg(cli_home: Path) -> None:
    _write_metrics(cli_home, _verification_payload(), _population_payload())

    result = CliRunner().invoke(app, ["viz", "figures"])

    assert result.exit_code == 0, result.output
    figures_dir = cli_home / "reports" / "figures"
    written = sorted(path.name for path in figures_dir.iterdir())
    assert written == sorted(f"{stem}.{suffix}" for stem in _FIGURE_STEMS for suffix in ("png", "svg"))


def test_figures_when_one_metrics_file_absent_then_exits_without_writing(cli_home: Path) -> None:
    _write_metrics(cli_home, _verification_payload(), _population_payload())
    (cli_home / "reports" / "metrics" / "population_estimates.json").unlink()

    result = CliRunner().invoke(app, ["viz", "figures"])

    assert result.exit_code == 1
    assert "population_estimates.json" in result.stderr
    assert not (cli_home / "reports" / "figures").exists()


def test_figures_when_metrics_file_is_truncated_then_exits_without_traceback(cli_home: Path) -> None:
    metrics_dir = _write_metrics(cli_home, _verification_payload(), _population_payload())
    (metrics_dir / "verification.json").write_text('{"fields": [', encoding="utf-8")

    result = CliRunner().invoke(app, ["viz", "figures"])

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert "не вдалося прочитати метрики" in result.stderr
    assert not (cli_home / "reports" / "figures").exists()


def test_figures_when_metrics_schema_lacks_key_then_exits_without_traceback(cli_home: Path) -> None:
    population = _population_payload()
    del population["method_type_distribution"]["census_years"]
    _write_metrics(cli_home, _verification_payload(), population)

    result = CliRunner().invoke(app, ["viz", "figures"])

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert "census_years" in result.stderr


def test_figures_when_inputs_are_from_different_runs_then_warns_and_writes(cli_home: Path) -> None:
    _write_metrics(cli_home, _verification_payload(git_sha="a" * 40), _population_payload(git_sha="b" * 40))

    result = CliRunner().invoke(app, ["viz", "figures"])

    assert result.exit_code == 0, result.output
    assert "a" * 40 in result.stderr
    assert "b" * 40 in result.stderr
    assert (cli_home / "reports" / "figures" / "рисунок_3_1_uzhodzhenist.png").exists()
