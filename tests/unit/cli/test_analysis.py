import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
import structlog
from typer.testing import CliRunner

from tests.unit.analysis.tables import api_table, cpv_map_table, frame_table, items_table
from varta.cli.analysis import _decree1178_start
from varta.cli.main import app
from varta.core.config import get_settings
from varta.core.exceptions import SchemaError
from varta.core.pipeline import _git_state

_ENV_EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"
_REAL_THRESHOLDS = Path(__file__).resolve().parents[3] / "data" / "external" / "thresholds.csv"

_THRESHOLDS_HEADER = (
    "valid_from,valid_to,category,buyer_kind,threshold_uah,obligation,disclosure,legal_source,legal_article,note"
)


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


def _write_inputs(root: Path, frame_ids: tuple[str, ...], api_ids: tuple[str, ...]) -> None:
    """Готує мінімальний набір Parquet/CSV, який читає команда verify."""
    bronze = root / "data" / "bronze" / "api" / "verification"
    bronze.mkdir(parents=True, exist_ok=True)
    (root / "data" / "external").mkdir(parents=True, exist_ok=True)

    frame_table(*({"id": tid} for tid in frame_ids)).write_parquet(root / "data" / "bronze" / "tenders.parquet")
    api_table(*({"id": tid, "tender_id": f"UA-2024-05-15-{i:06d}-a"} for i, tid in enumerate(api_ids))).write_parquet(
        bronze / "tenders.parquet"
    )
    items_table(*({"id": tid} for tid in api_ids)).write_parquet(bronze / "items.parquet")
    cpv_map_table(("09", "goods")).write_csv(root / "data" / "external" / "cpv_category_map.csv")
    (root / "data" / "external" / "thresholds.csv").write_text(
        _REAL_THRESHOLDS.read_text(encoding="utf-8"), encoding="utf-8"
    )


def test_decree1178_start_when_real_reference_then_returns_regime_start() -> None:
    assert _decree1178_start(_REAL_THRESHOLDS) == date(2022, 10, 19)


def test_decree1178_start_when_no_matching_row_then_schema_error(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.csv"
    path.write_text(
        _THRESHOLDS_HEADER + "\n2022-01-01,2022-02-27,all,general,0,report,mandatory,Закон № 922-VIII,ст. 3,-\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="1178"):
        _decree1178_start(path)


def test_decree1178_start_when_column_renamed_then_schema_error_not_traceback(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.csv"
    path.write_text("effective_from,legal_source\n2022-10-19,Постанова № 1178\n", encoding="utf-8")
    with pytest.raises(SchemaError):
        _decree1178_start(path)


def test_verify_when_inputs_are_valid_then_writes_metrics_and_table(cli_home: Path) -> None:
    ids = ("a" * 32, "b" * 32)
    _write_inputs(cli_home, ids, ids)

    result = CliRunner().invoke(app, ["analysis", "verify"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((cli_home / "reports" / "metrics" / "verification.json").read_text(encoding="utf-8"))
    assert metrics["matched_rows"] == 2
    assert metrics["cause_scheme_check"]["cutoff_date"] == "2022-10-19"
    assert metrics["input_rows"] == 2
    assert (cli_home / "reports" / "tables" / "verification_agreement.md").exists()


def test_verify_when_key_intersection_is_empty_then_exits_without_writing(cli_home: Path) -> None:
    _write_inputs(cli_home, frame_ids=("c" * 32,), api_ids=("a" * 32,))

    result = CliRunner().invoke(app, ["analysis", "verify"])

    assert result.exit_code == 1
    assert not (cli_home / "reports" / "metrics" / "verification.json").exists()
    assert not (cli_home / "reports" / "tables" / "verification_agreement.md").exists()
