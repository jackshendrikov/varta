import json
from collections.abc import Iterator
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
import structlog
from typer.testing import CliRunner

from tests.unit.analysis.tables import (
    api_table,
    bunching_row,
    bunching_table,
    coverage_row,
    coverage_table,
    cpv_map_table,
    frame_table,
    items_table,
    profile_row,
    profile_table,
)
from varta.cli.analysis import _accepted_scorer_inputs, _decree1178_start
from varta.cli.main import app
from varta.core.config import get_settings
from varta.core.exceptions import SchemaError
from varta.core.pipeline import _git_state

_ENV_EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"
_REAL_EXTERNAL = Path(__file__).resolve().parents[3] / "data" / "external"
_REAL_THRESHOLDS = _REAL_EXTERNAL / "thresholds.csv"
_REAL_PLACEHOLDERS = _REAL_EXTERNAL / "edrpou_placeholders.csv"
_REAL_COMPARABILITY = _REAL_EXTERNAL / "unit_comparability.csv"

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


def _write_coverage_inputs(root: Path) -> None:
    """Готує каркас у колонках кроку coverage і реальний довідник порогів."""
    bronze = root / "data" / "bronze"
    bronze.mkdir(parents=True, exist_ok=True)
    (root / "data" / "external").mkdir(parents=True, exist_ok=True)

    rows = [coverage_row(year, month) for year in (2022, 2023) for month in range(1, 13)]
    coverage_table(rows).write_parquet(bronze / "tenders.parquet")
    (root / "data" / "external" / "thresholds.csv").write_text(
        _REAL_THRESHOLDS.read_text(encoding="utf-8"), encoding="utf-8"
    )


def test_coverage_when_frame_exists_then_writes_metrics_with_months(cli_home: Path) -> None:
    _write_coverage_inputs(cli_home)

    result = CliRunner().invoke(app, ["analysis", "coverage"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((cli_home / "reports" / "metrics" / "coverage_by_month.json").read_text(encoding="utf-8"))
    assert metrics["step"] == "coverage"
    assert metrics["params"]["layer"] == "bronze"
    assert len(metrics["months"]) == 24
    assert metrics["months"][0]["month"] == "2022-01"
    assert metrics["input_rows"] == 24
    assert metrics["output_rows"] == 24


def test_coverage_when_frame_file_is_absent_then_exits_without_writing(cli_home: Path) -> None:
    _write_coverage_inputs(cli_home)
    missing = cli_home / "data" / "bronze" / "silver.parquet"

    result = CliRunner().invoke(app, ["analysis", "coverage", "--frame", str(missing)])

    assert result.exit_code == 1
    assert not (cli_home / "reports" / "metrics" / "coverage_by_month.json").exists()


def test_coverage_when_frame_lacks_required_column_then_exits_without_writing(cli_home: Path) -> None:
    _write_coverage_inputs(cli_home)
    thin = cli_home / "data" / "bronze" / "thin.parquet"
    rows = [coverage_row(2022, month) for month in range(1, 13)]
    coverage_table(rows).drop("is_competitive").write_parquet(thin)

    result = CliRunner().invoke(app, ["analysis", "coverage", "--frame", str(thin)])

    assert result.exit_code == 1
    assert "is_competitive" in result.stderr
    assert not (cli_home / "reports" / "metrics" / "coverage_by_month.json").exists()


def _write_profile_inputs(root: Path) -> None:
    """Готує каркас у колонках кроку profile і реальні довідники data/external/."""
    bronze = root / "data" / "bronze"
    bronze.mkdir(parents=True, exist_ok=True)
    external = root / "data" / "external"
    external.mkdir(parents=True, exist_ok=True)

    rows = [profile_row(tender_id=f"UA-2023-{i:04d}", year=2023, month=(i % 12) + 1) for i in range(24)]
    profile_table(rows).write_parquet(bronze / "tenders.parquet")
    for name in ("thresholds", "cpv_category_map", "edrpou_validation", "edrpou_placeholders"):
        (external / f"{name}.csv").write_text(
            (_REAL_EXTERNAL / f"{name}.csv").read_text(encoding="utf-8"), encoding="utf-8"
        )


def test_profile_when_inputs_present_then_writes_three_artifacts(cli_home: Path) -> None:
    _write_profile_inputs(cli_home)

    result = CliRunner().invoke(app, ["analysis", "profile"])

    assert result.exit_code == 0, result.output
    quality = json.loads((cli_home / "reports" / "metrics" / "quality_bronze.json").read_text(encoding="utf-8"))
    profile = json.loads((cli_home / "reports" / "metrics" / "profile.json").read_text(encoding="utf-8"))
    assert quality["step"] == "profile"
    assert quality["n_rows"] == 24
    assert profile["thresholds_coverage"]["n_eligible"] == 24
    assert (cli_home / "reports" / "tables" / "data_quality_bronze.md").exists()


def test_profile_when_frame_file_is_absent_then_exits_without_writing(cli_home: Path) -> None:
    _write_profile_inputs(cli_home)
    missing = cli_home / "data" / "bronze" / "silver.parquet"

    result = CliRunner().invoke(app, ["analysis", "profile", "--frame", str(missing)])

    assert result.exit_code == 1
    assert not (cli_home / "reports" / "metrics" / "profile.json").exists()


def test_profile_when_frame_lacks_required_column_then_exits_without_writing(cli_home: Path) -> None:
    _write_profile_inputs(cli_home)
    thin = cli_home / "data" / "bronze" / "thin.parquet"
    profile_table([profile_row(tender_id="x", year=2023, month=5)]).drop("number_of_awards").write_parquet(thin)

    result = CliRunner().invoke(app, ["analysis", "profile", "--frame", str(thin)])

    assert result.exit_code == 1
    assert "number_of_awards" in result.stderr
    assert not (cli_home / "reports" / "metrics" / "profile.json").exists()


def test_profile_when_layer_is_not_bronze_then_exits(cli_home: Path) -> None:
    _write_profile_inputs(cli_home)

    result = CliRunner().invoke(app, ["analysis", "profile", "--layer", "silver"])

    assert result.exit_code == 1
    assert not (cli_home / "reports" / "metrics" / "profile.json").exists()


def _write_bunching_inputs(root: Path, rows: list[dict[str, Any]]) -> Path:
    """Готує зріз silver у колонках кроку bunching і реальний довідник порогів."""
    silver = root / "data" / "silver"
    silver.mkdir(parents=True, exist_ok=True)
    (root / "data" / "external").mkdir(parents=True, exist_ok=True)

    path = silver / "tenders.parquet"
    bunching_table(rows).write_parquet(path)
    (root / "data" / "external" / "thresholds.csv").write_text(
        _REAL_THRESHOLDS.read_text(encoding="utf-8"), encoding="utf-8"
    )
    return path


def test_bunching_when_silver_exists_then_writes_metrics_with_density_cells(cli_home: Path) -> None:
    rows = [bunching_row(4_950_000) for _ in range(6)] + [bunching_row(5_050_000) for _ in range(2)]
    _write_bunching_inputs(cli_home, rows)

    result = CliRunner().invoke(app, ["analysis", "bunching"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((cli_home / "reports" / "metrics" / "bunching.json").read_text(encoding="utf-8"))
    cell = next(item for item in metrics["salient"] if item["threshold_kop"] == 5_000_000)
    assert metrics["step"] == "bunching"
    assert (metrics["input_rows"], metrics["output_rows"]) == (8, 8)
    assert (cell["n_below"], cell["n_above"], cell["density_ratio"]) == (6, 2, 3.0)
    # 6 контрольних значень x (1 рік + пул за всі роки) = 12 клітинок
    assert len(metrics["controls"]) == 12


def test_bunching_when_no_band_has_both_sides_then_summary_reports_it(cli_home: Path) -> None:
    _write_bunching_inputs(cli_home, [bunching_row(4_950_000) for _ in range(3)])

    result = CliRunner().invoke(app, ["analysis", "bunching"])

    assert result.exit_code == 0, result.output
    assert "жодна смуга" in result.output
    assert (cli_home / "reports" / "metrics" / "bunching.json").exists()


def test_bunching_when_frame_file_is_absent_then_exits_without_writing(cli_home: Path) -> None:
    _write_bunching_inputs(cli_home, [bunching_row(4_950_000)])
    missing = cli_home / "data" / "silver" / "absent.parquet"

    result = CliRunner().invoke(app, ["analysis", "bunching", "--frame", str(missing)])

    assert result.exit_code == 1
    assert not (cli_home / "reports" / "metrics" / "bunching.json").exists()


def test_bunching_when_frame_lacks_required_column_then_exits_without_writing(cli_home: Path) -> None:
    _write_bunching_inputs(cli_home, [bunching_row(4_950_000)])
    thin = cli_home / "data" / "silver" / "thin.parquet"
    bunching_table([bunching_row(4_950_000)]).drop("value_vat_included").write_parquet(thin)

    result = CliRunner().invoke(app, ["analysis", "bunching", "--frame", str(thin)])

    assert result.exit_code == 1
    assert "value_vat_included" in result.stderr
    assert not (cli_home / "reports" / "metrics" / "bunching.json").exists()


_CONCENTRATION_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "buyer_id": pl.String,
    "supplier_id": pl.String,
    "cpv5": pl.String,
    "currency": pl.String,
    "award_value_kop": pl.Int64,
    "regime_date": pl.Date,
}


def _write_concentration_inputs(root: Path, rows: list[dict[str, Any]]) -> Path:
    """Готує зріз silver у колонках кроку concentration і реальні довідники (пороги, валідність, заглушки)."""
    silver = root / "data" / "silver"
    silver.mkdir(parents=True, exist_ok=True)
    external = root / "data" / "external"
    external.mkdir(parents=True, exist_ok=True)

    path = silver / "tenders.parquet"
    pl.DataFrame(rows, schema=_CONCENTRATION_SCHEMA).write_parquet(path)
    for name, source in (
        ("edrpou_placeholders.csv", _REAL_PLACEHOLDERS),
        ("edrpou_validation.csv", _REAL_EXTERNAL / "edrpou_validation.csv"),
        ("thresholds.csv", _REAL_THRESHOLDS),
    ):
        (external / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def _concentration_row(buyer_id: str, supplier_id: str, value_kop: int) -> dict[str, Any]:
    # buyer_id/supplier_id - валідні 8-значні форми legal_entity (IdentifierClassifier), інакше
    # рядок виключається як no_buyer/supplier_unknown ще до того, як тест перевірить те, що хотів
    return {
        "buyer_id": buyer_id,
        "supplier_id": supplier_id,
        "cpv5": "45000",
        "currency": "UAH",
        "award_value_kop": value_kop,
        "regime_date": date(2023, 1, 1),
    }


def test_concentration_when_silver_exists_then_writes_metrics_with_hhi(cli_home: Path) -> None:
    rows = [
        _concentration_row("10000001", "20000001", 600_00),
        _concentration_row("10000001", "20000002", 300_00),
        _concentration_row("10000001", "20000003", 100_00),
    ]
    _write_concentration_inputs(cli_home, rows)

    result = CliRunner().invoke(app, ["analysis", "concentration"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((cli_home / "reports" / "metrics" / "concentration.json").read_text(encoding="utf-8"))
    assert metrics["step"] == "concentration"
    assert (metrics["input_rows"], metrics["output_rows"]) == (3, 3)
    portfolio = next(item for item in metrics["by_buyer"] if item["buyer_id"] == "10000001")
    assert portfolio["hhi"] == pytest.approx(0.46)
    assert metrics["summary"]["n_buyers"] == 1


def test_concentration_when_supplier_is_confirmed_placeholder_then_excluded_from_metrics(cli_home: Path) -> None:
    _write_concentration_inputs(cli_home, [_concentration_row("10000002", "88888888", 400_000)])

    result = CliRunner().invoke(app, ["analysis", "concentration"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((cli_home / "reports" / "metrics" / "concentration.json").read_text(encoding="utf-8"))
    assert (metrics["input_rows"], metrics["output_rows"]) == (1, 0)
    assert metrics["by_buyer"] == []


def test_concentration_when_regime_date_is_deferred_then_excluded_from_metrics(cli_home: Path) -> None:
    row = _concentration_row("10000003", "20000004", 400_000)
    row["regime_date"] = date(2022, 5, 1)
    _write_concentration_inputs(cli_home, [row])

    result = CliRunner().invoke(app, ["analysis", "concentration"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((cli_home / "reports" / "metrics" / "concentration.json").read_text(encoding="utf-8"))
    assert (metrics["input_rows"], metrics["output_rows"]) == (1, 0)
    reason = next(item for item in metrics["exclusions"] if item["reason"] == "deferred_disclosure")
    assert reason["n_rows"] == 1


def test_concentration_when_frame_file_is_absent_then_exits_without_writing(cli_home: Path) -> None:
    _write_concentration_inputs(cli_home, [_concentration_row("10000004", "20000005", 400_000)])
    missing = cli_home / "data" / "silver" / "absent.parquet"

    result = CliRunner().invoke(app, ["analysis", "concentration", "--frame", str(missing)])

    assert result.exit_code == 1
    assert not (cli_home / "reports" / "metrics" / "concentration.json").exists()


def test_concentration_when_frame_lacks_required_column_then_exits_without_writing(cli_home: Path) -> None:
    _write_concentration_inputs(cli_home, [_concentration_row("10000005", "20000006", 400_000)])
    thin = cli_home / "data" / "silver" / "thin.parquet"
    pl.DataFrame([_concentration_row("10000005", "20000006", 400_000)], schema=_CONCENTRATION_SCHEMA).drop(
        "cpv5"
    ).write_parquet(thin)

    result = CliRunner().invoke(app, ["analysis", "concentration", "--frame", str(thin)])

    assert result.exit_code == 1
    assert "cpv5" in result.stderr
    assert not (cli_home / "reports" / "metrics" / "concentration.json").exists()


_PRICE_SILVER_SCHEMA: dict[str, Any] = {"id": pl.String, "cpv5": pl.String, "segment": pl.String}
_PRICE_ITEMS_SCHEMA: dict[str, Any] = {"id": pl.String, "unit_code": pl.String, "quantity": pl.Decimal(38, 10)}


def _write_price_feasibility_inputs(root: Path, **plans: tuple[str, ...]) -> None:
    """Каркас silver, позиції кожного названого плану (по одній на процедуру) і реальний довідник одиниць."""
    silver = root / "data" / "silver"
    silver.mkdir(parents=True, exist_ok=True)
    external = root / "data" / "external"
    external.mkdir(parents=True, exist_ok=True)

    ids = tuple(f"t{index}" for index in range(max(len(units) for units in plans.values())))
    pl.DataFrame(
        [{"id": tender_id, "cpv5": "09132", "segment": "C"} for tender_id in ids], schema=_PRICE_SILVER_SCHEMA
    ).write_parquet(silver / "tenders.parquet")
    for plan, units in plans.items():
        api = root / "data" / "bronze" / "api" / plan
        api.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            [
                {"id": tender_id, "unit_code": unit, "quantity": Decimal(10)}
                for tender_id, unit in zip(ids, units, strict=False)
            ],
            schema=_PRICE_ITEMS_SCHEMA,
        ).write_parquet(api / "items.parquet")
    (external / "unit_comparability.csv").write_text(_REAL_COMPARABILITY.read_text(encoding="utf-8"), encoding="utf-8")


def _price_metrics_path(root: Path, plan: str = "verification") -> Path:
    """Шлях до файлу метрик воріт для плану - кожен план, крім verification, має власний файл."""
    filename = "price_feasibility.json" if plan == "verification" else f"price_feasibility_{plan}.json"
    return root / "reports" / "metrics" / filename


def _price_metrics(root: Path, plan: str = "verification") -> dict[str, Any]:
    """Читає reports/metrics/price_feasibility[_<plan>].json тестового прогону."""
    payload: dict[str, Any] = json.loads(_price_metrics_path(root, plan).read_text("utf-8"))
    return payload


def _write_crawl_metrics(root: Path, plan: str, *, total: int = 2, failed: int = 0, interrupted: bool = False) -> None:
    """Мінімальний crawl_<plan>.json - лише поля, які читає ворота повноти збору перед прямим рахунком."""
    metrics_dir = root / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"crawl_{plan}.json").write_text(
        json.dumps({"total": total, "failed": failed, "interrupted": interrupted}), encoding="utf-8"
    )


def _focus_group(metrics: dict[str, Any]) -> dict[str, Any]:
    """Числа групи (b) - сегмент C у CPV 0913."""
    group: dict[str, Any] = next(item for item in metrics["groups"] if item["group"] == "focus")
    return group


def test_price_feasibility_when_inputs_present_then_writes_metrics_with_gate(cli_home: Path) -> None:
    _write_price_feasibility_inputs(cli_home, verification=("LTR", "H87"))

    result = CliRunner().invoke(app, ["analysis", "price-feasibility"])

    assert result.exit_code == 0, result.output
    metrics = _price_metrics(cli_home)
    assert metrics["step"] == "price_feasibility"
    assert metrics["params"]["plan"] == "verification"
    assert metrics["gate"]["basis"] == "extrapolated_lower_bound"
    assert (_focus_group(metrics)["n_dimensional"], _focus_group(metrics)["n_countable"]) == (1, 2)


def test_price_feasibility_when_metrics_file_belongs_to_stale_plan_then_exits_without_overwriting(
    cli_home: Path,
) -> None:
    _write_price_feasibility_inputs(cli_home, verification=("LTR", "LTR"))
    runner = CliRunner()
    assert runner.invoke(app, ["analysis", "price-feasibility"]).exit_code == 0
    path = _price_metrics_path(cli_home)
    stale = json.loads(path.read_text(encoding="utf-8"))
    stale["params"]["plan"] = "old-run"
    path.write_text(json.dumps(stale), encoding="utf-8")
    before = path.read_text(encoding="utf-8")

    result = runner.invoke(app, ["analysis", "price-feasibility"])

    assert result.exit_code == 1
    assert "--force" in result.stderr
    assert path.read_text(encoding="utf-8") == before


def test_price_feasibility_when_stale_plan_forced_then_metrics_replaced(cli_home: Path) -> None:
    _write_price_feasibility_inputs(cli_home, verification=("LTR", "LTR"))
    runner = CliRunner()
    assert runner.invoke(app, ["analysis", "price-feasibility"]).exit_code == 0
    path = _price_metrics_path(cli_home)
    stale = json.loads(path.read_text(encoding="utf-8"))
    stale["params"]["plan"] = "old-run"
    path.write_text(json.dumps(stale), encoding="utf-8")

    result = runner.invoke(app, ["analysis", "price-feasibility", "--force"])

    assert result.exit_code == 0, result.output
    metrics = _price_metrics(cli_home)
    assert metrics["params"]["plan"] == "verification"


def test_price_feasibility_when_plan_is_benchmark_then_verification_metrics_untouched(cli_home: Path) -> None:
    """Кожен план пише у власний файл (ADR-023/ING-5c): прямий прогін не чіпає вже процитовані числа ML-0."""
    _write_price_feasibility_inputs(cli_home, verification=("LTR", "LTR"), benchmark=("H87",))
    _write_crawl_metrics(cli_home, "benchmark", total=1, failed=0)
    runner = CliRunner()
    assert runner.invoke(app, ["analysis", "price-feasibility"]).exit_code == 0
    before = _price_metrics_path(cli_home).read_text(encoding="utf-8")

    result = runner.invoke(app, ["analysis", "price-feasibility", "--plan", "benchmark"])

    assert result.exit_code == 0, result.output
    assert _price_metrics_path(cli_home).read_text(encoding="utf-8") == before
    benchmark_metrics = _price_metrics(cli_home, "benchmark")
    assert benchmark_metrics["params"]["plan"] == "benchmark"
    assert (_focus_group(benchmark_metrics)["n_dimensional"], _focus_group(benchmark_metrics)["n_countable"]) == (0, 1)


def test_price_feasibility_when_same_plan_repeated_then_metrics_overwritten(cli_home: Path) -> None:
    _write_price_feasibility_inputs(cli_home, verification=("LTR",))
    runner = CliRunner()
    assert runner.invoke(app, ["analysis", "price-feasibility"]).exit_code == 0
    _write_price_feasibility_inputs(cli_home, verification=("LTR", "LTR", "H87"))

    result = runner.invoke(app, ["analysis", "price-feasibility"])

    assert result.exit_code == 0, result.output
    metrics = _price_metrics(cli_home)
    assert metrics["params"]["plan"] == "verification"
    assert (_focus_group(metrics)["n_dimensional"], _focus_group(metrics)["n_countable"]) == (2, 3)


def test_price_feasibility_when_plan_is_benchmark_then_gate_is_direct_and_message_final(cli_home: Path) -> None:
    _write_price_feasibility_inputs(cli_home, benchmark=("LTR", "H87"))
    _write_crawl_metrics(cli_home, "benchmark", total=2, failed=0)

    result = CliRunner().invoke(app, ["analysis", "price-feasibility", "--plan", "benchmark"])

    assert result.exit_code == 0, result.output
    metrics = _price_metrics(cli_home, "benchmark")
    assert metrics["params"]["direct"] is True
    assert metrics["gate"]["basis"] == "direct_count"
    assert metrics["gate"]["provisional"] is False
    assert metrics["gate"]["observed"] == 1.0
    assert "ING-5c" in metrics["base_note"]
    assert "ING-5c" in metrics["groups"][0]["rule"]
    assert "остаточне" in result.stdout
    assert "попереднє" not in result.stdout


def test_price_feasibility_when_plan_is_benchmark_and_crawl_metrics_missing_then_exits_without_writing(
    cli_home: Path,
) -> None:
    _write_price_feasibility_inputs(cli_home, benchmark=("LTR", "H87"))

    result = CliRunner().invoke(app, ["analysis", "price-feasibility", "--plan", "benchmark"])

    assert result.exit_code == 1
    assert "crawl-benchmark" in result.stderr
    assert not _price_metrics_path(cli_home, "benchmark").exists()


def test_price_feasibility_when_crawl_interrupted_then_exits_without_writing(cli_home: Path) -> None:
    _write_price_feasibility_inputs(cli_home, benchmark=("LTR", "H87"))
    _write_crawl_metrics(cli_home, "benchmark", total=2, failed=0, interrupted=True)

    result = CliRunner().invoke(app, ["analysis", "price-feasibility", "--plan", "benchmark"])

    assert result.exit_code == 1
    assert "перервано" in result.stderr
    assert not _price_metrics_path(cli_home, "benchmark").exists()


def test_price_feasibility_when_crawl_failed_share_exceeds_tolerance_then_exits_without_writing(cli_home: Path) -> None:
    _write_price_feasibility_inputs(cli_home, benchmark=("LTR", "H87"))
    _write_crawl_metrics(cli_home, "benchmark", total=100, failed=10)

    result = CliRunner().invoke(app, ["analysis", "price-feasibility", "--plan", "benchmark"])

    assert result.exit_code == 1
    assert "10.00 %" in result.stderr
    assert not _price_metrics_path(cli_home, "benchmark").exists()


def test_price_feasibility_when_plan_is_verification_then_gate_stays_extrapolated_and_provisional(
    cli_home: Path,
) -> None:
    _write_price_feasibility_inputs(cli_home, verification=("LTR", "H87"))

    result = CliRunner().invoke(app, ["analysis", "price-feasibility"])

    assert result.exit_code == 0, result.output
    metrics = _price_metrics(cli_home)
    assert metrics["params"]["direct"] is False
    assert metrics["gate"]["basis"] == "extrapolated_lower_bound"
    assert metrics["gate"]["provisional"] is True
    assert "попереднє" in result.stdout


def test_price_feasibility_when_items_of_plan_are_absent_then_exits_without_writing(cli_home: Path) -> None:
    _write_price_feasibility_inputs(cli_home, verification=("LTR",))

    result = CliRunner().invoke(app, ["analysis", "price-feasibility", "--plan", "benchmark"])

    assert result.exit_code == 1
    assert not _price_metrics_path(cli_home, "benchmark").exists()


@pytest.fixture
def external_validity_home(cli_home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Фіксує кінець вікна навчання скорера й підміняє models/: артефакт не в git і на CI відсутній."""
    monkeypatch.setattr("varta.cli.analysis._accepted_scorer_train_end", lambda: date(2024, 12, 31))
    models_dir = cli_home / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("varta.cli.analysis._MODELS_DIR", models_dir)
    _accepted_scorer_inputs(get_settings()).artifact.touch()
    return cli_home


def _write_external_validity_inputs(root: Path, monitoring: list[tuple[str, str]]) -> Path:
    """Готує gold/scores.parquet (20 процедур, бал = позиція), вітрину й monitoring_index.

    Дати вітрини - 2025 рік, тобто поза вікном навчання прийнятого скорера (training_window.end):
    інакше ворота витоку залишили б тестову популяцію порожньою.
    """
    gold = root / "data" / "gold"
    audit = root / "data" / "bronze" / "audit"
    gold.mkdir(parents=True, exist_ok=True)
    audit.mkdir(parents=True, exist_ok=True)

    scores_path = gold / "scores.parquet"
    pl.DataFrame(
        {"tender_id": [f"t{index:02d}" for index in range(20)], "score_final": [float(index) for index in range(20)]},
        schema={"tender_id": pl.String, "score_final": pl.Float64},
    ).write_parquet(scores_path)
    pl.DataFrame(
        {
            "tender_id": [f"t{index:02d}" for index in range(20)],
            "regime_date": [date(2025, 6, 1) for _ in range(20)],
            "buyer_id": [f"0000000{index % 4}" for index in range(20)],
        },
        schema={"tender_id": pl.String, "regime_date": pl.Date, "buyer_id": pl.String},
    ).write_parquet(gold / "mart_tender.parquet")
    pl.DataFrame(
        {
            "monitoring_id": [f"m{index}" for index in range(len(monitoring))],
            "tender_id": [row[0] for row in monitoring],
            "status": [row[1] for row in monitoring],
        },
        schema={"monitoring_id": pl.String, "tender_id": pl.String, "status": pl.String},
    ).write_parquet(audit / "monitoring_index.parquet")
    return scores_path


_CONCENTRATED_MONITORING = [
    ("t19", "addressed"),
    ("t18", "addressed"),
    ("t10", "declined"),
    ("t01", "declined"),
    ("t00", "declined"),
]


def test_external_validity_when_inputs_present_then_writes_metrics_with_lift(external_validity_home: Path) -> None:
    _write_external_validity_inputs(external_validity_home, _CONCENTRATED_MONITORING)

    result = CliRunner().invoke(app, ["analysis", "external-validity"])

    assert result.exit_code == 0, result.output
    metrics = json.loads(
        (external_validity_home / "reports" / "metrics" / "external_validity.json").read_text(encoding="utf-8")
    )
    assert metrics["step"] == "external_validity"
    # input_rows - скорована популяція, output_rows - лише її перетин із мітками ДАСУ
    assert (metrics["input_rows"], metrics["output_rows"]) == (20, 5)
    assert metrics["n_scored_population"] == 20
    assert metrics["n_external_labels"] == 5
    assert metrics["base_rate"] == pytest.approx(0.4)
    assert metrics["top_bin_lift"] == pytest.approx(2.5)
    assert metrics["top_bin_lift_ci"]["n_bootstrap"] > 0
    assert metrics["params"]["n_bins"] == 10
    assert "5 з 20" in metrics["params"]["intersection_note"]
    assert "5 з 20" in result.stdout


def test_external_validity_when_n_bins_overridden_then_bins_follow_option(external_validity_home: Path) -> None:
    _write_external_validity_inputs(external_validity_home, _CONCENTRATED_MONITORING)

    result = CliRunner().invoke(app, ["analysis", "external-validity", "--n-bins", "5"])

    assert result.exit_code == 0, result.output
    metrics = json.loads(
        (external_validity_home / "reports" / "metrics" / "external_validity.json").read_text(encoding="utf-8")
    )
    assert metrics["n_bins"] == 5
    assert len(metrics["bins"]) == 5
    assert metrics["params"]["n_bins"] == 5


def test_external_validity_when_labels_have_no_addressed_then_lift_is_reported_as_unavailable(
    external_validity_home: Path,
) -> None:
    _write_external_validity_inputs(external_validity_home, [("t19", "declined"), ("t00", "declined")])

    result = CliRunner().invoke(app, ["analysis", "external-validity"])

    assert result.exit_code == 0, result.output
    metrics = json.loads(
        (external_validity_home / "reports" / "metrics" / "external_validity.json").read_text(encoding="utf-8")
    )
    assert metrics["top_bin_lift"] is None
    assert metrics["cumulative_curve"] == []
    assert "н/д" in result.stdout


def test_external_validity_when_scores_file_is_absent_then_exits_without_writing(external_validity_home: Path) -> None:
    scores_path = _write_external_validity_inputs(external_validity_home, _CONCENTRATED_MONITORING)
    scores_path.unlink()

    result = CliRunner().invoke(app, ["analysis", "external-validity"])

    assert result.exit_code == 1
    assert "scores.parquet" in result.stderr
    assert not (external_validity_home / "reports" / "metrics" / "external_validity.json").exists()


_INJECTION_SILVER_SCHEMA: dict[str, Any] = {
    "id": pl.String,
    "buyer_id": pl.String,
    "supplier_id": pl.String,
    "cpv5": pl.String,
    "cpv2": pl.String,
    "currency": pl.String,
    "regime_date": pl.Date,
    "category": pl.String,
    "tender_value_kop": pl.Int64,
    "year": pl.Int64,
    "value_source": pl.String,
    "n_lots": pl.Int64,
    "value_vat_included": pl.Boolean,
    "threshold_ambiguous": pl.Boolean,
}

_INJECTION_ITEMS_SCHEMA: dict[str, Any] = {
    "id": pl.String,
    "classification_id": pl.String,
    "quantity": pl.Decimal(38, 10),
    "unit_value_amount_kop": pl.Int64,
}


def _write_injection_inputs(root: Path) -> None:
    """Готує носій silver, позиції ярусу 1 і реальні довідники порогів та заглушок ЄДРПОУ."""
    silver = root / "data" / "silver"
    silver.mkdir(parents=True, exist_ok=True)
    bronze = root / "data" / "bronze" / "api" / "verification"
    bronze.mkdir(parents=True, exist_ok=True)
    external = root / "data" / "external"
    external.mkdir(parents=True, exist_ok=True)

    start = date(2023, 1, 1)
    rows = [
        {
            "id": f"t{index}",
            "buyer_id": f"1{index:07d}",
            "supplier_id": f"2{index:07d}",
            "cpv5": "45000",
            "cpv2": "45",
            "currency": "UAH",
            "regime_date": start + timedelta(days=index * 30),
            "category": "goods",
            "tender_value_kop": 1_234_500 + index,
            "year": (start + timedelta(days=index * 30)).year,
            "value_source": None,
            "n_lots": None,
            "value_vat_included": None,
            "threshold_ambiguous": False,
        }
        for index in range(24)
    ]
    pl.DataFrame(rows, schema=_INJECTION_SILVER_SCHEMA).write_parquet(silver / "tenders.parquet")

    items = [
        {"id": f"i{step}", "classification_id": "09132000-1", "quantity": 2, "unit_value_amount_kop": 1_000 + step}
        for step in range(12)
    ]
    pl.DataFrame(items, schema=_INJECTION_ITEMS_SCHEMA).write_parquet(bronze / "items.parquet")

    (external / "thresholds.csv").write_text(_REAL_THRESHOLDS.read_text(encoding="utf-8"), encoding="utf-8")
    (external / "edrpou_placeholders.csv").write_text(_REAL_PLACEHOLDERS.read_text(encoding="utf-8"), encoding="utf-8")


def _seed_injection_scorer_paths(cli_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Готує шляхи CLI без залежності від великих локальних артефактів моделі."""
    models_dir = cli_home / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("varta.cli.analysis._MODELS_DIR", models_dir)
    scorer = _accepted_scorer_inputs(get_settings())
    scorer.artifact.touch()
    scorer.vocabulary.touch()
    indicators = cli_home / "data" / "gold" / f"indicators_{scorer.feature_set_version.value}.parquet"
    indicators.parent.mkdir(parents=True, exist_ok=True)
    indicators.touch()


def test_injection_when_inputs_present_then_writes_recall_curve_for_each_pattern(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_injection_inputs(cli_home)
    _seed_injection_scorer_paths(cli_home, monkeypatch)
    monkeypatch.setattr("varta.cli.analysis.load_scorer_artifact", lambda _path: SimpleNamespace(feature_names=()))
    sensitivity = SimpleNamespace(
        as_dict=lambda: {},
        identity=SimpleNamespace(mismatched=0, hosts=0),
        model_id="synthetic",
        hosts=0,
        reference_rows=24,
    )
    monkeypatch.setattr("varta.cli.analysis.compute_scorer_sensitivity", lambda *args, **kwargs: sensitivity)

    result = CliRunner().invoke(app, ["analysis", "injection", "--carrier-rows", "24", "--cases", "2"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((cli_home / "reports" / "metrics" / "injection.json").read_text(encoding="utf-8"))
    assert metrics["step"] == "injection"
    assert [item["pattern"] for item in metrics["patterns"]] == ["splitting", "threshold_shift", "price_markup"]
    assert metrics["design"]["seeds"] == [1, 2, 3, 4, 5]
    assert metrics["carrier"]["rows"] == 24


def test_injection_when_items_are_absent_then_exits_without_writing(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_injection_inputs(cli_home)
    _seed_injection_scorer_paths(cli_home, monkeypatch)
    (cli_home / "data" / "bronze" / "api" / "verification" / "items.parquet").unlink()

    result = CliRunner().invoke(app, ["analysis", "injection", "--carrier-rows", "24", "--cases", "2"])

    assert result.exit_code == 1
    assert "items.parquet" in result.output
    assert not (cli_home / "reports" / "metrics" / "injection.json").exists()
