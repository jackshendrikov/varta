import hashlib
import json
import shutil
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest
import structlog
import zstandard
from typer.testing import CliRunner

from varta.cli.etl import _labeled_tender_ids
from varta.cli.main import app
from varta.core.config import get_settings
from varta.core.exceptions import ScoringError
from varta.core.pipeline import _git_state
from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
    LabelProvenance,
    feature_space,
    fit_robust_scaler,
    robust_scaler_to_dict,
)
from varta.domain.scoring.artifact import ScorerArtifact
from varta.services.analysis.frozen_scorer import FrozenScorerReport
from varta.services.analysis.model_development import (
    CandidateFamily,
    CandidateResult,
    DevelopmentBlock,
    DevelopmentReport,
    GoNoGo,
    SkippedCandidate,
)
from varta.services.analysis.scoring import (
    EvaluationBlock,
    FoldSpec,
    ModelEvaluation,
    ModelMetrics,
    ProtocolReport,
    ScoringReport,
    UnifiedMetrics,
    fit_logistic_preprocessor,
    persist_scorer_artifact,
)
from varta.services.etl import accepted_snapshot

_ENV_EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"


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
    monkeypatch.setattr(
        "varta.cli.etl._FROZEN_SCORER_SPEC_PATH",
        Path(__file__).resolve().parents[2] / "fixtures/scoring/frozen_scorer_v1.json",
    )
    structlog.configure(logger_factory=structlog.ReturnLoggerFactory(), cache_logger_on_first_use=False)
    get_settings.cache_clear()
    _git_state.cache_clear()
    yield tmp_path
    structlog.reset_defaults()
    get_settings.cache_clear()
    _git_state.cache_clear()


def _tender(tender_id: str) -> dict[str, Any]:
    return {
        "id": tender_id,
        "tenderID": "UA-2024-01-01-000001",
        "procurementMethod": "limited",
        "procurementMethodType": "reporting",
        "date": "2024-01-01T10:00:00+02:00",
        "value": {"amount": 1000.0, "currency": "UAH", "valueAddedTaxIncluded": True},
        "procuringEntity": {"identifier": {"id": "02142891"}, "kind": "general"},
        "items": [{"id": "item-1", "quantity": 2.0, "unit": {"code": "H87"}}],
        "awards": [],
        "contracts": [],
    }


def _seed_raw(home: Path, plan: str, tender_ids: list[str]) -> None:
    compressor = zstandard.ZstdCompressor()
    for tender_id in tender_ids:
        shard = home / "data" / "raw" / "api" / plan / tender_id[:2]
        shard.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(_tender(tender_id), ensure_ascii=False).encode("utf-8")
        (shard / f"{tender_id}.json.zst").write_bytes(compressor.compress(payload))


def test_parse_when_plan_given_then_outputs_are_routed_into_plan_subdirectory(cli_home: Path):
    _seed_raw(cli_home, "enrichment", ["1" * 32, "2" * 32])

    result = CliRunner().invoke(app, ["etl", "parse", "--plan", "enrichment"])

    assert result.exit_code == 0
    assert pl.read_parquet(cli_home / "data" / "bronze" / "api" / "enrichment" / "tenders.parquet").height == 2
    assert pl.read_parquet(cli_home / "data" / "bronze" / "api" / "enrichment" / "items.parquet").height == 2
    assert (cli_home / "reports" / "metrics" / "parse_enrichment.json").exists()
    assert (cli_home / "reports" / "metrics" / "cause_details_enrichment.json").exists()


def test_parse_when_two_plans_run_then_outputs_do_not_overwrite_each_other(cli_home: Path):
    _seed_raw(cli_home, "verification", ["1" * 32, "2" * 32, "3" * 32])
    _seed_raw(cli_home, "enrichment", ["4" * 32])
    runner = CliRunner()

    runner.invoke(app, ["etl", "parse"])
    runner.invoke(app, ["etl", "parse", "--plan", "enrichment"])

    bronze = cli_home / "data" / "bronze" / "api"
    assert pl.read_parquet(bronze / "verification" / "tenders.parquet").height == 3
    assert pl.read_parquet(bronze / "enrichment" / "tenders.parquet").height == 1


def test_parse_when_metrics_written_then_report_holds_real_counts(cli_home: Path):
    _seed_raw(cli_home, "verification", ["1" * 32, "2" * 32])

    CliRunner().invoke(app, ["etl", "parse"])

    metrics = json.loads((cli_home / "reports" / "metrics" / "parse_verification.json").read_text(encoding="utf-8"))
    assert metrics["files"] == 2
    assert metrics["tenders"] == 2
    assert metrics["items"] == 2


def test_parse_when_raw_plan_directory_missing_then_exit_code_is_one(cli_home: Path):
    result = CliRunner().invoke(app, ["etl", "parse", "--plan", "absent"])

    assert result.exit_code == 1


_KYIV = ZoneInfo("Europe/Kyiv")
_REPO_EXTERNAL = Path(__file__).resolve().parents[3] / "data" / "external"

_BRONZE_SILVER_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.String,
    "main_cpv_code": pl.String,
    "main_cpv_2_digit": pl.String,
    "main_cpv_4_digit": pl.String,
    "published_date": pl.Datetime("us", "Europe/Kyiv"),
    "main_procurement_category": pl.String,
    "tender_value": pl.Int64,
    "award_value": pl.Int64,
    "currency": pl.String,
    "supplier_id": pl.String,
    "year": pl.Int64,
    "buyer_id": pl.String,
    "procuring_entity_id": pl.String,
}

_API_SILVER_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.String,
    "date_created": pl.Datetime("us", "Europe/Kyiv"),
    "main_procurement_category": pl.String,
    "procuring_entity_region": pl.String,
    "procuring_entity_kind": pl.String,
    "procuring_entity_scheme": pl.String,
    "value_vat_included": pl.Boolean,
    "value_source": pl.String,
    "n_lots": pl.Int64,
    "contract_amount_net_kop": pl.Int64,
    "value_amount_kop": pl.Int64,
    "supplier_ids": pl.List(pl.String),
    "cause_code": pl.String,
    "cause_scheme": pl.String,
    "cause_title": pl.String,
    "contract_date_signed": pl.Datetime("us", "Europe/Kyiv"),
    "supplier_regions": pl.List(pl.String),
}


def _seed_silver_inputs(home: Path) -> None:
    bronze_dir = home / "data" / "bronze"
    (bronze_dir / "census").mkdir(parents=True, exist_ok=True)
    (bronze_dir / "api" / "verification").mkdir(parents=True, exist_ok=True)

    bronze = [
        {
            "id": f"t{i}",
            "main_cpv_code": "09134000-7",
            "main_cpv_2_digit": "09",
            "main_cpv_4_digit": "0913",
            "published_date": datetime(2023, 6, 1, 12, tzinfo=_KYIV),
            "main_procurement_category": "goods",
            "tender_value": 9_900_000,
            "award_value": 9_800_000,
            "currency": "UAH",
            "supplier_id": "12345678",
            "year": 2023,
            "buyer_id": "00012345",
            "procuring_entity_id": "00012345",
        }
        for i in range(2)
    ]
    pl.DataFrame(bronze, schema=_BRONZE_SILVER_SCHEMA).write_parquet(bronze_dir / "tenders.parquet")
    pl.DataFrame(
        [{"id": f"t{i}", "procurement_method_type": "aboveThreshold"} for i in range(2)],
        schema={"id": pl.String, "procurement_method_type": pl.String},
    ).write_parquet(bronze_dir / "census" / "feed_census.parquet")
    pl.DataFrame([], schema=_API_SILVER_SCHEMA).write_parquet(bronze_dir / "api" / "verification" / "tenders.parquet")

    external = home / "data" / "external"
    external.mkdir(parents=True, exist_ok=True)
    for name in ("thresholds.csv", "procurement_segments.csv", "cpv_category_map.csv", "edrpou_validation.csv"):
        (external / name).write_text((_REPO_EXTERNAL / name).read_text(encoding="utf-8"), encoding="utf-8")


def test_silver_when_inputs_present_then_writes_layer_and_metrics(cli_home: Path):
    _seed_silver_inputs(cli_home)

    result = CliRunner().invoke(app, ["etl", "silver"])

    assert result.exit_code == 0, result.output
    assert (cli_home / "data" / "silver" / "tenders.parquet").exists()
    metrics = json.loads((cli_home / "reports" / "metrics" / "silver.json").read_text(encoding="utf-8"))
    assert metrics["total_rows"] == 2
    assert metrics["bronze_rows"] == 2
    assert "active_award_rows" in metrics
    assert "contract_date_signed_share" in metrics
    assert "supplier_region_share" in metrics


def test_silver_ignores_stale_verification_expectation(cli_home: Path):
    _seed_silver_inputs(cli_home)
    metrics_dir = cli_home / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "verification.json").write_text(json.dumps({"matched_rows": 2}), encoding="utf-8")

    result = CliRunner().invoke(app, ["etl", "silver"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((metrics_dir / "silver.json").read_text(encoding="utf-8"))
    assert metrics["expected_enriched_rows"] == metrics["enriched_rows"] == 0


def test_silver_when_enriched_share_drifts_but_bronze_used_frame_dir_then_exit_code_is_zero(cli_home: Path):
    # Регресія: --frame-dir дає частковий каркас, для якого matched_rows (з повного каркаса)
    # структурно непорівнянний із total_rows - розрив тут очікуваний, не дефект даних
    _seed_silver_inputs(cli_home)
    metrics_dir = cli_home / "reports" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "verification.json").write_text(json.dumps({"matched_rows": 2}), encoding="utf-8")
    (metrics_dir / "bronze.json").write_text(
        json.dumps({"expected_mismatch": {"tenders_2023.csv": [3491748, 2]}}), encoding="utf-8"
    )

    result = CliRunner().invoke(app, ["etl", "silver"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((metrics_dir / "silver.json").read_text(encoding="utf-8"))
    assert metrics["expected_enriched_rows"] == 0


def test_silver_when_bronze_missing_then_exit_code_is_one(cli_home: Path):
    result = CliRunner().invoke(app, ["etl", "silver"])

    assert result.exit_code == 1


def test_accepted_silver_is_repeatable_and_archives_previous_layer(cli_home: Path):
    _seed_silver_inputs(cli_home)
    runner = CliRunner()
    previous = runner.invoke(app, ["etl", "silver"])
    assert previous.exit_code == 0, previous.output
    silver_path = cli_home / "data" / "silver" / "tenders.parquet"
    previous_bytes = silver_path.read_bytes()
    result = runner.invoke(app, ["etl", "silver", "--plan", "accepted"])
    assert result.exit_code == 0, result.output
    metrics = cli_home / "reports" / "metrics"
    manifest = json.loads((metrics / "data_snapshot_manifest.json").read_text(encoding="utf-8"))
    snapshot = cli_home / "data" / "snapshots" / manifest["snapshot_id"]
    assert (snapshot / "previous" / "tenders.parquet").read_bytes() == previous_bytes
    assert manifest["prospective_eligible"] is False
    assert manifest["union"]["expected_enriched_rows"] == 0
    assert (metrics / "enrichment_coverage.json").is_file()
    assert (cli_home / "reports" / "tables" / "cohort_attrition.md").is_file()
    again = runner.invoke(app, ["etl", "silver", "--plan", "accepted"])
    assert again.exit_code == 0, again.output
    repeated = json.loads((metrics / "data_snapshot_manifest.json").read_text(encoding="utf-8"))
    assert repeated == manifest
    assert silver_path.read_bytes() == (snapshot / "silver" / "tenders.parquet").read_bytes()
    # Відновлення не залежить від подальшої доступності мінливого дерева входів.
    bronze = cli_home / "data" / "bronze" / "tenders.parquet"
    bronze.rename(bronze.with_suffix(".saved"))
    restored = runner.invoke(app, ["etl", "silver", "--plan", "accepted", "--snapshot", manifest["snapshot_id"]])
    assert restored.exit_code == 0, restored.output
    assert silver_path.read_bytes() == (snapshot / "silver" / "tenders.parquet").read_bytes()


def test_failed_accepted_promotion_rolls_back_live_files(cli_home: Path, monkeypatch: pytest.MonkeyPatch):
    _seed_silver_inputs(cli_home)
    runner = CliRunner()
    assert runner.invoke(app, ["etl", "silver"]).exit_code == 0
    silver_path = cli_home / "data" / "silver" / "tenders.parquet"
    before = silver_path.read_bytes()
    bronze = cli_home / "data" / "bronze" / "tenders.parquet"
    pl.read_parquet(bronze).with_columns((pl.col("tender_value") + 100).alias("tender_value")).write_parquet(bronze)
    original_copy = accepted_snapshot.shutil.copyfile

    def fail_late(source, target, **kwargs):
        if Path(source).name == "new-1" and str(target).endswith(".promotion.tmp"):
            raise OSError("змодельована помилка диска після заміни silver")
        return original_copy(source, target, **kwargs)

    monkeypatch.setattr(accepted_snapshot.shutil, "copyfile", fail_late)
    result = runner.invoke(app, ["etl", "silver", "--plan", "accepted"])
    assert result.exit_code == 1
    assert "змодельована помилка диска" in result.output
    assert silver_path.read_bytes() == before
    assert not (cli_home / "reports" / "metrics" / "data_snapshot_manifest.json").exists()
    assert not (cli_home / "data" / "snapshots" / ".promotion").exists()


def test_accepted_missing_plan_preserves_current_silver(cli_home: Path):
    _seed_silver_inputs(cli_home)
    runner = CliRunner()
    assert runner.invoke(app, ["etl", "silver"]).exit_code == 0
    current = cli_home / "data" / "silver" / "tenders.parquet"
    before = current.read_bytes()
    result = runner.invoke(app, ["etl", "silver", "--plan", "accepted", "--source-plan", "missing"])
    assert result.exit_code == 1
    assert current.read_bytes() == before
    assert not (cli_home / "reports" / "metrics" / "data_snapshot_manifest.json").exists()


def test_comparison_baseline_remains_before_first_accepted_snapshot(cli_home: Path):
    reports = cli_home / "reports" / "metrics"
    snapshots = cli_home / "data" / "snapshots"
    reports.mkdir(parents=True)
    first = snapshots / ("a" * 64)
    second = snapshots / ("b" * 64)
    (first / "previous" / "metrics").mkdir(parents=True)
    (second / "previous" / "metrics").mkdir(parents=True)
    root_baseline = first / "previous" / "tenders.parquet"
    root_baseline.write_bytes(b"initial silver")
    (second / "previous" / "tenders.parquet").write_bytes(b"first accepted silver")
    (second / "previous" / "metrics" / "data_snapshot_manifest.json").write_text(
        json.dumps({"snapshot_id": "a" * 64}), encoding="utf-8"
    )
    (reports / "data_snapshot_manifest.json").write_text(json.dumps({"snapshot_id": "b" * 64}), encoding="utf-8")

    baseline, origin = accepted_snapshot._comparison_baseline(get_settings(), cli_home / "fallback.parquet")

    assert baseline == root_baseline
    assert origin == "a" * 64


def test_contracts_when_layer_silver_then_validates_written_layer(cli_home: Path):
    _seed_silver_inputs(cli_home)
    CliRunner().invoke(app, ["etl", "silver"])

    result = CliRunner().invoke(app, ["etl", "contracts", "--layer", "silver"])

    assert result.exit_code == 0, result.output
    assert (cli_home / "reports" / "metrics" / "contracts_silver.json").exists()


_REPO_GOLD_FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "gold"
_GOLD_FILES = ("mart_tender.parquet", "dim_cpv.parquet", "dim_region.parquet")


def _seed_gold(home: Path, *, files: tuple[str, ...] = _GOLD_FILES) -> Path:
    """Копіює комітовані синтетичні gold-фікстури (CORE-7) у data/gold каркаса CLI."""
    gold_dir = home / "data" / "gold"
    gold_dir.mkdir(parents=True, exist_ok=True)
    for name in files:
        shutil.copy(_REPO_GOLD_FIXTURES / name, gold_dir / name)
    return gold_dir


def test_contracts_when_layer_gold_then_validates_three_files(cli_home: Path):
    _seed_gold(cli_home)

    result = CliRunner().invoke(app, ["etl", "contracts", "--layer", "gold"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((cli_home / "reports" / "metrics" / "contracts_gold.json").read_text(encoding="utf-8"))
    assert set(metrics) == set(_GOLD_FILES) | {"gold_dir", "generated_at", "git_sha", "git_dirty", "source_sha256"}
    assert metrics["source_sha256"]
    assert all(payload["passed"] for name, payload in metrics.items() if name in _GOLD_FILES)


def test_contracts_when_layer_gold_and_file_missing_then_exit_code_is_one(cli_home: Path):
    _seed_gold(cli_home, files=("dim_cpv.parquet", "dim_region.parquet"))

    result = CliRunner().invoke(app, ["etl", "contracts", "--layer", "gold"])

    assert result.exit_code == 1


def test_contracts_when_layer_gold_and_mart_tender_corrupted_then_exit_code_is_one(cli_home: Path):
    gold_dir = _seed_gold(cli_home)
    mart = pl.read_parquet(gold_dir / "mart_tender.parquet")
    duplicated_id = mart[0, "tender_id"]
    corrupted = mart.with_columns(
        pl.when(pl.int_range(pl.len()) == 1)
        .then(pl.lit(duplicated_id))
        .otherwise(pl.col("tender_id"))
        .alias("tender_id")
    )
    corrupted.write_parquet(gold_dir / "mart_tender.parquet")

    result = CliRunner().invoke(app, ["etl", "contracts", "--layer", "gold"])

    assert result.exit_code == 1


def test_load_when_gold_dir_missing_then_exit_code_is_one(cli_home: Path):
    result = CliRunner().invoke(app, ["etl", "load"])

    assert result.exit_code == 1


def test_load_when_gold_contract_fails_then_exit_code_is_one_before_db_access(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
):
    # Провал контракту стається до будь-якого звернення до БД - тест не потребує живого Postgres,
    # і доводить це прямо: bulk_copy_gold замінено на функцію, що падає при виклику
    def _fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("bulk_copy_gold не має викликатись - контракт провалився раніше")

    monkeypatch.setattr("varta.cli.etl.bulk_copy_gold", _fail_if_called)

    gold_dir = _seed_gold(cli_home)
    mart = pl.read_parquet(gold_dir / "mart_tender.parquet")
    duplicated_id = mart[0, "tender_id"]
    corrupted = mart.with_columns(
        pl.when(pl.int_range(pl.len()) == 1)
        .then(pl.lit(duplicated_id))
        .otherwise(pl.col("tender_id"))
        .alias("tender_id")
    )
    corrupted.write_parquet(gold_dir / "mart_tender.parquet")

    result = CliRunner().invoke(app, ["etl", "load"])

    assert result.exit_code == 1
    assert "tender_id" in result.output


def test_load_when_gold_contract_metrics_written_then_gold_dir_recorded(cli_home: Path):
    # Arrange: --gold-dir підміняє джерело - contracts_gold.json має зберігати, звідки взято дані
    gold_dir = _seed_gold(cli_home)

    CliRunner().invoke(app, ["etl", "contracts", "--layer", "gold"])

    metrics = json.loads((cli_home / "reports" / "metrics" / "contracts_gold.json").read_text(encoding="utf-8"))
    assert metrics["gold_dir"] == str(gold_dir)


def test_load_when_step_fails_then_journal_does_not_contain_db_password(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
):
    # Arrange: pipeline_step біндить усі аргументи _load у журнал - conninfo/пароль не має бути
    # серед них навіть на провальному прогоні
    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("з'єднання з Postgres недоступне")

    monkeypatch.setattr("varta.cli.etl.bulk_copy_gold", _boom)
    _seed_gold(cli_home)

    result = CliRunner().invoke(app, ["etl", "load"])

    assert result.exit_code == 1
    journal_path = cli_home / "data" / "meta" / "pipeline_runs.jsonl"
    lines = journal_path.read_text(encoding="utf-8").splitlines()
    load_records = [json.loads(line) for line in lines if json.loads(line)["step"] == "load"]
    assert load_records
    record = load_records[-1]
    assert record["status"] == "failed"
    assert "conninfo" not in record["params"]
    assert "change_me" not in json.dumps(record)


# ── indicators: артефакти кроку, включно з діагностикою датування ────

_IND_SILVER_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.String,
    "buyer_id": pl.String,
    "supplier_id": pl.String,
    "cpv5": pl.String,
    "currency": pl.String,
    "regime_date": pl.Date,
    "category": pl.String,
    "tender_value_kop": pl.Int64,
    "award_value_kop": pl.Int64,
    "value_source": pl.String,
    "n_lots": pl.Int64,
    "contract_date_signed": pl.Date,
    "published_date": pl.Datetime("us", "UTC"),
    "supplier_region": pl.String,
    "procuring_entity_region": pl.String,
    "segment": pl.String,
    "threshold_ambiguous": pl.Boolean,
}


def _seed_indicators_inputs(home: Path) -> None:
    """silver у навчальному вікні (дві дати підпису - щоб focal-зріз діагностики датування не був порожнім)."""
    silver_dir = home / "data" / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(Path(__file__).resolve().parents[3] / "data" / "external", home / "data" / "external")
    rows = [
        {
            "id": f"i{i}",
            "buyer_id": "10000000",
            "supplier_id": f"2000000{i}",
            "cpv5": "45000",
            "currency": "UAH",
            "regime_date": date(2023, 6, 1 + i),
            "category": "goods",
            "tender_value_kop": 4_000_000,
            "award_value_kop": 4_000_000 + i,
            "value_source": "tender",
            "n_lots": 0,
            "contract_date_signed": date(2023, 6, 1 + i),
            "published_date": datetime(2023, 6, 1 + i, 9, tzinfo=UTC),
            "supplier_region": "м. Київ",
            "procuring_entity_region": "м. Київ",
            "segment": "C",
            "threshold_ambiguous": False,
        }
        for i in range(4)
    ]
    pl.DataFrame(rows, schema=_IND_SILVER_SCHEMA).write_parquet(silver_dir / "tenders.parquet")


def test_indicators_when_inputs_present_then_writes_dating_sensitivity_metrics_and_table(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: models/ репозиторію незмінний, тож версійний scaler кроку відводиться в tmp
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", cli_home / "models")
    _seed_indicators_inputs(cli_home)

    # Act
    result = CliRunner().invoke(app, ["etl", "indicators"])

    # Assert: діагностика датування - артефакт того самого кроку, окремого прогону не потребує
    assert result.exit_code == 0, result.output
    assert (cli_home / "reports" / "metrics" / "indicators.json").exists()
    payload = json.loads((cli_home / "reports" / "metrics" / "dating_sensitivity.json").read_text(encoding="utf-8"))
    assert payload["window_days"] == 365
    assert payload["focal_by_regime_year"]["2023"] == 4
    assert payload["focal_by_regime_year"]["2025"] == 0
    assert "не утворюють адитивного розкладу" in payload["interpretation"]
    table = (cli_home / "reports" / "tables" / "dating_sensitivity.md").read_text(encoding="utf-8")
    assert "Спільних для axis_effect" in table


# ── score: ind_tender + мітка ДАСУ -> WeightedIndex/IsolationForest/GBM ──────

# Команда score читає версію набору ознак, яку називає довідник заморозки: заморожений скорер
# живе на контекстному блоці V2, тому фікстура пише саме indicators_v2.parquet.
_SCORE_FEATURE_NAMES = feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V2, registry=FEATURES)
_CONTEXT_FEATURE_NAMES = tuple(name for name in _SCORE_FEATURE_NAMES if FEATURES[name].group is FeatureGroup.CONTEXT)
# Реальний config/scoring_weights_v2.csv (SCR-1c: дефолтний довідник ваг) seed не потребує; скейлер
# і артефакт скорера пишуться в tmp, бо models/ репозиторію лишається незмінним.


def _score_indicators_schema() -> dict[str, pl.DataType | type[pl.DataType]]:
    schema: dict[str, pl.DataType | type[pl.DataType]] = {"tender_id": pl.String}
    for name in _SCORE_FEATURE_NAMES:
        spec = FEATURES[name]
        if spec.dtype is FeatureDtype.BINARY:
            schema[name] = pl.Int8
        elif spec.dtype is FeatureDtype.COUNT:
            schema[name] = pl.Int64
        else:
            schema[name] = pl.Float64
    return schema


def _score_indicator_row(tender_id: str) -> dict[str, Any]:
    row: dict[str, Any] = {"tender_id": tender_id}
    for name in _SCORE_FEATURE_NAMES:
        spec = FEATURES[name]
        row[name] = 0 if spec.dtype in (FeatureDtype.BINARY, FeatureDtype.COUNT) else 0.0
    return row


def _write_scorer_artifact(models_dir: Path, category_vocabulary_sha256: str = "d" * 64) -> Path:
    """Синтетичний заморожений скорер: CLI-тест перевіряє плюмбінг команди, а не якість моделі."""
    frame = pl.DataFrame({name: [0.0, 3.0] for name in _CONTEXT_FEATURE_NAMES})
    preprocessor = fit_logistic_preprocessor(frame, _CONTEXT_FEATURE_NAMES, block_id="cli")
    artifact = ScorerArtifact(
        model_id="additive_context",
        version="v1",
        feature_names=_CONTEXT_FEATURE_NAMES,
        feature_set_version="v2",
        feature_scope="context",
        numeric_feature_names=preprocessor.numeric_feature_names,
        categorical_feature_names=preprocessor.categorical_feature_names,
        category_levels=dict(preprocessor.category_levels),
        output_feature_names=preprocessor.output_feature_names,
        scaler=preprocessor.scaler,
        coefficients=dict.fromkeys(preprocessor.output_feature_names, 0.0),
        intercept=-1.0,
        c=0.01,
        train_start=date(2022, 10, 19),
        train_end=date(2024, 12, 31),
        registry_fingerprint="0f1e2d3c4b5a6978",
        feature_fingerprint="a" * 64,
        input_sha256={"indicators": "b" * 64},
        category_vocabulary_sha256=category_vocabulary_sha256,
        git_sha="c" * 40,
        fitted_at=datetime(2026, 1, 15, 9, 30, tzinfo=UTC),
    )
    path = models_dir / "scorer_additive_context_v1.json"
    persist_scorer_artifact(artifact, path)
    return path


def _seed_score_inputs(home: Path) -> None:
    gold_dir = home / "data" / "gold"
    silver_dir = home / "data" / "silver"
    audit_dir = home / "data" / "bronze" / "audit"
    gold_dir.mkdir(parents=True, exist_ok=True)
    silver_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    tender_ids = ["train1", "train2", "test1", "test2"]
    pl.DataFrame([_score_indicator_row(tid) for tid in tender_ids], schema=_score_indicators_schema()).write_parquet(
        gold_dir / "indicators_v2.parquet"
    )
    pl.DataFrame(
        [
            {"id": "train1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "train2", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "test1", "segment": "A", "regime_date": date(2025, 3, 1)},
            {"id": "test2", "segment": "A", "regime_date": date(2025, 4, 1)},
        ],
        schema={"id": pl.String, "segment": pl.String, "regime_date": pl.Date},
    ).write_parquet(silver_dir / "tenders.parquet")
    pl.DataFrame(
        [
            {"monitoring_id": "m1", "tender_id": "train1", "status": "addressed"},
            {"monitoring_id": "m2", "tender_id": "train2", "status": "declined"},
        ],
        schema={"monitoring_id": pl.String, "tender_id": pl.String, "status": pl.String},
    ).write_parquet(audit_dir / "monitoring_index.parquet")


def _vocabulary_name() -> str:
    """Ім'я словника категорій, яке резолвить команда: версія скейлера плюс версія набору ознак."""
    return f"category_vocabulary_{get_settings().pipeline.scaler_version}_{FeatureSetVersion.V2.value}.json"


def _seed_score_models(models_dir: Path) -> None:
    """Файли, наявність яких перевіряє сама команда; вміст читає вже compute_scoring."""
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / f"scaler_{get_settings().pipeline.scaler_version}.json").touch()
    (models_dir / "scorer_additive_context_v1.json").touch()
    (models_dir / _vocabulary_name()).touch()


def _fake_scoring_report() -> ScoringReport:
    """Порожній звіт прогону: CLI-тест перевіряє передані аргументи, а не числа скорингу."""
    metrics = ModelMetrics(
        fit_duration_s=0.1,
        n_train_rows=2,
        n_test_rows=2,
        score_min=0.0,
        score_q25=0.0,
        score_median=0.0,
        score_q75=0.0,
        score_max=0.0,
        extra={"auc_roc": None},
    )
    return ScoringReport(
        weights_version="v2",
        feature_names=(),
        train_start=date(2022, 10, 19),
        train_end=date(2024, 12, 31),
        test_year=2025,
        join_mismatches=0,
        noncompetitive_test_population=2,
        feature_null_share={},
        feature_null_share_train={},
        models={"additive_context": metrics, "gbm": metrics},
    )


def _capture_score_call(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Підміняє сам прогін скорингу, лишаючи резолв шляхів і прапорців команді."""
    captured: dict[str, Any] = {}

    def fake_compute(*args: Any, **kwargs: Any) -> ScoringReport:
        captured.update(args=args, **kwargs)
        return _fake_scoring_report()

    monkeypatch.setattr("varta.cli.etl.compute_scoring", fake_compute)
    return captured


def test_score_when_confirmation_flag_absent_then_reused_test_not_confirmed(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: підтвердження одноразового фінального тесту має бути вимкненим за замовчуванням -
    # інакше звичайний прогін конвеєра мовчки витрачає benchmark 2025 року (ADR-029)
    models_dir = cli_home / "models"
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", models_dir)
    _seed_score_models(models_dir)
    _seed_score_inputs(cli_home)
    captured = _capture_score_call(monkeypatch)

    result = CliRunner().invoke(app, ["etl", "score"])

    assert result.exit_code == 0, result.output
    assert captured["confirm_reused_test"] is False


def test_score_when_confirmation_flag_given_then_passed_through_with_vocabulary_path(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = cli_home / "models"
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", models_dir)
    _seed_score_models(models_dir)
    _seed_score_inputs(cli_home)
    captured = _capture_score_call(monkeypatch)

    result = CliRunner().invoke(app, ["etl", "score", "--confirm-reused-test"])

    assert result.exit_code == 0, result.output
    assert captured["confirm_reused_test"] is True
    assert captured["args"][6] == models_dir / _vocabulary_name()


def test_score_when_category_vocabulary_missing_then_exit_code_is_one(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: без словника категорій звірити коди номінальних ознак із артефактом нічим
    models_dir = cli_home / "models"
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", models_dir)
    _seed_score_models(models_dir)
    (models_dir / _vocabulary_name()).unlink()
    _seed_score_inputs(cli_home)

    result = CliRunner().invoke(app, ["etl", "score"])

    assert result.exit_code == 1
    assert _vocabulary_name() in result.output


def test_score_when_inputs_present_then_writes_metrics_with_frozen_scorer_and_comparisons(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
):
    models_dir = cli_home / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    # Ізольований скейлер та словник: тест працює на свіжому клоні без локального models/.
    scaler = fit_robust_scaler(
        [_score_indicator_row("train1"), _score_indicator_row("train2")],
        tuple(name for name in _SCORE_FEATURE_NAMES if FEATURES[name].dtype is not FeatureDtype.BINARY),
        version=get_settings().pipeline.scaler_version,
    )
    (models_dir / f"scaler_{scaler.version}.json").write_text(
        json.dumps(robust_scaler_to_dict(scaler)), encoding="utf-8"
    )
    vocabulary_path = models_dir / _vocabulary_name()
    vocabulary_path.write_text("{}", encoding="utf-8")
    with vocabulary_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    _write_scorer_artifact(models_dir, category_vocabulary_sha256=digest)
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", models_dir)
    _seed_score_inputs(cli_home)

    result = CliRunner().invoke(app, ["etl", "score", "--confirm-reused-test"])

    assert result.exit_code == 0, result.output
    metrics = json.loads((cli_home / "reports" / "metrics" / "scoring_models.json").read_text(encoding="utf-8"))
    assert metrics["weights_version"] == "v2"
    assert metrics["config_version"] == "v2"
    assert metrics["noncompetitive_test_population"] == 2
    assert set(metrics["models"]) == {"additive_context", "weighted_index", "isolation_forest", "gbm"}
    assert metrics["models"]["gbm"]["n_train_rows"] == 2
    frame = pl.read_parquet(cli_home / "data" / "gold" / "scores.parquet")
    assert "score_weighted_index" in frame.columns
    assert json.loads(frame.get_column("indicators")[0])["model_id"] == "additive_context"


def test_score_when_scorer_artifact_missing_then_exit_code_is_one(cli_home: Path, monkeypatch: pytest.MonkeyPatch):
    # Arrange: без прийнятого артефакту score_final нічим рахувати - мовчазного відкату на індекс немає
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", cli_home / "models")
    _seed_score_inputs(cli_home)

    result = CliRunner().invoke(app, ["etl", "score"])

    assert result.exit_code == 1
    assert "scorer_additive_context_v1.json" in result.output


def test_score_when_indicators_missing_then_exit_code_is_one(cli_home: Path):
    result = CliRunner().invoke(app, ["etl", "score"])

    assert result.exit_code == 1


# ── freeze-scorer: заморозка продуктового скорера ───────────────────────────
# Фіт, самоперевірка відтворення й маніфест перевірені в tests/unit/analysis/test_frozen_scorer.py;
# тут - лише плюмбінг CLI: резолв версійних шляхів, запис двох артефактів і fail-closed.


def _fake_frozen_report() -> FrozenScorerReport:
    frame = pl.DataFrame({name: [0.0, 3.0] for name in _CONTEXT_FEATURE_NAMES})
    preprocessor = fit_logistic_preprocessor(frame, _CONTEXT_FEATURE_NAMES, block_id="cli")
    artifact = ScorerArtifact(
        model_id="additive_context",
        version="v1",
        feature_names=_CONTEXT_FEATURE_NAMES,
        feature_set_version="v2",
        feature_scope="context",
        numeric_feature_names=preprocessor.numeric_feature_names,
        categorical_feature_names=preprocessor.categorical_feature_names,
        category_levels=dict(preprocessor.category_levels),
        output_feature_names=preprocessor.output_feature_names,
        scaler=preprocessor.scaler,
        coefficients=dict.fromkeys(preprocessor.output_feature_names, 0.0),
        intercept=-1.0,
        c=0.01,
        train_start=date(2022, 10, 19),
        train_end=date(2024, 12, 31),
        registry_fingerprint="0f1e2d3c4b5a6978",
        feature_fingerprint="a" * 64,
        input_sha256={"indicators": "b" * 64},
        category_vocabulary_sha256="d" * 64,
        git_sha="c" * 40,
        fitted_at=datetime(2026, 1, 15, 9, 30, tzinfo=UTC),
    )
    return FrozenScorerReport(
        artifact=artifact,
        spec_version="v1",
        spec_fingerprint="9a8b7c6d5e4f3021",
        candidate="additive_context",
        training_fold_id="reused_2025",
        class_weight="balanced",
        n_train_rows=2126,
        n_train_positive=402,
        n_model_columns=len(preprocessor.output_feature_names),
        n_iter=137,
        converged=True,
        replay_raw_max_abs_diff=0.0,
        replay_score_max_abs_diff=1.1e-16,
    )


def _seed_freeze_scorer_inputs(home: Path, models_dir: Path | None = None) -> None:
    gold_dir = home / "data" / "gold"
    silver_dir = home / "data" / "silver"
    gold_dir.mkdir(parents=True, exist_ok=True)
    silver_dir.mkdir(parents=True, exist_ok=True)
    (gold_dir / "indicators_v2.parquet").touch()
    (silver_dir / "tenders.parquet").touch()
    (silver_dir / "audit_labels_v1.parquet").touch()
    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        (models_dir / _vocabulary_name()).touch()


def test_freeze_scorer_when_indicators_missing_then_exit_code_is_one(cli_home: Path):
    silver_dir = cli_home / "data" / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)
    (silver_dir / "tenders.parquet").touch()
    (silver_dir / "audit_labels_v1.parquet").touch()

    result = CliRunner().invoke(app, ["etl", "freeze-scorer"])

    assert result.exit_code == 1
    assert "indicators_v2.parquet" in result.output


def test_freeze_scorer_when_category_vocabulary_missing_then_exit_code_is_one(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: без словника категорій артефакт не може назвати, що означає код у one-hot колонці
    models_dir = cli_home / "models"
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", models_dir)
    _seed_freeze_scorer_inputs(cli_home)

    result = CliRunner().invoke(app, ["etl", "freeze-scorer"])

    assert result.exit_code == 1
    assert _vocabulary_name() in result.output


def test_freeze_scorer_when_report_built_then_writes_artifact_and_manifest(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = cli_home / "models"
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", models_dir)
    _seed_freeze_scorer_inputs(cli_home, models_dir)
    captured: dict[str, Any] = {}

    def fake_build(
        indicators_path: Path,
        silver_path: Path,
        labels_path: Path,
        registry_path: Path,
        spec_path: Path,
        category_vocabulary_path: Path,
        *,
        git_sha: str,
        fitted_at: datetime,
        audit_details_path: Path | None = None,
        violation_mapping_path: Path | None = None,
    ) -> FrozenScorerReport:
        captured.update(
            indicators_path=indicators_path,
            spec_path=spec_path,
            fitted_at=fitted_at,
            category_vocabulary_path=category_vocabulary_path,
        )
        return _fake_frozen_report()

    monkeypatch.setattr("varta.cli.etl.build_frozen_scorer_report", fake_build)

    result = CliRunner().invoke(app, ["etl", "freeze-scorer"])

    assert result.exit_code == 0, result.output
    artifact_path = models_dir / "scorer_additive_context_v1.json"
    assert json.loads(artifact_path.read_text(encoding="utf-8"))["model_id"] == "additive_context"
    manifest = json.loads(
        (cli_home / "reports" / "metrics" / "accepted_scorer_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["model_id"] == "additive_context"
    assert manifest["training_window"] == {"start": "2022-10-19", "end": "2024-12-31"}
    assert manifest["artifact_path"] == str(artifact_path)
    assert manifest["artifact_sha256"]
    assert manifest["git_dirty"] in (True, False)
    assert captured["indicators_path"] == cli_home / "data" / "gold" / "indicators_v2.parquet"
    assert captured["spec_path"].name == "frozen_scorer_v1.json"
    assert captured["fitted_at"].tzinfo is not None
    # Словник резолвиться тією самою парою версій, що й в indicators: версія скейлера й версія набору
    assert captured["category_vocabulary_path"] == models_dir / _vocabulary_name()


def test_freeze_scorer_when_self_check_fails_then_nothing_written(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: розбіжність відтворення має лишити артефакт попереднього прийняття недоторканим
    models_dir = cli_home / "models"
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", models_dir)
    _seed_freeze_scorer_inputs(cli_home, models_dir)

    def failing_build(*args: Any, **kwargs: Any) -> FrozenScorerReport:
        raise ScoringError("frozen scorer: бал до посилання з артефакту розійшовся з моделлю на 0.5")

    monkeypatch.setattr("varta.cli.etl.build_frozen_scorer_report", failing_build)

    result = CliRunner().invoke(app, ["etl", "freeze-scorer"])

    assert result.exit_code == 1
    assert "розійшовся" in result.output
    assert not (models_dir / "scorer_additive_context_v1.json").exists()
    assert not (cli_home / "reports" / "metrics" / "accepted_scorer_manifest.json").exists()


# ── evaluate-protocol: заморожений протокол SCR-1e (SCR-1e) ─────────────────
# Домен build_evaluation_protocol_report/run_evaluation_protocol і рендер артефактів уже вичерпно
# перевірені в tests/unit/analysis/test_scoring.py на реальних вагах і сітці; тут - лише плюмбінг
# CLI: резолв шляхів, guard відсутніх файлів і те, що три артефакти справді записуються на диск.


def _fake_protocol_report() -> ProtocolReport:
    metrics = UnifiedMetrics(
        n_labeled=6,
        n_positive=2,
        positive_rate=2 / 6,
        auc_roc=0.8123,
        auc_roc_ci={"low": 0.6, "high": 0.95, "n_bootstrap": 50},
        average_precision=0.5,
        precision_at_k={"10": 0.6},
        lift_at_k={"10": 1.8},
    )
    models = {
        name: ModelEvaluation(
            model=name,
            metrics=metrics,
            buyer_cluster_auc_ci={"low": 0.55, "high": 0.97, "n_bootstrap": 50, "n_clusters": 2},
        )
        for name in ("additive_context", "weighted_index", "isolation_forest", "gbm", "random_baseline")
    }
    block = EvaluationBlock(
        block_id="dev_2024h1",
        block_kind="chronological_fold",
        cohort_status="development",
        train_label_cutoff=datetime(2023, 12, 31, 21, 59, 59, 999999, tzinfo=UTC),
        n_train_rows=10,
        n_train_labeled=8,
        n_train_buyers=3,
        n_evaluation_rows=6,
        n_evaluation_buyers=2,
        n_labeled_intersection=6,
        models=models,
        paired_deltas=(),
    )
    fold = FoldSpec(
        fold_id="dev_2024h1",
        train_start=date(2022, 10, 19),
        train_end=date(2023, 12, 31),
        eval_start=date(2024, 1, 1),
        eval_end=date(2024, 6, 30),
        cohort_status="development",
    )
    return ProtocolReport(
        feature_names=("distance_to_salient_threshold",),
        manifest=(fold,),
        blocks=(block,),
        practical_delta_auc=0.02,
        evaluation_label_basis="retrospective_final",
        additive_logistic_c=0.01,
        additive_class_weight="balanced",
    )


def _seed_evaluate_protocol_inputs(home: Path) -> None:
    gold_dir = home / "data" / "gold"
    silver_dir = home / "data" / "silver"
    gold_dir.mkdir(parents=True, exist_ok=True)
    silver_dir.mkdir(parents=True, exist_ok=True)
    (gold_dir / "indicators.parquet").touch()
    (silver_dir / "tenders.parquet").touch()
    (silver_dir / "audit_labels_v1.parquet").touch()


def test_evaluate_protocol_when_labels_missing_then_exit_code_is_one(cli_home: Path):
    # Arrange: без audit_labels_v1 (ING-7b) немає legacy fallback - протокол не має мовчки з'їхати
    # на застарілий monitoring_index
    result = CliRunner().invoke(app, ["etl", "evaluate-protocol"])

    assert result.exit_code == 1
    assert "audit_labels_v1" in result.output


def test_evaluate_protocol_when_indicators_missing_then_exit_code_is_one(cli_home: Path):
    silver_dir = cli_home / "data" / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)
    (silver_dir / "audit_labels_v1.parquet").touch()

    result = CliRunner().invoke(app, ["etl", "evaluate-protocol"])

    assert result.exit_code == 1


def test_evaluate_protocol_when_report_built_then_writes_three_artifacts(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_evaluate_protocol_inputs(cli_home)
    captured: dict[str, Any] = {}

    def fake_build(
        indicators_path: Path,
        silver_path: Path,
        monitoring_index_path: Path,
        weights_path: Path,
        tuning_grid_path: Path,
        *,
        random_state: int,
        additive_c: float,
        additive_balanced: bool,
        feature_set_version: FeatureSetVersion | None = None,
        confirm_reused_test: bool,
        scorer_artifact: Any,
        category_vocabulary_sha256: str | None,
        audit_details_path: Path,
        audit_violation_mapping_path: Path,
    ) -> ProtocolReport:
        captured.update(
            indicators_path=indicators_path,
            silver_path=silver_path,
            monitoring_index_path=monitoring_index_path,
            weights_path=weights_path,
            tuning_grid_path=tuning_grid_path,
            random_state=random_state,
            additive_c=additive_c,
            additive_balanced=additive_balanced,
            feature_set_version=feature_set_version,
            confirm_reused_test=confirm_reused_test,
            scorer_artifact=scorer_artifact,
            category_vocabulary_sha256=category_vocabulary_sha256,
            audit_details_path=audit_details_path,
            audit_violation_mapping_path=audit_violation_mapping_path,
        )
        return _fake_protocol_report()

    monkeypatch.setattr("varta.cli.etl.build_evaluation_protocol_report", fake_build)

    result = CliRunner().invoke(app, ["etl", "evaluate-protocol"])

    assert result.exit_code == 0, result.output
    tables_dir = cli_home / "reports" / "tables"
    protocol_md = (tables_dir / "model_evaluation_protocol.md").read_text(encoding="utf-8")
    assert "dev_2024h1" in protocol_md
    manifest = json.loads((tables_dir / "split_cohort_manifest.json").read_text(encoding="utf-8"))
    assert manifest["folds"][0]["fold_id"] == "dev_2024h1"
    fingerprint = json.loads((tables_dir / "gbm_tuning_fingerprint.json").read_text(encoding="utf-8"))
    assert fingerprint["grid_version"]
    assert captured["monitoring_index_path"] == cli_home / "data" / "silver" / "audit_labels_v1.parquet"
    # Сила регуляризації й вага класу приходять із довідника замороженого скорера, а не з коду CLI
    assert (captured["additive_c"], captured["additive_balanced"]) == (0.01, True)
    assert "dev_2024h1 additive_context=0.8123" in result.output


# ── model-development: абляція кандидатів ──────────────────────────
# Логіка порівняння перевірена в tests/unit/analysis/test_model_development.py; тут - лише плюмбінг
# CLI: резолв версійних шляхів, guard відсутніх файлів і запис чотирьох артефактів.


def _fake_development_report() -> DevelopmentReport:
    metrics = UnifiedMetrics(
        n_labeled=8,
        n_positive=3,
        positive_rate=3 / 8,
        auc_roc=0.7321,
        auc_roc_ci={"low": 0.6, "high": 0.9, "n_bootstrap": 40},
        average_precision=0.6,
        precision_at_k={"4": 0.5},
        lift_at_k={"4": 1.3333},
    )
    candidates = {
        name: CandidateResult(
            name=name,
            family=CandidateFamily.GBM,
            variant="native",
            feature_names=("log_amount",),
            categorical_features=(),
            metrics=metrics,
            buyer_cluster_auc_ci=None,
            tuning={"selected": {"n_estimators": 5}, "trials": [{"params": {"num_leaves": 4}}]},
        )
        for name in ("context_only", "package_ab")
    }
    block = DevelopmentBlock(
        block_id="dev_2024h1",
        block_kind="chronological_fold",
        cohort_status="development",
        train_label_cutoff=datetime(2023, 12, 31, 21, 59, 59, 999999, tzinfo=UTC),
        train_max_date=date(2023, 12, 20),
        evaluation_min_date=date(2024, 1, 5),
        n_train_labeled=20,
        n_train_positive=9,
        n_train_buyers=4,
        n_evaluation_labeled=8,
        n_evaluation_buyers=3,
        n_labeled_intersection=8,
        candidates=candidates,
        paired_deltas=(),
        group_importance=(),
    )
    fold = FoldSpec(
        fold_id="dev_2024h1",
        train_start=date(2022, 10, 19),
        train_end=date(2023, 12, 31),
        eval_start=date(2024, 1, 1),
        eval_end=date(2024, 6, 30),
        cohort_status="development",
    )
    return DevelopmentReport(
        feature_set_version="v3",
        feature_names=("log_amount",),
        registry_version="v1",
        registry_fingerprint="abc123",
        reference_candidate="context_only",
        practical_delta_auc=0.02,
        evaluation_label_basis="retrospective_final",
        excluded_cohorts=("reused_2025",),
        manifest=(fold,),
        blocks=(block,),
        skipped=(SkippedCandidate(name="package_c", family=CandidateFamily.GBM, reason="ознаки не реалізовані"),),
        go_no_go=GoNoGo(
            decision="no_go",
            reference="context_only",
            practical_delta_auc=0.02,
            blocks=("dev_2024h1",),
            qualifying=(),
            rule="ΔAUC ≥ 0,020",
            note="робочий поріг",
        ),
        stability={
            "package_ab": {
                "auc_roc_by_block": {"dev_2024h1": 0.7321},
                "auc_roc_buyer_disjoint": None,
                "auc_roc_spread": 0.0,
            }
        },
        predictions=pl.DataFrame(
            {
                "tender_id": ["t1"],
                "block": ["dev_2024h1"],
                "candidate": ["package_ab"],
                "score": [0.5],
                "label": pl.Series([1], dtype=pl.Int8),
            }
        ),
        trials={"dev_2024h1": {"package_ab": {"trials": [{"params": {"num_leaves": 4}}]}}},
        tuning_grid_version="v1",
    )


def test_model_development_when_indicators_missing_then_exit_code_is_one(cli_home: Path):
    silver_dir = cli_home / "data" / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)
    (silver_dir / "audit_labels_v1.parquet").touch()
    (silver_dir / "tenders.parquet").touch()

    result = CliRunner().invoke(app, ["etl", "model-development"])

    assert result.exit_code == 1
    assert "indicators_v3.parquet" in result.output


def test_model_development_when_report_built_then_writes_four_versioned_artifacts(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gold_dir = cli_home / "data" / "gold"
    silver_dir = cli_home / "data" / "silver"
    gold_dir.mkdir(parents=True, exist_ok=True)
    silver_dir.mkdir(parents=True, exist_ok=True)
    (gold_dir / "indicators_v3.parquet").touch()
    (silver_dir / "tenders.parquet").touch()
    (silver_dir / "audit_labels_v1.parquet").touch()
    captured: dict[str, Any] = {}

    def fake_build(
        indicators_path: Path,
        silver_path: Path,
        labels_path: Path,
        weights_path: Path,
        tuning_grid_path: Path,
        registry_path: Path,
        *,
        random_state: int,
        feature_set_version: Any,
    ) -> DevelopmentReport:
        captured.update(
            indicators_path=indicators_path,
            labels_path=labels_path,
            registry_path=registry_path,
            random_state=random_state,
            feature_set_version=feature_set_version,
        )
        return _fake_development_report()

    monkeypatch.setattr("varta.cli.etl.build_model_development_report", fake_build)

    result = CliRunner().invoke(app, ["etl", "model-development", "--feature-set-version", "v3"])

    assert result.exit_code == 0, result.output
    tables_dir = cli_home / "reports" / "tables"
    metrics = json.loads((cli_home / "reports" / "metrics" / "model_development_v3.json").read_text(encoding="utf-8"))
    assert metrics["reference_candidate"] == "context_only"
    assert metrics["go_no_go"]["decision"] == "no_go"
    ablation = (tables_dir / "model_ablation_v3.md").read_text(encoding="utf-8")
    assert "package_c" in ablation
    trials = json.loads((tables_dir / "model_development_trials_v3.json").read_text(encoding="utf-8"))
    assert trials["blocks"]["dev_2024h1"]["package_ab"]["trials"]
    predictions = pl.read_parquet(tables_dir / "model_development_predictions_v3.parquet")
    assert predictions.columns == ["tender_id", "block", "candidate", "score", "label"]
    assert captured["indicators_path"] == gold_dir / "indicators_v3.parquet"
    assert captured["registry_path"].name == "model_development_v1.json"


def test_indicators_when_feature_set_v2_then_writes_versioned_artifacts_and_coverage_only(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: silver із V2-колонками; V1-артефакти не мають з'явитися під тими самими іменами
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", cli_home / "models")
    _seed_indicators_inputs(cli_home)
    silver_path = cli_home / "data" / "silver" / "tenders.parquet"
    pl.read_parquet(silver_path).with_columns(
        pl.lit("45").alias("cpv2"),
        pl.lit("4500").alias("cpv4"),
        pl.lit("reporting").alias("procurement_method_type"),
        pl.lit("general").alias("procuring_entity_kind"),
        pl.lit(10_000_000, dtype=pl.Int64).alias("threshold_applied_kop"),
        pl.lit(value=True).alias("threshold_applicable"),
        pl.lit("mandatory").alias("disclosure"),
        pl.lit(value=True).alias("enriched"),
    ).write_parquet(silver_path)

    # Act
    result = CliRunner().invoke(app, ["etl", "indicators", "--feature-set-version", "v2"])

    # Assert
    assert result.exit_code == 0, result.output
    assert (cli_home / "data" / "gold" / "indicators_v2.parquet").exists()
    assert not (cli_home / "data" / "gold" / "indicators.parquet").exists()
    assert (cli_home / "reports" / "metrics" / "indicators_v2.json").exists()
    coverage = json.loads((cli_home / "reports" / "metrics" / "feature_coverage.json").read_text(encoding="utf-8"))
    assert coverage["feature_set_version"] == "v2"
    assert coverage["overall"]["n_rows"] == 4
    assert coverage["by_label"] is None


def test_indicators_when_feature_set_v3_without_full_history_then_stops_before_expensive_build(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    monkeypatch.setattr("varta.cli.etl._MODELS_DIR", cli_home / "models")
    _seed_indicators_inputs(cli_home)

    # Act
    result = CliRunner().invoke(app, ["etl", "indicators", "--feature-set-version", "v3"])

    # Assert
    assert result.exit_code == 1
    assert "спочатку виконайте `varta etl history-features`" in result.output
    assert not (cli_home / "data" / "gold" / "indicators_v3.parquet").exists()


def test_labeled_tender_ids_when_unknown_label_then_excludes_it(cli_home: Path) -> None:
    labels_path = cli_home / "data" / "silver" / "audit_labels_v1.parquet"
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"tender_id": ["positive", "negative", "unknown"], "primary_label": [1, 0, None]}).write_parquet(
        labels_path
    )

    assert set(_labeled_tender_ids(get_settings()) or ()) == {"positive", "negative"}
