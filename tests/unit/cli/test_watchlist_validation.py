import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from tests.watchlist_fixtures import THRESHOLDS_CSV, Series, Tender, tid, write_base
from varta.cli.main import app as main_app
from varta.cli.watchlist_validation import ValidationScope, _guard_filled_template, app, default_outputs
from varta.core.exceptions import ManualReviewError
from varta.services.analysis.watchlist_manual_review import review_key_hash

_ROOT = Path(__file__).resolve().parents[3]
_FEATURES = {
    "series_sum_crosses_threshold": 0.0,
    "in_salient_band_1pct": 1.0,
    "buyer_hhi_window": 0.4,
    "buyer_history_support_365d": 10.0,
    "pair_prior_count_365d": 0.0,
}


def _key() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "review_id": [1, 2],
            "tender_id": ["000a", "000b"],
            "group": ["I-1", "control"],
            "rank": [1, None],
            "buyer_id": ["00000001", "00000002"],
        }
    )


def _invoke_review(tmp_path: Path, report: dict[str, object], verdicts: list[str | None]) -> tuple[int, Path]:
    key_path, review_path, report_path = (tmp_path / name for name in ("key.csv", "review.csv", "report.json"))
    _key().write_csv(key_path)
    pl.DataFrame({"review_id": [1, 2], "tender_id": ["000a", "000b"], "verdict": verdicts}).write_csv(review_path)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    result = CliRunner().invoke(
        app, ["review-results", "--review", str(review_path), "--key", str(key_path), "--report", str(report_path)]
    )
    return result.exit_code, report_path


def test_review_results_when_matching_key_then_appended_without_replacing_machine_metrics(tmp_path: Path) -> None:
    # Arrange
    report = {"coverage": {"n": 3}, "manual_review": {"key_sha256": review_key_hash(_key())}}

    # Act
    code, path = _invoke_review(tmp_path, report, ["risk_confirmed", "risk_not_confirmed"])

    # Assert
    assert code == 0
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["coverage"] == {"n": 3}
    assert written["manual_review"]["status"] == "reviewed"
    assert written["manual_review"]["results"]["I-1"]["risk_lower"]["point"] == 1.0
    assert written["manual_review"]["results"]["control"]["risk_lower"]["point"] == 0.0


def test_review_results_when_mismatched_key_then_report_unchanged(tmp_path: Path) -> None:
    # Arrange
    report = {"manual_review": {"key_sha256": "different"}}

    # Act
    code, path = _invoke_review(tmp_path, report, ["risk_confirmed", "risk_confirmed"])

    # Assert
    assert code == 1
    assert json.loads(path.read_text(encoding="utf-8")) == report


def test_review_results_when_review_incomplete_then_report_unchanged(tmp_path: Path) -> None:
    # Arrange
    report = {"manual_review": {"key_sha256": review_key_hash(_key()), "status": "pending_author_review"}}

    # Act
    code, path = _invoke_review(tmp_path, report, ["risk_confirmed", None])

    # Assert
    assert code == 1
    assert json.loads(path.read_text(encoding="utf-8")) == report


def test_outputs_when_scope_given_then_sample_isolated_and_full_blind_beside_scr4_template(tmp_path: Path) -> None:
    # Arrange
    reports, data = tmp_path / "reports", tmp_path / "data"

    # Act
    sample = default_outputs(reports, data, ValidationScope.SAMPLE)
    full = default_outputs(reports, data, ValidationScope.FULL)

    # Assert
    assert sample == (
        reports / "metrics" / "indicator_watchlist_validation_sample.json",
        reports / "tables" / "watchlist_manual_review_sample.csv",
        reports / "tables" / "watchlist_manual_review_sample_key.csv",
    )
    assert full == (
        reports / "metrics" / "indicator_watchlist_validation.json",
        data / "external" / "watchlist_manual_review.csv",
        reports / "tables" / "watchlist_manual_review_key.csv",
    )


def _bundle(cli_home: Path) -> tuple[Path, Path]:
    tenders = [
        Tender(1, day=date(2024, 2, 1), features=_FEATURES),
        Tender(2, buyer="22222222", day=date(2024, 9, 1), value=Decimal("60000.00"), features=_FEATURES),
        Tender(3, buyer="33333333", day=date(2024, 5, 1), value=Decimal("70000.00"), features={}),
    ]
    base = write_base(cli_home / "base", tenders, [Series("S1", date(2024, 9, 1), [2, 20])])
    result = CliRunner().invoke(
        main_app,
        [
            "etl",
            "indicator-watchlist",
            str(base),
            "--output-dir",
            str(cli_home / "products"),
            "--thresholds",
            str(THRESHOLDS_CSV),
            "--memory-limit-mb",
            "256",
        ],
    )
    assert result.exit_code == 0, result.output
    bundle = next((cli_home / "products").glob("watchlist_*"))
    return base, bundle


def _sources(cli_home: Path) -> tuple[Path, Path]:
    monitorings = cli_home / "monitorings.parquet"
    pl.DataFrame(
        {
            "monitoring_id": ["m1"],
            "tender_id": [tid(1)],
            "status": ["completed"],
            "violation_occurred": [True],
            "violation_types": ['["useProceduresNotByLaw"]'],
            "conclusion_published_at": [datetime(2024, 10, 1, tzinfo=UTC)],
            "exclusion_reason": [None],
        },
        schema_overrides={"exclusion_reason": pl.String},
    ).write_parquet(monitorings)
    context = cli_home / "review_context.parquet"
    pl.DataFrame(
        {
            "tender_id": [tid(number) for number in (1, 2, 3)],
            "tender_code": [f"UA-2024-01-01-00000{number}-a" for number in (1, 2, 3)],
            "published_date": [datetime(2024, 1, 1, tzinfo=UTC)] * 3,
            "procurement_method_type": ["reporting"] * 3,
            "cpv5": ["09130"] * 3,
            "award_value": [Decimal("60000.00")] * 3,
            "cause_title": [None] * 3,
        },
        schema_overrides={"cause_title": pl.String, "award_value": pl.Decimal(18, 2)},
    ).write_parquet(context)
    return monitorings, context


def _validate_args(base: Path, bundle: Path, monitorings: Path, context: Path, *extra: str) -> list[str]:
    return [
        "analysis",
        "watchlist",
        "validate",
        "--fact",
        str(base / "fact_tender.parquet"),
        "--context",
        str(bundle / "tender_indicator_context.parquet"),
        "--monitorings",
        str(monitorings),
        "--review-context",
        str(context),
        "--scope",
        "sample",
        "--thresholds",
        str(THRESHOLDS_CSV),
        "--model",
        str(_ROOT / "models" / "scorer_additive_context_support_v2.json"),
        "--mapping",
        str(_ROOT / "config" / "audit_violation_types_v2.csv"),
        "--placeholders",
        str(_ROOT / "data" / "external" / "edrpou_placeholders.csv"),
        "--splitting-sql",
        str(_ROOT / "sql" / "indicators_splitting.sql"),
        "--cases",
        "2",
        "--bootstrap-repeats",
        "20",
        *extra,
    ]


def test_validate_when_sample_bundle_then_sample_report_and_blind_template_written(cli_home: Path) -> None:
    # Arrange
    base, bundle = _bundle(cli_home)
    monitorings, context = _sources(cli_home)

    # Act
    result = CliRunner().invoke(main_app, _validate_args(base, bundle, monitorings, context))

    # Assert
    assert result.exit_code == 0, result.output
    metrics_dir = cli_home / "reports" / "metrics"
    assert not (metrics_dir / "indicator_watchlist_validation.json").exists()
    report = json.loads((metrics_dir / "indicator_watchlist_validation_sample.json").read_text(encoding="utf-8"))
    assert report["scope"] == "sample"
    assert report["research_results_ready"] is False
    assert report["output_rows"] == 3
    assert report["coverage"]["below_model_support"]["n"] == 3
    assert report["monitoring_coverage"]["in_population"] == 1
    assert report["manual_review"]["groups"]["I-1"] + report["manual_review"]["groups"]["control"] == 3
    assert report["bundle"]["mandatory_start"] == "2022-10-19"
    blind = pl.read_csv(cli_home / "reports" / "tables" / "watchlist_manual_review_sample.csv")
    assert {"group", "rank", "level", "buyer_id"}.isdisjoint(blind.columns)


def test_validate_when_fact_is_not_bundle_base_then_exit_one_without_report(cli_home: Path) -> None:
    # Arrange
    base, bundle = _bundle(cli_home)
    monitorings, context = _sources(cli_home)
    other = cli_home / "other_fact.parquet"
    pl.read_parquet(base / "fact_tender.parquet").head(2).write_parquet(other)
    args = _validate_args(base, bundle, monitorings, context)
    args[args.index("--fact") + 1] = str(other)

    # Act
    result = CliRunner().invoke(main_app, args)

    # Assert
    assert result.exit_code == 1
    assert "fact_tender" in result.output
    assert not (cli_home / "reports" / "metrics" / "indicator_watchlist_validation_sample.json").exists()


def test_validate_when_sample_targets_full_report_then_existing_report_unchanged(cli_home: Path) -> None:
    # Arrange
    base, bundle = _bundle(cli_home)
    monitorings, context = _sources(cli_home)
    report = cli_home / "reports" / "metrics" / "indicator_watchlist_validation.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    original = '{"scope": "full"}\n'
    report.write_text(original, encoding="utf-8")

    # Act
    result = CliRunner().invoke(main_app, _validate_args(base, bundle, monitorings, context, "--report", str(report)))

    # Assert
    assert result.exit_code == 1
    assert report.read_text(encoding="utf-8") == original


def test_validate_when_thresholds_differ_from_bundle_then_outputs_unchanged(cli_home: Path) -> None:
    # Arrange
    base, bundle = _bundle(cli_home)
    monitorings, context = _sources(cli_home)
    thresholds = cli_home / "other_thresholds.csv"
    thresholds.write_bytes(THRESHOLDS_CSV.read_bytes().replace(b",100000,", b",110000,"))
    report = cli_home / "existing_sample.json"
    blind = cli_home / "existing_blind.csv"
    key = cli_home / "existing_key.csv"
    original = '{"scope": "sample"}\n'
    report.write_text(original, encoding="utf-8")
    args = _validate_args(
        base, bundle, monitorings, context, "--report", str(report), "--blind", str(blind), "--key", str(key)
    )
    args[args.index("--thresholds") + 1] = str(thresholds)

    # Act
    result = CliRunner().invoke(main_app, args)

    # Assert
    assert result.exit_code == 1
    assert "довідник порогів" in result.output
    assert report.read_text(encoding="utf-8") == original
    assert not blind.exists()
    assert not key.exists()


def test_validate_when_context_differs_from_bundle_then_outputs_unchanged(cli_home: Path) -> None:
    # Arrange
    base, bundle = _bundle(cli_home)
    monitorings, context = _sources(cli_home)
    other = bundle / "other_context.parquet"
    pl.read_parquet(bundle / "tender_indicator_context.parquet").with_columns(
        pl.lit("unknown").alias("i3_state")
    ).write_parquet(other)
    report = cli_home / "existing_sample.json"
    blind = cli_home / "existing_blind.csv"
    key = cli_home / "existing_key.csv"
    original = '{"scope": "sample"}\n'
    report.write_text(original, encoding="utf-8")
    args = _validate_args(
        base, bundle, monitorings, context, "--report", str(report), "--blind", str(blind), "--key", str(key)
    )
    args[args.index("--context") + 1] = str(other)

    # Act
    result = CliRunner().invoke(main_app, args)

    # Assert
    assert result.exit_code == 1
    assert "контекст" in result.output
    assert report.read_text(encoding="utf-8") == original
    assert not blind.exists()
    assert not key.exists()


@pytest.mark.parametrize("field", ["verdict", "reviewer", "reviewed_at", "note"])
def test_guard_when_any_author_field_started_then_refuses_overwrite(tmp_path: Path, field: str) -> None:
    # Arrange
    blind = tmp_path / "blind.csv"
    row = dict.fromkeys(("verdict", "reviewer", "reviewed_at", "note"), None)
    row[field] = "Перевірку розпочато"
    pl.DataFrame([row], schema=dict.fromkeys(row, pl.String)).write_csv(blind)
    original = blind.read_bytes()

    # Act, Assert
    with pytest.raises(ManualReviewError, match="перезаписати"):
        _guard_filled_template(blind)
    assert blind.read_bytes() == original
