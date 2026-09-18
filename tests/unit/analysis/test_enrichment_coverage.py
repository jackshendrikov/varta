import json
from datetime import date

import polars as pl
import pytest

from varta.services.analysis.enrichment_coverage import write_enrichment_coverage


def _silver(path, *, dates=None, enriched=None):
    pl.DataFrame(
        {
            "id": ["positive-secret", "negative-secret", "active-secret", "excluded-secret"],
            "segment": ["A", "A", "A", "B"],
            "regime_date": dates or [date(2024, 12, 31), date(2025, 1, 1), date(2025, 2, 1), date(2023, 1, 1)],
            "enriched": enriched or [True, False, True, False],
            "supplier_region": ["region", None, None, None],
            "threshold_applied_kop": [100, None, None, None],
            "threshold_applicable": [True, True, False, None],
        }
    ).write_parquet(path)


def _monitoring(path):
    pl.DataFrame(
        {
            "tender_id": ["positive-secret"] * 3
            + ["negative-secret"] * 2
            + ["active-secret"] * 2
            + ["excluded-secret"],
            "status": ["addressed", "active", "declined", "declined", "closed", "active", "declined", "completed"],
        }
    ).write_parquet(path)


def _run(tmp_path, previous=None, monitoring=True):
    return write_enrichment_coverage(
        tmp_path / "silver.parquet",
        tmp_path / "monitoring.parquet" if monitoring else None,
        previous,
        tmp_path / "reports",
        train_start=date(2022, 10, 19),
        train_end=date(2024, 12, 31),
        test_year=2025,
    )


def test_coverage_label_policy_and_missing_reasons(tmp_path):
    _silver(tmp_path / "silver.parquet")
    _monitoring(tmp_path / "monitoring.parquet")
    report = _run(tmp_path)
    assert report["summary"]["overall"]["rows"] == 4
    assert report["summary"]["segment_A"]["rows"] == 3
    assert report["summary"]["segment_A"]["enriched_rows"] == 2
    fields = report["summary"]["segment_A"]["fields"]
    assert fields["supplier_region"]["missing_reasons"] == {"no_enrichment": 1, "not_observed": 1, "inapplicable": 0}
    assert fields["threshold_applied_kop"]["missing_reasons"] == {
        "no_enrichment": 1,
        "not_observed": 0,
        "inapplicable": 1,
    }
    groups = [r for r in report["groups"] if r["scope"] == "segment_A"]
    assert {(r["window"], r["label_group"], r["rows"]) for r in groups} == {
        ("train", "positive", 1),
        ("test", "negative", 1),
        ("test", "unlabeled", 1),
    }
    assert report["no_history"]["assessed"] is False
    assert "contract_date_signed" in report["unavailable_columns"]
    for path in (tmp_path / "reports").iterdir():
        assert "secret" not in path.read_text(encoding="utf-8")
    assert json.loads((tmp_path / "reports/enrichment_coverage.json").read_text(encoding="utf-8")) == report


def test_date_boundary_attrition_and_lost_enrichment(tmp_path):
    _silver(tmp_path / "silver.parquet")
    _monitoring(tmp_path / "monitoring.parquet")
    previous = tmp_path / "previous.parquet"
    _silver(
        previous,
        dates=[date(2025, 1, 1), date(2024, 12, 31), date(2025, 2, 1), date(2023, 1, 1)],
        enriched=[True, True, True, False],
    )
    attrition = _run(tmp_path, previous)["cohort_attrition"]
    assert attrition["summary"]["date_changed_rows"] == 2
    assert attrition["summary"]["lost_enrichment_rows"] == 1
    assert attrition["summary"]["retained_enrichment_rows"] == 1
    assert attrition["segment_A_windows"]["train"] == {
        "previous_rows": 1,
        "current_rows": 1,
        "retained_rows": 0,
        "left_rows": 1,
        "entered_rows": 1,
    }
    assert attrition["segment_A_windows"]["test"]["left_rows"] == 1


def test_missing_monitoring_is_not_negative_evidence(tmp_path):
    _silver(tmp_path / "silver.parquet")
    report = _run(tmp_path, monitoring=False)
    assert report["labels_assessed"] is False
    assert report["cohort_attrition"]["assessed"] is False
    assert all(row["label_group"] == "unlabeled" for row in report["groups"])


def test_empty_population_has_no_division_by_zero(tmp_path):
    _silver(tmp_path / "silver.parquet")
    path = tmp_path / "silver.parquet"
    pl.read_parquet(path).head(0).write_parquet(path)
    report = _run(tmp_path, monitoring=False)
    assert report["summary"]["overall"]["rows"] == 0
    assert report["summary"]["overall"]["enriched_share"] is None
    assert report["groups"] == []


def test_attrition_reports_added_removed_labeled_rows(tmp_path):
    _silver(tmp_path / "silver.parquet")
    _monitoring(tmp_path / "monitoring.parquet")
    previous = tmp_path / "previous.parquet"
    _silver(previous)
    old = pl.read_parquet(previous)
    old.filter(pl.col("id") != "negative-secret").write_parquet(previous)
    current = tmp_path / "silver.parquet"
    old.filter(pl.col("id") != "positive-secret").write_parquet(current)
    summary = _run(tmp_path, previous)["cohort_attrition"]["summary"]
    assert summary["previous_labeled_rows"] == 1
    assert summary["current_labeled_rows"] == 1
    assert summary["added_rows"] == 1
    assert summary["removed_rows"] == 1
    assert summary["lost_enrichment_rows"] == 1
    assert summary["date_changed_rows"] == 0


def test_overlapping_train_and_test_windows_rejected(tmp_path):
    with pytest.raises(ValueError, match="перетинатися"):
        write_enrichment_coverage(
            tmp_path / "unused.parquet",
            None,
            None,
            tmp_path / "reports",
            train_start=date(2024, 1, 1),
            train_end=date(2025, 1, 1),
            test_year=2025,
        )
