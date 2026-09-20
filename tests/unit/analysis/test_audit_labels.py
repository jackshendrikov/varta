import asyncio
import json
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis.audit_labels import binary_labels_from_audit, build_audit_labels
from varta.services.prozorro.audit_client import collect_monitoring_conclusions, parse_monitoring_conclusion

_ROOT = Path(__file__).resolve().parents[3]
_MAPPING = _ROOT / "config" / "audit_violation_types_v1.csv"
_FIXTURES = _ROOT / "tests" / "fixtures" / "monitorings"


def _at(day: int) -> datetime:
    return datetime(2026, 8, day, 12, 0, tzinfo=UTC)


def _details(path: Path) -> None:
    pl.DataFrame(
        {
            "monitoring_id": ["m1", "m2", "m3", "m4", "m5", "m6"],
            "tender_id": ["t1", "t1", "t2", "t3", "t4", "t5"],
            "status": ["addressed", "declined", "closed", "active", "completed", "addressed"],
            "violation_occurred": [True, False, False, None, True, True],
            "violation_types": [["corruptionAwarded"], [], [], [], ["other"], ["futureUnmappedCode"]],
            "conclusion_published_at": [_at(3), _at(4), _at(5), None, _at(6), _at(7)],
            "exclusion_reason": [None, None, None, "missing_conclusion", None, None],
        },
        schema={
            "monitoring_id": pl.String,
            "tender_id": pl.String,
            "status": pl.String,
            "violation_occurred": pl.Boolean,
            "violation_types": pl.List(pl.String),
            "conclusion_published_at": pl.Datetime("us", "UTC"),
            "exclusion_reason": pl.String,
        },
    ).write_parquet(path)


def test_parse_conclusion_when_fixture_has_real_list_violation_type_then_preserves_it() -> None:
    body = json.loads((_FIXTURES / "completed_190d3ee69a804abfb2a92c3481809c68.json").read_text(encoding="utf-8"))

    parsed = parse_monitoring_conclusion(body, observed_at=_at(28))

    assert parsed.violation_occurred is True
    assert parsed.violation_types == ("other",)
    assert parsed.conclusion_published_at == datetime(2026, 8, 13, 13, 40, 54, 394656, tzinfo=UTC)
    assert parsed.exclusion_reason is None


def test_parse_conclusion_when_positive_has_no_type_then_marks_outcome_unknown() -> None:
    parsed = parse_monitoring_conclusion(
        {
            "id": "m1",
            "tender_id": "t1",
            "status": "completed",
            "conclusion": {"violationOccurred": True, "datePublished": "2026-08-01T12:00:00+00:00"},
        },
        observed_at=_at(2),
    )

    assert parsed.violation_occurred is None
    assert parsed.exclusion_reason == "positive_without_violation_type"


def test_build_labels_when_conflicts_unknowns_and_secondary_types_then_policies_are_explicit(tmp_path: Path) -> None:
    details = tmp_path / "details.parquet"
    labels_path = tmp_path / "audit_labels_v1.parquet"
    audit_path = tmp_path / "label_audit.json"
    sensitivity_path = tmp_path / "label_sensitivity.json"
    _details(details)

    result = build_audit_labels(details, _MAPPING, labels_path, audit_path, sensitivity_path)
    labels = pl.read_parquet(labels_path).sort("tender_id")
    by_tender = {row["tender_id"]: row for row in labels.iter_rows(named=True)}

    assert by_tender["t1"]["primary_label"] == 1
    assert by_tender["t1"]["unanimous_label"] is None
    assert by_tender["t1"]["outcome_conflict"] is True
    assert by_tender["t1"]["secondary_label"] == 1
    assert by_tender["t2"]["primary_label"] == 0
    assert by_tender["t2"]["status_compat_label"] is None  # closed є лише sensitivity старої policy
    assert by_tender["t2"]["status_terminal_label"] == 0
    assert by_tender["t3"]["primary_label"] is None
    assert by_tender["t4"]["primary_label"] == 1  # completed визначає conclusion, а не status
    assert by_tender["t4"]["secondary_label"] is None  # `other` виключено з вузького subtype target
    assert by_tender["t5"]["primary_label"] == 1
    assert by_tender["t5"]["unknown_violation_types"] == ["futureUnmappedCode"]
    assert result.audit["outcome_conflicts"] == 1
    assert result.sensitivity["policies"]["primary_label"] == {"positive": 3, "negative": 1, "unknown": 1}
    assert result.sensitivity["policies"]["status_terminal_label"] == {"positive": 3, "negative": 1, "unknown": 1}


def test_build_labels_when_resolved_outcome_has_no_date_then_keeps_it_unknown(tmp_path: Path) -> None:
    details = tmp_path / "details.parquet"
    _details(details)
    frame = pl.read_parquet(details).with_columns(
        pl.when(pl.col("monitoring_id") == "m5")
        .then(pl.lit(None, dtype=pl.Datetime("us", "UTC")))
        .otherwise(pl.col("conclusion_published_at"))
        .alias("conclusion_published_at")
    )
    frame.write_parquet(details)

    build_audit_labels(
        details, _MAPPING, tmp_path / "labels.parquet", tmp_path / "audit.json", tmp_path / "sensitivity.json"
    )
    labels = pl.read_parquet(tmp_path / "labels.parquet")
    row = labels.filter(pl.col("tender_id") == "t4").row(0, named=True)

    assert row["primary_label"] is None
    assert row["unknown_count"] == 1


def test_binary_labels_when_cutoff_precedes_publication_then_excludes_future_label(tmp_path: Path) -> None:
    details = tmp_path / "details.parquet"
    labels_path = tmp_path / "audit_labels_v1.parquet"
    _details(details)
    build_audit_labels(details, _MAPPING, labels_path, tmp_path / "audit.json", tmp_path / "sensitivity.json")

    labels = pl.read_parquet(labels_path)

    assert binary_labels_from_audit(labels, available_by=_at(4)) == {"t1": 1}
    assert binary_labels_from_audit(labels, available_by=_at(8)) == {"t1": 1, "t2": 0, "t4": 1, "t5": 1}


def test_build_labels_when_cohort_provided_then_reports_primary_attrition_by_year(tmp_path: Path) -> None:
    details = tmp_path / "details.parquet"
    cohort = tmp_path / "silver.parquet"
    _details(details)
    pl.DataFrame(
        {
            "id": ["t1", "t2", "t3", "t4", "t5"],
            "regime_date": [date(2024, 1, 1), date(2024, 2, 1), date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1)],
        }
    ).write_parquet(cohort)

    result = build_audit_labels(
        details,
        _MAPPING,
        tmp_path / "labels.parquet",
        tmp_path / "audit.json",
        tmp_path / "sensitivity.json",
        cohort_path=cohort,
    )

    assert result.audit["primary_label_by_year"] == {
        "2024": {"positive": 1, "negative": 1, "unknown": 0},
        "2025": {"positive": 2, "negative": 0, "unknown": 1},
    }


def test_collect_conclusions_when_request_fails_then_preserves_tender_as_unknown(tmp_path: Path) -> None:
    class FailingClient:
        async def get_monitoring(self, _monitoring_id: str) -> dict[str, object]:
            raise SchemaError("synthetic failure")

    index = tmp_path / "index.parquet"
    cohort = tmp_path / "silver.parquet"
    pl.DataFrame({"monitoring_id": ["m1"], "tender_id": ["t1"], "status": ["active"]}).write_parquet(index)
    pl.DataFrame({"id": ["t1"], "segment": ["A"]}).write_parquet(cohort)

    result = asyncio.run(
        collect_monitoring_conclusions(  # type: ignore[arg-type]
            FailingClient(), index, cohort, tmp_path / "cache", tmp_path / "details.parquet", concurrency=1
        )
    )
    row = pl.read_parquet(tmp_path / "details.parquet").row(0, named=True)

    assert result == {"selected": 1, "fetched": 0, "cached": 0, "failed": 1, "written": 1}
    assert row["tender_id"] == "t1"
    assert row["status"] == "active"
    assert row["violation_occurred"] is None
    assert row["exclusion_reason"] == "fetch_or_parse_failed"


def test_collect_conclusions_when_response_ids_mismatch_then_preserves_indexed_tender_as_unknown(
    tmp_path: Path,
) -> None:
    class MismatchingClient:
        async def get_monitoring(self, _monitoring_id: str) -> dict[str, object]:
            return {
                "id": "wrong-monitoring",
                "tender_id": "wrong-tender",
                "status": "completed",
                "conclusion": {
                    "violationOccurred": True,
                    "violationType": ["other"],
                    "datePublished": "2026-08-01T12:00:00+00:00",
                },
            }

    index = tmp_path / "index.parquet"
    cohort = tmp_path / "silver.parquet"
    pl.DataFrame({"monitoring_id": ["m1"], "tender_id": ["t1"], "status": ["active"]}).write_parquet(index)
    pl.DataFrame({"id": ["t1"], "segment": ["A"]}).write_parquet(cohort)

    result = asyncio.run(
        collect_monitoring_conclusions(  # type: ignore[arg-type]
            MismatchingClient(), index, cohort, tmp_path / "cache", tmp_path / "details.parquet", concurrency=1
        )
    )
    row = pl.read_parquet(tmp_path / "details.parquet").row(0, named=True)

    assert result["failed"] == 1
    assert row["monitoring_id"] == "m1"
    assert row["tender_id"] == "t1"
    assert row["violation_occurred"] is None


def test_build_labels_when_collection_metrics_provided_then_persists_them(tmp_path: Path) -> None:
    details = tmp_path / "details.parquet"
    audit_path = tmp_path / "audit.json"
    _details(details)
    collection = {"selected": 6, "fetched": 0, "cached": 6, "failed": 0, "written": 6}

    result = build_audit_labels(
        details,
        _MAPPING,
        tmp_path / "labels.parquet",
        audit_path,
        tmp_path / "sensitivity.json",
        collection_metrics=collection,
    )

    assert result.audit["collection"] == collection
    assert json.loads(audit_path.read_text(encoding="utf-8"))["collection"] == collection
