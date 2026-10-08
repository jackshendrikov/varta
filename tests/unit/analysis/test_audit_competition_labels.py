import csv
import hashlib
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.services.analysis.audit_labels import (
    CompetitionViolationTypes,
    build_audit_labels,
    build_competition_labels,
    load_competition_violation_types,
    load_violation_type_mapping,
    violation_type_mention_report,
)

_ROOT = Path(__file__).resolve().parents[3]
_MAPPING_V1 = _ROOT / "config" / "audit_violation_types_v1.csv"
_MAPPING_V2 = _ROOT / "config" / "audit_violation_types_v2.csv"
_MAPPING_V1_SHA256 = "9bfdde7cc717485d36c17c6da7dd23555488157a5ad34782e01733fa16432ef3"

_DETAIL_SCHEMA = {
    "monitoring_id": pl.String,
    "tender_id": pl.String,
    "status": pl.String,
    "violation_occurred": pl.Boolean,
    "violation_types": pl.List(pl.String),
    "conclusion_published_at": pl.Datetime("us", "UTC"),
    "exclusion_reason": pl.String,
}

# Синтетична класифікація з реальними назвами кодів, незалежна від вмісту CSV.
_TYPES = CompetitionViolationTypes(
    known=frozenset({"useProceduresNotByLaw", "corruptionAwarded", "corruptionChanges", "other"}),
    core=frozenset({"useProceduresNotByLaw"}),
    extended=frozenset({"useProceduresNotByLaw", "corruptionAwarded"}),
)

_V2_HEADER = "violation_type,procurement_relevant,competition_core,competition_extended,note\n"

Monitoring = tuple[str, bool | None, list[str], int | None]


def _at(day: int) -> datetime:
    return datetime(2026, 8, day, 12, 0, tzinfo=UTC)


def _details(monitorings: list[Monitoring]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "monitoring_id": [f"m{index}" for index in range(len(monitorings))],
            "tender_id": [tender_id for tender_id, _, _, _ in monitorings],
            "status": ["completed" for _ in monitorings],
            "violation_occurred": [occurred for _, occurred, _, _ in monitorings],
            "violation_types": [types for _, _, types, _ in monitorings],
            "conclusion_published_at": [None if day is None else _at(day) for _, _, _, day in monitorings],
            "exclusion_reason": [None for _ in monitorings],
        },
        schema=_DETAIL_SCHEMA,
    )


def _tender(labels: pl.DataFrame, tender_id: str) -> dict[str, object]:
    return labels.filter(pl.col("tender_id") == tender_id).row(0, named=True)


def _report_details() -> pl.DataFrame:
    return _details(
        [
            ("t1", True, ["useProceduresNotByLaw", "corruptionAwarded"], 3),
            ("t2", True, ["corruptionAwarded"], 4),
            ("t3", True, ["useProceduresNotByLaw"], None),
            ("t4", False, [], 5),
            ("t5", True, ["other"], 6),
        ]
    ).with_columns(pl.Series("year", [2023, 2024, 2024, 2023, 2024]), pl.Series("segment", ["A", "A", "B", "B", "A"]))


def test_v1_mapping_when_hashed_then_matches_frozen_sha256() -> None:
    content = _MAPPING_V1.read_bytes()

    digest = hashlib.sha256(content).hexdigest()

    assert digest == _MAPPING_V1_SHA256


def test_v2_mapping_when_read_then_has_expected_columns() -> None:
    with _MAPPING_V2.open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))

    assert header == ["violation_type", "procurement_relevant", "competition_core", "competition_extended", "note"]


def test_v2_mapping_when_loaded_then_contains_exactly_known_codes() -> None:
    types = load_competition_violation_types(_MAPPING_V2)

    assert types.known == {
        "administrativePenalties",
        "contractsWithoutProcurement",
        "corruptionAwarded",
        "corruptionBidSecurity",
        "corruptionBiddingDocuments",
        "corruptionCancelled",
        "corruptionChanges",
        "corruptionConsideration",
        "corruptionContracting",
        "corruptionDescription",
        "corruptionFailureDocuments",
        "corruptionProcurementMethodType",
        "corruptionPublicDisclosure",
        "corruptionUntimely",
        "deadlineForThePublicationDocumentation",
        "documentsForm",
        "inaccuratePersonalData",
        "notComplyDecisionACU",
        "rejectionOfBidsNotByLaw",
        "servicesWithoutProcurementProcedure",
        "useProceduresNotByLaw",
        "other",
    }
    assert len(types.known) == 22


def test_v2_mapping_when_loaded_then_competition_sets_match_decision() -> None:
    types = load_competition_violation_types(_MAPPING_V2)

    assert types.core == {
        "corruptionProcurementMethodType",
        "useProceduresNotByLaw",
        "servicesWithoutProcurementProcedure",
        "contractsWithoutProcurement",
    }
    assert types.extended == {
        "corruptionProcurementMethodType",
        "useProceduresNotByLaw",
        "servicesWithoutProcurementProcedure",
        "contractsWithoutProcurement",
        "rejectionOfBidsNotByLaw",
        "corruptionAwarded",
        "corruptionBiddingDocuments",
        "corruptionDescription",
    }


def test_v2_mapping_when_loaded_then_core_is_subset_of_extended() -> None:
    types = load_competition_violation_types(_MAPPING_V2)

    outside_extended = types.core - types.extended

    assert outside_extended == frozenset()


def test_v2_mapping_when_read_by_v1_loader_then_v1_codes_keep_procurement_relevance() -> None:
    v1 = load_violation_type_mapping(_MAPPING_V1)

    v2 = load_violation_type_mapping(_MAPPING_V2)

    assert {code: v2[code] for code in v1} == v1


def test_v2_mapping_when_new_codes_read_then_relevance_follows_name_or_marked_for_review() -> None:
    with _MAPPING_V2.open(encoding="utf-8", newline="") as handle:
        rows = {row["violation_type"]: row for row in csv.DictReader(handle)}

    relevance = load_violation_type_mapping(_MAPPING_V2)

    assert relevance["corruptionProcurementMethodType"] is True
    assert relevance["corruptionCancelled"] is True
    assert relevance["documentsForm"] is False
    assert rows["documentsForm"]["note"] == "потребує звірки з довідником"


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(_V2_HEADER + "x,true,true,false,n\n", id="core_without_extended"),
        pytest.param(_V2_HEADER + "x,true,yes,true,n\n", id="invalid_flag"),
        pytest.param(_V2_HEADER + "x,true,false,false,n\nx,true,false,false,n\n", id="duplicate_code"),
        pytest.param(_V2_HEADER + ",true,false,false,n\n", id="empty_code"),
        pytest.param(
            "violation_type,procurement_relevant,competition_core,note\nx,true,false,n\n", id="missing_column"
        ),
        pytest.param(_V2_HEADER, id="no_rows"),
    ],
)
def test_load_competition_types_when_csv_malformed_then_raises_schema_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "mapping.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(SchemaError):
        load_competition_violation_types(path)


def test_load_competition_types_when_file_missing_then_raises_schema_error(tmp_path: Path) -> None:
    path = tmp_path / "absent.csv"

    with pytest.raises(SchemaError):
        load_competition_violation_types(path)


@pytest.mark.parametrize(
    ("code", "core", "extended"),
    [
        pytest.param("useProceduresNotByLaw", True, True, id="core"),
        pytest.param("corruptionAwarded", False, True, id="extended_only"),
        pytest.param("corruptionChanges", False, False, id="neither"),
    ],
)
def test_competition_labels_when_single_confirmed_violation_then_flags_follow_code_set(
    code: str, core: bool, extended: bool
) -> None:
    details = _details([("t1", True, [code], 3)])

    labels = build_competition_labels(details, _TYPES)

    assert labels.select("tender_id", "competition_core", "competition_extended").rows() == [("t1", core, extended)]


def test_competition_labels_when_monitoring_has_several_types_then_any_set_code_marks_tender() -> None:
    details = _details([("t1", True, ["other", "corruptionAwarded", "useProceduresNotByLaw"], 3)])

    row = _tender(build_competition_labels(details, _TYPES), "t1")

    assert row["competition_core"] is True
    assert row["competition_extended"] is True
    assert row["unknown_violation_types"] == []


def test_competition_labels_when_several_tenders_then_one_sorted_row_per_tender() -> None:
    details = _details(
        [
            ("t2", True, ["corruptionAwarded"], 4),
            ("t1", True, ["useProceduresNotByLaw"], 3),
            ("t2", True, ["corruptionChanges"], 5),
        ]
    )

    labels = build_competition_labels(details, _TYPES)

    assert labels.select("tender_id", "competition_core", "competition_extended").rows() == [
        ("t1", True, True),
        ("t2", False, True),
    ]


def test_competition_labels_when_core_published_after_other_violation_then_available_at_core_publication() -> None:
    details = _details([("t1", True, ["corruptionChanges"], 3), ("t1", True, ["useProceduresNotByLaw"], 12)])

    row = _tender(build_competition_labels(details, _TYPES), "t1")

    assert row["competition_core"] is True
    assert row["competition_core_available_at"] == _at(12)
    assert row["competition_extended_available_at"] == _at(12)


def test_competition_labels_when_extended_published_before_core_then_extended_available_earlier() -> None:
    details = _details([("t1", True, ["corruptionAwarded"], 4), ("t1", True, ["useProceduresNotByLaw"], 9)])

    row = _tender(build_competition_labels(details, _TYPES), "t1")

    assert row["competition_core_available_at"] == _at(9)
    assert row["competition_extended_available_at"] == _at(4)


def test_competition_labels_when_explicit_no_violation_then_false_at_publication() -> None:
    details = _details([("t1", False, [], 7)])

    row = _tender(build_competition_labels(details, _TYPES), "t1")

    assert row["competition_core"] is False
    assert row["competition_extended"] is False
    assert row["competition_core_available_at"] == _at(7)


def test_competition_labels_when_non_set_violation_and_later_no_violation_then_false_at_last_conclusion() -> None:
    details = _details([("t1", True, ["corruptionChanges"], 3), ("t1", False, [], 11)])

    row = _tender(build_competition_labels(details, _TYPES), "t1")

    assert row["competition_core"] is False
    assert row["competition_core_available_at"] == _at(11)


def test_competition_labels_when_core_conclusion_unpublished_then_not_positive() -> None:
    details = _details([("t1", True, ["useProceduresNotByLaw"], None)])

    row = _tender(build_competition_labels(details, _TYPES), "t1")

    assert row["competition_core"] is None
    assert row["competition_extended"] is None
    assert row["competition_core_available_at"] is None


def test_competition_labels_when_other_published_and_core_unpublished_then_core_unresolved() -> None:
    details = _details([("t1", True, ["corruptionChanges"], 3), ("t1", True, ["useProceduresNotByLaw"], None)])

    row = _tender(build_competition_labels(details, _TYPES), "t1")

    assert row["competition_core"] is None
    assert row["competition_extended"] is None


def test_competition_labels_when_only_unknown_code_then_unresolved_and_reported() -> None:
    details = _details([("t1", True, ["futureUnmappedCode"], 3)])

    row = _tender(build_competition_labels(details, _TYPES), "t1")

    assert row["competition_core"] is None
    assert row["competition_extended"] is None
    assert row["unknown_violation_types"] == ["futureUnmappedCode"]


def test_competition_labels_when_unknown_code_with_core_then_core_positive_and_reported() -> None:
    details = _details([("t1", True, ["futureUnmappedCode", "useProceduresNotByLaw"], 3)])

    row = _tender(build_competition_labels(details, _TYPES), "t1")

    assert row["competition_core"] is True
    assert row["unknown_violation_types"] == ["futureUnmappedCode"]


def test_competition_labels_when_detail_column_missing_then_raises_schema_error() -> None:
    details = _details([("t1", True, ["useProceduresNotByLaw"], 3)]).drop("conclusion_published_at")

    with pytest.raises(SchemaError):
        build_competition_labels(details, _TYPES)


def test_build_audit_labels_when_run_with_v1_mapping_then_output_fields_unchanged(tmp_path: Path) -> None:
    details_path = tmp_path / "details.parquet"
    _details([("t1", True, ["useProceduresNotByLaw"], 3)]).write_parquet(details_path)

    result = build_audit_labels(
        details_path, _MAPPING_V1, tmp_path / "labels.parquet", tmp_path / "audit.json", tmp_path / "sensitivity.json"
    )
    labels = pl.read_parquet(tmp_path / "labels.parquet")

    assert labels.columns == [
        "tender_id",
        "primary_label",
        "secondary_label",
        "unanimous_label",
        "status_compat_label",
        "status_terminal_label",
        "label_available_at",
        "label_policy_version",
        "label_reason",
        "monitoring_count",
        "positive_count",
        "negative_count",
        "unknown_count",
        "outcome_conflict",
        "violation_types",
        "unknown_violation_types",
    ]
    assert sorted(result.audit) == [
        "availability_field",
        "collection",
        "exclusion_reason_counts",
        "interpretation",
        "label_parquet",
        "mapping",
        "n_monitorings",
        "n_tenders",
        "outcome_conflicts",
        "outcome_counts",
        "policy_version",
        "primary_label_by_year",
        "schema_version",
        "status_counts",
        "unknown_violation_types",
        "violation_type_counts",
    ]
    assert labels.row(0, named=True)["secondary_label"] == 1


def test_mention_report_when_details_given_then_counts_each_code_and_set_monitorings() -> None:
    details = _report_details()

    report = violation_type_mention_report(details, _TYPES)

    assert report["overall"] == {
        "monitorings": 5,
        "confirmed_monitorings": 3,
        "mentions": {"corruptionAwarded": 2, "other": 1, "useProceduresNotByLaw": 2},
        "confirmed_mentions": {"corruptionAwarded": 2, "other": 1, "useProceduresNotByLaw": 1},
        "core_monitorings": 1,
        "extended_monitorings": 2,
    }


def test_mention_report_when_year_column_present_then_splits_by_year() -> None:
    details = _report_details()

    report = violation_type_mention_report(details, _TYPES)

    assert report["by_year"] == {
        "2023": {
            "monitorings": 2,
            "confirmed_monitorings": 1,
            "mentions": {"corruptionAwarded": 1, "useProceduresNotByLaw": 1},
            "confirmed_mentions": {"corruptionAwarded": 1, "useProceduresNotByLaw": 1},
            "core_monitorings": 1,
            "extended_monitorings": 1,
        },
        "2024": {
            "monitorings": 3,
            "confirmed_monitorings": 2,
            "mentions": {"corruptionAwarded": 1, "other": 1, "useProceduresNotByLaw": 1},
            "confirmed_mentions": {"corruptionAwarded": 1, "other": 1},
            "core_monitorings": 0,
            "extended_monitorings": 1,
        },
    }


def test_mention_report_when_segment_and_year_present_then_splits_by_segment_and_within_segment_by_year() -> None:
    details = _report_details()

    report = violation_type_mention_report(details, _TYPES)

    assert report["by_segment"]["A"]["confirmed_mentions"] == {
        "corruptionAwarded": 2,
        "other": 1,
        "useProceduresNotByLaw": 1,
    }
    assert report["by_segment"]["B"]["confirmed_monitorings"] == 0
    assert report["by_segment_year"]["A"]["2024"]["confirmed_mentions"] == {"corruptionAwarded": 1, "other": 1}
    assert report["by_segment_year"]["B"]["2024"]["mentions"] == {"useProceduresNotByLaw": 1}


def test_mention_report_when_unknown_code_present_then_listed_not_dropped() -> None:
    details = _details([("t1", True, ["futureUnmappedCode", "useProceduresNotByLaw"], 3)])

    report = violation_type_mention_report(details, _TYPES)

    assert report["unknown_violation_types"] == ["futureUnmappedCode"]
    assert report["overall"]["confirmed_mentions"] == {"futureUnmappedCode": 1, "useProceduresNotByLaw": 1}


def test_mention_report_when_no_year_or_segment_columns_then_only_overall() -> None:
    details = _details([("t1", True, ["useProceduresNotByLaw"], 3)])

    report = violation_type_mention_report(details, _TYPES)

    assert sorted(report) == ["overall", "unknown_violation_types"]


def test_mention_report_when_year_missing_for_row_then_groups_as_unmatched() -> None:
    details = _details([("t1", True, ["useProceduresNotByLaw"], 3)]).with_columns(
        pl.Series("year", [None], dtype=pl.Int32)
    )

    report = violation_type_mention_report(details, _TYPES)

    assert list(report["by_year"]) == ["unmatched"]


def test_mention_report_when_types_are_null_then_monitoring_counted_without_mentions() -> None:
    details = _details([("t1", None, [], None)]).with_columns(
        pl.lit(None, dtype=pl.List(pl.String)).alias("violation_types")
    )

    report = violation_type_mention_report(details, _TYPES)

    assert report["overall"] == {
        "monitorings": 1,
        "confirmed_monitorings": 0,
        "mentions": {},
        "confirmed_mentions": {},
        "core_monitorings": 0,
        "extended_monitorings": 0,
    }


def test_mention_report_when_types_column_missing_then_raises_schema_error() -> None:
    details = _details([("t1", True, ["useProceduresNotByLaw"], 3)]).drop("violation_types")

    with pytest.raises(SchemaError):
        violation_type_mention_report(details, _TYPES)
