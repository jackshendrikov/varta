import json
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from tests.unit.analysis.tables import (
    API_SCHEMA,
    FRAME_ROW,
    FRAME_SCHEMA,
    ITEMS_SCHEMA,
    KYIV,
    api_table,
    cpv_map_table,
    frame_table,
    items_table,
)
from varta.core.exceptions import SchemaError
from varta.core.money import parse_amount
from varta.services.analysis.verification import (
    AgreementClass,
    CategoryOrigin,
    VerificationReport,
    render_latex,
    render_markdown,
    wilson_interval,
)
from varta.services.analysis.verification import compare as _raw_compare
from varta.services.prozorro.parser import parse_tender

_KYIV = KYIV
_FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
# Дата постанови № 1178 у тестах фіксована; у проді її бере CLI з thresholds.csv
_DECREE_START = date(2022, 10, 19)


def compare(
    frame: pl.DataFrame,
    api: pl.DataFrame,
    items: pl.DataFrame,
    cpv_map: pl.DataFrame,
    decree1178_start: date = _DECREE_START,
) -> VerificationReport:
    """Обгортка verification.compare з фіксованою датою розкриття для тестів."""
    return _raw_compare(frame, api, items, cpv_map, decree1178_start)


# Процедури, у яких датасет відніс до 2022 року записи з tenderID UA-2021-*
_SHIFTED_IDS = (
    "257042ddb46444839acae83c18fc2193",
    "ab427896977e4ec889cd3ceaede865eb",
    "f7511fbf7bb44e659e65dd98382d14f3",
    "f0280485d9cc400a899c15ae5a4f4c3c",
    "4c7381a0c00b4fbd940bcdd0f1d15077",
    "1c0c072d362548d99d5275cb1f67cbce",
)

_frame = frame_table
_api = api_table
_items = items_table
_cpv_map = cpv_map_table


def _class_of(report: VerificationReport, field: str, tender_id: str | None = None) -> str:
    """Клас звірки поля для єдиної процедури звіту."""
    agreement = next(item for item in report.fields if item.field == field)
    counts = {name: value for name, value in agreement.counts.items() if value}
    assert len(counts) == 1, f"{field}: очікувався один клас, отримано {counts}"
    name = next(iter(counts))
    if tender_id is not None:
        assert tender_id in agreement.examples[name]
    return name


def _origin_counts(report: VerificationReport) -> dict[str, int]:
    """Кількості за висновком про походження категорії предмета закупівлі."""
    return {outcome.origin: outcome.n for outcome in report.category.outcomes}


def _fixture_body(tender_id: str) -> dict[str, Any]:
    """Збережена відповідь API для процедури з tests/fixtures/tenders."""
    return json.loads((_FIXTURES / "tenders" / f"{tender_id}.json").read_text(encoding="utf-8"))


def _manifest_items() -> dict[str, dict[str, Any]]:
    """Записи каркаса з tests/fixtures/MANIFEST.json за ідентифікатором процедури."""
    manifest = json.loads((_FIXTURES / "MANIFEST.json").read_text(encoding="utf-8"))
    return {item["tender_id"]: item for item in manifest["items"]}


def _fixture_tables(tender_ids: tuple[str, ...]) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Каркас, api_tenders і api_items для набору реальних фікстур."""
    manifest = _manifest_items()
    frame_rows: list[dict[str, Any]] = []
    api_rows: list[dict[str, Any]] = []
    item_rows: list[dict[str, Any]] = []
    for tender_id in tender_ids:
        tender, items = parse_tender(_fixture_body(tender_id))
        parsed = asdict(tender)
        api_rows.append({name: parsed[name] for name in API_SCHEMA})
        item_rows.extend({name: asdict(item)[name] for name in ITEMS_SCHEMA} for item in items)
        entry = manifest[tender_id]
        cpv = str(entry["dataset_cpv"])
        published = datetime.fromisoformat(entry["dataset_published"]).replace(tzinfo=_KYIV)
        frame_rows.append(
            FRAME_ROW
            | {
                "id": tender_id,
                "published_date": published,
                "procurement_method": entry["dataset_method"],
                "main_cpv_code": cpv,
                "main_cpv_2_digit": cpv[:2],
                "main_cpv_4_digit": cpv[:4],
                "tender_value": parse_amount(str(entry["dataset_value"])),
                "main_procurement_category": None,
                "buyer_id": None,
                "supplier_id": None,
                "award_value": None,
                "number_of_tenderers": None,
                "number_of_bids": None,
            }
        )
    return (
        pl.DataFrame(frame_rows, schema=FRAME_SCHEMA),
        pl.DataFrame(api_rows, schema=API_SCHEMA),
        pl.DataFrame(item_rows, schema=ITEMS_SCHEMA),
    )


def test_compare_when_frame_repeats_api_then_every_field_is_exact() -> None:
    # Arrange
    frame, api, items, cpv_map = _frame(), _api(), _items(), _cpv_map()

    # Act
    report = compare(frame, api, items, cpv_map)

    # Assert
    assert report.matched_rows == 1
    assert {agreement.field for agreement in report.fields}
    for agreement in report.fields:
        assert agreement.counts[AgreementClass.EXACT] == 1, agreement.field


def test_compare_when_value_differs_by_one_kopiyka_then_within_tolerance() -> None:
    # Arrange
    frame = _frame({"tender_value": 100_001})

    # Act
    report = compare(frame, _api(), _items(), _cpv_map())

    # Assert
    assert _class_of(report, "tender_value") == AgreementClass.WITHIN_TOLERANCE


def test_compare_when_supplier_code_needs_padding_then_exact() -> None:
    # Arrange
    frame = _frame({"supplier_id": "01234567"})
    api = _api({"supplier_ids": ["1234567", "0987654321"], "supplier_schemes": ["UA-EDR", "UA-EDR"], "n_awards": 2})

    # Act
    report = compare(frame, api, _items(), _cpv_map())

    # Assert
    assert _class_of(report, "supplier_id") == AgreementClass.EXACT


def test_compare_when_buyer_code_lost_leading_zero_in_api_then_exact() -> None:
    # Arrange
    api = _api({"procuring_entity_id": "1234567"})

    # Act
    report = compare(_frame(), api, _items(), _cpv_map())

    # Assert
    assert _class_of(report, "buyer_id") == AgreementClass.EXACT


def test_compare_when_modal_classification_matches_then_cpv_exact() -> None:
    # Arrange
    items = _items(
        {"item_index": 0, "classification_id": "09134200-9"},
        {"item_index": 1, "classification_id": "09134200-9"},
        {"item_index": 2, "classification_id": "03110000-5"},
    )

    # Act
    report = compare(_frame(), _api(), items, _cpv_map())

    # Assert
    assert _class_of(report, "main_cpv_code") == AgreementClass.EXACT
    assert _class_of(report, "main_cpv_4_digit") == AgreementClass.EXACT


def test_compare_when_published_date_equals_api_date_then_exact() -> None:
    # Arrange
    api = _api({"date": datetime(2024, 5, 15, 23, 30, tzinfo=_KYIV)})

    # Act
    report = compare(_frame(), api, _items(), _cpv_map())

    # Assert
    assert _class_of(report, "published_date_vs_api_date") == AgreementClass.EXACT
    assert report.published_date.equal_api_date == 1


def test_compare_when_dataset_category_equals_api_then_origin_is_authentic() -> None:
    # Arrange
    frame, api = _frame({"main_procurement_category": "services"}), _api({"main_procurement_category": "services"})

    # Act
    report = compare(frame, api, _items(), _cpv_map(("09", "goods")))

    # Assert
    assert _origin_counts(report) == {CategoryOrigin.AUTHENTIC: 1}


def test_compare_when_dataset_category_equals_map_only_then_origin_is_derived() -> None:
    # Arrange
    frame, api = _frame({"main_procurement_category": "goods"}), _api({"main_procurement_category": "services"})

    # Act
    report = compare(frame, api, _items(), _cpv_map(("09", "goods")))

    # Assert
    assert _origin_counts(report) == {CategoryOrigin.DERIVED_FROM_CPV: 1}
    assert report.category.matrix[0].n == 1


def test_compare_when_defense_entity_present_then_share_is_counted() -> None:
    # Arrange
    api = _api({"procuring_entity_kind": "defense"})

    # Act
    report = compare(_frame(), api, _items(), _cpv_map())

    # Assert
    assert report.defense_entities == 1


def test_compare_when_cause_scheme_after_decree_date_then_split_by_scheme() -> None:
    # Arrange
    frame = _frame({"id": "a" * 32}, {"id": "b" * 32})
    api = _api(
        {"id": "a" * 32, "date_created": datetime(2022, 10, 19, 0, 1, tzinfo=_KYIV), "cause_scheme": "DECREE1178"},
        {"id": "b" * 32, "date_created": datetime(2022, 10, 18, 23, 59, tzinfo=_KYIV), "cause_scheme": "LAW922"},
    )
    items = _items({"id": "a" * 32}, {"id": "b" * 32})

    # Act
    report = compare(frame, api, items, _cpv_map())

    # Assert
    assert (report.cause_scheme.eligible, report.cause_scheme.decree1178, report.cause_scheme.law922) == (1, 1, 0)


def test_compare_when_published_date_lags_creation_then_distribution_is_reported() -> None:
    # Arrange
    frame = _frame({"id": "a" * 32}, {"id": "b" * 32, "published_date": datetime(2024, 11, 20, 9, 0, tzinfo=_KYIV)})
    api = _api({"id": "a" * 32}, {"id": "b" * 32, "date_created": datetime(2024, 5, 1, 9, 0, tzinfo=_KYIV)})
    items = _items({"id": "a" * 32}, {"id": "b" * 32})

    # Act
    report = compare(frame, api, items, _cpv_map())

    # Assert
    assert (report.published_date.lag_min_days, report.published_date.lag_max_days) == (0, 203)
    assert (report.published_date.lag_positive, report.published_date.lag_over_180) == (1, 1)


def test_compare_when_methods_differ_across_rows_then_strata_are_split() -> None:
    # Arrange
    frame = _frame({"id": "a" * 32}, {"id": "b" * 32, "procurement_method": "open"})
    api = _api(
        {"id": "a" * 32}, {"id": "b" * 32, "procurement_method": "open", "procurement_method_type": "belowThreshold"}
    )
    items = _items({"id": "a" * 32}, {"id": "b" * 32})

    # Act
    report = compare(frame, api, items, _cpv_map())

    # Assert
    strata = {(row.dimension, row.stratum) for row in report.strata}
    assert ("procurement_method", "open") in strata
    assert ("procurement_method_type", "belowThreshold") in strata


def test_agreement_table_when_report_is_built_then_row_per_field_and_class() -> None:
    # Arrange
    report = compare(_frame(), _api(), _items(), _cpv_map())

    # Act
    table = report.as_agreement_table()

    # Assert
    assert table.columns == ["field", "frame_column", "api_column", "class", "n", "share"]
    assert table.height == len(report.fields) * len(AgreementClass)


def test_as_metrics_when_report_is_built_then_all_sections_present() -> None:
    # Arrange
    report = compare(_frame(), _api(), _items(), _cpv_map())

    # Act
    metrics = report.as_metrics()

    # Assert
    expected = {
        "matched_rows",
        "fields",
        "by_procurement_method",
        "by_procurement_method_type",
        "main_procurement_category",
        "published_date_analysis",
        "defense_share",
        "award_shape",
        "cause_scheme_check",
        "sampling",
    }
    assert expected <= set(metrics)
    assert json.dumps(metrics, ensure_ascii=False)


def test_render_markdown_when_table_is_built_then_header_and_rows_are_pipe_separated() -> None:
    # Arrange
    table = compare(_frame(), _api(), _items(), _cpv_map()).as_agreement_table()

    # Act
    markdown, latex = render_markdown(table), render_latex(table)

    # Assert
    assert markdown.splitlines()[0].startswith("| field |")
    assert "\\begin{tabular}" in latex


def test_wilson_interval_when_share_is_zero_then_bounds_stay_inside_unit_range() -> None:
    # Arrange
    successes, total = 0, 40_000

    # Act
    low, high = wilson_interval(successes, total)

    # Assert
    assert low == 0.0
    assert 0.0 < high < 0.001


def test_compare_when_value_differs_by_two_kopiykas_then_mismatch() -> None:
    # Arrange
    frame = _frame({"tender_value": 100_002})

    # Act
    report = compare(frame, _api(), _items(), _cpv_map())

    # Assert
    assert _class_of(report, "tender_value", "aaaa0000000000000000000000000001") == AgreementClass.MISMATCH


def test_compare_when_api_has_no_active_award_then_award_value_missing_in_api() -> None:
    # Arrange
    api = _api({"award_amount_kop": None, "n_awards": 1, "award_statuses": ["cancelled"]})

    # Act
    report = compare(_frame(), api, _items(), _cpv_map())

    # Assert
    assert _class_of(report, "award_value") == AgreementClass.MISSING_IN_API


def test_compare_when_supplier_scheme_is_foreign_then_incomparable() -> None:
    # Arrange
    api = _api({"supplier_ids": ["PL9999999"], "supplier_schemes": ["PL-NIP"]})

    # Act
    report = compare(_frame(), api, _items(), _cpv_map())

    # Assert
    assert _class_of(report, "supplier_id") == AgreementClass.INCOMPARABLE


def test_compare_when_api_supplier_list_is_empty_then_missing_in_api() -> None:
    # Arrange
    api = _api({"supplier_ids": [], "supplier_schemes": [], "n_awards": 0, "award_statuses": []})

    # Act
    report = compare(_frame(), api, _items(), _cpv_map())

    # Assert
    assert _class_of(report, "supplier_id") == AgreementClass.MISSING_IN_API


def test_compare_when_procuring_entity_is_non_resident_then_buyer_incomparable() -> None:
    # Arrange
    api = _api({"procuring_entity_id": "PL1234567890", "procuring_entity_scheme": "PL-NIP"})

    # Act
    report = compare(_frame(), api, _items(), _cpv_map())

    # Assert
    assert _class_of(report, "buyer_id") == AgreementClass.INCOMPARABLE


def test_compare_when_category_matches_neither_source_then_origin_is_unusable() -> None:
    # Arrange
    frame, api = _frame({"main_procurement_category": "works"}), _api({"main_procurement_category": "services"})

    # Act
    report = compare(frame, api, _items(), _cpv_map(("09", "goods")))

    # Assert
    assert _origin_counts(report) == {CategoryOrigin.UNUSABLE: 1}


def test_compare_when_category_absent_in_both_sources_then_origin_is_absent_in_both() -> None:
    # Arrange
    frame, api = _frame({"main_procurement_category": None}), _api({"main_procurement_category": None})

    # Act
    report = compare(frame, api, _items(), _cpv_map(("09", "goods")))

    # Assert
    assert _origin_counts(report) == {CategoryOrigin.ABSENT_IN_BOTH: 1}
    assert _class_of(report, "main_procurement_category") == AgreementClass.EXACT


def test_compare_when_api_supplier_list_is_all_null_then_missing_in_api() -> None:
    # Arrange
    frame = _frame({"supplier_id": "87654321"})
    api = _api({"supplier_ids": [None], "supplier_schemes": [None]})

    # Act
    report = compare(frame, api, _items(), _cpv_map())

    # Assert
    assert _class_of(report, "supplier_id") == AgreementClass.MISSING_IN_API


def test_compare_when_cpv_division_is_absent_from_map_then_origin_is_unmapped() -> None:
    # Arrange
    frame, api = _frame({"main_procurement_category": "goods"}), _api({"main_procurement_category": "services"})

    # Act
    report = compare(frame, api, _items(), _cpv_map(("45", "works")))

    # Assert
    assert _origin_counts(report) == {CategoryOrigin.UNMAPPED: 1}


def test_compare_when_procurement_method_differs_then_mismatch() -> None:
    # Arrange
    api = _api({"procurement_method": "open"})

    # Act
    report = compare(_frame(), api, _items(), _cpv_map())

    # Assert
    assert _class_of(report, "procurement_method") == AgreementClass.MISMATCH


def test_compare_when_published_date_differs_from_api_date_then_mismatch() -> None:
    # Arrange
    api = _api({"date": datetime(2024, 5, 16, 0, 10, tzinfo=_KYIV)})

    # Act
    report = compare(_frame(), api, _items(), _cpv_map())

    # Assert
    assert _class_of(report, "published_date_vs_api_date") == AgreementClass.MISMATCH
    assert report.published_date.equal_api_date == 0


def test_compare_when_frame_column_is_missing_then_schema_error() -> None:
    # Arrange
    frame = _frame().drop("main_cpv_4_digit")

    # Act / Assert
    with pytest.raises(SchemaError, match="main_cpv_4_digit"):
        compare(frame, _api(), _items(), _cpv_map())


def test_compare_when_api_column_is_missing_then_schema_error() -> None:
    # Arrange
    api = _api().drop("cause_scheme")

    # Act / Assert
    with pytest.raises(SchemaError, match="cause_scheme"):
        compare(_frame(), api, _items(), _cpv_map())


def test_compare_when_api_has_duplicate_id_then_schema_error() -> None:
    # Arrange
    api = _api({"id": "a" * 32}, {"id": "a" * 32})

    # Act / Assert
    with pytest.raises(SchemaError, match="api_tenders.*дубльован"):
        compare(_frame({"id": "a" * 32}), api, _items({"id": "a" * 32}), _cpv_map())


def test_compare_when_frame_has_duplicate_id_in_intersection_then_schema_error() -> None:
    # Arrange
    frame = _frame({"id": "a" * 32}, {"id": "a" * 32})

    # Act / Assert
    with pytest.raises(SchemaError, match="перетин"):
        compare(frame, _api({"id": "a" * 32}), _items({"id": "a" * 32}), _cpv_map())


def test_compare_when_category_absent_in_dataset_only_then_origin_is_absent_in_dataset() -> None:
    # Arrange
    frame, api = _frame({"main_procurement_category": None}), _api({"main_procurement_category": "goods"})

    # Act
    report = compare(frame, api, _items(), _cpv_map(("09", "goods")))

    # Assert
    assert _origin_counts(report) == {CategoryOrigin.ABSENT_IN_DATASET: 1}


def test_compare_when_keys_do_not_intersect_then_report_is_empty() -> None:
    # Arrange
    frame = _frame({"id": "c" * 32})

    # Act
    report = compare(frame, _api(), _items(), _cpv_map())

    # Assert
    assert (report.matched_rows, report.unmatched_api_rows) == (0, 1)
    assert report.as_metrics()["fields"][0]["agreement"]["share"] == 0.0


def test_compare_when_tender_has_no_items_then_cpv_incomparable() -> None:
    # Arrange
    items = _items({"id": "d" * 32})

    # Act
    report = compare(_frame(), _api(), items, _cpv_map())

    # Assert
    assert _class_of(report, "main_cpv_code") == AgreementClass.INCOMPARABLE


def test_compare_when_awards_are_multiple_then_award_shape_is_reported() -> None:
    # Arrange
    api = _api({"n_awards": 3, "award_statuses": ["active", "cancelled", "unsuccessful"], "award_amount_kop": 190_000})

    # Act
    report = compare(_frame(), api, _items(), _cpv_map())

    # Assert
    assert (report.award_shape.multi_award, report.award_shape.non_active_award) == (1, 1)
    assert report.award_shape.affected == 1


def test_compare_when_modal_classification_ties_then_highest_unit_value_wins() -> None:
    # Arrange
    items = _items(
        {"item_index": 0, "classification_id": "03110000-5", "unit_value_amount_kop": 100},
        {"item_index": 1, "classification_id": "09134200-9", "unit_value_amount_kop": 900},
    )

    # Act
    report = compare(_frame(), _api(), items, _cpv_map())

    # Assert
    assert _class_of(report, "main_cpv_code") == AgreementClass.EXACT


def test_compare_when_real_fixtures_are_used_then_value_and_method_agree() -> None:
    # Arrange
    frame, api, items = _fixture_tables(_SHIFTED_IDS)

    # Act
    report = compare(frame, api, items, _cpv_map(("60", "services"), ("09", "goods"), ("15", "goods"), ("03", "goods")))

    # Assert
    assert report.matched_rows == len(_SHIFTED_IDS)
    for name in ("tender_value", "procurement_method", "main_cpv_code"):
        agreement = next(item for item in report.fields if item.field == name)
        assert agreement.counts[AgreementClass.EXACT] == len(_SHIFTED_IDS), name


def test_published_date_when_real_fixtures_are_used_then_it_tracks_modification_not_creation() -> None:
    # Arrange
    frame, api, items = _fixture_tables(_SHIFTED_IDS)

    # Act
    report = compare(frame, api, items, _cpv_map())

    # Assert
    assert report.published_date.equal_api_date == len(_SHIFTED_IDS)
    assert report.published_date.equal_date_modified == len(_SHIFTED_IDS)
    assert report.published_date.equal_date_created == 0
    assert report.published_date.tender_id_year_differs == len(_SHIFTED_IDS)
    assert "dateModified" in report.published_date.conclusion
