from pathlib import Path
from typing import Any

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.services.analysis.scope import (
    NIGHT_BUDGET_HOURS,
    ScopeReport,
    build_benchmark_plan,
    build_enrichment_plan,
    build_full_enrichment_plan,
    compute_scope,
    render_markdown,
)
from varta.services.prozorro.crawler import read_plan

# Темп 0,001 запиту/с = 3,6 процедури/год: бюджет 16 год вичерпується на 57,6 процедурах,
# тому межу бюджету можна перетнути на десятках синтетичних рядків.
_RPS = 0.001
_SECONDS_PER_HOUR = 3600


def test_full_enrichment_includes_all_cpv_but_only_above_threshold_segment_a(tmp_path: Path) -> None:
    silver = _silver(("09130", "A", 2, 1), ("99999", "A", 2, 2), ("99999", "B", 1, 1), ("99999", "C", 1, 1))
    extra = silver.head(1).with_columns(
        pl.lit("unknown-threshold").alias("id"), pl.lit(None).alias("is_above_salient_threshold")
    )
    missing_cpv = silver.head(1).with_columns(pl.lit("missing-cpv").alias("id"), pl.lit(None).alias("cpv5"))
    silver = pl.concat([silver, extra, missing_cpv, silver.head(1)], how="vertical_relaxed")
    silver_path, _ = _write(tmp_path, silver, _items())
    plan_path = tmp_path / "full" / "plan.jsonl"

    count = build_full_enrichment_plan(silver_path, plan_path)

    assert count == 4
    assert read_plan(plan_path) == ["09130-A-0000", "99999-A-0000", "99999-A-0001", "missing-cpv"]
    original = plan_path.read_bytes()
    assert build_full_enrichment_plan(silver_path, plan_path) == count
    assert plan_path.read_bytes() == original


_SILVER_SCHEMA: dict[str, Any] = {
    "id": pl.String,
    "cpv5": pl.String,
    "segment": pl.String,
    "is_above_salient_threshold": pl.Boolean,
    "tender_value_kop": pl.Int64,
    "currency": pl.String,
    "threshold_ambiguous": pl.Boolean,
}

_ITEMS_SCHEMA: dict[str, Any] = {
    "id": pl.String,
    "quantity": pl.Float64,
    "unit_code": pl.String,
    "unit_value_amount_kop": pl.Int64,
}


def _silver(*groups: tuple[str, str, int, int]) -> pl.DataFrame:
    """Групи (cpv5, сегмент, усього процедур, з них вище порогу) у колонках silver; валюта - UAH, вікно не двозначне."""
    rows: list[dict[str, Any]] = []
    for cpv5, segment, total, above in groups:
        for index in range(total):
            rows.append(
                {
                    "id": f"{cpv5}-{segment}-{index:04d}",
                    "cpv5": cpv5,
                    "segment": segment,
                    "is_above_salient_threshold": index < above,
                    "tender_value_kop": 1_000_000,
                    "currency": "UAH",
                    "threshold_ambiguous": False,
                }
            )
    return pl.DataFrame(rows, schema=_SILVER_SCHEMA)


def _items(*rows: tuple[str, str | None]) -> pl.DataFrame:
    """Позиції ярусу 1: пари (id процедури, код одиниці виміру)."""
    return pl.DataFrame(
        [
            {"id": tender_id, "quantity": 1.0, "unit_code": unit_code, "unit_value_amount_kop": 1000}
            for tender_id, unit_code in rows
        ],
        schema=_ITEMS_SCHEMA,
    )


def _write(tmp_path: Path, silver: pl.DataFrame, items: pl.DataFrame) -> tuple[Path, Path]:
    """Кладе синтетичні таблиці у Parquet і повертає шляхи."""
    silver_path = tmp_path / "tenders.parquet"
    items_path = tmp_path / "items.parquet"
    silver.write_parquet(silver_path)
    items.write_parquet(items_path)
    return silver_path, items_path


def _basket(tmp_path: Path) -> ScopeReport:
    """Кошик, у якому межу бюджету перетинає третій кумулятивний крок."""
    silver = _silver(
        ("09130", "A", 23, 20),
        ("09134", "A", 10, 10),
        ("09130", "B", 5, 5),
        ("09310", "A", 20, 20),
        ("09320", "A", 20, 20),
        ("15890", "A", 5, 5),
        ("44110", "A", 5, 5),
    )
    silver_path, items_path = _write(tmp_path, silver, _items(("09130-A-0000", "LTR")))
    return compute_scope(silver_path, items_path, _RPS)


# ── happy path ──────────────────────────────────────────────────────────────


def test_compute_scope_when_segments_differ_then_top_cpv5_counts_only_noncompetitive(tmp_path: Path) -> None:
    # Arrange: у 09130 п'ять неконкурентних (три вище порогу) і три конкурентні, які не рахуються
    silver = _silver(("09130", "A", 5, 3), ("09130", "B", 3, 3), ("09310", "A", 4, 4), ("44110", "A", 2, 1))
    silver_path, items_path = _write(tmp_path, silver, _items(("09130-A-0000", "LTR")))

    # Act
    report = compute_scope(silver_path, items_path, _RPS)

    # Assert
    assert [(row.cpv5, row.noncompetitive_total, row.above_threshold) for row in report.top_cpv5] == [
        ("09130", 5, 3),
        ("09310", 4, 4),
        ("44110", 2, 1),
    ]


def test_compute_scope_when_top_n_smaller_than_groups_then_largest_returned(tmp_path: Path) -> None:
    # Arrange
    silver = _silver(("09130", "A", 5, 5), ("09310", "A", 4, 4), ("09320", "A", 3, 3))
    silver_path, items_path = _write(tmp_path, silver, _items(("09130-A-0000", "LTR")))

    # Act
    report = compute_scope(silver_path, items_path, _RPS, top_n=2)

    # Assert
    assert [row.cpv5 for row in report.top_cpv5] == ["09130", "09310"]


def test_compute_scope_when_basket_built_then_steps_follow_fixed_order(tmp_path: Path) -> None:
    # Arrange / Act
    report = _basket(tmp_path)

    # Assert: порядок розширення зафіксовано правилом порядку розширення вибірки і не залежить від даних
    assert [candidate.step for candidate in report.candidates] == ["0913*", "+09310", "+09320", "+15890", "+44110"]


def test_compute_scope_when_extension_crosses_budget_then_last_fitting_step_chosen(tmp_path: Path) -> None:
    # Arrange / Act: кумулятивно 30 -> 50 -> 70 -> 75 -> 80 процедур при межі 57,6
    report = _basket(tmp_path)

    # Assert
    assert [candidate.cumulative_count for candidate in report.candidates] == [30, 50, 70, 75, 80]
    assert [candidate.fits_budget for candidate in report.candidates] == [True, True, False, False, False]
    assert [candidate.chosen for candidate in report.candidates] == [False, True, False, False, False]


def test_compute_scope_when_step_chosen_then_chosen_cpv5_lists_actual_codes(tmp_path: Path) -> None:
    # Arrange / Act
    report = _basket(tmp_path)

    # Assert: стартовий кандидат добирається префіксом, розширення - точним кодом
    assert report.chosen_cpv5 == ("09130", "09134", "09310")


def test_compute_scope_when_rps_measured_then_hours_are_count_over_rps(tmp_path: Path) -> None:
    # Arrange / Act
    report = _basket(tmp_path)

    # Assert
    assert report.actual_rps == _RPS
    assert report.night_budget_hours == NIGHT_BUDGET_HOURS
    assert report.candidates[0].estimated_hours == pytest.approx(30 / _RPS / _SECONDS_PER_HOUR)


def test_compute_scope_when_one_unit_dominates_group_then_share_is_its_ratio(tmp_path: Path) -> None:
    # Arrange: у групі 0913* вісім позицій у літрах і дві в кілограмах
    silver = _silver(("09130", "A", 2, 2), ("09310", "A", 1, 1))
    items = _items(*[("09130-A-0000", "LTR")] * 8, *[("09130-A-0001", "KGM")] * 2, ("09310-A-0000", "KWH"))
    silver_path, items_path = _write(tmp_path, silver, items)

    # Act
    report = compute_scope(silver_path, items_path, _RPS)
    homogeneity = {row.group: row for row in report.homogeneity}

    # Assert
    assert homogeneity["0913*"].items_with_unit == 10
    assert homogeneity["0913*"].dominant_unit_code == "LTR"
    assert homogeneity["0913*"].dominant_share == pytest.approx(0.8)
    assert homogeneity["09310"].dominant_unit_code == "KWH"


def test_compute_scope_when_report_ready_then_metrics_hold_numbers_not_strings(tmp_path: Path) -> None:
    # Arrange / Act
    metrics = _basket(tmp_path).as_metrics()

    # Assert
    assert metrics["actual_rps"] == _RPS
    assert metrics["night_budget_hours"] == NIGHT_BUDGET_HOURS
    assert metrics["chosen"]["step"] == "+09310"
    assert metrics["chosen"]["procedures"] == 50
    assert metrics["chosen"]["fits_budget"] is True
    assert metrics["chosen"]["cpv5"] == ["09130", "09134", "09310"]
    assert isinstance(metrics["candidates"][0]["estimated_hours"], float)


def test_render_markdown_when_basket_fits_then_decision_and_groups_listed(tmp_path: Path) -> None:
    # Arrange / Act
    text = render_markdown(_basket(tmp_path))

    # Assert
    assert "+09310" in text
    assert "09130, 09134, 09310" in text
    assert "Бюджет перевищено" not in text


def test_build_enrichment_plan_when_basket_given_then_plan_holds_matching_ids(tmp_path: Path) -> None:
    # Arrange: у план ідуть лише неконкурентні вище порогу з кодів кошика
    silver = _silver(("09130", "A", 3, 2), ("09130", "B", 2, 2), ("09310", "A", 1, 1), ("09320", "A", 4, 4))
    silver_path, _ = _write(tmp_path, silver, _items(("09130-A-0000", "LTR")))
    plan_path = tmp_path / "enrichment" / "plan.jsonl"

    # Act
    planned = build_enrichment_plan(silver_path, ("09130", "09310"), plan_path)

    # Assert
    assert planned == 3
    assert read_plan(plan_path) == ["09130-A-0000", "09130-A-0001", "09310-A-0000"]


def test_build_benchmark_plan_when_basket_given_then_plan_holds_competitive_ids_matching_cpv5(tmp_path: Path) -> None:
    # Arrange: у план ідуть лише конкурентні процедури з кодів кошика, незалежно від порогу
    silver = _silver(("09130", "C", 3, 2), ("09130", "A", 2, 2), ("09310", "C", 1, 1), ("09320", "C", 4, 4))
    silver_path, _ = _write(tmp_path, silver, _items(("09130-C-0000", "LTR")))
    plan_path = tmp_path / "benchmark" / "plan.jsonl"

    # Act
    planned = build_benchmark_plan(silver_path, ("09130", "09310"), plan_path)

    # Assert
    assert planned == 4
    assert read_plan(plan_path) == ["09130-C-0000", "09130-C-0001", "09130-C-0002", "09310-C-0000"]


def test_build_enrichment_plan_when_run_twice_then_plan_is_identical(tmp_path: Path) -> None:
    # Arrange
    silver = _silver(("09130", "A", 4, 4))
    silver_path, _ = _write(tmp_path, silver, _items(("09130-A-0000", "LTR")))
    plan_path = tmp_path / "enrichment" / "plan.jsonl"

    # Act
    build_enrichment_plan(silver_path, ("09130",), plan_path)
    first = plan_path.read_bytes()
    build_enrichment_plan(silver_path, ("09130",), plan_path)

    # Assert
    assert plan_path.read_bytes() == first


# ── негативні ───────────────────────────────────────────────────────────────


def test_compute_scope_when_rps_is_zero_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    silver_path, items_path = _write(tmp_path, _silver(("09130", "A", 1, 1)), _items(("09130-A-0000", "LTR")))

    # Act / Assert
    with pytest.raises(SchemaError, match="actual_rps"):
        compute_scope(silver_path, items_path, 0.0)


def test_compute_scope_when_rps_is_negative_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    silver_path, items_path = _write(tmp_path, _silver(("09130", "A", 1, 1)), _items(("09130-A-0000", "LTR")))

    # Act / Assert
    with pytest.raises(SchemaError, match="actual_rps"):
        compute_scope(silver_path, items_path, -1.0)


def test_compute_scope_when_silver_missing_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    _, items_path = _write(tmp_path, _silver(("09130", "A", 1, 1)), _items(("09130-A-0000", "LTR")))

    # Act / Assert
    with pytest.raises(SchemaError, match="не знайдено"):
        compute_scope(tmp_path / "absent.parquet", items_path, _RPS)


def test_compute_scope_when_items_missing_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    silver_path, _ = _write(tmp_path, _silver(("09130", "A", 1, 1)), _items(("09130-A-0000", "LTR")))

    # Act / Assert
    with pytest.raises(SchemaError, match="не знайдено"):
        compute_scope(silver_path, tmp_path / "absent.parquet", _RPS)


def test_compute_scope_when_silver_lacks_threshold_column_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    silver = _silver(("09130", "A", 1, 1)).drop("is_above_salient_threshold")
    silver_path, items_path = _write(tmp_path, silver, _items(("09130-A-0000", "LTR")))

    # Act / Assert
    with pytest.raises(SchemaError, match="is_above_salient_threshold"):
        compute_scope(silver_path, items_path, _RPS)


def test_compute_scope_when_silver_is_not_parquet_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    silver_path, items_path = _write(tmp_path, _silver(("09130", "A", 1, 1)), _items(("09130-A-0000", "LTR")))
    silver_path.write_text("не parquet", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="не вдалося прочитати"):
        compute_scope(silver_path, items_path, _RPS)


def test_compute_scope_when_start_candidate_over_budget_then_chosen_without_fitting(tmp_path: Path) -> None:
    # Arrange: 100 процедур при межі 57,6 - звужувати кошик нікуди
    silver = _silver(("09130", "A", 100, 100), ("09310", "A", 10, 10))
    silver_path, items_path = _write(tmp_path, silver, _items(("09130-A-0000", "LTR")))

    # Act
    report = compute_scope(silver_path, items_path, _RPS)

    # Assert
    assert report.candidates[0].chosen is True
    assert report.candidates[0].fits_budget is False
    assert [candidate.chosen for candidate in report.candidates[1:]] == [False, False, False, False]
    assert report.chosen_cpv5 == ("09130",)
    assert "Бюджет перевищено" in render_markdown(report)


def test_build_enrichment_plan_when_basket_empty_then_plan_empty(tmp_path: Path) -> None:
    # Arrange
    silver_path, _ = _write(tmp_path, _silver(("09130", "A", 2, 2)), _items(("09130-A-0000", "LTR")))
    plan_path = tmp_path / "enrichment" / "plan.jsonl"

    # Act
    planned = build_enrichment_plan(silver_path, (), plan_path)

    # Assert
    assert planned == 0
    assert plan_path.read_text(encoding="utf-8") == ""


def test_build_benchmark_plan_when_threshold_null_or_false_then_procedure_still_included(tmp_path: Path) -> None:
    # Arrange: на відміну від build_enrichment_plan, конкурентна процедура не фільтрується порогом -
    # тип процедури вже гарантує вихід за поріг, тому None/False у is_above_salient_threshold не виключає рядок.
    rows = [
        {
            "id": "09130-C-below",
            "cpv5": "09130",
            "segment": "C",
            "is_above_salient_threshold": False,
            "tender_value_kop": 1_000_000,
            "currency": "UAH",
            "threshold_ambiguous": False,
        },
        {
            "id": "09130-C-null",
            "cpv5": "09130",
            "segment": "C",
            "is_above_salient_threshold": None,
            "tender_value_kop": 1_000_000,
            "currency": "UAH",
            "threshold_ambiguous": False,
        },
    ]
    silver_path, _ = _write(tmp_path, pl.DataFrame(rows, schema=_SILVER_SCHEMA), _items(("09130-C-below", "LTR")))
    plan_path = tmp_path / "benchmark" / "plan.jsonl"

    # Act
    planned = build_benchmark_plan(silver_path, ("09130",), plan_path)

    # Assert
    assert planned == 2
    assert read_plan(plan_path) == ["09130-C-below", "09130-C-null"]


def test_build_benchmark_plan_when_basket_empty_then_plan_empty(tmp_path: Path) -> None:
    # Arrange
    silver_path, _ = _write(tmp_path, _silver(("09130", "C", 2, 2)), _items(("09130-C-0000", "LTR")))
    plan_path = tmp_path / "benchmark" / "plan.jsonl"

    # Act
    planned = build_benchmark_plan(silver_path, (), plan_path)

    # Assert
    assert planned == 0
    assert plan_path.read_text(encoding="utf-8") == ""


# ── граничні ────────────────────────────────────────────────────────────────


def test_compute_scope_when_group_has_no_unit_codes_then_share_is_none(tmp_path: Path) -> None:
    # Arrange: позиції 09310 є, але жодна не має unit.code
    silver = _silver(("09130", "A", 1, 1), ("09310", "A", 1, 1))
    items = _items(("09130-A-0000", "LTR"), ("09310-A-0000", None), ("09310-A-0000", None))
    silver_path, items_path = _write(tmp_path, silver, items)

    # Act
    report = compute_scope(silver_path, items_path, _RPS)
    homogeneity = {row.group: row for row in report.homogeneity}

    # Assert: відсутність даних лишається відсутністю, а не нульовою часткою
    assert homogeneity["09310"].items_with_unit == 0
    assert homogeneity["09310"].dominant_unit_code is None
    assert homogeneity["09310"].dominant_share is None


def test_compute_scope_when_group_absent_from_data_then_candidate_adds_nothing(tmp_path: Path) -> None:
    # Arrange: у даних немає жодного коду 15890
    silver = _silver(("09130", "A", 2, 2))
    silver_path, items_path = _write(tmp_path, silver, _items(("09130-A-0000", "LTR")))

    # Act
    report = compute_scope(silver_path, items_path, _RPS)
    homogeneity = {row.group: row for row in report.homogeneity}

    # Assert
    assert report.candidates[3].cumulative_count == 2
    assert homogeneity["15890"].items_with_unit == 0
    assert report.chosen_cpv5 == ("09130",)


def test_compute_scope_when_units_tie_then_dominant_is_deterministic(tmp_path: Path) -> None:
    # Arrange: рівна кількість позицій у двох одиницях
    silver = _silver(("09130", "A", 1, 1))
    items = _items(*[("09130-A-0000", "LTR")] * 3, *[("09130-A-0000", "KGM")] * 3)
    silver_path, items_path = _write(tmp_path, silver, items)

    # Act
    report = compute_scope(silver_path, items_path, _RPS)
    homogeneity = {row.group: row for row in report.homogeneity}

    # Assert: за рівності перемагає лексикографічно менший код, інакше звіт не відтворюваний
    assert homogeneity["0913*"].dominant_unit_code == "KGM"
    assert homogeneity["0913*"].dominant_share == pytest.approx(0.5)


def test_compute_scope_when_row_has_non_uah_currency_then_excluded_from_population_and_plan(tmp_path: Path) -> None:
    # Arrange: неконкурентна процедура в EUR - поріг незастосовний (null), тому вона не рахується "вище порогу"
    rows = [
        {
            "id": "09130-A-uah",
            "cpv5": "09130",
            "segment": "A",
            "is_above_salient_threshold": True,
            "tender_value_kop": 1_000_000,
            "currency": "UAH",
            "threshold_ambiguous": False,
        },
        {
            "id": "09130-A-eur",
            "cpv5": "09130",
            "segment": "A",
            "is_above_salient_threshold": None,
            "tender_value_kop": 1_000_000,
            "currency": "EUR",
            "threshold_ambiguous": False,
        },
    ]
    silver_path, items_path = _write(
        tmp_path, pl.DataFrame(rows, schema=_SILVER_SCHEMA), _items(("09130-A-uah", "LTR"))
    )
    plan_path = tmp_path / "enrichment" / "plan.jsonl"

    # Act
    report = compute_scope(silver_path, items_path, _RPS)
    planned = build_enrichment_plan(silver_path, ("09130",), plan_path)

    # Assert: сукупність рахує обидві неконкурентні, а "вище порогу" і план - лише гривневу
    assert report.population.noncompetitive_total == 2
    assert report.population.above_threshold_total == 1
    assert report.population.excluded_non_uah == 1
    assert report.population.excluded_non_uah_share == pytest.approx(0.5)
    assert planned == 1
    assert read_plan(plan_path) == ["09130-A-uah"]


def test_compute_scope_when_threshold_window_ambiguous_then_excluded_from_population(tmp_path: Path) -> None:
    # Arrange: вікно 01.01-27.02.2022 - тип замовника не визначений, поріг незастосовний (null)
    rows = [
        {
            "id": "09130-A-clear",
            "cpv5": "09130",
            "segment": "A",
            "is_above_salient_threshold": True,
            "tender_value_kop": 1_000_000,
            "currency": "UAH",
            "threshold_ambiguous": False,
        },
        {
            "id": "09130-A-ambiguous",
            "cpv5": "09130",
            "segment": "A",
            "is_above_salient_threshold": None,
            "tender_value_kop": 1_000_000,
            "currency": "UAH",
            "threshold_ambiguous": True,
        },
    ]
    silver_path, items_path = _write(
        tmp_path, pl.DataFrame(rows, schema=_SILVER_SCHEMA), _items(("09130-A-clear", "LTR"))
    )

    # Act
    report = compute_scope(silver_path, items_path, _RPS)

    # Assert
    assert report.population.noncompetitive_total == 2
    assert report.population.above_threshold_total == 1
    assert report.population.excluded_ambiguous_window == 1
    assert report.population.excluded_ambiguous_window_share == pytest.approx(0.5)


def test_build_enrichment_plan_when_threshold_null_then_procedure_excluded(tmp_path: Path) -> None:
    # Arrange: null у is_above_salient_threshold - поріг незастосовний, а не "вище порогу" за замовчуванням.
    # Тест ловить регресію fill_null(False) -> fill_null(True), яка інакше нічим не покривається.
    rows = [
        {
            "id": "09130-A-above",
            "cpv5": "09130",
            "segment": "A",
            "is_above_salient_threshold": True,
            "tender_value_kop": 1_000_000,
            "currency": "UAH",
            "threshold_ambiguous": False,
        },
        {
            "id": "09130-A-null",
            "cpv5": "09130",
            "segment": "A",
            "is_above_salient_threshold": None,
            "tender_value_kop": 1_000_000,
            "currency": "UAH",
            "threshold_ambiguous": False,
        },
    ]
    silver_path, _ = _write(tmp_path, pl.DataFrame(rows, schema=_SILVER_SCHEMA), _items(("09130-A-above", "LTR")))
    plan_path = tmp_path / "enrichment" / "plan.jsonl"

    # Act
    planned = build_enrichment_plan(silver_path, ("09130",), plan_path)

    # Assert
    assert planned == 1
    assert read_plan(plan_path) == ["09130-A-above"]


def test_compute_scope_when_item_refers_outside_silver_then_schema_error(tmp_path: Path) -> None:
    # Arrange: позиція items.parquet посилається на id, якого немає в silver - ознака чужого items_path
    silver = _silver(("09130", "A", 1, 1))
    items = _items(("09130-A-0000", "LTR"), ("невідома-процедура", "KGM"))
    silver_path, items_path = _write(tmp_path, silver, items)

    # Act / Assert
    with pytest.raises(SchemaError, match="поза silver"):
        compute_scope(silver_path, items_path, _RPS)


def test_compute_scope_when_code_has_no_above_threshold_rows_then_excluded_from_chosen_cpv5(tmp_path: Path) -> None:
    # Arrange: 09134 трапляється лише в конкурентних (B) - у сегменті A з префіксом 0913 його немає
    silver = _silver(("09130", "A", 3, 3), ("09134", "B", 5, 5))
    silver_path, items_path = _write(tmp_path, silver, _items(("09130-A-0000", "LTR")))

    # Act
    report = compute_scope(silver_path, items_path, _RPS)

    # Assert: код без жодної процедури аналітичної сукупності не потрапляє в перелік кошика
    assert report.chosen_cpv5 == ("09130",)
