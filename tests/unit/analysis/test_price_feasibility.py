from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.services.analysis.price_feasibility import (
    GATE_MIN_PROCEDURES,
    PriceFeasibilityArtifact,
    compute_price_feasibility,
    load_unit_comparability,
)

_ITEMS_SCHEMA: dict[str, Any] = {"id": pl.String, "unit_code": pl.String, "quantity": pl.Decimal(38, 10)}
_SILVER_SCHEMA: dict[str, Any] = {"id": pl.String, "cpv5": pl.String, "segment": pl.String}

# Підмножина реальних кодів unit_comparability.csv - по одному представнику кожної градації
_COMPARABILITY: dict[str, str] = {
    "LTR": "dimensional",
    "KGM": "dimensional",
    "H87": "countable",
    "E48": "none",
    "PK": "none",
}

_FOCUS_CPV = "09132"
_FOCUS_SEGMENT = "C"


def _items(*rows: tuple[str, str | None, str | None]) -> pl.DataFrame:
    """Позиції ярусу 1: трійки (id процедури, код одиниці, кількість як рядок або None)."""
    return pl.DataFrame(
        [
            {"id": tender_id, "unit_code": unit_code, "quantity": None if qty is None else Decimal(qty)}
            for tender_id, unit_code, qty in rows
        ],
        schema=_ITEMS_SCHEMA,
    )


def _silver(*rows: tuple[str, str, str]) -> pl.DataFrame:
    """Каркас silver: трійки (id процедури, cpv5, сегмент)."""
    return pl.DataFrame(
        [{"id": tender_id, "cpv5": cpv5, "segment": segment} for tender_id, cpv5, segment in rows],
        schema=_SILVER_SCHEMA,
    )


def _write(tmp_path: Path, silver: pl.DataFrame, items: pl.DataFrame) -> tuple[Path, Path]:
    """Кладе синтетичні таблиці у Parquet і повертає шляхи."""
    silver_path = tmp_path / "tenders.parquet"
    items_path = tmp_path / "items.parquet"
    silver.write_parquet(silver_path)
    items.write_parquet(items_path)
    return silver_path, items_path


def _compute(
    tmp_path: Path,
    silver: pl.DataFrame,
    items: pl.DataFrame,
    comparability: dict[str, str] | None = None,
    *,
    direct: bool = False,
) -> PriceFeasibilityArtifact:
    """Прогін воріт на синтетичних таблицях."""
    silver_path, items_path = _write(tmp_path, silver, items)
    return compute_price_feasibility(silver_path, items_path, comparability or _COMPARABILITY, direct=direct)


def _one(tmp_path: Path, unit_code: str | None, quantity: str | None) -> PriceFeasibilityArtifact:
    """Одна однопозиційна процедура в групі (b) із заданими одиницею й кількістю."""
    return _compute(tmp_path, _silver(("t1", _FOCUS_CPV, _FOCUS_SEGMENT)), _items(("t1", unit_code, quantity)))


def _focus_population(size: int) -> pl.DataFrame:
    """Сукупність клітинки (b) у каркасі silver: `size` процедур сегмента C у CPV 0913."""
    return _silver(*((f"p{index:06d}", _FOCUS_CPV, _FOCUS_SEGMENT) for index in range(size)))


def _sampled_items(*blocks: tuple[str, int]) -> pl.DataFrame:
    """Позиції, зібрані лише для частини сукупності: блоки (код одиниці, скільки процедур)."""
    rows: list[tuple[str, str | None, str | None]] = []
    for unit_code, count in blocks:
        offset = len(rows)
        rows.extend((f"p{offset + index:06d}", unit_code, "4") for index in range(count))
    return _items(*rows)


def _reference_csv(tmp_path: Path, body: str) -> Path:
    """Пише довідник порівнянності одиниць із заданими рядками."""
    path = tmp_path / "unit_comparability.csv"
    path.write_text("unit_code,comparability,title_uk,note\n" + body, encoding="utf-8")
    return path


def test_load_unit_comparability_when_file_valid_then_returns_code_to_grade_map(tmp_path: Path) -> None:
    # Arrange
    path = _reference_csv(tmp_path, "LTR,dimensional,літр,квант задає код\nH87,countable,штука,квант задає товар\n")

    # Act
    mapping = load_unit_comparability(path)

    # Assert
    assert mapping == {"LTR": "dimensional", "H87": "countable"}


def test_load_unit_comparability_when_grade_outside_vocabulary_then_schema_error_names_code_and_value(
    tmp_path: Path,
) -> None:
    # Arrange
    path = _reference_csv(tmp_path, "LTR,physical,літр,вигадана градація\n")

    # Act / Assert
    with pytest.raises(SchemaError) as error:
        load_unit_comparability(path)
    message = str(error.value)
    assert "LTR" in message
    assert "physical" in message


@pytest.mark.parametrize("grade", ["", "   "])
def test_load_unit_comparability_when_grade_blank_then_schema_error_names_code(tmp_path: Path, grade: str) -> None:
    # Arrange
    path = _reference_csv(tmp_path, f"H87,countable,штука,квант задає товар\nLTR,{grade},літр,градації немає\n")

    # Act / Assert
    with pytest.raises(SchemaError, match="LTR"):
        load_unit_comparability(path)


def test_load_unit_comparability_when_code_duplicated_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    path = _reference_csv(tmp_path, "LTR,dimensional,літр,перший рядок\nLTR,countable,літр,другий рядок\n")

    # Act / Assert
    with pytest.raises(SchemaError, match="LTR"):
        load_unit_comparability(path)


def test_compute_when_unit_code_absent_from_reference_then_schema_error_lists_every_code(tmp_path: Path) -> None:
    # Arrange
    silver = _silver(("t1", _FOCUS_CPV, _FOCUS_SEGMENT), ("t2", _FOCUS_CPV, _FOCUS_SEGMENT))
    items = _items(("t1", "ZZZ", "2"), ("t2", "QQQ", "3"))

    # Act / Assert
    with pytest.raises(SchemaError) as error:
        _compute(tmp_path, silver, items)
    message = str(error.value)
    assert "QQQ" in message
    assert "ZZZ" in message


def test_compute_when_unit_code_blank_then_row_is_not_computable(tmp_path: Path) -> None:
    # Arrange
    silver = _silver(("t1", _FOCUS_CPV, _FOCUS_SEGMENT), ("t2", _FOCUS_CPV, _FOCUS_SEGMENT))
    items = _items(("t1", None, "2"), ("t2", "", "3"))

    # Act
    artifact = _compute(tmp_path, silver, items)

    # Assert
    assert artifact.overall.items_in_scope == 2
    assert (artifact.overall.n_dimensional, artifact.overall.n_countable, artifact.overall.n_all) == (0, 0, 0)


def test_compute_when_dimensional_unit_and_quantity_above_one_then_counted_in_all_three(tmp_path: Path) -> None:
    # Arrange / Act
    artifact = _one(tmp_path, "LTR", "2")

    # Assert
    counts = artifact.focus
    assert (counts.n_dimensional, counts.n_countable, counts.n_all) == (1, 1, 1)


def test_compute_when_dimensional_unit_and_quantity_one_then_only_in_n_all(tmp_path: Path) -> None:
    # Arrange / Act
    artifact = _one(tmp_path, "LTR", "1")

    # Assert
    counts = artifact.focus
    assert (counts.n_dimensional, counts.n_countable, counts.n_all) == (0, 0, 1)
    assert counts.degenerate_excluded == 1


def test_compute_when_countable_unit_and_quantity_above_one_then_counted_outside_dimensional(tmp_path: Path) -> None:
    # Arrange / Act
    artifact = _one(tmp_path, "H87", "2")

    # Assert
    counts = artifact.focus
    assert (counts.n_dimensional, counts.n_countable, counts.n_all) == (0, 1, 1)


def test_compute_when_comparability_none_then_counted_in_no_number(tmp_path: Path) -> None:
    # Arrange / Act
    artifact = _one(tmp_path, "E48", "2")

    # Assert
    counts = artifact.focus
    assert counts.items_in_scope == 1
    assert (counts.n_dimensional, counts.n_countable, counts.n_all) == (0, 0, 0)


def test_compute_when_tender_has_several_items_then_out_of_computation_scope(tmp_path: Path) -> None:
    # Arrange
    silver = _silver(("t1", _FOCUS_CPV, _FOCUS_SEGMENT))
    items = _items(("t1", "LTR", "500"), ("t1", "KGM", "20"))

    # Act
    artifact = _compute(tmp_path, silver, items)

    # Assert
    counts = artifact.focus
    assert counts.tenders_with_items == 1
    assert counts.single_item_tenders == 0
    assert (counts.items_in_scope, counts.n_dimensional, counts.n_countable, counts.n_all) == (0, 0, 0, 0)


@pytest.mark.parametrize("quantity", ["0", None])
def test_compute_when_quantity_missing_or_zero_then_not_counted(tmp_path: Path, quantity: str | None) -> None:
    # Arrange / Act
    artifact = _one(tmp_path, "LTR", quantity)

    # Assert
    counts = artifact.focus
    assert (counts.items_in_scope, counts.n_dimensional, counts.n_countable, counts.n_all) == (0, 0, 0, 0)


def test_compute_when_row_outside_focus_then_counted_only_in_overall_group(tmp_path: Path) -> None:
    # Arrange
    silver = _silver(("t1", _FOCUS_CPV, "B"), ("t2", "15890", _FOCUS_SEGMENT))
    items = _items(("t1", "LTR", "10"), ("t2", "LTR", "10"))

    # Act
    artifact = _compute(tmp_path, silver, items)

    # Assert
    assert artifact.overall.n_dimensional == 2
    assert artifact.focus.tenders_with_items == 0
    assert artifact.focus.n_dimensional == 0


def test_compute_when_extrapolated_lower_bound_reaches_threshold_then_epic_continues(tmp_path: Path) -> None:
    # Arrange
    silver = _focus_population(20_000)
    items = _sampled_items(("LTR", 30), ("E48", 30))

    # Act
    artifact = _compute(tmp_path, silver, items)

    # Assert
    assert artifact.focus.n_dimensional == 30
    assert artifact.estimate.population_total == 20_000
    assert artifact.estimate.extrapolated_low == pytest.approx(7547.0, abs=1.0)
    assert artifact.gate.epic_e4_continues is True
    assert artifact.gate.holds_on_countable_only is False
    assert artifact.gate.basis == "extrapolated_lower_bound"
    assert artifact.gate.provisional is True


def test_compute_when_extrapolated_lower_bound_below_threshold_then_epic_cancelled(tmp_path: Path) -> None:
    # Arrange
    silver = _focus_population(2_000)
    items = _sampled_items(("LTR", 30), ("E48", 30))

    # Act
    artifact = _compute(tmp_path, silver, items)

    # Assert
    assert artifact.estimate.population_total == 2_000
    assert artifact.estimate.extrapolated_low == pytest.approx(754.7, abs=1.0)
    assert artifact.gate.epic_e4_continues is False
    assert artifact.gate.holds_on_countable_only is False


def test_compute_when_population_counted_then_taken_from_silver_not_from_sample(tmp_path: Path) -> None:
    # Arrange
    silver = _focus_population(500).vstack(_silver(("x1", "15890", "B"), ("x2", _FOCUS_CPV, "B")))
    items = _sampled_items(("LTR", 3))

    # Act
    artifact = _compute(tmp_path, silver, items)

    # Assert
    assert artifact.estimate.population_total == 500
    assert artifact.estimate.n_max_possible == 3
    assert artifact.focus.tenders_with_items == 3


def test_compute_when_threshold_holds_only_on_countable_then_epic_cancelled_and_flagged(tmp_path: Path) -> None:
    # Arrange
    silver = _focus_population(20_000)
    items = _sampled_items(("H87", 30), ("E48", 30))

    # Act
    artifact = _compute(tmp_path, silver, items)

    # Assert
    assert artifact.focus.n_dimensional == 0
    assert artifact.focus.n_countable == 30
    assert artifact.estimate.extrapolated_low == pytest.approx(0.0)
    assert artifact.countable_estimate.extrapolated_low == pytest.approx(7547.0, abs=1.0)
    assert artifact.gate.epic_e4_continues is False
    assert artifact.gate.holds_on_countable_only is True
    assert artifact.gate.basis == "extrapolated_lower_bound"


def test_gate_when_direct_and_raw_count_meets_threshold_then_final_and_epic_continues(tmp_path: Path) -> None:
    # Arrange - зібрано всю клітинку, тому екстрапольована нижня межа (2996) поріг НЕ перетинає, а сира - так
    silver = _focus_population(3_000)
    items = _sampled_items(("LTR", 3_000))

    # Act
    artifact = _compute(tmp_path, silver, items, direct=True)

    # Assert
    assert artifact.focus.n_dimensional == 3_000
    assert artifact.gate.observed == 3_000.0
    assert artifact.gate.raw_n_dimensional == 3_000
    assert artifact.gate.basis == "direct_count"
    assert artifact.gate.provisional is False
    assert artifact.gate.epic_e4_continues is True
    assert artifact.estimate.extrapolated_low == pytest.approx(2996.16, abs=0.01)


def test_gate_when_direct_and_raw_count_below_threshold_then_epic_cancelled(tmp_path: Path) -> None:
    # Arrange - екстрапольована нижня межа (7547) поріг перетинає, сирий рахунок (30) - ні
    silver = _focus_population(20_000)
    items = _sampled_items(("LTR", 30), ("E48", 30))

    # Act
    artifact = _compute(tmp_path, silver, items, direct=True)

    # Assert
    assert artifact.estimate.extrapolated_low == pytest.approx(7547.0, abs=1.0)
    assert artifact.gate.observed == 30.0
    assert artifact.gate.basis == "direct_count"
    assert artifact.gate.provisional is False
    assert artifact.gate.epic_e4_continues is False
    assert artifact.gate.holds_on_countable_only is False


def test_gate_when_direct_and_only_countable_meets_threshold_then_epic_cancelled_and_flagged(tmp_path: Path) -> None:
    # Arrange
    silver = _focus_population(3_000)
    items = _sampled_items(("H87", 3_000))

    # Act
    artifact = _compute(tmp_path, silver, items, direct=True)

    # Assert
    assert (artifact.focus.n_dimensional, artifact.focus.n_countable) == (0, 3_000)
    assert artifact.gate.observed == 0.0
    assert artifact.gate.epic_e4_continues is False
    assert artifact.gate.holds_on_countable_only is True
    assert artifact.gate.provisional is False


def test_gate_when_not_direct_then_matches_existing_provisional_behaviour(tmp_path: Path) -> None:
    # Arrange
    silver = _focus_population(20_000)
    items = _sampled_items(("LTR", 30), ("E48", 30))

    # Act
    artifact = _compute(tmp_path, silver, items, direct=False)

    # Assert
    assert artifact.gate.observed == pytest.approx(7547.0, abs=1.0)
    assert artifact.gate.raw_n_dimensional == 30
    assert artifact.gate.basis == "extrapolated_lower_bound"
    assert artifact.gate.provisional is True
    assert artifact.gate.epic_e4_continues is True


def test_compute_price_feasibility_when_direct_true_then_population_estimate_still_present(tmp_path: Path) -> None:
    # Arrange
    silver = _focus_population(20_000)
    items = _sampled_items(("LTR", 30), ("E48", 30))

    # Act
    metrics = _compute(tmp_path, silver, items, direct=True).as_metrics()

    # Assert
    estimate = metrics["population_estimate"]
    assert (estimate["numerator"], estimate["population_total"]) == ("n_dimensional", 20_000)
    assert (estimate["observed"], estimate["n_max_possible"]) == (30, 60)
    assert estimate["share"] == 0.5
    assert estimate["extrapolated_point"] == 10_000.0
    assert estimate["extrapolated_low"] == pytest.approx(7547.0, abs=1.0)
    assert metrics["countable_estimate"]["numerator"] == "n_countable"
    assert metrics["countable_estimate"]["observed"] == 30
    assert "прям" in metrics["basis_note"]


def test_compute_price_feasibility_when_direct_true_then_overall_group_covers_full_basket(tmp_path: Path) -> None:
    """Група (a) в прямому режимі суцільного збору - весь кошик CPV, не лише префікс 0913 групи (b)."""
    # Arrange: t1/t2 у фокусі (0913), t3 - інший код кошика (15890), теж сегмент C
    silver = _silver(
        ("t1", _FOCUS_CPV, _FOCUS_SEGMENT), ("t2", _FOCUS_CPV, _FOCUS_SEGMENT), ("t3", "15890", _FOCUS_SEGMENT)
    )
    items = _items(("t1", "LTR", "4"), ("t2", "LTR", "4"), ("t3", "LTR", "4"))

    # Act
    metrics = _compute(tmp_path, silver, items, direct=True).as_metrics()

    # Assert
    overall, focus = metrics["groups"][0], metrics["groups"][1]
    assert (overall["group"], focus["group"]) == ("all", "focus")
    assert (overall["n_all"], focus["n_all"]) == (3, 2)
    assert "суцільного збору" in overall["rule"]
    assert "суцільного збору" in metrics["base_note"]


def test_compute_when_mixed_sample_then_counts_and_unit_distribution_are_exact(tmp_path: Path) -> None:
    # Arrange
    silver = _silver(
        ("t1", _FOCUS_CPV, _FOCUS_SEGMENT),
        ("t2", _FOCUS_CPV, _FOCUS_SEGMENT),
        ("t3", "09134", _FOCUS_SEGMENT),
        ("t4", _FOCUS_CPV, "B"),
        ("t5", "15890", _FOCUS_SEGMENT),
        ("t6", _FOCUS_CPV, _FOCUS_SEGMENT),
        ("t7", _FOCUS_CPV, _FOCUS_SEGMENT),
        ("t8", _FOCUS_CPV, _FOCUS_SEGMENT),
    )
    items = _items(
        ("t1", "LTR", "1000"),
        ("t2", "LTR", "1"),
        ("t3", "H87", "5"),
        ("t4", "KGM", "20"),
        ("t5", "LTR", "300"),
        ("t6", "LTR", "10"),
        ("t6", "H87", "3"),
        ("t7", "LTR", None),
        ("t8", "E48", "12"),
        ("t9", "LTR", "5"),
    )

    # Act
    artifact = _compute(tmp_path, silver, items)

    # Assert
    assert (artifact.input_rows, artifact.joined_rows) == (10, 9)
    assert (artifact.overall.tenders_with_items, artifact.overall.single_item_tenders) == (8, 7)
    assert artifact.overall.items_in_scope == 6
    assert (artifact.overall.n_dimensional, artifact.overall.n_countable, artifact.overall.n_all) == (3, 4, 5)
    assert (artifact.focus.tenders_with_items, artifact.focus.single_item_tenders) == (6, 5)
    assert artifact.focus.items_in_scope == 4
    assert (artifact.focus.n_dimensional, artifact.focus.n_countable, artifact.focus.n_all) == (1, 2, 3)
    assert [(row.unit_code, row.comparability, row.n_items) for row in artifact.focus_unit_codes] == [
        ("LTR", "dimensional", 2),
        ("E48", "none", 1),
        ("H87", "countable", 1),
    ]
    assert artifact.focus_unit_codes[0].share == pytest.approx(0.5)
    assert artifact.gate.raw_n_dimensional == 1
    assert artifact.estimate.population_total == 6
    assert artifact.gate.epic_e4_continues is False


def test_compute_when_sample_mixed_then_metrics_carry_both_groups_and_gate(tmp_path: Path) -> None:
    # Arrange
    silver = _silver(("t1", _FOCUS_CPV, _FOCUS_SEGMENT), ("t2", "15890", "B"))
    items = _items(("t1", "LTR", "8"), ("t2", "KGM", "9"))

    # Act
    metrics = _compute(tmp_path, silver, items).as_metrics()

    # Assert
    groups = {group["group"]: group for group in metrics["groups"]}
    assert groups["all"]["n_dimensional"] == 2
    assert groups["focus"]["n_dimensional"] == 1
    assert groups["focus"]["share_all"]["ci_high"] >= groups["focus"]["share_all"]["point"]
    assert metrics["population_estimate"]["population_total"] == 1
    assert metrics["population_estimate"]["numerator"] == "n_dimensional"
    assert metrics["gate"]["min_procedures"] == GATE_MIN_PROCEDURES
    assert metrics["gate"]["basis"] == "extrapolated_lower_bound"
    assert metrics["gate"]["epic_e4_continues"] is False
    assert metrics["gate"]["provisional"] is True


def test_load_unit_comparability_when_file_absent_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "unit_comparability.csv"

    # Act / Assert
    with pytest.raises(SchemaError, match="не знайдено"):
        load_unit_comparability(path)


def test_load_unit_comparability_when_column_absent_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "unit_comparability.csv"
    path.write_text("unit_code,comparability,title_uk\nLTR,dimensional,літр\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="note"):
        load_unit_comparability(path)


def test_compute_when_items_file_absent_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    silver_path = tmp_path / "tenders.parquet"
    _silver(("t1", _FOCUS_CPV, _FOCUS_SEGMENT)).write_parquet(silver_path)

    # Act / Assert
    with pytest.raises(SchemaError, match="файл не знайдено"):
        compute_price_feasibility(silver_path, tmp_path / "items.parquet", _COMPARABILITY)


def test_compute_when_items_lack_quantity_column_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    silver_path, items_path = _write(
        tmp_path, _silver(("t1", _FOCUS_CPV, _FOCUS_SEGMENT)), _items(("t1", "LTR", "2")).drop("quantity")
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="quantity"):
        compute_price_feasibility(silver_path, items_path, _COMPARABILITY)


def test_compute_when_reference_empty_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    silver_path, items_path = _write(tmp_path, _silver(("t1", _FOCUS_CPV, _FOCUS_SEGMENT)), _items(("t1", "LTR", "2")))

    # Act / Assert
    with pytest.raises(SchemaError, match="порожній"):
        compute_price_feasibility(silver_path, items_path, {})
