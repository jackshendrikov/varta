from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from tests.unit.analysis.tables import bunching_row, bunching_table
from varta.core.exceptions import SchemaError
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.bunching import compute_bunching
from varta.services.etl.external import load_threshold_rows

_THRESHOLDS_CSV = Path(__file__).parents[3] / "data" / "external" / "thresholds.csv"
_REGIME_DAY = date(2023, 6, 1)


@pytest.fixture
def resolver() -> ThresholdResolver:
    return ThresholdResolver(load_threshold_rows(_THRESHOLDS_CSV))


def _row(value_kop: int, **overrides: Any) -> dict[str, Any]:
    """Рядок silver у режимі постанови № 1178; перевизначається лише те, що перевіряє тест."""
    return bunching_row(value_kop, **overrides)


def _write(tmp_path: Path, *rows: dict[str, Any]) -> Path:
    """Матеріалізує синтетичний зріз silver у Parquet."""
    path = tmp_path / "tenders.parquet"
    bunching_table(list(rows)).write_parquet(path)
    return path


def _cell(cells: tuple[Any, ...], threshold_kop: int, **keys: Any) -> Any:
    """Єдина клітинка блоку із заданим порогом і ключами групи."""
    matched = [
        cell
        for cell in cells
        if cell.threshold_kop == threshold_kop and all(getattr(cell, name) == value for name, value in keys.items())
    ]
    assert len(matched) == 1
    return matched[0]


def test_compute_bunching_when_rows_are_in_regime_then_all_retained(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, *(_row(4_950_000) for _ in range(3)), *(_row(5_050_000) for _ in range(2)))

    artifact = compute_bunching(path, resolver)

    assert (artifact.report.input_rows, artifact.report.retained_rows) == (5, 5)


def test_compute_bunching_when_values_bunch_below_threshold_then_ratio_counted(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, *(_row(4_950_000) for _ in range(6)), *(_row(5_050_000) for _ in range(2)))

    artifact = compute_bunching(path, resolver)

    cell = _cell(artifact.report.salient, 5_000_000, year=2023)
    assert (cell.n_below, cell.n_above, cell.density_ratio) == (6, 2, 3.0)


def test_compute_bunching_when_row_is_not_hryvnia_then_excluded(tmp_path: Path, resolver: ThresholdResolver) -> None:
    path = _write(tmp_path, _row(4_950_000), _row(4_950_000, currency="USD"))

    artifact = compute_bunching(path, resolver)

    assert (artifact.report.retained_rows, _cell(artifact.report.salient, 5_000_000, year=2023).n_below) == (1, 1)


def test_compute_bunching_when_row_in_deferred_window_then_excluded(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # 01.08.2022: disclosure = deferred у thresholds.csv, звіти про договори тоді не оприлюднювалися
    path = _write(tmp_path, _row(4_950_000, regime_date=date(2022, 8, 1)))

    artifact = compute_bunching(path, resolver)

    reasons = {item.reason: item.n_rows for item in artifact.report.exclusions}
    assert (artifact.report.retained_rows, reasons["deferred_disclosure"]) == (0, 1)


def test_compute_bunching_when_row_in_ambiguous_window_then_excluded(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _row(4_950_000, regime_date=date(2022, 2, 10)))

    artifact = compute_bunching(path, resolver)

    reasons = {item.reason: item.n_rows for item in artifact.report.exclusions}
    assert (artifact.report.retained_rows, reasons["ambiguous_window"]) == (0, 1)


def test_compute_bunching_when_row_precedes_reference_coverage_then_no_ladder(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _row(4_950_000, regime_date=date(2021, 11, 17)))

    artifact = compute_bunching(path, resolver)

    reasons = {item.reason: item.n_rows for item in artifact.report.exclusions}
    assert (artifact.report.retained_rows, reasons["no_ladder"]) == (0, 1)


def test_compute_bunching_when_regime_date_is_missing_then_excluded_without_mismatch(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _row(4_950_000, regime_date=None, year=2023, threshold_ambiguous=None))

    artifact = compute_bunching(path, resolver)

    reasons = {item.reason: item.n_rows for item in artifact.report.exclusions}
    assert (artifact.report.retained_rows, reasons["no_ladder"], artifact.ambiguous_mismatch_rows) == (0, 1, 0)


def test_compute_bunching_when_value_is_lot_sum_of_many_lots_then_excluded(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(
        tmp_path, _row(4_950_000, value_source="lot", n_lots=1), _row(4_950_000, value_source="lot", n_lots=3)
    )

    artifact = compute_bunching(path, resolver)

    reasons = {item.reason: item.n_rows for item in artifact.report.exclusions}
    assert (artifact.report.retained_rows, reasons["multi_lot_value"]) == (1, 1)


def test_compute_bunching_when_category_is_works_then_ladder_holds_own_thresholds(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # для робіт чинні пороги - 50 000 і 1 500 000 грн; нульова смуга-підлога порогом не є
    path = _write(tmp_path, _row(4_950_000, category="works", cpv2="45"))

    artifact = compute_bunching(path, resolver)

    assert [cell.threshold_kop for cell in artifact.report.categorical] == [5_000_000, 150_000_000]


def test_compute_bunching_when_category_is_goods_then_ladder_holds_own_thresholds(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _row(4_950_000, category="goods"))

    artifact = compute_bunching(path, resolver)

    assert [cell.threshold_kop for cell in artifact.report.categorical] == [5_000_000, 10_000_000]


def test_compute_bunching_when_silver_flag_contradicts_predicate_then_mismatch_counted(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _row(4_950_000, regime_date=date(2022, 2, 10), threshold_ambiguous=False))

    artifact = compute_bunching(path, resolver)

    assert artifact.ambiguous_mismatch_rows == 1


def test_compute_bunching_when_year_column_contradicts_regime_date_then_mismatch_counted(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _row(4_950_000, year=2022), _row(4_950_000))

    artifact = compute_bunching(path, resolver)

    assert (artifact.year_mismatch_rows, artifact.regime_days) == (1, 1)


def test_compute_bunching_when_vat_flag_known_then_subgroup_cells_built(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(
        tmp_path,
        *(_row(4_950_000, value_vat_included=True) for _ in range(2)),
        _row(4_950_000, value_vat_included=False),
        _row(4_950_000),
    )

    artifact = compute_bunching(path, resolver)

    result = (
        _cell(artifact.report.by_vat, 5_000_000, vat_included=True, year=2023).n_below,
        _cell(artifact.report.by_vat, 5_000_000, vat_included=False, year=2023).n_below,
    )
    assert result == (2, 1)


def test_compute_bunching_when_frame_lacks_column_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = tmp_path / "tenders.parquet"
    pl.DataFrame({"regime_date": [_REGIME_DAY]}, schema={"regime_date": pl.Date}).write_parquet(path)

    with pytest.raises(SchemaError):
        compute_bunching(path, resolver)


def test_compute_bunching_when_frame_is_missing_then_schema_error(tmp_path: Path, resolver: ThresholdResolver) -> None:
    with pytest.raises(SchemaError):
        compute_bunching(tmp_path / "absent.parquet", resolver)


def test_compute_bunching_when_frame_is_not_parquet_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = tmp_path / "tenders.parquet"
    path.write_text("не parquet", encoding="utf-8")

    with pytest.raises(SchemaError):
        compute_bunching(path, resolver)


def test_as_metrics_when_artifact_built_then_agreement_block_present(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _row(4_950_000), _row(5_050_000))

    metrics = compute_bunching(path, resolver).as_metrics()

    result = (metrics["silver_agreement"]["regime_days"], metrics["input_rows"], len(metrics["controls"]))
    # 6 контрольних значень x (1 рік + пул за всі роки) = 12 клітинок
    assert result == (1, 2, 12)
