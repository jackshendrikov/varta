from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import ThresholdResolver, ThresholdRow
from varta.services.analysis.splitting import _stage_frame, compute_splitting
from varta.services.etl.external import PlaceholderRule, load_edrpou_placeholders

_UAH = "UAH"
_CPV5 = "45000"
_SQL_PATH = Path(__file__).resolve().parents[3] / "sql" / "indicators_splitting.sql"
_PLACEHOLDERS_CSV = Path(__file__).resolve().parents[3] / "data" / "external" / "edrpou_placeholders.csv"
_NO_PLACEHOLDERS: tuple[PlaceholderRule, ...] = ()


@pytest.fixture
def resolver() -> ThresholdResolver:
    """Мінімальний детермінований довідник: підлога all і власний поріг works, без прив'язки до реального CSV."""
    rows = (
        ThresholdRow(
            valid_from=date(2020, 1, 1),
            valid_to=None,
            category="all",
            buyer_kind="general",
            threshold_uah=0,
            obligation="publish",
            disclosure="mandatory",
            legal_source="test-floor",
        ),
        ThresholdRow(
            valid_from=date(2020, 1, 1),
            valid_to=None,
            category="works",
            buyer_kind="general",
            threshold_uah=10_000,
            obligation="tender",
            disclosure="mandatory",
            legal_source="test-works",
        ),
    )
    return ThresholdResolver(rows)


_ROW_SEQ = iter(range(1, 1_000_000))


def _row(
    buyer_id: str, supplier_id: str, regime_date: date | None, value_kop: int | None, **overrides: Any
) -> dict[str, Any]:
    """Мінімальний рядок silver, потрібний для SQL серій дроблення."""
    base: dict[str, Any] = {
        "id": f"t{next(_ROW_SEQ)}",
        "buyer_id": buyer_id,
        "supplier_id": supplier_id,
        "cpv5": _CPV5,
        "currency": _UAH,
        "regime_date": regime_date,
        "category": "works",
        "tender_value_kop": value_kop,
    }
    base.update(overrides)
    return base


def _write(tmp_path: Path, *rows: dict[str, Any]) -> Path:
    """Матеріалізує синтетичний зріз silver у Parquet зі схемою, узгодженою з indicators_splitting.sql."""
    path = tmp_path / "tenders.parquet"
    frame = pl.DataFrame(
        rows,
        schema={
            "id": pl.String,
            "buyer_id": pl.String,
            "supplier_id": pl.String,
            "cpv5": pl.String,
            "currency": pl.String,
            "regime_date": pl.Date,
            "category": pl.String,
            "tender_value_kop": pl.Int64,
        },
    )
    frame.write_parquet(path)
    return path


def _last(frame: pl.DataFrame, buyer_id: str) -> dict[str, Any]:
    """Останній (за regime_date) рядок групи buyer_id для перевірки накопиченої серії."""
    rows = frame.filter(pl.col("buyer_id") == buyer_id).sort("regime_date").to_dicts()
    return rows[-1]


# ── DuckDB-вікно: три обов'язкові синтетичні кейси ───────────────────────────


def test_stage_frame_when_series_has_5_contracts_in_20_days_then_full_series_on_last_row(tmp_path: Path) -> None:
    dates = [date(2023, 1, 1), date(2023, 1, 5), date(2023, 1, 10), date(2023, 1, 15), date(2023, 1, 20)]
    values = [100_00, 200_00, 300_00, 400_00, 500_00]
    path = _write(tmp_path, *(_row("B1", "S1", day, value) for day, value in zip(dates, values, strict=True)))

    frame = _stage_frame(path, _SQL_PATH)

    last = _last(frame, "B1")
    assert last["series_length"] == 5
    assert last["series_sum_kop"] == sum(values)
    assert last["series_max_value_kop"] == max(values)
    assert last["series_start_date"] == dates[0]


def test_stage_frame_when_series_has_2_contracts_within_30_days_then_length_2(tmp_path: Path) -> None:
    path = _write(tmp_path, _row("B2", "S2", date(2023, 2, 1), 1_000_00), _row("B2", "S2", date(2023, 2, 20), 2_000_00))

    frame = _stage_frame(path, _SQL_PATH)

    last = _last(frame, "B2")
    assert last["series_length"] == 2
    assert last["series_sum_kop"] == 3_000_00
    assert last["series_start_date"] == date(2023, 2, 1)


def test_stage_frame_when_gap_is_40_days_then_first_contract_falls_out_of_window(tmp_path: Path) -> None:
    path = _write(tmp_path, _row("B3", "S3", date(2023, 3, 1), 5_000_00), _row("B3", "S3", date(2023, 4, 10), 6_000_00))

    frame = _stage_frame(path, _SQL_PATH)

    last = _last(frame, "B3")
    assert last["series_length"] == 1
    assert last["series_sum_kop"] == 6_000_00
    assert last["series_start_date"] == date(2023, 4, 10)


def test_stage_frame_when_value_is_missing_then_row_kept_in_null_branch(tmp_path: Path) -> None:
    path = _write(tmp_path, _row("B4", "S4", date(2023, 5, 1), None))

    frame = _stage_frame(path, _SQL_PATH)

    assert frame.height == 1
    row = frame.to_dicts()[0]
    assert row["series_length"] is None
    assert row["series_sum_kop"] is None
    assert row["series_max_value_kop"] is None
    assert row["series_start_date"] is None
    # цілісність гроші: сума не перетворюється на float/decimal навіть коли колонка типізована
    assert frame.schema["series_sum_kop"] == pl.Int64


def test_stage_frame_when_regime_date_is_missing_then_row_kept_in_null_branch(tmp_path: Path) -> None:
    path = _write(tmp_path, _row("B5", "S5", None, 1_000_00))

    frame = _stage_frame(path, _SQL_PATH)

    assert frame.height == 1
    row = frame.to_dicts()[0]
    assert row["series_length"] is None
    assert row["value_kop"] == 1_000_00


# ── compute_splitting: облік входу і схемні помилки ──────────────────────────


def test_compute_splitting_when_row_has_no_value_then_counted_as_input_and_excluded(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = _write(tmp_path, _row("B6", "S6", date(2023, 6, 1), 1_000_00), _row("B6", "S6", date(2023, 6, 2), None))

    artifact = compute_splitting(path, resolver, _SQL_PATH, _NO_PLACEHOLDERS)

    assert artifact.report.input_rows == 2
    assert artifact.report.retained_rows == 1


def test_compute_splitting_when_series_sum_crosses_threshold_then_flagged_and_group_3plus(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # Поріг works = 10 000 грн (1 000 000 коп); кожен договір окремо (400 000 коп) під ним,
    # сума трьох (1 200 000 коп) - над ним
    dates = [date(2023, 6, 1), date(2023, 6, 10), date(2023, 6, 20)]
    path = _write(tmp_path, *(_row("B7", "S7", day, 400_000) for day in dates))

    artifact = compute_splitting(path, resolver, _SQL_PATH, _NO_PLACEHOLDERS)

    assert artifact.report.retained_rows == 3
    assert artifact.report.groups_3plus == 1
    assert artifact.report.crosses_threshold_rows == 1


def test_compute_splitting_when_frame_lacks_column_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    path = tmp_path / "tenders.parquet"
    pl.DataFrame({"buyer_id": ["B1"]}, schema={"buyer_id": pl.String}).write_parquet(path)

    with pytest.raises(SchemaError):
        compute_splitting(path, resolver, _SQL_PATH, _NO_PLACEHOLDERS)


def test_compute_splitting_when_frame_is_missing_then_schema_error(tmp_path: Path, resolver: ThresholdResolver) -> None:
    with pytest.raises(SchemaError):
        compute_splitting(tmp_path / "absent.parquet", resolver, _SQL_PATH, _NO_PLACEHOLDERS)


def test_compute_splitting_when_supplier_is_placeholder_then_series_excluded_not_counted(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # П'ять різних невідомих постачальників, замаскованих тим самим кодом-заглушкою "0000000000",
    # не мають утворювати серію дроблення - це п'ять окремих контрагентів, а не один.
    placeholder = "0" * 10
    dates = [date(2023, 7, 1), date(2023, 7, 5), date(2023, 7, 10), date(2023, 7, 15), date(2023, 7, 20)]
    path = _write(tmp_path, *(_row("B8", placeholder, day, 400_000) for day in dates))
    placeholders = (PlaceholderRule(value=placeholder, kind="literal", action="exclude", description="test"),)

    artifact = compute_splitting(path, resolver, _SQL_PATH, placeholders)

    assert artifact.report.retained_rows == 0
    assert artifact.report.groups_total == 0
    assert artifact.report.groups_3plus == 0


def test_compute_splitting_when_supplier_matches_real_placeholder_pattern_then_excluded(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # edrpou_placeholders.csv кодує заглушки шаблонами (kind=pattern: ^0{8}$, ^0{10}$), не літералами -
    # тест на kind=literal вище не покриває цю гілку _is_placeholder(); тут беремо реальний довідник.
    placeholder = "0" * 10
    path = _write(tmp_path, _row("B9", placeholder, date(2023, 8, 1), 400_000))
    placeholders = load_edrpou_placeholders(_PLACEHOLDERS_CSV)
    assert any(rule.kind == "pattern" for rule in placeholders), "довідник мав містити хоча б один pattern-рядок"

    artifact = compute_splitting(path, resolver, _SQL_PATH, placeholders)

    assert artifact.report.retained_rows == 0
    assert artifact.report.groups_total == 0


def test_compute_splitting_when_supplier_is_real_edrpou_then_not_excluded(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # негативний контроль до попереднього тесту: восьмизначний код, що НЕ складається з самих нулів,
    # не повинен збігтися з жодним pattern-правилом заглушки
    path = _write(tmp_path, _row("B10", "38351628", date(2023, 8, 1), 400_000))
    placeholders = load_edrpou_placeholders(_PLACEHOLDERS_CSV)

    artifact = compute_splitting(path, resolver, _SQL_PATH, placeholders)

    assert artifact.report.retained_rows == 1
    assert artifact.report.groups_total == 1
