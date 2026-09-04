from datetime import date
from pathlib import Path

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.domain.segments import Segment, SegmentMap
from varta.services.etl.external import (
    _read_csv,
    _validate_cpi_deflator,
    _validate_cpv_category_map,
    _validate_ecatalog_rules,
    _validate_edrpou_cross_check,
    _validate_enrichment_basket,
    _validate_procurement_segments,
    _validate_thresholds,
    load_external_references,
    load_segment_map,
    load_threshold_rows,
)

_THRESHOLDS_CSV = Path(__file__).resolve().parents[4] / "data" / "external" / "thresholds.csv"

_ROOT = Path(__file__).resolve().parents[4]
_EXTERNAL_DIR = _ROOT / "data" / "external"

_THRESHOLD_ROW: dict[str, object] = {
    "valid_from": date(2022, 1, 1),
    "valid_to": date(2022, 2, 27),
    "category": "all",
    "buyer_kind": "general",
    "threshold_uah": 0,
    "obligation": "report",
    "disclosure": "mandatory",
    "legal_source": "Закон 922",
    "legal_article": "ст. 3",
    "note": "",
}


def _thresholds_frame(*rows: dict[str, object]) -> pl.DataFrame:
    return pl.DataFrame([_THRESHOLD_ROW | row for row in rows])


def _cpi_months(n: int) -> list[tuple[int, int]]:
    """n послідовних місяців, починаючи з 2022-01."""
    return [(2022 + i // 12, i % 12 + 1) for i in range(n)]


def test_load_external_references_when_real_data_then_all_eight_loaded(tmp_path: Path) -> None:
    # Act
    report = load_external_references(_EXTERNAL_DIR, tmp_path)

    # Assert
    names = {ref.name for ref in report.references}
    assert names == {
        "thresholds",
        "ecatalog_rules",
        "cpi_deflator",
        "cpv_category_map",
        "enrichment_basket",
        "edrpou_validation",
        "edrpou_placeholders",
        "procurement_segments",
    }
    assert len(report.references) == 8
    assert all(ref.rows > 0 for ref in report.references)
    metrics = report.as_metrics()["references"]
    for ref in report.references:
        assert metrics[ref.name]["rows"] == ref.rows
        assert (tmp_path / f"{ref.name}.parquet").exists()


def test_load_threshold_rows_when_real_data_then_rows_parsed_with_open_period() -> None:
    rows = load_threshold_rows(_THRESHOLDS_CSV)

    assert len(rows) > 0
    assert any(row.valid_to is None for row in rows)
    assert {row.disclosure for row in rows} <= {"mandatory", "voluntary", "deferred"}


def test_load_threshold_rows_when_periods_overlap_then_schema_error(tmp_path: Path) -> None:
    # інваріант неперетинності (all, general) має ловитися вже на завантаженні, не пізніше
    broken = _THRESHOLDS_CSV.read_text(encoding="utf-8").replace("2022-02-27,all,general", "2022-06-30,all,general", 1)
    path = tmp_path / "thresholds.csv"
    path.write_text(broken, encoding="utf-8")

    with pytest.raises(SchemaError):
        load_threshold_rows(path)


def test_validate_thresholds_when_category_not_allowed_then_schema_error() -> None:
    # Arrange
    frame = _thresholds_frame({"category": "hardware"})

    # Act / Assert
    with pytest.raises(SchemaError, match="category"):
        _validate_thresholds(frame)


def test_validate_thresholds_when_disclosure_blank_then_schema_error() -> None:
    # Arrange
    frame = _thresholds_frame({"disclosure": ""})

    # Act / Assert
    with pytest.raises(SchemaError, match="disclosure"):
        _validate_thresholds(frame)


def test_validate_thresholds_when_periods_overlap_then_schema_error() -> None:
    # Arrange: другий рядок goods/general починається до того, як завершився перший
    frame = _thresholds_frame(
        {"category": "goods", "valid_from": date(2022, 1, 1), "valid_to": date(2022, 6, 30)},
        {"category": "goods", "valid_from": date(2022, 6, 1), "valid_to": date(2022, 12, 31)},
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="перетинаються"):
        _validate_thresholds(frame)


def test_validate_thresholds_when_all_category_has_gap_then_schema_error() -> None:
    # Arrange: між 2022-02-27 і 2022-03-05 немає жодного рядка category=all
    frame = _thresholds_frame(
        {"valid_from": date(2022, 1, 1), "valid_to": date(2022, 2, 27)},
        {"valid_from": date(2022, 3, 5), "valid_to": None},
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="розрив"):
        _validate_thresholds(frame)


def test_validate_thresholds_when_all_category_last_row_closed_then_schema_error() -> None:
    # Arrange
    frame = _thresholds_frame({"valid_from": date(2022, 1, 1), "valid_to": date(2022, 12, 31)})

    # Act / Assert
    with pytest.raises(SchemaError, match="відкрит"):
        _validate_thresholds(frame)


def test_validate_thresholds_when_category_null_then_schema_error() -> None:
    # Arrange
    frame = _thresholds_frame({"category": None})

    # Act / Assert
    with pytest.raises(SchemaError, match="category"):
        _validate_thresholds(frame)


def test_validate_thresholds_when_threshold_uah_null_then_schema_error() -> None:
    # Arrange
    frame = _thresholds_frame({"threshold_uah": None})

    # Act / Assert
    with pytest.raises(SchemaError, match="threshold_uah"):
        _validate_thresholds(frame)


def test_validate_thresholds_when_valid_from_after_valid_to_then_schema_error() -> None:
    # Arrange
    frame = _thresholds_frame({"valid_from": date(2024, 1, 1), "valid_to": date(2023, 1, 1)})

    # Act / Assert
    with pytest.raises(SchemaError, match="valid_from"):
        _validate_thresholds(frame)


def test_validate_thresholds_when_open_ended_row_not_last_then_schema_error() -> None:
    # Arrange: goods/general має відкритий рядок з 2022-10-19, а після нього ще один закритий рядок
    frame = _thresholds_frame(
        {"category": "goods", "valid_from": date(2022, 10, 19), "valid_to": None},
        {"category": "goods", "valid_from": date(2026, 9, 1), "valid_to": date(2026, 12, 31)},
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="не останній у групі"):
        _validate_thresholds(frame)


def test_validate_cpi_deflator_when_row_count_not_48_then_schema_error() -> None:
    # Arrange
    frame = pl.DataFrame(
        {
            "year": [2022],
            "month": [1],
            "cpi_mom": ["101.3"],
            "cpi_yoy": ["110.0"],
            "cpi_index_base_2022_01": ["100.0"],
            "source": ["Держстат"],
        }
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="48"):
        _validate_cpi_deflator(frame)


def test_validate_cpi_deflator_when_month_missing_then_schema_error() -> None:
    # Arrange: 48 рядків, але лютий 2022 продубльовано замість березня - березень випадає з ряду
    months = _cpi_months(48)
    months[2] = months[1]
    frame = pl.DataFrame(
        {
            "year": [y for y, _ in months],
            "month": [m for _, m in months],
            "cpi_mom": ["100.0"] * 48,
            "cpi_yoy": ["100.0"] * 48,
            "cpi_index_base_2022_01": ["100.0"] * 48,
            "source": ["Держстат"] * 48,
        }
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="пропущений або дубльований"):
        _validate_cpi_deflator(frame)


def test_validate_cpi_deflator_when_chain_diverges_from_control_column_then_schema_error() -> None:
    # Arrange: 48 послідовних місяців, але контрольна колонка не узгоджена з ланцюгом cpi_mom
    months = _cpi_months(48)
    frame = pl.DataFrame(
        {
            "year": [y for y, _ in months],
            "month": [m for _, m in months],
            "cpi_mom": ["110.0"] * 48,
            "cpi_yoy": ["100.0"] * 48,
            "cpi_index_base_2022_01": ["100.0"] * 48,
            "source": ["Держстат"] * 48,
        }
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="розбіжність понад"):
        _validate_cpi_deflator(frame)


def test_validate_cpv_category_map_when_division_duplicated_then_schema_error() -> None:
    # Arrange
    frame = pl.DataFrame({"cpv_division": ["09", "09"], "category": ["goods", "goods"], "division_name": ["a", "b"]})

    # Act / Assert
    with pytest.raises(SchemaError, match="унікальний"):
        _validate_cpv_category_map(frame)


def test_validate_cpv_category_map_when_category_not_allowed_then_schema_error() -> None:
    # Arrange
    frame = pl.DataFrame(
        {"cpv_division": ["45"], "category": ["current_repair"], "division_name": ["Будівельні роботи"]}
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="category"):
        _validate_cpv_category_map(frame)


def test_validate_enrichment_basket_when_code_outside_prefix_then_schema_error() -> None:
    # Arrange
    frame = pl.DataFrame({"cpv_code": ["09130000-9", "15111000-9"], "label": ["Нафта", "Яловичина"]})

    # Act / Assert
    with pytest.raises(SchemaError, match="0913"):
        _validate_enrichment_basket(frame)


def test_validate_ecatalog_rules_when_obligation_not_ecatalog_then_schema_error() -> None:
    # Arrange
    frame = pl.DataFrame(
        {
            "valid_from": [date(2023, 1, 1)],
            "valid_to": [None],
            "cpv_prefix": ["33"],
            "list_ref": ["перелік"],
            "threshold_uah": [50000],
            "obligation": ["open_tender"],
            "legal_source": ["Постанова 1178"],
            "legal_article": ["п. 11-1"],
            "note": [""],
        },
        schema_overrides={"valid_to": pl.Date},
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="ecatalog"):
        _validate_ecatalog_rules(frame)


def test_validate_edrpou_cross_check_when_exclude_matches_validation_pattern_then_schema_error() -> None:
    # Arrange: заглушка помилково повторює правило валідності будь-якого ЄДРПОУ - викине всі юрособи з аналізу
    placeholders = pl.DataFrame(
        {"value": [r"^\d{8}$"], "kind": ["pattern"], "action": ["exclude"], "description": ["помилка"]}
    )
    validation = pl.DataFrame(
        {
            "rule_id": ["legal_entity_format"],
            "kind": ["pattern"],
            "pattern_or_rule": [r"^\d{8}$"],
            "applies_to": ["legal_entity"],
            "description": ["Код ЄДРПОУ - вісім цифр."],
        }
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="збігається з правилом валідності"):
        _validate_edrpou_cross_check(placeholders, validation)


def test_read_csv_when_column_missing_from_header_then_schema_error(tmp_path: Path) -> None:
    # Arrange: cpi_deflator.csv без колонки source - позиційне читання інакше мовчки дало б source=None
    path = tmp_path / "cpi_deflator.csv"
    path.write_text("year,month,cpi_mom,cpi_yoy,cpi_index_base_2022_01\n2022,1,101.3,110.0,100.0\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="колон"):
        _read_csv(
            path,
            {
                "year": pl.Int64,
                "month": pl.Int64,
                "cpi_mom": pl.String,
                "cpi_yoy": pl.String,
                "cpi_index_base_2022_01": pl.String,
                "source": pl.String,
            },
        )


def test_validate_edrpou_cross_check_when_candidate_matches_validation_pattern_then_no_error() -> None:
    # Arrange: kind=candidate не виключається автоматично, тому збіг з правилом валідності тут не помилка
    placeholders = pl.DataFrame(
        {"value": [r"^\d{8}$"], "kind": ["pattern"], "action": ["candidate"], "description": ["кандидат"]}
    )
    validation = pl.DataFrame(
        {
            "rule_id": ["legal_entity_format"],
            "kind": ["pattern"],
            "pattern_or_rule": [r"^\d{8}$"],
            "applies_to": ["legal_entity"],
            "description": ["Код ЄДРПОУ - вісім цифр."],
        }
    )

    # Act
    _validate_edrpou_cross_check(placeholders, validation)  # не піднімає виняток


def test_load_segment_map_when_real_data_then_segment_map_with_known_mapping() -> None:
    # Act
    result = load_segment_map(_EXTERNAL_DIR / "procurement_segments.csv")

    # Assert
    assert isinstance(result, SegmentMap)
    assert result.of("reporting") == Segment.A
    assert result.of("aboveThreshold") == Segment.C
    assert result.of("complexAsset.arma") == Segment.X


def test_load_segment_map_when_segment_letter_unknown_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "procurement_segments.csv"
    path.write_text("procurement_method_type,segment,title_uk,note\nreporting,Z,Звіт про договір,-\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="segment"):
        load_segment_map(path)


def test_validate_procurement_segments_when_segment_letter_unknown_then_schema_error() -> None:
    # Arrange
    frame = pl.DataFrame(
        {"procurement_method_type": ["reporting"], "segment": ["D"], "title_uk": ["Звіт про договір"], "note": ["-"]}
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="segment"):
        _validate_procurement_segments(frame)


def test_validate_procurement_segments_when_method_type_repeats_then_schema_error() -> None:
    # Arrange
    frame = pl.DataFrame(
        {
            "procurement_method_type": ["reporting", "reporting"],
            "segment": ["A", "B"],
            "title_uk": ["Звіт", "Звіт"],
            "note": ["-", "-"],
        }
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="reporting"):
        _validate_procurement_segments(frame)


def test_validate_procurement_segments_when_method_type_blank_then_schema_error() -> None:
    # Arrange
    frame = pl.DataFrame({"procurement_method_type": [""], "segment": ["A"], "title_uk": ["Порожній"], "note": ["-"]})

    # Act / Assert
    with pytest.raises(SchemaError, match="procurement_method_type"):
        _validate_procurement_segments(frame)
