import json
from pathlib import Path
from typing import Any

import pytest

from varta.viz.figures.verification import (
    _annotation,
    _Bar,
    _incomparable_note,
    _period,
    _read_method_types,
    plot_field_agreement,
    plot_method_type_distribution,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _field(
    field: str, share: float, ci_low: float, ci_high: float, n: int, total: int = 40000, incomparable: int = 0
) -> dict[str, Any]:
    counts = {"exact": n, "mismatch": total - n - incomparable, "missing_in_api": 0, "incomparable": incomparable}
    return {
        "field": field,
        "total": total,
        "counts": counts,
        "agreement": {"n": n, "total": total, "share": share, "ci_low": ci_low, "ci_high": ci_high},
    }


def _verification_payload() -> dict[str, Any]:
    return {
        "fields": [
            _field("tender_value", 0.99765, 0.99712, 0.99808, 39906),
            _field("published_date_vs_date_created", 0.8504, 0.8469, 0.8539, 34016),
            _field("buyer_id", 1.0, 0.99990, 1.0, 40000),
            _field("supplier_id", 0.996375, 0.99586, 0.99682, 39855, incomparable=145),
        ]
    }


def _population_payload() -> dict[str, Any]:
    types: list[dict[str, Any]] = [
        {"method_type": "reporting", "census_count": 12354445, "census_share": 0.8691887146587329},
        {"method_type": "aboveThreshold", "census_count": 911157, "census_share": 0.06410560016254664},
        {"method_type": "aboveThresholdEU", "census_count": 8446, "census_share": 0.0005942126808616379},
        {"method_type": "competitiveOrdering", "census_count": 732, "census_share": 5.149937039909057e-05},
    ]
    return {"method_type_distribution": {"types": types, "census_years": [2022, 2023, 2024, 2025]}}


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _assert_raster_and_vector(png_path: Path, svg_path: Path) -> None:
    assert png_path.exists() and svg_path.exists()
    assert png_path.suffix == ".png"
    assert svg_path.suffix == ".svg"
    assert png_path.read_bytes().startswith(PNG_MAGIC)
    assert b"<svg" in svg_path.read_bytes()


def test_field_agreement_when_metrics_valid_then_writes_png_and_svg(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "verification.json", _verification_payload())
    out_dir = tmp_path / "figures"

    png_path, svg_path = plot_field_agreement(metrics_path, out_dir)

    assert png_path == out_dir / "рисунок_3_1_uzhodzhenist.png"
    assert svg_path == out_dir / "рисунок_3_1_uzhodzhenist.svg"
    _assert_raster_and_vector(png_path, svg_path)


def test_incomparable_note_when_rows_are_incomparable_then_text_states_their_share() -> None:
    note = _incomparable_note(145, 40000)

    assert note == "непорівнянно 0,36 %"


def test_incomparable_note_when_no_incomparable_rows_then_note_is_absent() -> None:
    assert _incomparable_note(0, 40000) is None


def test_annotation_when_note_present_then_value_is_followed_by_note() -> None:
    bar = _Bar(label="Код постачальника", point=0.996375, ci_low=0.99586, ci_high=0.99682, note="непорівнянно 0,36 %")

    assert _annotation(bar) == "99,64 % (непорівнянно 0,36 %)"


def test_annotation_when_note_absent_then_only_value() -> None:
    bar = _Bar(label="Код замовника", point=1.0, ci_low=0.9999, ci_high=1.0)

    assert _annotation(bar) == "100,00 %"


def test_field_agreement_when_incomparable_rows_appear_then_figure_differs_from_clean_field(tmp_path: Path) -> None:
    clean = {"fields": [_field("supplier_id", 0.996375, 0.99586, 0.99682, 39855, incomparable=0)]}
    noted = {"fields": [_field("supplier_id", 0.996375, 0.99586, 0.99682, 39855, incomparable=145)]}

    _, clean_svg = plot_field_agreement(_write_json(tmp_path / "clean.json", clean), tmp_path / "clean")
    _, noted_svg = plot_field_agreement(_write_json(tmp_path / "noted.json", noted), tmp_path / "noted")

    assert clean_svg.read_bytes() != noted_svg.read_bytes()


def test_field_agreement_when_out_dir_absent_then_creates_directory(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "verification.json", _verification_payload())
    out_dir = tmp_path / "nested" / "figures"

    png_path, _ = plot_field_agreement(metrics_path, out_dir)

    assert out_dir.is_dir()
    assert png_path.parent == out_dir


def test_field_agreement_when_rendered_twice_then_files_are_byte_identical(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "verification.json", _verification_payload())

    first_png, first_svg = plot_field_agreement(metrics_path, tmp_path / "run1")
    second_png, second_svg = plot_field_agreement(metrics_path, tmp_path / "run2")

    assert first_png.read_bytes() == second_png.read_bytes()
    assert first_svg.read_bytes() == second_svg.read_bytes()


def test_field_agreement_when_dpi_reduced_then_png_is_smaller(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "verification.json", _verification_payload())

    coarse_png, _ = plot_field_agreement(metrics_path, tmp_path / "low", dpi=72)
    fine_png, _ = plot_field_agreement(metrics_path, tmp_path / "high", dpi=300)

    assert coarse_png.stat().st_size < fine_png.stat().st_size


def test_field_agreement_when_metrics_file_missing_then_raises_file_not_found(tmp_path: Path) -> None:
    metrics_path = tmp_path / "absent.json"

    with pytest.raises(FileNotFoundError):
        plot_field_agreement(metrics_path, tmp_path / "figures")


def test_field_agreement_when_agreement_key_absent_then_raises_key_error(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "verification.json", {"fields": [{"field": "tender_value"}]})

    with pytest.raises(KeyError):
        plot_field_agreement(metrics_path, tmp_path / "figures")


def test_field_agreement_when_field_has_no_label_then_raises_key_error(tmp_path: Path) -> None:
    payload = {"fields": [_field("field_without_label", 0.5, 0.49, 0.51, 20000)]}
    metrics_path = _write_json(tmp_path / "verification.json", payload)

    with pytest.raises(KeyError, match="field_without_label"):
        plot_field_agreement(metrics_path, tmp_path / "figures")


def test_method_type_distribution_when_metrics_valid_then_writes_png_and_svg(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "population_estimates.json", _population_payload())
    out_dir = tmp_path / "figures"

    png_path, svg_path = plot_method_type_distribution(metrics_path, out_dir)

    assert png_path == out_dir / "рисунок_3_2_rozpodil_procedur.png"
    assert svg_path == out_dir / "рисунок_3_2_rozpodil_procedur.svg"
    _assert_raster_and_vector(png_path, svg_path)


def test_read_method_types_when_sample_estimates_present_then_census_share_is_read(tmp_path: Path) -> None:
    payload = _population_payload()
    # Вибіркові оцінки в тому самому блоці мають роль звірки, тому на рисунок вони не потрапляють
    for item in payload["method_type_distribution"]["types"]:
        item["point"] = 0.5
        item["ci_low"] = 0.4
        item["ci_high"] = 0.6
    metrics_path = _write_json(tmp_path / "population_estimates.json", payload)

    series = _read_method_types(metrics_path)

    assert [bar.share for bar in series.bars] == [
        5.149937039909057e-05,
        0.0005942126808616379,
        0.06410560016254664,
        0.8691887146587329,
    ]
    assert series.period == "2022-2025"


def test_method_type_distribution_when_sample_estimates_present_then_figure_is_unchanged(tmp_path: Path) -> None:
    payload = _population_payload()
    for item in payload["method_type_distribution"]["types"]:
        item["point"] = 0.5
        item["ci_low"] = 0.4
        item["ci_high"] = 0.6
    with_sample = _write_json(tmp_path / "with_sample.json", payload)
    census_only = _write_json(tmp_path / "census_only.json", _population_payload())

    _, sample_svg = plot_method_type_distribution(with_sample, tmp_path / "with_sample")
    _, census_svg = plot_method_type_distribution(census_only, tmp_path / "census_only")

    assert sample_svg.read_bytes() == census_svg.read_bytes()


def test_method_type_distribution_when_share_is_four_orders_below_maximum_then_figure_is_written(
    tmp_path: Path,
) -> None:
    payload = _population_payload()
    metrics_path = _write_json(tmp_path / "population_estimates.json", payload)

    png_path, svg_path = plot_method_type_distribution(metrics_path, tmp_path / "figures")

    # Найменша частка перепису 0,00515 % лежить на чотири порядки нижче за найбільшу і має власний стовпчик
    series = _read_method_types(metrics_path)
    assert min(bar.share for bar in series.bars) < 1e-4
    _assert_raster_and_vector(png_path, svg_path)


def test_period_when_census_covers_several_years_then_range_is_returned() -> None:
    assert _period([2022, 2023, 2024, 2025]) == "2022-2025"


def test_period_when_census_covers_one_year_then_single_year_is_returned() -> None:
    assert _period([2024]) == "2024"


def test_method_type_distribution_when_rendered_twice_then_files_are_byte_identical(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "population_estimates.json", _population_payload())

    first_png, first_svg = plot_method_type_distribution(metrics_path, tmp_path / "run1")
    second_png, second_svg = plot_method_type_distribution(metrics_path, tmp_path / "run2")

    assert first_png.read_bytes() == second_png.read_bytes()
    assert first_svg.read_bytes() == second_svg.read_bytes()


def test_method_type_distribution_when_types_key_absent_then_raises_key_error(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "population_estimates.json", {"method_type_distribution": {}})

    with pytest.raises(KeyError):
        plot_method_type_distribution(metrics_path, tmp_path / "figures")


def test_method_type_distribution_when_census_share_absent_then_raises_key_error(tmp_path: Path) -> None:
    payload = {
        "method_type_distribution": {
            "types": [{"method_type": "reporting", "point": 0.9078, "ci_low": 0.9049, "ci_high": 0.9106}],
            "census_years": [2022, 2025],
        }
    }
    metrics_path = _write_json(tmp_path / "population_estimates.json", payload)

    with pytest.raises(KeyError, match="census_share"):
        plot_method_type_distribution(metrics_path, tmp_path / "figures")


def test_method_type_distribution_when_metrics_file_missing_then_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        plot_method_type_distribution(tmp_path / "absent.json", tmp_path / "figures")
