import json
from pathlib import Path
from typing import Any

import pytest

from varta.viz.figures.injection import _number, _read_curves, plot_injection_curve

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _point(intensity: float, mean: float, low: float, high: float) -> dict[str, Any]:
    return {
        "intensity": intensity,
        "n_cases": 200,
        "detected_by_seed": [200, 200],
        "recall_by_seed": [high, low],
        "recall_mean": mean,
        "recall_std": 0.0,
        "recall_min": low,
        "recall_max": high,
    }


def _pattern(pattern: str, unit: str, points: list[dict[str, Any]]) -> dict[str, Any]:
    return {"pattern": pattern, "intensity_unit": unit, "detector": "test", "note": "test", "points": points}


def _payload() -> dict[str, Any]:
    return {
        "patterns": [
            _pattern(
                "splitting",
                "кількість частин серії",
                [_point(2.0, 1.0, 1.0, 1.0), _point(4.0, 0.9, 0.88, 0.93), _point(6.0, 0.62, 0.59, 0.66)],
            ),
            _pattern(
                "threshold_shift",
                "зсув під поріг, %",
                [_point(0.1, 1.0, 1.0, 1.0), _point(1.5, 0.0, 0.0, 0.0), _point(10.0, 0.0, 0.0, 0.0)],
            ),
            _pattern(
                "price_markup", "завищення ціни, %", [_point(5.0, 0.01, 0.0, 0.02), _point(100.0, 0.04, 0.03, 0.05)]
            ),
        ]
    }


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_injection_curve_when_metrics_valid_then_writes_png_and_svg(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "injection.json", _payload())
    out_dir = tmp_path / "figures"

    png_path, svg_path = plot_injection_curve(metrics_path, out_dir)

    assert png_path == out_dir / "рисунок_3_3_kryva_povnoty.png"
    assert svg_path == out_dir / "рисунок_3_3_kryva_povnoty.svg"
    assert png_path.read_bytes().startswith(PNG_MAGIC)
    assert b"<svg" in svg_path.read_bytes()


def test_read_curves_when_three_patterns_present_then_titles_are_ukrainian(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "injection.json", _payload())

    curves = _read_curves(metrics_path)

    assert [curve.title for curve in curves] == [
        "Дроблення договору",
        "Зсув суми під поріг",
        "Завищення одиничної ціни",
    ]


def test_number_when_intensity_is_whole_then_no_decimal_part() -> None:
    assert _number(6.0) == "6"


def test_number_when_intensity_is_fractional_then_decimal_comma() -> None:
    assert _number(0.1) == "0,1"


def test_injection_curve_when_spread_differs_then_figure_differs(tmp_path: Path) -> None:
    flat = _payload()
    spread = _payload()
    spread["patterns"][0]["points"][2] = _point(6.0, 0.62, 0.30, 0.95)

    _, flat_svg = plot_injection_curve(_write_json(tmp_path / "flat.json", flat), tmp_path / "flat")
    _, spread_svg = plot_injection_curve(_write_json(tmp_path / "spread.json", spread), tmp_path / "spread")

    assert flat_svg.read_bytes() != spread_svg.read_bytes()


def test_injection_curve_when_rendered_twice_then_files_are_byte_identical(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "injection.json", _payload())

    first_png, first_svg = plot_injection_curve(metrics_path, tmp_path / "run1")
    second_png, second_svg = plot_injection_curve(metrics_path, tmp_path / "run2")

    assert first_png.read_bytes() == second_png.read_bytes()
    assert first_svg.read_bytes() == second_svg.read_bytes()


def test_injection_curve_when_metrics_file_missing_then_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        plot_injection_curve(tmp_path / "absent.json", tmp_path / "figures")


def test_injection_curve_when_pattern_has_no_label_then_raises_key_error(tmp_path: Path) -> None:
    payload = {"patterns": [_pattern("unknown_pattern", "x", [_point(1.0, 1.0, 1.0, 1.0)])]}
    metrics_path = _write_json(tmp_path / "injection.json", payload)

    with pytest.raises(KeyError, match="unknown_pattern"):
        plot_injection_curve(metrics_path, tmp_path / "figures")


def test_injection_curve_when_recall_key_absent_then_raises_key_error(tmp_path: Path) -> None:
    payload = {"patterns": [_pattern("splitting", "x", [{"intensity": 2.0}])]}
    metrics_path = _write_json(tmp_path / "injection.json", payload)

    with pytest.raises(KeyError, match="recall_mean"):
        plot_injection_curve(metrics_path, tmp_path / "figures")
