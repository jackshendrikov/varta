import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from varta.viz.figures.external_validity import _read_cumulative_curve, _x_label, plot_cumulative_capture

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

_FIGURE_STEM = "рисунок_3_х_kryva_nakopychenoi_chastky"


def _payload(curve: Sequence[tuple[float, float]]) -> dict[str, Any]:
    return {
        "step": "external_validity",
        "n_scored_population": 666,
        "n_labeled": 48,
        "base_rate": 0.4375,
        "top_bin_lift": 1.62,
        "cumulative_curve": [
            {"population_share": population, "capture_share": capture} for population, capture in curve
        ],
    }


def _concentrated_curve() -> list[tuple[float, float]]:
    """Крива, де перші 20 % рангу збирають половину порушень."""
    return [(0.2, 0.5), (0.4, 0.75), (0.6, 0.9), (0.8, 0.97), (1.0, 1.0)]


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_cumulative_capture_when_curve_present_then_writes_png_and_svg(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "external_validity.json", _payload(_concentrated_curve()))
    out_dir = tmp_path / "figures"

    png_path, svg_path = plot_cumulative_capture(metrics_path, out_dir)

    assert png_path == out_dir / f"{_FIGURE_STEM}.png"
    assert svg_path == out_dir / f"{_FIGURE_STEM}.svg"
    assert png_path.read_bytes().startswith(PNG_MAGIC)
    assert b"<svg" in svg_path.read_bytes()
    assert png_path.stat().st_size > 0
    assert svg_path.stat().st_size > 0


def test_cumulative_capture_when_out_dir_absent_then_creates_directory(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "external_validity.json", _payload(_concentrated_curve()))
    out_dir = tmp_path / "nested" / "figures"

    png_path, _ = plot_cumulative_capture(metrics_path, out_dir)

    assert out_dir.is_dir()
    assert png_path.parent == out_dir


def test_cumulative_capture_when_rendered_twice_then_files_are_byte_identical(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "external_validity.json", _payload(_concentrated_curve()))

    first_png, first_svg = plot_cumulative_capture(metrics_path, tmp_path / "run1")
    second_png, second_svg = plot_cumulative_capture(metrics_path, tmp_path / "run2")

    assert first_png.read_bytes() == second_png.read_bytes()
    assert first_svg.read_bytes() == second_svg.read_bytes()


def test_cumulative_capture_when_curve_starts_at_origin_then_first_point_is_read_unchanged(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "external_validity.json", _payload(_concentrated_curve()))

    points = _read_cumulative_curve(metrics_path)

    assert (points[0].population_share, points[0].capture_share) == (0.2, 0.5)
    assert len(points) == 5


def test_cumulative_capture_when_curve_is_empty_then_raises_and_writes_nothing(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "external_validity.json", _payload([]))
    out_dir = tmp_path / "figures"

    with pytest.raises(ValueError, match="cumulative_curve"):
        plot_cumulative_capture(metrics_path, out_dir)

    assert not out_dir.exists()


def test_cumulative_capture_when_curve_key_absent_then_raises_key_error(tmp_path: Path) -> None:
    metrics_path = _write_json(tmp_path / "external_validity.json", {"n_labeled": 48})

    with pytest.raises(KeyError):
        plot_cumulative_capture(metrics_path, tmp_path / "figures")


def test_cumulative_capture_when_metrics_file_missing_then_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        plot_cumulative_capture(tmp_path / "absent.json", tmp_path / "figures")


def test_x_label_when_built_then_states_labeled_subset_size_explicitly() -> None:
    # population_share на цьому рисунку - частка МІЧЕНОЇ підмножини, не всієї скорованої популяції;
    # без явного n у підписі число з рисунка читалося б як частка генеральної сукупності
    assert _x_label(666) == "Частка мічених процедур за спаданням рангу (n = 666), %"
