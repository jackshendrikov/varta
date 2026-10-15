import json
from pathlib import Path
from typing import Any

import pytest

from varta.core.exceptions import SchemaError
from varta.viz.figures import (
    FIGURES,
    FigureInputs,
    _regime_segments,
    build_deciles,
    build_levels,
    build_models,
    build_regime,
    coefficient_points,
    generate_figures,
)
from varta.viz.theme import figure_style, fmt


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _inputs(tmp_path: Path) -> FigureInputs:
    return FigureInputs(tmp_path / "reports", tmp_path / "models")


def test_fmt_when_value_has_thousands_then_uses_nbsp_and_decimal_comma() -> None:
    assert fmt(1234567.891, 2) == "1 234 567,89"


def test_fmt_when_value_negative_then_uses_true_minus() -> None:
    assert fmt(-0.45, 2) == "−0,45"


def test_coefficient_points_when_category_code_then_label_is_translated_and_sorted_by_modulus() -> None:
    model = {"coefficients": {"log_amount": -0.45, "method_code==3": -0.11, "series_length": 0.05}}
    vocabulary = {"method_code": {"codes": {"reporting": 3}}}

    result = coefficient_points(model, vocabulary, limit=2)

    assert result == [("Логарифм суми", -0.45), ("Вид процедури: звіт про договір", -0.11)]


def test_regime_segments_when_gap_then_splits_and_moves_october_to_reform_day() -> None:
    rows = [
        {"month": "2022-09-01", "ratio": None},
        {"month": "2022-10-01", "ratio": 2.0},
        {"month": "2022-11-01", "ratio": 6.0},
        {"month": "2022-12-01", "ratio": None},
        {"month": "2023-01-01", "ratio": 7.0},
    ]

    segments = _regime_segments(rows)

    assert [[d.isoformat() for d, _ in segment] for segment in segments] == [
        ["2022-10-19", "2022-11-01"],
        ["2023-01-01"],
    ]


def test_generate_figures_when_name_unknown_then_raises(tmp_path: Path) -> None:
    with pytest.raises(SchemaError, match="рис_3_99"):
        generate_figures(_inputs(tmp_path), tmp_path / "out", frozenset({"рис_3_99"}))


def test_generate_figures_when_source_missing_then_raises_schema_error(tmp_path: Path) -> None:
    with pytest.raises(SchemaError, match="verification.json"):
        generate_figures(_inputs(tmp_path), tmp_path / "out", frozenset({"рис_3_01_api_agreement"}))


def test_generate_figures_when_levels_snapshot_valid_then_png_is_written(tmp_path: Path) -> None:
    rows = [
        {"lower_kop": 5_000_000, "upper_kop": 5_500_000, "level": level, "n": n}
        for level, n in ((1, 5), (2, 5), (3, 40), (None, 50))
    ]
    _write(tmp_path / "reports" / "metrics" / "thesis_database_evidence.json", {"amount_levels": rows})

    written = generate_figures(_inputs(tmp_path), tmp_path / "out", frozenset({"рис_3_08_levels_by_amount"}))

    assert [path.name for path in written] == ["рис_3_08_levels_by_amount.png"]
    assert written[0].stat().st_size > 0


def test_build_levels_when_band_has_no_procedures_then_raises(tmp_path: Path) -> None:
    rows = [{"lower_kop": 5_000_000, "upper_kop": 5_500_000, "level": None, "n": 0}]
    _write(tmp_path / "reports" / "metrics" / "thesis_database_evidence.json", {"amount_levels": rows})

    with figure_style(), pytest.raises(SchemaError, match="Порожня смуга"):
        build_levels(_inputs(tmp_path))


def test_figures_registry_when_listed_then_numbers_follow_thesis_order() -> None:
    numbers = [int(stem.split("_")[2]) for stem in FIGURES]

    assert numbers == sorted(set(numbers))
    assert numbers[0] == 1


def test_generate_figures_when_bunching_has_both_groups_then_single_png_is_written(tmp_path: Path) -> None:
    def cell(kop: int, year: int) -> dict[str, Any]:
        return {"threshold_kop": kop, "year": year, "density_ratio": 2.0, "ci_low": 1.8, "ci_high": 2.2}

    payload = {"salient": [cell(10_000_000, 2023), cell(5_000_000, 2022)], "controls": [cell(7_500_000, 2023)]}
    _write(tmp_path / "reports" / "metrics" / "bunching.json", payload)

    written = generate_figures(_inputs(tmp_path), tmp_path / "out", frozenset({"рис_3_03_bunching_by_year"}))

    assert [path.name for path in written] == ["рис_3_03_bunching_by_year.png"]


def test_build_regime_when_monthly_before_missing_then_adds_frozen_period_with_interval(tmp_path: Path) -> None:
    _write(
        tmp_path / "reports/metrics/thesis_database_evidence.json",
        {
            "regime_monthly": [
                {"month": "2022-10-01", "ratio": 2.2, "ci_low": 1.9, "ci_high": 2.5, "partial_month": True}
            ]
        },
    )
    _write(
        tmp_path / "reports/metrics/regime_break.json",
        {
            "density": [
                {"period": "before_primary", "anchor_kop": 7_500_000, "disclosure": "mandatory", "density_ratio": 0.95},
                {
                    "period": "before_primary",
                    "anchor_kop": 10_000_000,
                    "disclosure": "mandatory",
                    "start": "2022-01-01",
                    "end": "2022-02-27",
                    "density_ratio": 1.0825752274317704,
                    "ci_low": 1.007456697724422,
                    "ci_high": 1.1632947854693085,
                },
            ]
        },
    )

    with figure_style():
        figure = build_regime(_inputs(tmp_path))

    axis = figure.axes[0]
    before = next(container for container in axis.containers if container.get_label() == "До зміни правил")
    assert list(before.lines[0].get_ydata()) == [pytest.approx(1.0825752274317704)]
    assert len(before.lines[0].get_xdata()) == 1
    assert any("01.01" in text.get_text() and "27.02" in text.get_text() for text in axis.texts)
    assert any("1,08" in text.get_text() for text in axis.texts)


def test_build_models_when_control_method_then_uses_chapter_terminology(tmp_path: Path) -> None:
    models = {
        key: {"auc_roc": 0.65, "buyer_cluster_auc_ci": {"low": 0.60, "high": 0.70}}
        for key in (
            "additive_context",
            "gbm",
            "weighted_index",
            "isolation_forest",
            "random_baseline",
            "amount_threshold_rank",
        )
    }
    _write(
        tmp_path / "reports/tables/model_evaluation_protocol_v3_final.json",
        {"blocks": [{"block_id": key, "models": models} for key in ("dev_2024h1", "dev_2024h2")]},
    )

    with figure_style():
        figure = build_models(_inputs(tmp_path))

    labels = [text.get_text() for text in figure.axes[0].get_yticklabels()]
    assert "Відношення суми до порогу" in labels
    assert "Відстань до порога" not in labels


def test_build_deciles_when_ten_bins_then_draws_base_rate_and_bars(tmp_path: Path) -> None:
    bins = [{"bin": i, "addressed_share": 0.5 + i / 25, "n_labeled": 10 * i} for i in range(1, 11)]
    _write(
        tmp_path / "reports/metrics/support_validation.json", {"external_validity": {"bins": bins, "base_rate": 0.7}}
    )

    with figure_style():
        figure = build_deciles(_inputs(tmp_path))

    texts = [text.get_text() for text in figure.axes[0].texts]
    assert len(figure.axes[0].patches) == 10
    assert "усі мічені:\n70,0 %" in texts


def test_build_deciles_when_bins_incomplete_then_raises(tmp_path: Path) -> None:
    _write(
        tmp_path / "reports/metrics/support_validation.json",
        {"external_validity": {"bins": [{"bin": 1, "addressed_share": 0.5, "n_labeled": 3}], "base_rate": 0.7}},
    )

    with figure_style(), pytest.raises(SchemaError, match="десять"):
        build_deciles(_inputs(tmp_path))
