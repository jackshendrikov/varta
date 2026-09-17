from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.services.analysis import external_validity as external_validity_module
from varta.services.analysis.external_validity import compute_external_validity
from varta.services.analysis.scoring import binary_labels_from_monitoring

_RANDOM_STATE = 42


def _write_scores(path: Path, rows: Sequence[tuple[str, float]]) -> None:
    """Пише gold/scores.parquet із зайвими колонками: модуль має читати лише tender_id і score_final."""
    frame = pl.DataFrame(
        {
            "tender_id": [row[0] for row in rows],
            "score_final": [row[1] for row in rows],
            "score_gbm": [0.0 for _ in rows],
            "indicators": ["{}" for _ in rows],
        },
        schema={"tender_id": pl.String, "score_final": pl.Float64, "score_gbm": pl.Float64, "indicators": pl.String},
    )
    frame.write_parquet(path)


def _write_monitoring(path: Path, rows: Sequence[tuple[str, str, str]]) -> None:
    frame = pl.DataFrame(
        {
            "monitoring_id": [row[0] for row in rows],
            "tender_id": [row[1] for row in rows],
            "status": [row[2] for row in rows],
        },
        schema={"monitoring_id": pl.String, "tender_id": pl.String, "status": pl.String},
    )
    frame.write_parquet(path)


def _linear_population() -> list[tuple[str, float]]:
    """20 процедур, бал дорівнює позиції: ранг збігається з номером, бін = номер//2 + 1 при n_bins=10."""
    return [(f"t{index:02d}", float(index)) for index in range(20)]


def _paths(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "scores.parquet", tmp_path / "monitoring_index.parquet"


# ── концентрація addressed за рангом ────────────────────────────────────────


def test_external_validity_when_addressed_concentrated_in_top_bin_then_lift_matches_hand_count(tmp_path: Path) -> None:
    # Arrange: 20 процедур, мічених 5; обидва addressed (t18, t19) лежать у верхньому біні (ранги 18-19)
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, _linear_population())
    _write_monitoring(
        monitoring_path,
        [
            ("m1", "t19", "addressed"),
            ("m2", "t18", "addressed"),
            ("m3", "t10", "declined"),
            ("m4", "t01", "declined"),
            ("m5", "t00", "declined"),
        ],
    )

    report = compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)

    # Assert: base_rate = 2/5 = 0,4; верхній бін - 2 addressed з 2 мічених = 1,0; ліфт = 1,0/0,4 = 2,5
    assert report.n_scored_population == 20
    assert report.n_labeled == 5
    assert report.base_rate == pytest.approx(0.4)
    assert report.bins[9].bin == 10
    assert report.bins[9].n_scored == 2
    assert report.bins[9].n_labeled == 2
    assert report.bins[9].n_addressed == 2
    assert report.bins[9].addressed_share == pytest.approx(1.0)
    assert report.bins[0].n_labeled == 2
    assert report.bins[0].addressed_share == pytest.approx(0.0)
    assert report.bins[1].n_labeled == 0
    assert report.bins[1].addressed_share is None
    assert report.top_bin_lift == pytest.approx(2.5)
    assert report.n_external_labels == 5


def test_external_validity_when_addressed_concentrated_then_cumulative_curve_matches_hand_count(tmp_path: Path) -> None:
    # Arrange: та сама популяція; мічена підмножина за спаданням балу - t19(1), t18(1), t10(0), t01(0), t00(0)
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, _linear_population())
    _write_monitoring(
        monitoring_path,
        [
            ("m1", "t19", "addressed"),
            ("m2", "t18", "addressed"),
            ("m3", "t10", "declined"),
            ("m4", "t01", "declined"),
            ("m5", "t00", "declined"),
        ],
    )

    report = compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)

    # Assert: 5 точок; частка сукупності 1/5..5/5, накопичена частка addressed 1/2, 2/2, далі плато
    assert [point["population_share"] for point in report.cumulative_curve] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert [point["capture_share"] for point in report.cumulative_curve] == pytest.approx([0.5, 1.0, 1.0, 1.0, 1.0])


def test_external_validity_when_labeled_scores_tie_then_curve_order_reverses_bin_tie_break(tmp_path: Path) -> None:
    # Arrange: t05 і t06 мічені з однаковим балом 5.0. Ранг (для бінів) - зростаючий тай-брейк по tender_id,
    # тож у порядку зростання рангу t05 йде перед t06. Крива - точний розворот цього порядку, тому в
    # порядку спадання рангу t06 має йти ПЕРЕД t05 (а не в тому самому порядку, що для рангу зростання)
    population = _linear_population()
    population[5] = ("t05", 5.0)
    population[6] = ("t06", 5.0)
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, population)
    _write_monitoring(monitoring_path, [("m1", "t06", "addressed"), ("m2", "t05", "declined")])

    report = compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)

    # Assert: перша точка кривої - t06 (addressed), тому весь один addressed зібраний одразу
    assert [point["population_share"] for point in report.cumulative_curve] == pytest.approx([0.5, 1.0])
    assert [point["capture_share"] for point in report.cumulative_curve] == pytest.approx([1.0, 1.0])


def test_external_validity_when_labels_uniform_across_ranks_then_lift_is_one(tmp_path: Path) -> None:
    # Arrange: addressed на кожному парному ранзі - частка addressed у верхньому біні дорівнює базовій
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, _linear_population())
    _write_monitoring(
        monitoring_path,
        [(f"m{index}", f"t{index:02d}", "addressed" if index % 2 == 0 else "declined") for index in range(20)],
    )

    report = compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)

    # Assert: base_rate = 10/20 = 0,5; верхній бін (t18 addressed, t19 declined) = 1/2 = 0,5; ліфт 0,5/0,5 = 1,0
    assert report.n_labeled == 20
    assert report.base_rate == pytest.approx(0.5)
    assert report.bins[9].addressed_share == pytest.approx(0.5)
    assert report.top_bin_lift == pytest.approx(1.0)
    assert report.top_bin_lift_ci is not None
    assert report.top_bin_lift_ci["low"] <= 1.0 <= report.top_bin_lift_ci["high"]
    assert 0 < int(report.top_bin_lift_ci["n_bootstrap"]) <= 2000


def test_external_validity_when_monitoring_has_active_without_addressed_then_row_leaves_labeled_subset(
    tmp_path: Path,
) -> None:
    # Arrange: t19 має пару {declined, active} - вирок не винесено, рядок не мічений (дефект дедупу ING-7)
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, _linear_population())
    _write_monitoring(
        monitoring_path,
        [("m1", "t19", "declined"), ("m2", "t19", "active"), ("m3", "t18", "addressed"), ("m4", "t00", "declined")],
    )

    report = compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)

    # Assert: мічених 2 (t18, t00), не 3; верхній бін несе лише t18 -> частка 1/1, ліфт 1,0/0,5 = 2,0
    assert report.n_labeled == 2
    assert report.base_rate == pytest.approx(0.5)
    assert report.bins[9].n_scored == 2
    assert report.bins[9].n_labeled == 1
    assert report.bins[9].addressed_share == pytest.approx(1.0)
    assert report.top_bin_lift == pytest.approx(2.0)
    assert report.n_external_labels == 2


def test_external_validity_when_labels_built_then_rule_is_shared_with_scoring() -> None:
    # Arrange/Act: правило мітки - той самий об'єкт, що й у scoring.py, а не власна копія логіки
    shared = external_validity_module.binary_labels_from_monitoring

    assert shared is binary_labels_from_monitoring


def test_external_validity_when_report_serialized_then_metrics_separate_population_and_labeled_counts(
    tmp_path: Path,
) -> None:
    # Arrange: мічених рядків менше за скоровану популяцію, і є мітка ДАСУ поза нею (x99) - три
    # знаменники (популяція/перетин/повний критерій) не повинні злитися в один
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, _linear_population())
    _write_monitoring(
        monitoring_path, [("m1", "t19", "addressed"), ("m2", "t00", "declined"), ("m3", "x99", "addressed")]
    )

    metrics = compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE).as_metrics()

    assert metrics["n_scored_population"] == 20
    assert metrics["n_labeled"] == 2
    assert metrics["n_external_labels"] == 3
    assert metrics["n_addressed"] == 1
    assert metrics["n_bins"] == 10
    assert metrics["base_rate"] == pytest.approx(0.5)
    assert len(metrics["bins"]) == 10
    assert metrics["bins"][9] == {"bin": 10, "n_scored": 2, "n_labeled": 1, "n_addressed": 1, "addressed_share": 1.0}
    assert metrics["top_bin_lift"] == pytest.approx(2.0)
    assert metrics["cumulative_curve"][0]["capture_share"] == pytest.approx(1.0)
    assert set(metrics) == {
        "n_scored_population",
        "n_labeled",
        "n_external_labels",
        "n_addressed",
        "base_rate",
        "n_bins",
        "bins",
        "top_bin_lift",
        "top_bin_lift_ci",
        "cumulative_curve",
        "design_note",
        "coverage_note",
        "label_rule_note",
    }


# ── порожні й однокласові множини ───────────────────────────────────────────


def test_external_validity_when_monitoring_does_not_intersect_scores_then_labeled_subset_is_empty(
    tmp_path: Path,
) -> None:
    # Arrange: мітки ДАСУ охоплюють процедури поза скорованою популяцією - перетин порожній
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, _linear_population())
    _write_monitoring(monitoring_path, [("m1", "x01", "addressed"), ("m2", "x02", "declined")])

    report = compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)

    assert report.n_scored_population == 20
    assert report.n_labeled == 0
    assert report.n_external_labels == 2
    assert report.base_rate == 0.0
    assert report.top_bin_lift is None
    assert report.top_bin_lift_ci is None
    assert report.cumulative_curve == ()
    # Популяція лишається розписаною по бінах: без цього порожній перетин не відрізнити від порожніх даних
    assert sum(item.n_scored for item in report.bins) == 20
    assert all(item.n_labeled == 0 and item.addressed_share is None for item in report.bins)


def test_external_validity_when_every_label_is_declined_then_lift_and_curve_are_undefined(tmp_path: Path) -> None:
    # Arrange: однокласова мічена підмножина - базова частка нульова, ділити на неї нема чого
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, _linear_population())
    _write_monitoring(
        monitoring_path, [("m1", "t19", "declined"), ("m2", "t18", "declined"), ("m3", "t00", "declined")]
    )

    report = compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)

    assert report.n_labeled == 3
    assert report.base_rate == 0.0
    assert report.bins[9].n_labeled == 2
    assert report.bins[9].addressed_share == pytest.approx(0.0)
    assert report.top_bin_lift is None
    assert report.top_bin_lift_ci is None
    assert report.cumulative_curve == ()


def test_external_validity_when_population_smaller_than_bins_then_top_bin_is_empty_and_lift_is_none(
    tmp_path: Path,
) -> None:
    # Arrange: 5 рядків на 10 бінів - формула rank*10//5+1 дає біни 1,3,5,7,9, десятий лишається порожнім
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, [(f"t{index:02d}", float(index)) for index in range(5)])
    _write_monitoring(
        monitoring_path,
        [(f"m{index}", f"t{index:02d}", "addressed" if index == 4 else "declined") for index in range(5)],
    )

    report = compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)

    assert [item.n_scored for item in report.bins] == [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    assert report.base_rate == pytest.approx(0.2)
    assert report.bins[9].n_labeled == 0
    assert report.bins[9].addressed_share is None
    assert report.top_bin_lift is None
    assert report.top_bin_lift_ci is None
    # Крива від порожнього верхнього біна не залежить: addressed у підмножині є
    assert report.cumulative_curve[0]["capture_share"] == pytest.approx(1.0)


# ── детермінованість і схема ────────────────────────────────────────────────


def test_external_validity_when_scores_tie_then_bin_assignment_does_not_depend_on_row_order(tmp_path: Path) -> None:
    # Arrange: t17 і t18 мають однаковий бал 17.0; повний тай-брейк по tender_id ставить t17 у бін 9,
    # а стабільне сортування без нього віддало б бін за порядком читання parquet
    population = [(f"t{index:02d}", float(index)) for index in range(20)]
    population[18] = ("t18", 17.0)
    forward_scores, monitoring_path = _paths(tmp_path)
    reversed_scores = tmp_path / "scores_reversed.parquet"
    _write_scores(forward_scores, population)
    _write_scores(reversed_scores, list(reversed(population)))
    _write_monitoring(
        monitoring_path, [("m1", "t17", "addressed"), ("m2", "t19", "declined"), ("m3", "t00", "declined")]
    )

    forward = compute_external_validity(forward_scores, monitoring_path, random_state=_RANDOM_STATE)
    backward = compute_external_validity(reversed_scores, monitoring_path, random_state=_RANDOM_STATE)

    assert forward == backward
    # t17 - ранг 17 (бін 9), t18 - ранг 18, t19 - ранг 19 (бін 10): addressed лишається поза верхнім біном
    assert forward.bins[8].n_addressed == 1
    assert forward.bins[9].n_labeled == 1
    assert forward.bins[9].n_addressed == 0
    assert forward.top_bin_lift == pytest.approx(0.0)


def test_external_validity_when_scores_file_lacks_score_column_then_schema_error(tmp_path: Path) -> None:
    scores_path, monitoring_path = _paths(tmp_path)
    pl.DataFrame({"tender_id": ["t01"]}, schema={"tender_id": pl.String}).write_parquet(scores_path)
    _write_monitoring(monitoring_path, [("m1", "t01", "addressed")])

    with pytest.raises(SchemaError):
        compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)


def test_external_validity_when_monitoring_file_lacks_status_column_then_schema_error(tmp_path: Path) -> None:
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, _linear_population())
    pl.DataFrame({"tender_id": ["t01"]}, schema={"tender_id": pl.String}).write_parquet(monitoring_path)

    with pytest.raises(SchemaError):
        compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)


def test_external_validity_when_scored_population_is_empty_then_schema_error(tmp_path: Path) -> None:
    # Arrange: без жодного скорованого рядка ранг не будується - ділення на n_rows у формулі біна
    scores_path, monitoring_path = _paths(tmp_path)
    _write_scores(scores_path, [])
    _write_monitoring(monitoring_path, [("m1", "t01", "addressed")])

    with pytest.raises(SchemaError):
        compute_external_validity(scores_path, monitoring_path, random_state=_RANDOM_STATE)
