from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.services.analysis import external_validity as external_validity_module
from varta.services.analysis.external_validity import ExternalValidityReport, compute_external_validity
from varta.services.analysis.scoring import binary_labels_from_monitoring

_RANDOM_STATE = 42
# Вікно навчання продуктового скорера: маніфест прийняття називає його training_window.end
_TRAIN_END = date(2024, 12, 31)
_TEST_DATE = date(2025, 6, 1)
# Бутстреп тут не предмет перевірки, а 2000 ресемплів на 4 моделі й 2 схеми - десятки секунд
_BOOTSTRAP = 100


def _write_scores(path: Path, rows: Sequence[tuple[str, float]], *, all_models: bool = False) -> None:
    """Пише gold/scores.parquet; за all_models додає бали трьох моделей порівняння поруч зі score_final."""
    data: dict[str, Any] = {
        "tender_id": [row[0] for row in rows],
        "score_final": [row[1] for row in rows],
        "indicators": ["{}" for _ in rows],
    }
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "tender_id": pl.String,
        "score_final": pl.Float64,
        "indicators": pl.String,
    }
    if all_models:
        # Порядок балів навмисно різний: три моделі не ансамбль, і перетин має лишатися спільним
        data["score_gbm"] = [row[1] for row in rows]
        data["score_weighted_index"] = [-row[1] for row in rows]
        data["score_isolation"] = [row[1] * 0.5 for row in rows]
        schema["score_gbm"] = pl.Float64
        schema["score_weighted_index"] = pl.Float64
        schema["score_isolation"] = pl.Float64
    pl.DataFrame(data, schema=schema).write_parquet(path)


def _write_population(
    path: Path,
    tender_ids: Sequence[str],
    *,
    regime_date: date = _TEST_DATE,
    overrides: dict[str, date] | None = None,
    buyers: dict[str, str] | None = None,
) -> None:
    """Пише gold/mart_tender.parquet: саме звідти беруться regime_date і buyer_id для скорованих рядків."""
    pl.DataFrame(
        {
            "tender_id": list(tender_ids),
            "regime_date": [(overrides or {}).get(tender_id, regime_date) for tender_id in tender_ids],
            "buyer_id": [
                (buyers or {}).get(tender_id, f"0000000{index % 4}") for index, tender_id in enumerate(tender_ids)
            ],
            "segment": ["A" for _ in tender_ids],
        },
        schema={"tender_id": pl.String, "regime_date": pl.Date, "buyer_id": pl.String, "segment": pl.String},
    ).write_parquet(path)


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


def _write_audit_labels(path: Path, rows: Sequence[tuple[str, int | None, int | None, int | None]]) -> None:
    """Пише silver/audit_labels_v1.parquet із трьома політиками версійованої мітки порушення."""
    pl.DataFrame(
        {
            "tender_id": [row[0] for row in rows],
            "primary_label": [row[1] for row in rows],
            "status_compat_label": [row[2] for row in rows],
            "status_terminal_label": [row[3] for row in rows],
            "label_available_at": [datetime(2025, 9, 1, tzinfo=UTC) for _ in rows],
        },
        schema={
            "tender_id": pl.String,
            "primary_label": pl.Int8,
            "status_compat_label": pl.Int8,
            "status_terminal_label": pl.Int8,
            "label_available_at": pl.Datetime("us", "UTC"),
        },
    ).write_parquet(path)


def _linear_population() -> list[tuple[str, float]]:
    """20 процедур, бал дорівнює позиції: ранг збігається з номером, бін = номер//2 + 1 при n_bins=10."""
    return [(f"t{index:02d}", float(index)) for index in range(20)]


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return tmp_path / "scores.parquet", tmp_path / "monitoring_index.parquet", tmp_path / "mart_tender.parquet"


def _run(
    scores_path: Path, monitoring_path: Path, population_path: Path, *, n_bins: int = 10
) -> ExternalValidityReport:
    return compute_external_validity(
        scores_path,
        monitoring_path,
        population_path,
        train_end=_TRAIN_END,
        n_bins=n_bins,
        random_state=_RANDOM_STATE,
        bootstrap_repeats=_BOOTSTRAP,
    )


def _seed(tmp_path: Path, population: Sequence[tuple[str, float]], **kwargs: Any) -> tuple[Path, Path, Path]:
    """Три файли входу під ту саму скоровану популяцію; мітки пише сам тест."""
    scores_path, monitoring_path, population_path = _paths(tmp_path)
    _write_scores(scores_path, population, all_models=bool(kwargs.pop("all_models", False)))
    _write_population(population_path, [row[0] for row in population], **kwargs)
    return scores_path, monitoring_path, population_path


# ── концентрація addressed за рангом ────────────────────────────────────────


def test_external_validity_when_addressed_concentrated_in_top_bin_then_lift_matches_hand_count(tmp_path: Path) -> None:
    # Arrange: 20 процедур, мічених 5; обидва addressed (t18, t19) лежать у верхньому біні (ранги 18-19)
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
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

    report = _run(scores_path, monitoring_path, population_path)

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
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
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

    report = _run(scores_path, monitoring_path, population_path)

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
    scores_path, monitoring_path, population_path = _seed(tmp_path, population)
    _write_monitoring(monitoring_path, [("m1", "t06", "addressed"), ("m2", "t05", "declined")])

    report = _run(scores_path, monitoring_path, population_path)

    # Assert: перша точка кривої - t06 (addressed), тому весь один addressed зібраний одразу
    assert [point["population_share"] for point in report.cumulative_curve] == pytest.approx([0.5, 1.0])
    assert [point["capture_share"] for point in report.cumulative_curve] == pytest.approx([1.0, 1.0])


def test_external_validity_when_labels_uniform_across_ranks_then_lift_is_one(tmp_path: Path) -> None:
    # Arrange: addressed на кожному парному ранзі - частка addressed у верхньому біні дорівнює базовій
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
    _write_monitoring(
        monitoring_path,
        [(f"m{index}", f"t{index:02d}", "addressed" if index % 2 == 0 else "declined") for index in range(20)],
    )

    report = _run(scores_path, monitoring_path, population_path)

    # Assert: base_rate = 10/20 = 0,5; верхній бін (t18 addressed, t19 declined) = 1/2 = 0,5; ліфт 0,5/0,5 = 1,0
    assert report.n_labeled == 20
    assert report.base_rate == pytest.approx(0.5)
    assert report.bins[9].addressed_share == pytest.approx(0.5)
    assert report.top_bin_lift == pytest.approx(1.0)
    assert report.top_bin_lift_ci is not None
    assert report.top_bin_lift_ci["low"] <= 1.0 <= report.top_bin_lift_ci["high"]
    assert 0 < int(report.top_bin_lift_ci["n_bootstrap"]) <= _BOOTSTRAP


def test_external_validity_when_monitoring_has_active_without_addressed_then_row_leaves_labeled_subset(
    tmp_path: Path,
) -> None:
    # Arrange: t19 має пару {declined, active} - вирок не винесено, рядок не мічений
    # (дефект дедупу покриття моніторингу)
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
    _write_monitoring(
        monitoring_path,
        [("m1", "t19", "declined"), ("m2", "t19", "active"), ("m3", "t18", "addressed"), ("m4", "t00", "declined")],
    )

    report = _run(scores_path, monitoring_path, population_path)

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


# ── ворота навчального вікна ────────────────────────────────────────────────


def test_external_validity_when_regime_date_inside_train_window_then_row_leaves_test_population(tmp_path: Path) -> None:
    # Arrange: t00 і t19 датовані 2024 роком - вікном навчання продуктового скорера. Їхній бал
    # порахований in-sample, тож вони мають вибути з тестової популяції, а не добирати n_labeled
    population = _linear_population()
    scores_path, monitoring_path, population_path = _seed(
        tmp_path, population, overrides={"t00": date(2024, 3, 1), "t19": date(2024, 12, 31)}
    )
    _write_monitoring(
        monitoring_path,
        [("m1", "t19", "addressed"), ("m2", "t18", "addressed"), ("m3", "t00", "declined"), ("m4", "t01", "declined")],
    )

    report = _run(scores_path, monitoring_path, population_path)

    assert report.n_input_rows == 20
    assert report.n_train_window_rows == 2
    assert report.n_scored_population == 18
    # З чотирьох мічених лишаються два: t18 (addressed) і t01 (declined)
    assert report.n_labeled == 2
    assert report.base_rate == pytest.approx(0.5)


def test_external_validity_when_scored_row_absent_from_population_then_counted_and_dropped(tmp_path: Path) -> None:
    # Arrange: рядок без пари у вітрині не має ані regime_date, ані buyer_id - перевірити вікно
    # навчання й віднести його до кластера нема чим, тож він вибуває, але лишається порахованим
    population = _linear_population()
    scores_path, monitoring_path, population_path = _paths(tmp_path)
    _write_scores(scores_path, population)
    _write_population(population_path, [row[0] for row in population[:-1]])
    _write_monitoring(monitoring_path, [("m1", "t18", "addressed"), ("m2", "t00", "declined")])

    report = _run(scores_path, monitoring_path, population_path)

    assert report.n_input_rows == 20
    assert report.n_without_population_match == 1
    assert report.n_train_window_rows == 0
    assert report.n_scored_population == 19


def test_external_validity_when_whole_population_inside_train_window_then_schema_error(tmp_path: Path) -> None:
    # Arrange: усе датоване навчальним вікном - незалежної тестової популяції не існує взагалі,
    # і мовчазний звіт на нульовій вибірці приховав би саме це
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population(), regime_date=date(2024, 6, 1))
    _write_monitoring(monitoring_path, [("m1", "t19", "addressed"), ("m2", "t00", "declined")])

    with pytest.raises(SchemaError, match="2024-12-31"):
        _run(scores_path, monitoring_path, population_path)


# ── чотири моделі на спільному перетині ─────────────────────────────────────


def test_external_validity_when_all_model_scores_present_then_each_ranks_same_labeled_rows(tmp_path: Path) -> None:
    # Arrange: чотири бали різного порядку на тих самих рядках; порівнювати їх можна лише за
    # однаково порахованими метриками на однаковому міченому перетині
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population(), all_models=True)
    _write_monitoring(
        monitoring_path,
        [(f"m{index}", f"t{index:02d}", "addressed" if index >= 15 else "declined") for index in range(20)],
    )

    report = _run(scores_path, monitoring_path, population_path)

    by_model = {item.model: item for item in report.models}
    assert set(by_model) == {"additive_context", "weighted_index", "isolation_forest", "gbm"}
    assert {item.metrics.n_labeled for item in report.models} == {report.n_labeled}
    assert {tuple(sorted(item.metrics.as_dict())) for item in report.models} == {
        (
            "auc_roc",
            "auc_roc_ci",
            "average_precision",
            "lift_at_k",
            "n_labeled",
            "n_positive",
            "positive_rate",
            "precision_at_k",
            "precision_at_k_ci",
        )
    }
    # score_weighted_index - точна інверсія score_final, тож AUC мають бути дзеркальними
    assert by_model["additive_context"].metrics.auc_roc == pytest.approx(1.0)
    assert by_model["weighted_index"].metrics.auc_roc == pytest.approx(0.0)
    assert by_model["isolation_forest"].metrics.auc_roc == pytest.approx(1.0)


def test_external_validity_when_only_final_score_present_then_single_model_reported(tmp_path: Path) -> None:
    # Arrange: файли ранніх прогонів несуть лише score_final - решта кандидатів не вигадується нулями
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
    _write_monitoring(monitoring_path, [("m1", "t19", "addressed"), ("m2", "t00", "declined")])

    report = _run(scores_path, monitoring_path, population_path)

    assert [item.model for item in report.models] == ["additive_context"]
    assert report.models[0].score_column == "score_final"


# ── кластерний інтервал ліфта ───────────────────────────────────────────────


def test_external_validity_when_rows_are_clustered_by_buyer_then_cluster_interval_not_narrower(tmp_path: Path) -> None:
    # Arrange: 40 процедур на 4 замовників по 10 суміжних рангів кожен, мітка збігається з замовником.
    # Рядковий ресемпл трактує 40 корельованих рядків як 40 незалежних спостережень, тож кластерний
    # інтервал (одиниця - замовник) має бути щонайменше не вужчим
    population = [(f"t{index:02d}", float(index)) for index in range(40)]
    buyers = {f"t{index:02d}": f"0000000{index // 10}" for index in range(40)}
    scores_path, monitoring_path, population_path = _seed(tmp_path, population, buyers=buyers)
    _write_monitoring(
        monitoring_path,
        [(f"m{index}", f"t{index:02d}", "addressed" if index // 10 % 2 else "declined") for index in range(40)],
    )

    report = _run(scores_path, monitoring_path, population_path)

    assert report.top_bin_lift_ci is not None
    assert report.top_bin_lift_ci_by_buyer is not None
    row_width = report.top_bin_lift_ci["high"] - report.top_bin_lift_ci["low"]
    cluster_width = report.top_bin_lift_ci_by_buyer["high"] - report.top_bin_lift_ci_by_buyer["low"]
    assert cluster_width >= row_width
    assert report.top_bin_lift_ci_by_buyer["n_clusters"] == 4


def test_external_validity_when_buyer_unknown_then_row_becomes_its_own_cluster(tmp_path: Path) -> None:
    # Arrange: порожній buyer_id у вітрині не має злити всі невідомі в один кластер - це роздуло б
    # інтервал штучно; кожен такий рядок лишається окремою одиницею ресемплу
    population = _linear_population()
    scores_path, monitoring_path, population_path = _paths(tmp_path)
    _write_scores(scores_path, population)
    pl.DataFrame(
        {
            "tender_id": [row[0] for row in population],
            "regime_date": [_TEST_DATE for _ in population],
            "buyer_id": [None for _ in population],
        },
        schema={"tender_id": pl.String, "regime_date": pl.Date, "buyer_id": pl.String},
    ).write_parquet(population_path)
    _write_monitoring(
        monitoring_path,
        [(f"m{index}", f"t{index:02d}", "addressed" if index % 2 == 0 else "declined") for index in range(20)],
    )

    report = _run(scores_path, monitoring_path, population_path)

    assert report.top_bin_lift_ci_by_buyer is not None
    assert report.top_bin_lift_ci_by_buyer["n_clusters"] == 20


# ── політики мітки поруч ────────────────────────────────────────────────────


def test_external_validity_when_status_policies_disagree_then_counts_differ_on_same_rows(tmp_path: Path) -> None:
    # Arrange: addressed/declined (primary) і completed/closed (status_*) - різні правила. t02 має
    # порушення за primary, але лишається невідомим за status_compat; t03 - навпаки. Розбіжність
    # має бути видною рахунками, а не зникати в одному числі
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
    _write_audit_labels(monitoring_path, [("t19", 1, 1, 1), ("t18", 0, 0, 0), ("t02", 1, None, 1), ("t03", None, 0, 0)])

    report = _run(scores_path, monitoring_path, population_path)

    policies = report.label_policies
    assert set(policies) == {"primary_label", "status_compat_label", "status_terminal_label"}
    assert (policies["primary_label"]["positive"], policies["primary_label"]["negative"]) == (2, 1)
    assert (policies["status_compat_label"]["positive"], policies["status_compat_label"]["negative"]) == (1, 2)
    assert (policies["status_terminal_label"]["positive"], policies["status_terminal_label"]["negative"]) == (2, 2)
    # unknown рахується від скорованої популяції, а не від versioned-шару міток
    assert policies["primary_label"]["unknown"] == 17
    assert policies["status_compat_label"]["unknown"] == 17
    assert policies["status_terminal_label"]["unknown"] == 16


def test_external_validity_when_legacy_monitoring_index_then_only_primary_policy_reported(tmp_path: Path) -> None:
    # Arrange: застарілий monitoring_index не має колонок політик - вигадувати status_* нема з чого
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
    _write_monitoring(monitoring_path, [("m1", "t19", "addressed"), ("m2", "t00", "declined")])

    report = _run(scores_path, monitoring_path, population_path)

    assert set(report.label_policies) == {"primary_label"}
    assert report.label_policies["primary_label"]["n_labeled"] == 2


# ── серіалізація ────────────────────────────────────────────────────────────


def test_external_validity_when_report_serialized_then_metrics_separate_population_and_labeled_counts(
    tmp_path: Path,
) -> None:
    # Arrange: мічених рядків менше за скоровану популяцію, і є мітка ДАСУ поза нею (x99) - три
    # знаменники (популяція/перетин/повний критерій) не повинні злитися в один
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
    _write_monitoring(
        monitoring_path, [("m1", "t19", "addressed"), ("m2", "t00", "declined"), ("m3", "x99", "addressed")]
    )

    metrics = _run(scores_path, monitoring_path, population_path).as_metrics()

    assert metrics["n_scored_population"] == 20
    assert metrics["n_labeled"] == 2
    assert metrics["n_external_labels"] == 3
    assert metrics["n_addressed"] == 1
    assert metrics["n_bins"] == 10
    assert metrics["train_end"] == "2024-12-31"
    assert metrics["base_rate"] == pytest.approx(0.5)
    assert len(metrics["bins"]) == 10
    assert metrics["bins"][9] == {"bin": 10, "n_scored": 2, "n_labeled": 1, "n_addressed": 1, "addressed_share": 1.0}
    assert metrics["top_bin_lift"] == pytest.approx(2.0)
    assert metrics["cumulative_curve"][0]["capture_share"] == pytest.approx(1.0)
    assert set(metrics["models"]) == {"additive_context"}
    assert set(metrics["label_policies"]) == {"policy_version", "policies", "note"}
    assert set(metrics) == {
        "n_input_rows",
        "n_without_population_match",
        "n_train_window_rows",
        "train_end",
        "n_scored_population",
        "n_labeled",
        "n_external_labels",
        "n_addressed",
        "base_rate",
        "n_bins",
        "bins",
        "top_bin_lift",
        "top_bin_lift_ci",
        "top_bin_lift_ci_by_buyer",
        "cumulative_curve",
        "models",
        "label_policies",
        "design_note",
        "coverage_note",
        "label_rule_note",
        "train_window_note",
        "cluster_note",
    }


# ── порожні й однокласові множини ───────────────────────────────────────────


def test_external_validity_when_monitoring_does_not_intersect_scores_then_labeled_subset_is_empty(
    tmp_path: Path,
) -> None:
    # Arrange: мітки ДАСУ охоплюють процедури поза скорованою популяцією - перетин порожній
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
    _write_monitoring(monitoring_path, [("m1", "x01", "addressed"), ("m2", "x02", "declined")])

    report = _run(scores_path, monitoring_path, population_path)

    assert report.n_scored_population == 20
    assert report.n_labeled == 0
    assert report.n_external_labels == 2
    assert report.base_rate == 0.0
    assert report.top_bin_lift is None
    assert report.top_bin_lift_ci is None
    assert report.top_bin_lift_ci_by_buyer is None
    assert report.models == ()
    assert report.cumulative_curve == ()
    # Популяція лишається розписаною по бінах: без цього порожній перетин не відрізнити від порожніх даних
    assert sum(item.n_scored for item in report.bins) == 20
    assert all(item.n_labeled == 0 and item.addressed_share is None for item in report.bins)


def test_external_validity_when_every_label_is_declined_then_lift_and_curve_are_undefined(tmp_path: Path) -> None:
    # Arrange: однокласова мічена підмножина - базова частка нульова, ділити на неї нема чого
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
    _write_monitoring(
        monitoring_path, [("m1", "t19", "declined"), ("m2", "t18", "declined"), ("m3", "t00", "declined")]
    )

    report = _run(scores_path, monitoring_path, population_path)

    assert report.n_labeled == 3
    assert report.base_rate == 0.0
    assert report.bins[9].n_labeled == 2
    assert report.bins[9].addressed_share == pytest.approx(0.0)
    assert report.top_bin_lift is None
    assert report.top_bin_lift_ci is None
    assert report.top_bin_lift_ci_by_buyer is None
    assert report.cumulative_curve == ()
    # Метрики моделі лишаються, але AUC на однокласовій вибірці невизначений
    assert report.models[0].metrics.auc_roc is None


def test_external_validity_when_population_smaller_than_bins_then_top_bin_is_empty_and_lift_is_none(
    tmp_path: Path,
) -> None:
    # Arrange: 5 рядків на 10 бінів - формула rank*10//5+1 дає біни 1,3,5,7,9, десятий лишається порожнім
    scores_path, monitoring_path, population_path = _seed(
        tmp_path, [(f"t{index:02d}", float(index)) for index in range(5)]
    )
    _write_monitoring(
        monitoring_path,
        [(f"m{index}", f"t{index:02d}", "addressed" if index == 4 else "declined") for index in range(5)],
    )

    report = _run(scores_path, monitoring_path, population_path)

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
    forward_scores, monitoring_path, population_path = _paths(tmp_path)
    reversed_scores = tmp_path / "scores_reversed.parquet"
    _write_scores(forward_scores, population)
    _write_scores(reversed_scores, list(reversed(population)))
    _write_population(population_path, [row[0] for row in population])
    _write_monitoring(
        monitoring_path, [("m1", "t17", "addressed"), ("m2", "t19", "declined"), ("m3", "t00", "declined")]
    )

    forward = _run(forward_scores, monitoring_path, population_path)
    backward = _run(reversed_scores, monitoring_path, population_path)

    assert forward == backward
    # t17 - ранг 17 (бін 9), t18 - ранг 18, t19 - ранг 19 (бін 10): addressed лишається поза верхнім біном
    assert forward.bins[8].n_addressed == 1
    assert forward.bins[9].n_labeled == 1
    assert forward.bins[9].n_addressed == 0
    assert forward.top_bin_lift == pytest.approx(0.0)


def test_external_validity_when_scores_file_lacks_score_column_then_schema_error(tmp_path: Path) -> None:
    scores_path, monitoring_path, population_path = _paths(tmp_path)
    pl.DataFrame({"tender_id": ["t01"]}, schema={"tender_id": pl.String}).write_parquet(scores_path)
    _write_population(population_path, ["t01"])
    _write_monitoring(monitoring_path, [("m1", "t01", "addressed")])

    with pytest.raises(SchemaError):
        _run(scores_path, monitoring_path, population_path)


def test_external_validity_when_population_file_lacks_buyer_column_then_schema_error(tmp_path: Path) -> None:
    # Arrange: без buyer_id кластерного інтервалу не існує, і мовчазний пропуск sensitivity гірший за зупинку
    scores_path, monitoring_path, population_path = _paths(tmp_path)
    _write_scores(scores_path, _linear_population())
    pl.DataFrame(
        {"tender_id": ["t01"], "regime_date": [_TEST_DATE]}, schema={"tender_id": pl.String, "regime_date": pl.Date}
    ).write_parquet(population_path)
    _write_monitoring(monitoring_path, [("m1", "t01", "addressed")])

    with pytest.raises(SchemaError, match="buyer_id"):
        _run(scores_path, monitoring_path, population_path)


def test_external_validity_when_monitoring_file_lacks_status_column_then_schema_error(tmp_path: Path) -> None:
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
    pl.DataFrame({"tender_id": ["t01"]}, schema={"tender_id": pl.String}).write_parquet(monitoring_path)

    with pytest.raises(SchemaError):
        _run(scores_path, monitoring_path, population_path)


def test_external_validity_when_scored_population_is_empty_then_schema_error(tmp_path: Path) -> None:
    # Arrange: без жодного скорованого рядка ранг не будується - ділення на n_rows у формулі біна
    scores_path, monitoring_path, population_path = _seed(tmp_path, [])
    _write_monitoring(monitoring_path, [("m1", "t01", "addressed")])

    with pytest.raises(SchemaError):
        _run(scores_path, monitoring_path, population_path)


def test_external_validity_when_bins_not_positive_then_schema_error(tmp_path: Path) -> None:
    scores_path, monitoring_path, population_path = _seed(tmp_path, _linear_population())
    _write_monitoring(monitoring_path, [("m1", "t19", "addressed")])

    with pytest.raises(SchemaError):
        _run(scores_path, monitoring_path, population_path, n_bins=0)
