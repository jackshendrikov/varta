from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.stats import kendalltau, spearmanr

from tests.support_validation_fixtures import (
    MAPPING,
    THRESHOLDS,
    procedure,
    publish,
    support_artifact,
    unscored,
    write_facts,
    write_monitorings,
)
from varta.core.exceptions import SchemaError
from varta.domain.scoring.support import ModelSupport
from varta.services.analysis.external_validity import compute_external_validity
from varta.services.analysis.support_scorer import persist_support_artifact
from varta.services.analysis.support_validation import (
    SupportValidationInputs,
    _rank_correlations,
    compute_support_validation,
    decompose_unavailable,
    rank_agreement,
)

_SUPPORT = ModelSupport(1000, 100000)


def _inputs(
    tmp_path: Path, rows: list[dict[str, object]], extra: tuple[dict[str, object], ...] = ()
) -> SupportValidationInputs:
    artifact = support_artifact()
    persist_support_artifact(artifact, tmp_path / "model.json")
    facts, features = publish(rows, artifact)
    write_facts(tmp_path / "facts.parquet", facts, extra)
    features.write_parquet(tmp_path / "features.parquet")
    test_ids = [str(row["tender_id"]) for row in rows if row["regime_date"] > date(2024, 12, 31)]
    flags = [True, False, True, False, False, True]
    write_monitorings(tmp_path / "monitorings.parquet", test_ids[:6], flags[: len(test_ids[:6])])
    return SupportValidationInputs(
        tmp_path / "facts.parquet",
        tmp_path / "features.parquet",
        tmp_path / "monitorings.parquet",
        tmp_path / "model.json",
        THRESHOLDS,
        MAPPING,
    )


def _population() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(24):
        rows.append(
            procedure(
                f"t{index:02d}",
                buyer_id=f"0000000{index % 6}",
                regime_date=date(2025, 1 + index % 9, 10) if index >= 4 else date(2024, 6, 3),
                category=("services", "works", "goods")[index % 3],
                tender_value_kop=(11_000_000, 170_000_000, 40_000_000)[index % 3] + 10_000 * index,
                buyer_hhi_window=0.1 + 0.03 * index,
                pair_prior_count_365d=float(index % 5),
                series_sum_crosses_threshold=float(index % 4 == 0),
            )
        )
    return rows


def test_external_validity_when_mapping_supplied_then_reports_support_model(tmp_path: Path) -> None:
    scores, population, labels = (
        tmp_path / name for name in ("scores.parquet", "population.parquet", "labels.parquet")
    )
    ids = [f"t{i}" for i in range(20)]
    pl.DataFrame({"tender_id": ids, "score_final": list(range(20))}).write_parquet(scores)
    pl.DataFrame({"tender_id": ids, "buyer_id": ids, "regime_date": [date(2025, 1, 1)] * 20}).write_parquet(population)
    pl.DataFrame(
        {
            "tender_id": ids,
            "primary_label": [0] * 16 + [1] * 4,
            "label_available_at": [datetime(2025, 2, 1, tzinfo=UTC)] * 20,
        }
    ).write_parquet(labels)

    report = compute_external_validity(
        scores,
        labels,
        population,
        train_end=date(2024, 12, 31),
        random_state=42,
        bootstrap_repeats=50,
        model_score_columns={"additive_context_support_v2": "score_final"},
    )

    assert report.top_bin_lift == 5.0
    assert report.models[0].model == "additive_context_support_v2"
    assert report.top_bin_lift_ci_by_buyer is not None


def test_rank_correlations_when_binary_with_ties_then_equal_to_scipy() -> None:
    rng = np.random.default_rng(7)
    score = np.round(rng.random(400), 2)
    values = (rng.random(400) < 0.3).astype(np.float64)

    spearman, kendall = _rank_correlations(score, values) or (None, None)

    assert spearman == pytest.approx(spearmanr(score, values).statistic, abs=1e-12)
    assert kendall == pytest.approx(kendalltau(score, values).statistic, abs=1e-12)


def test_rank_correlations_when_continuous_with_ties_then_equal_to_scipy() -> None:
    rng = np.random.default_rng(8)
    score = np.round(rng.random(300), 2)
    values = np.round(score + rng.normal(0, 0.3, 300), 1)

    spearman, kendall = _rank_correlations(score, values) or (None, None)

    assert spearman == pytest.approx(spearmanr(score, values).statistic, abs=1e-12)
    assert kendall == pytest.approx(kendalltau(score, values).statistic, abs=1e-12)


def test_rank_agreement_when_unknown_present_then_excludes_unknown_pairs() -> None:
    rows = pl.DataFrame({"tender_id": ["a", "b", "c"], "score_final": [0.1, 0.2, 0.3], "I1": [0, None, 1]})

    report = rank_agreement(rows, names=("I1",), bootstrap_repeats=20)

    assert report["I1"]["n_pairs"] == 2
    assert report["I1"]["n_unknown"] == 1
    assert report["I1"]["n_fired"] == 1
    assert report["I1"]["spearman"] == pytest.approx(1.0)
    assert report["I1"]["kendall_tau_b"] == pytest.approx(1.0)


def test_rank_agreement_when_constant_then_correlation_and_interval_undefined() -> None:
    rows = pl.DataFrame({"tender_id": ["a", "b"], "score_final": [0.1, 0.2], "I1": [0, 0]})

    report = rank_agreement(rows, names=("I1",), bootstrap_repeats=20)

    assert report["I1"]["spearman"] is None
    assert report["I1"]["ci95_by_buyer"] is None


def test_rank_agreement_when_bootstrapped_by_buyer_then_interval_brackets_point_and_is_reproducible() -> None:
    rng = np.random.default_rng(3)
    score = rng.random(120)
    rows = pl.DataFrame(
        {
            "tender_id": [f"t{index}" for index in range(120)],
            "buyer_id": [f"b{index % 15}" for index in range(120)],
            "score_final": score,
            "log_amount": score * 2 + rng.normal(0, 0.5, 120),
        }
    )

    first = rank_agreement(rows, names=("log_amount",), random_state=5, bootstrap_repeats=200)["log_amount"]
    second = rank_agreement(rows, names=("log_amount",), random_state=5, bootstrap_repeats=200)["log_amount"]
    interval = first["ci95_by_buyer"]

    assert first == second
    assert interval["n_clusters"] == 15
    assert interval["n_bootstrap"] == 200
    assert interval["spearman"]["low"] <= first["spearman"] <= interval["spearman"]["high"]
    assert interval["kendall_tau_b"]["low"] <= first["kendall_tau_b"] <= interval["kendall_tau_b"]["high"]
    assert first["n_fired"] is None


def test_decomposition_when_reasons_mixed_then_splits_missing_from_supported_and_inconsistent() -> None:
    rows = pl.DataFrame(
        {
            "segment": ["A"] * 8 + ["B"],
            "has_score": [False] * 7 + [True, False],
            "score_unavailable_reason": ["insufficient_inputs"] * 8 + ["insufficient_inputs"],
            "tender_value_kop": [None, 5000, None, 5000, 5000, 10**9, -5, 5000, None],
            "currency": ["UAH", None, None, "UAH", "UAH", "UAH", "UAH", "UAH", None],
            "disclosure": [
                "mandatory",
                "mandatory",
                None,
                "mandatory",
                "mandatory",
                "mandatory",
                "mandatory",
                "mandatory",
                None,
            ],
            "feature_row_present": [False, False, False, True, False, False, False, True, False],
        }
    )

    report = decompose_unavailable(rows, _SUPPORT)

    assert report["n_insufficient_inputs"] == 8
    assert report["missing_required_inputs"]["patterns"] == {
        "currency": 1,
        "tender_value_kop": 1,
        "tender_value_kop+currency+disclosure": 1,
    }
    assert report["supported_complete_without_score"] == {
        "count": 2,
        "share": 0.25,
        "with_feature_record": 1,
        "without_feature_record": 1,
    }
    assert report["inconsistent_with_scoring_source"]["count"] == 2
    assert report["n_with_score_and_reason"] == 1


def test_decomposition_when_no_rows_then_shares_undefined() -> None:
    rows = pl.DataFrame(
        schema={
            "segment": pl.String,
            "has_score": pl.Boolean,
            "score_unavailable_reason": pl.String,
            "tender_value_kop": pl.Int64,
            "currency": pl.String,
            "disclosure": pl.String,
            "feature_row_present": pl.Boolean,
        }
    )

    report = decompose_unavailable(rows, _SUPPORT)

    assert report["n_insufficient_inputs"] == 0
    assert report["missing_required_inputs"]["share"] is None


def test_validation_when_published_population_given_then_all_sections_consistent(tmp_path: Path) -> None:
    extra = (
        unscored("u1", reason="insufficient_inputs", value_kop=None, currency="UAH", disclosure="mandatory"),
        unscored("u2", reason="insufficient_inputs", value_kop=12_000_000, currency="UAH", disclosure="mandatory"),
    )
    inputs = _inputs(tmp_path, _population(), extra)

    report = compute_support_validation(inputs, scope="sample", bootstrap_repeats=50, cases=5, memory_limit_mb=128)

    assert report["input_rows"] == 26
    assert report["n_scored_rows"] == 24
    assert report["output_rows"] == 20
    assert report["external_validity"]["n_train_window_rows"] == 4
    assert report["external_validity"]["n_labeled"] == 6
    assert report["external_validity"]["models"]["additive_context_support_v2"]["score_column"] == "score_final"
    assert report["restoration"]["replay_identity"]["n_mismatched"] == 0
    assert report["restoration"]["negative_control_without_restoration"]["n_mismatched"] == 20
    assert report["percentile_sensitivity"]["recomputed_identity"]["n_mismatched"] == 0
    assert report["percentile_sensitivity"]["n_excluded_unrestorable"] == 0
    assert set(report["rank_agreement"]) == {"I1", "I2", "I3", "I4", "log_amount"}
    assert report["rank_agreement"]["I3"]["n_pairs"] == 20
    assert report["insufficient_inputs"]["missing_required_inputs"]["count"] == 1
    assert report["insufficient_inputs"]["supported_complete_without_score"]["without_feature_record"] == 1
    assert report["deferred_censor_end"] == "2022-10-18"
    assert report["params"]["bootstrap_repeats"] == 50
    assert any("вибірка" in item for item in report["limitations"])


def test_validation_when_nothing_scored_after_training_then_schema_error(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path, _population()[:4])

    with pytest.raises(SchemaError, match="після навчального вікна"):
        compute_support_validation(inputs, scope="sample", bootstrap_repeats=5, cases=1, memory_limit_mb=128)


def test_rank_agreement_when_only_one_buyer_then_point_retained_but_cluster_interval_undefined() -> None:
    # Arrange
    rows = pl.DataFrame(
        {
            "tender_id": ["a", "b", "c", "d"],
            "buyer_id": ["00000001"] * 4,
            "score_final": [0.1, 0.2, 0.3, 0.4],
            "I1": [0, 0, 1, 1],
        }
    )

    # Act
    report = rank_agreement(rows, names=("I1",), bootstrap_repeats=10)["I1"]

    # Assert
    assert report["spearman"] == pytest.approx(0.8944271909999159)
    assert report["kendall_tau_b"] == pytest.approx(0.8164965809277261)
    interval = report["ci95_by_buyer"]
    assert interval["n_clusters"] == 1
    assert interval["n_bootstrap"] == 0
    assert interval["spearman"] is None
    assert interval["kendall_tau_b"] is None
    assert interval["status"] == "insufficient_buyer_clusters"


def test_rank_agreement_when_only_one_resample_then_cluster_interval_undefined() -> None:
    # Arrange
    rows = pl.DataFrame(
        {
            "tender_id": ["a", "b", "c", "d"],
            "buyer_id": ["00000001", "00000001", "00000002", "00000002"],
            "score_final": [0.1, 0.2, 0.3, 0.4],
            "I1": [0, 1, 0, 1],
        }
    )

    # Act
    report = rank_agreement(rows, names=("I1",), bootstrap_repeats=1)["I1"]

    # Assert
    interval = report["ci95_by_buyer"]
    assert interval["n_clusters"] == 2
    assert interval["n_bootstrap"] == 1
    assert interval["spearman"] is None
    assert interval["kendall_tau_b"] is None
    assert interval["status"] == "insufficient_valid_resamples"
