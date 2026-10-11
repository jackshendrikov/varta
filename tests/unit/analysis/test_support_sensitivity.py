from datetime import date
from typing import Any

import numpy as np
import polars as pl
import pytest

from tests.support_validation_fixtures import procedure, publish, resolver, support_artifact
from varta.core.exceptions import ScoringError
from varta.domain.scoring.support_artifact import SupportArtifact
from varta.services.analysis.support_sensitivity import (
    SENSITIVITY_BASE_COLUMNS,
    compute_support_sensitivity,
    replay_identity,
    update_amount_features,
)

_SERVICES_THRESHOLD = "10000000"
_WORKS_THRESHOLD = "150000000"


def _carriers(rows: list[dict[str, Any]], artifact: SupportArtifact) -> pl.DataFrame:
    facts, _ = publish(rows, artifact)
    frame = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        facts["score_final"].cast(pl.Float64).alias("score_final")
    )
    return frame.select(*SENSITIVITY_BASE_COLUMNS, *artifact.scorer.feature_names)


def _hosts() -> list[dict[str, Any]]:
    return [
        procedure("s1", category="services", tender_value_kop=11_000_000),
        procedure("w1", category="works", tender_value_kop=170_000_000, buyer_hhi_window=0.6),
        procedure("x1", category="goods", tender_value_kop=40_000_000, pair_prior_count_365d=12.0),
    ]


def test_features_when_shift_crosses_category_band_then_recomputes_one_hot() -> None:
    host = {"regime_date": date(2025, 1, 15), "category": "goods", "currency": "UAH", "disclosure": "mandatory"}

    injected = update_amount_features(host, 9_900_000, resolver())

    assert injected["in_salient_band_1pct"] == 1
    assert injected["threshold_band_ge_1_50"] == 1
    assert injected["threshold_band_0_90_1_00"] == 0
    assert sum(injected[name] for name in injected if name.startswith("threshold_band_")) == 1


def test_sensitivity_when_inputs_consistent_then_both_identities_hold() -> None:
    artifact = support_artifact()
    carriers = _carriers(_hosts(), artifact)

    report = compute_support_sensitivity(carriers, carriers["score_final"].to_numpy(), artifact, resolver(), cases=20)

    assert report["identity"]["n_mismatched"] == 0
    assert report["identity"]["max_abs_score_diff"] < 1e-9
    assert report["recomputed_identity"]["n_hosts"] == 2
    assert report["recomputed_identity"]["n_mismatched"] == 0
    assert report["hosts_by_threshold_kop"] == {_SERVICES_THRESHOLD: 1, _WORKS_THRESHOLD: 1}


def test_sensitivity_when_split_parts_stay_in_support_then_cases_scored_with_intervals() -> None:
    artifact = support_artifact()
    carriers = _carriers(_hosts(), artifact)

    report = compute_support_sensitivity(carriers, carriers["score_final"].to_numpy(), artifact, resolver(), cases=20)
    split = report["patterns"]["splitting"][0]

    assert split["level"] == 2
    assert split["n_scored_cases_by_threshold_kop"] == {_WORKS_THRESHOLD: split["n_scored_cases"]}
    assert split["n_scored_cases"] > 0
    assert split["mean_shift_ci95_by_seed"] is not None
    assert split["up"]["count"] + split["down"]["count"] + split["unchanged"]["count"] == split["n_scored_cases"]


def test_sensitivity_when_injection_leaves_support_then_point_undefined_not_zero() -> None:
    artifact = support_artifact()
    carriers = _carriers(_hosts()[:1], artifact)

    report = compute_support_sensitivity(carriers, carriers["score_final"].to_numpy(), artifact, resolver(), cases=20)
    shift_50 = next(point for point in report["patterns"]["threshold_shift"] if point["level"] == 50)
    shift_10 = next(point for point in report["patterns"]["threshold_shift"] if point["level"] == 10)

    assert shift_50["n_scored_cases"] == 0
    assert shift_50["n_outside_support_fragments"] == shift_50["n_drawn_cases"] > 0
    assert shift_50["mean_shift_pp"] is None
    assert shift_50["up"]["share"] is None
    assert shift_10["n_scored_cases"] == shift_10["n_drawn_cases"]


def test_sensitivity_when_arbitrary_control_applied_then_salient_band_never_fires() -> None:
    artifact = support_artifact()
    carriers = _carriers(_hosts(), artifact)

    report = compute_support_sensitivity(carriers, carriers["score_final"].to_numpy(), artifact, resolver(), cases=5)
    control = report["arbitrary_amount_control"]

    assert control["n_scored"] == 2
    assert control["n_I2_fired"] == 0
    assert control["mean_shift_pp"] is not None


def test_sensitivity_when_context_corrupted_then_replay_rejected() -> None:
    artifact = support_artifact()
    carriers = _carriers(_hosts(), artifact).with_columns(pl.lit(9.0).alias("audit_known_outcomes_365d"))

    with pytest.raises(ScoringError, match="frozen replay"):
        compute_support_sensitivity(carriers, carriers["score_final"].to_numpy(), artifact, resolver(), cases=5)


def test_sensitivity_when_stored_amount_feature_diverges_then_recomputation_rejected() -> None:
    artifact = support_artifact()
    hosts = _hosts()
    hosts[0]["distance_to_salient_threshold"] = 0.5

    carriers = _carriers(hosts, artifact)

    assert replay_identity(carriers, artifact)["n_mismatched"] == 0
    with pytest.raises(ScoringError, match="перерахунок ознак суми"):
        compute_support_sensitivity(carriers, carriers["score_final"].to_numpy(), artifact, resolver(), cases=5)


def test_sensitivity_when_no_eligible_hosts_then_reports_undefined_not_zero() -> None:
    artifact = support_artifact()
    carriers = _carriers([_hosts()[2]], artifact)

    report = compute_support_sensitivity(carriers, carriers["score_final"].to_numpy(), artifact, resolver(), cases=5)

    assert report["host_rows"] == 0
    assert report["patterns"]["splitting"][0]["mean_shift_pp"] is None
    assert report["patterns"]["splitting"][0]["n_scored_fragments"] == 0
    assert report["arbitrary_amount_control"]["n_scored"] == 0


def test_sensitivity_when_reference_empty_then_scoring_error() -> None:
    artifact = support_artifact()
    carriers = _carriers(_hosts(), artifact)

    with pytest.raises(ScoringError, match="еталона"):
        compute_support_sensitivity(carriers, np.array([np.nan]), artifact, resolver())
