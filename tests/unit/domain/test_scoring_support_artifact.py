import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pytest

from varta.core.exceptions import SchemaError, ScoringError
from varta.domain.features import RobustScalerParams
from varta.domain.scoring.artifact import ScorerArtifact, replay_raw_scores, replay_scores
from varta.domain.scoring.explanation import explanation_probability, verify_explanation
from varta.domain.scoring.support import ModelSupport, ScoreUnavailableReason, score_unavailable_reason
from varta.domain.scoring.support_artifact import (
    SupportArtifact,
    deserialize_support_artifact,
    serialize_support_artifact,
    support_explainer,
)

_SUPPORT = ModelSupport(min_value_kop=5_000_000, max_value_kop=2_000_000_000)
_OUTSIDE = ScoreUnavailableReason.OUTSIDE_MODEL_SUPPORT
_INSUFFICIENT = ScoreUnavailableReason.INSUFFICIENT_INPUTS
_COLUMNS = ("log_amount", "threshold_band_ge_1_50", "category_code==3", "category_code==4")
_COEFFICIENTS = {"log_amount": 0.4, "threshold_band_ge_1_50": -0.7, "category_code==3": 0.25, "category_code==4": -0.5}
_INTERCEPT = -0.3


def _artifact() -> SupportArtifact:
    scaler = RobustScalerParams(
        version="v",
        feature_names=("log_amount",),
        centers={"log_amount": 10.0},
        scales={"log_amount": 2.0},
        n_observed={"log_amount": 100},
        n_fit_rows=100,
    )
    scorer = ScorerArtifact(
        model_id="additive_context_support_v2",
        version="v1",
        feature_names=("log_amount", "threshold_band_ge_1_50", "category_code"),
        feature_set_version="v4",
        feature_scope="support_v4",
        numeric_feature_names=("log_amount", "threshold_band_ge_1_50"),
        categorical_feature_names=("category_code",),
        category_levels={"category_code": (3, 4)},
        output_feature_names=_COLUMNS,
        scaler=scaler,
        coefficients=dict(_COEFFICIENTS),
        intercept=_INTERCEPT,
        c=0.1,
        train_start=date(2022, 10, 19),
        train_end=date(2024, 12, 31),
        registry_fingerprint="r" * 16,
        feature_fingerprint="f" * 64,
        input_sha256={"silver": "a" * 64},
        category_vocabulary_sha256="b" * 64,
        git_sha="c" * 40,
        fitted_at=datetime(2026, 10, 7, 12, 0, tzinfo=UTC),
    )
    return SupportArtifact(scorer=scorer, support=_SUPPORT)


# ── формат артефакту ────────────────────────────────────────────────────────


def test_serialize_when_support_artifact_then_extension_keys_and_link_present():
    # Arrange
    artifact = _artifact()

    # Act
    payload = serialize_support_artifact(artifact)

    # Assert: ключі формату замороженого скорера та розширення support у цілих копійках
    for key in ("model_id", "feature_names", "coefficients", "intercept", "scaler", "category_levels"):
        assert key in payload
    assert payload["output_link"] == "sigmoid"
    assert payload["support"]["min_value_kop"] == 5_000_000
    assert payload["support"]["max_value_kop"] == 2_000_000_000
    assert type(payload["support"]["min_value_kop"]) is int
    assert type(payload["support"]["max_value_kop"]) is int


def test_deserialize_when_json_roundtrip_then_artifact_equal():
    # Arrange
    payload = json.loads(json.dumps(serialize_support_artifact(_artifact()), ensure_ascii=False))

    # Act
    restored = deserialize_support_artifact(payload)

    # Assert
    assert restored == _artifact()


@pytest.mark.parametrize("bad", [5_000_000.0, "5000000", True, None])
def test_deserialize_when_bound_not_integer_kopiyky_then_schema_error(bad: Any):
    # Arrange
    payload = serialize_support_artifact(_artifact())
    payload["support"]["min_value_kop"] = bad

    # Act / Assert
    with pytest.raises(SchemaError):
        deserialize_support_artifact(payload)


def test_deserialize_when_support_missing_then_schema_error():
    # Arrange
    payload = serialize_support_artifact(_artifact())
    del payload["support"]

    # Act / Assert
    with pytest.raises(SchemaError):
        deserialize_support_artifact(payload)


def test_deserialize_when_link_not_sigmoid_then_schema_error():
    # Arrange
    payload = serialize_support_artifact(_artifact())
    payload["output_link"] = "identity"

    # Act / Assert
    with pytest.raises(SchemaError):
        deserialize_support_artifact(payload)


def test_deserialize_when_bounds_inverted_then_scoring_error():
    # Arrange
    payload = serialize_support_artifact(_artifact())
    payload["support"]["min_value_kop"], payload["support"]["max_value_kop"] = 10, 5

    # Act / Assert
    with pytest.raises(ScoringError):
        deserialize_support_artifact(payload)


# ── розкладка в log-odds ────────────────────────────────────────────────────

_MATRIX = np.array([[0.5, 1.0, 1.0, 0.0], [-1.2, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])


def test_explain_when_known_coefficients_then_sum_of_contributions_plus_base_equals_raw():
    # Arrange
    explainer = support_explainer(_artifact().scorer)

    for row in _MATRIX:
        # Act
        explanation = explainer.explain(dict(zip(_COLUMNS, row.tolist(), strict=True)))

        # Assert
        total = explanation.base_value + math.fsum(item.contribution for item in explanation.contributions.values())
        assert total == pytest.approx(explanation.raw_score, abs=1e-12)


def test_explain_when_compared_with_numpy_then_raw_and_probability_identical():
    # Arrange
    artifact = _artifact()
    explainer = support_explainer(artifact.scorer)
    coefficients = np.array([_COEFFICIENTS[name] for name in _COLUMNS])
    expected_raw = _MATRIX @ coefficients + _INTERCEPT
    expected_score = 1.0 / (1.0 + np.exp(-expected_raw))

    for index, row in enumerate(_MATRIX):
        # Act
        explanation = explainer.explain(dict(zip(_COLUMNS, row.tolist(), strict=True)))

        # Assert
        assert explanation.raw_score == pytest.approx(expected_raw[index], abs=1e-12)
        assert explanation_probability(explanation) == pytest.approx(expected_score[index], abs=1e-12)
        verify_explanation(explanation, feature_names=artifact.scorer.feature_names, score=float(expected_score[index]))
    assert replay_raw_scores(artifact.scorer, _MATRIX) == pytest.approx(expected_raw, abs=1e-12)
    assert replay_scores(artifact.scorer, _MATRIX) == pytest.approx(expected_score, abs=1e-12)


def test_explain_when_category_active_then_value_is_level_and_contribution_its_coefficient():
    # Arrange
    explainer = support_explainer(_artifact().scorer)

    # Act
    active = explainer.explain(dict(zip(_COLUMNS, _MATRIX[0].tolist(), strict=True))).contributions["category_code"]
    unseen = explainer.explain(dict(zip(_COLUMNS, _MATRIX[2].tolist(), strict=True))).contributions["category_code"]

    # Assert: невідомий рівень не має власної колонки, тож не дає ні внеску, ні коду
    assert (active.value, active.contribution) == (3.0, 0.25)
    assert (unseen.value, unseen.contribution) == (None, 0.0)


def test_explainer_when_layout_leaves_a_coefficient_column_uncovered_then_scoring_error():
    # Arrange: колонка коефіцієнтів без ознаки, що її пояснює, зламала б адитивність розкладки
    uncovered = replace(
        _artifact().scorer,
        feature_names=("log_amount",),
        numeric_feature_names=("log_amount",),
        categorical_feature_names=(),
        category_levels={},
    )

    # Act / Assert
    with pytest.raises(ScoringError):
        support_explainer(uncovered)


# ── причина відсутності балу ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "currency", "disclosure", "expected"),
    [
        (160_000_000, "UAH", "mandatory", None),
        (5_000_000, "UAH", "mandatory", None),
        (2_000_000_000, "UAH", "mandatory", None),
        (4_999_999, "UAH", "mandatory", _OUTSIDE),
        (2_000_000_001, "UAH", "mandatory", _OUTSIDE),
        (160_000_000, "USD", "mandatory", _OUTSIDE),
        (160_000_000, "UAH", "voluntary", _OUTSIDE),
        (160_000_000, "UAH", "deferred", _OUTSIDE),
        # необов'язкове розкриття сильніше за нестачу суми чи валюти
        (None, "UAH", "voluntary", _OUTSIDE),
        (160_000_000, None, "voluntary", _OUTSIDE),
        (None, "UAH", "mandatory", _INSUFFICIENT),
        (160_000_000, None, "mandatory", _INSUFFICIENT),
        (160_000_000, "UAH", None, _INSUFFICIENT),
        (None, None, None, _INSUFFICIENT),
    ],
)
def test_score_unavailable_reason_when_inputs_given_then_reason_in_product_order(
    value: int | None, currency: str | None, disclosure: str | None, expected: ScoreUnavailableReason | None
):
    # Arrange / Act
    reason = score_unavailable_reason(value, currency, disclosure, _SUPPORT)

    # Assert
    assert reason == expected
