import json
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pytest

from varta.core.exceptions import SchemaError, ScoringError
from varta.domain.features import RobustScalerParams
from varta.domain.scoring.artifact import (
    ScorerArtifact,
    artifact_explainer,
    category_column_name,
    deserialize_artifact,
    presence_column_name,
    replay_raw_scores,
    replay_score,
    replay_scores,
    serialize_artifact,
)

_OUTPUT_NAMES = ("num", "cat==0", "cat==1", "num__missing", "cat__missing")
_COEFFICIENTS = {"num": 2.0, "cat==0": -1.0, "cat==1": 0.5, "num__missing": 0.25, "cat__missing": -0.5}


def _scaler() -> RobustScalerParams:
    return RobustScalerParams(
        version="frozen_v1",
        feature_names=("num",),
        centers={"num": 0.0},
        scales={"num": 1.0},
        n_observed={"num": 2},
        n_fit_rows=2,
    )


def _artifact(**overrides: Any) -> ScorerArtifact:
    fields: dict[str, Any] = {
        "model_id": "additive_context",
        "version": "v1",
        "feature_names": ("num", "cat"),
        "feature_set_version": "v2",
        "feature_scope": "context",
        "numeric_feature_names": ("num",),
        "categorical_feature_names": ("cat",),
        "category_levels": {"cat": (0, 1)},
        "output_feature_names": _OUTPUT_NAMES,
        "scaler": _scaler(),
        "coefficients": _COEFFICIENTS,
        "intercept": 0.1,
        "c": 0.01,
        "train_start": date(2022, 10, 19),
        "train_end": date(2024, 12, 31),
        "registry_fingerprint": "0f1e2d3c4b5a6978",
        "feature_fingerprint": "a" * 64,
        "input_sha256": {"indicators": "b" * 64},
        "category_vocabulary_sha256": "d" * 64,
        "git_sha": "c" * 40,
        "fitted_at": datetime(2026, 1, 15, 9, 30, tzinfo=UTC),
    }
    fields.update(overrides)
    return ScorerArtifact(**fields)


def _matrix() -> np.ndarray:
    return np.array([[3.0, 0.0, 1.0, 1.0, 0.0]], dtype=np.float64)


def _row() -> dict[str, float]:
    return dict(zip(_OUTPUT_NAMES, _matrix()[0].tolist(), strict=True))


def test_column_naming_when_built_then_matches_matrix_convention() -> None:
    feature = "cpv2_code"

    category, presence = category_column_name(feature, 7), presence_column_name(feature)

    assert category == "cpv2_code==7"
    assert presence == "cpv2_code__missing"


def test_serialize_artifact_when_round_tripped_then_equal_to_source() -> None:
    artifact = _artifact()

    restored = deserialize_artifact(serialize_artifact(artifact))

    assert restored == artifact


def test_serialize_artifact_when_dumped_to_json_then_content_survives_text_form() -> None:
    artifact = _artifact()

    payload = serialize_artifact(artifact)

    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload


def test_serialize_artifact_when_written_twice_then_text_identical() -> None:
    artifact = _artifact()

    first = json.dumps(serialize_artifact(artifact), ensure_ascii=False, sort_keys=True)
    second = json.dumps(
        serialize_artifact(deserialize_artifact(serialize_artifact(artifact))), ensure_ascii=False, sort_keys=True
    )

    assert first == second


def test_deserialize_artifact_when_key_missing_then_schema_error() -> None:
    payload = serialize_artifact(_artifact())
    del payload["intercept"]

    with pytest.raises(SchemaError, match="intercept"):
        deserialize_artifact(payload)


def test_deserialize_artifact_when_category_vocabulary_digest_missing_then_schema_error() -> None:
    # Arrange: артефакт без відбитка словника категорій не дає звірити коди, якими закодовані
    # номінальні ознаки входу, тому його не можна прочитати з дефолтом
    payload = serialize_artifact(_artifact())
    del payload["category_vocabulary_sha256"]

    with pytest.raises(SchemaError, match="category_vocabulary_sha256"):
        deserialize_artifact(payload)


def test_deserialize_artifact_when_fit_moment_is_naive_then_schema_error() -> None:
    payload = serialize_artifact(_artifact())
    payload["fitted_at"] = "2026-01-15T09:30:00"

    with pytest.raises(SchemaError, match="часов"):
        deserialize_artifact(payload)


def test_deserialize_artifact_when_coefficient_missing_for_column_then_schema_error() -> None:
    payload = serialize_artifact(_artifact())
    del payload["coefficients"]["cat==1"]

    with pytest.raises(SchemaError, match="cat==1"):
        deserialize_artifact(payload)


def test_artifact_explainer_when_built_then_layout_covers_every_model_column() -> None:
    artifact = _artifact()

    explainer = artifact_explainer(artifact)

    assert sorted(column for item in explainer.layout for column in item.columns) == sorted(_OUTPUT_NAMES)


def test_replay_score_when_row_replayed_then_contributions_match_hand_computed_sums() -> None:
    artifact = _artifact()

    explanation = replay_score(artifact, _row())

    # num: 2,0*3,0 + 0,25*1,0 = 6,25; cat: -1,0*0,0 + 0,5*1,0 - 0,5*0,0 = 0,5
    assert explanation.contributions["num"].contribution == pytest.approx(6.25, abs=1e-12)
    assert explanation.contributions["cat"].contribution == pytest.approx(0.5, abs=1e-12)
    assert explanation.raw_score == pytest.approx(6.85, abs=1e-12)


def test_replay_score_when_row_replayed_then_model_id_and_base_value_come_from_artifact() -> None:
    artifact = _artifact()

    explanation = replay_score(artifact, _row())

    assert explanation.model_id == "additive_context"
    assert explanation.base_value == 0.1


def test_replay_raw_scores_when_matrix_replayed_then_equals_hand_computed_log_odds() -> None:
    artifact = _artifact()

    raw = replay_raw_scores(artifact, _matrix())

    assert raw.tolist() == pytest.approx([6.85], abs=1e-12)


def test_replay_scores_when_matrix_replayed_then_equals_sigmoid_of_log_odds() -> None:
    artifact = _artifact()

    scores = replay_scores(artifact, _matrix())

    assert scores.tolist() == pytest.approx([0.9989416655655341], abs=1e-12)


def test_replay_scores_when_log_odds_far_negative_then_score_is_zero_without_overflow() -> None:
    artifact = _artifact(intercept=-1000.0)

    scores = replay_scores(artifact, np.zeros((1, len(_OUTPUT_NAMES)), dtype=np.float64))

    assert scores.tolist() == [0.0]


def test_replay_scores_when_called_twice_then_values_bitwise_identical() -> None:
    artifact = deserialize_artifact(serialize_artifact(_artifact()))

    first, second = replay_scores(artifact, _matrix()), replay_scores(artifact, _matrix())

    assert first.tolist() == second.tolist()


def test_replay_raw_scores_when_matrix_width_differs_from_artifact_then_scoring_error() -> None:
    artifact = _artifact()

    with pytest.raises(ScoringError, match="5 колонок"):
        replay_raw_scores(artifact, np.zeros((1, 3), dtype=np.float64))


def test_replay_raw_scores_when_matrix_holds_missing_value_then_scoring_error() -> None:
    artifact = _artifact()
    matrix = _matrix()
    matrix[0, 0] = np.nan

    with pytest.raises(ScoringError, match="пропуск"):
        replay_raw_scores(artifact, matrix)
