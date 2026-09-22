import json
import math
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import polars as pl
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, FeatureGroup, FeatureSetVersion, LabelProvenance, feature_space
from varta.domain.scoring.artifact import ScorerArtifact, replay_score, replay_scores
from varta.domain.scoring.explanation import explanation_to_dict, verify_explanation
from varta.services.analysis.scoring import fit_logistic_preprocessor, preprocessor_from_artifact

# Контракт колонки indicators у gold/scores.parquet і JSONB fact_tender.indicators: розкладка бала
# замороженого скорера. Перевіряється форма й інваріанти, а не числа конкретної моделі.
_CONTEXT_NAMES = tuple(
    name
    for name in feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V2, registry=FEATURES)
    if FEATURES[name].group is FeatureGroup.CONTEXT
)
_REQUIRED_KEYS = frozenset({"model_id", "explanation_space", "base_value", "raw_score", "output_link", "contributions"})
_CONTRIBUTION_KEYS = frozenset({"value", "contribution", "observed"})


def _artifact() -> ScorerArtifact:
    """Синтетичний артефакт на реальному складі контекстних ознак; коефіцієнти задані руками."""
    frame = pl.DataFrame({name: [0.0, 3.0] for name in _CONTEXT_NAMES})
    preprocessor = fit_logistic_preprocessor(frame, _CONTEXT_NAMES, block_id="contract")
    coefficients = dict.fromkeys(preprocessor.output_feature_names, 0.0)
    coefficients["log_amount"] = 0.5
    coefficients["cpv2_code==0"] = -0.25
    return ScorerArtifact(
        model_id="additive_context",
        version="v1",
        feature_names=_CONTEXT_NAMES,
        feature_set_version="v2",
        feature_scope="context",
        numeric_feature_names=preprocessor.numeric_feature_names,
        categorical_feature_names=preprocessor.categorical_feature_names,
        category_levels=dict(preprocessor.category_levels),
        output_feature_names=preprocessor.output_feature_names,
        scaler=preprocessor.scaler,
        coefficients=coefficients,
        intercept=-1.0,
        c=0.01,
        train_start=date(2022, 10, 19),
        train_end=date(2024, 12, 31),
        registry_fingerprint="0f1e2d3c4b5a6978",
        feature_fingerprint="a" * 64,
        input_sha256={"indicators": "b" * 64},
        category_vocabulary_sha256="d" * 64,
        git_sha="c" * 40,
        fitted_at=datetime(2026, 1, 15, 9, 30, tzinfo=UTC),
    )


def _payload() -> tuple[dict[str, Any], float]:
    """JSON-розкладка першого рядка й бал, який вона має пояснювати."""
    artifact = _artifact()
    frame = pl.DataFrame({name: [0.0, 3.0] for name in _CONTEXT_NAMES})
    matrix = preprocessor_from_artifact(artifact).transform(frame)
    row = dict(zip(artifact.output_feature_names, matrix[0].tolist(), strict=True))
    explanation = replay_score(artifact, row)
    text = json.dumps(explanation_to_dict(explanation), sort_keys=True, ensure_ascii=False)
    return json.loads(text), float(replay_scores(artifact, matrix)[0])


def test_score_explanation_when_serialised_then_holds_every_required_key() -> None:
    payload, _ = _payload()

    keys = set(payload)

    assert keys == _REQUIRED_KEYS


def test_score_explanation_when_serialised_then_scalar_fields_have_contract_types() -> None:
    payload, _ = _payload()

    types = {key: type(payload[key]) for key in ("model_id", "explanation_space", "output_link")}

    assert types == {"model_id": str, "explanation_space": str, "output_link": str}
    assert isinstance(payload["base_value"], float)
    assert isinstance(payload["raw_score"], float)
    assert payload["explanation_space"] == "log_odds"
    assert payload["output_link"] == "sigmoid"


def test_score_explanation_when_serialised_then_contributions_cover_feature_order_sorted() -> None:
    payload, _ = _payload()

    names = list(payload["contributions"])

    assert names == sorted(_CONTEXT_NAMES)


def test_score_explanation_when_serialised_then_each_contribution_has_contract_shape() -> None:
    payload, _ = _payload()

    entries = payload["contributions"]

    for name, item in entries.items():
        assert set(item) == _CONTRIBUTION_KEYS, name
        assert isinstance(item["contribution"], float), name
        assert isinstance(item["observed"], bool), name
        assert item["value"] is None or isinstance(item["value"], float), name


def test_score_explanation_when_contributions_summed_then_reproduce_raw_score() -> None:
    payload, _ = _payload()

    total = payload["base_value"] + math.fsum(item["contribution"] for item in payload["contributions"].values())

    assert total == pytest.approx(payload["raw_score"], abs=1e-9)


def test_score_explanation_when_link_applied_to_raw_score_then_reproduces_score_final() -> None:
    payload, score = _payload()

    linked = 1.0 / (1.0 + math.exp(-payload["raw_score"]))

    assert linked == pytest.approx(score, abs=1e-9)


def test_score_explanation_when_contribution_does_not_explain_score_then_scoring_error() -> None:
    # Негативний контроль: розкладка, яка не сходиться з балом, має зупиняти запис у вітрину
    artifact = _artifact()
    frame = pl.DataFrame({name: [0.0, 3.0] for name in _CONTEXT_NAMES})
    matrix = preprocessor_from_artifact(artifact).transform(frame)
    explanation = replay_score(artifact, dict(zip(artifact.output_feature_names, matrix[0].tolist(), strict=True)))

    with pytest.raises(ScoringError):
        verify_explanation(explanation, feature_names=artifact.feature_names, score=0.5)


def test_score_explanation_when_population_scored_then_every_row_passes_invariant() -> None:
    artifact = _artifact()
    frame = pl.DataFrame({name: [0.0, 3.0] for name in _CONTEXT_NAMES})
    matrix = preprocessor_from_artifact(artifact).transform(frame)
    scores = replay_scores(artifact, matrix)

    checked = [
        verify_explanation(
            replay_score(artifact, dict(zip(artifact.output_feature_names, row, strict=True))),
            feature_names=artifact.feature_names,
            score=score,
        )
        for row, score in zip(matrix.tolist(), scores.tolist(), strict=True)
    ]

    assert checked == [None, None]
    assert bool(np.all((scores > 0.0) & (scores < 1.0)))
