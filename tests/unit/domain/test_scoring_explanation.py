import math

import pytest

from varta.core.exceptions import ScoringError
from varta.domain.scoring.explanation import (
    LOG_ODDS_SPACE,
    SIGMOID_LINK,
    AdditiveExplainer,
    FeatureContribution,
    FeatureLayout,
    ScoreExplanation,
    explanation_probability,
    explanation_to_dict,
    verify_explanation,
)

_FEATURE_NAMES = ("x", "cat")
_COEFFICIENTS = {"x": 2.0, "cat==0": -1.0, "cat==1": 0.5, "x__missing": 0.25, "cat__missing": -0.5}
_LAYOUT = (
    FeatureLayout(name="x", value_column="x", category_columns=(), presence_column="x__missing"),
    FeatureLayout(
        name="cat", value_column=None, category_columns=((0, "cat==0"), (1, "cat==1")), presence_column="cat__missing"
    ),
)


def _explainer(**overrides: object) -> AdditiveExplainer:
    fields: dict[str, object] = {
        "model_id": "synthetic",
        "intercept": 0.1,
        "coefficients": _COEFFICIENTS,
        "layout": _LAYOUT,
    }
    fields.update(overrides)
    return AdditiveExplainer(**fields)  # type: ignore[arg-type] # словник зібраних полів для варіацій фікстури


def _row(**overrides: float) -> dict[str, float]:
    row = {"x": 3.0, "cat==0": 0.0, "cat==1": 1.0, "x__missing": 1.0, "cat__missing": 0.0}
    row.update(overrides)
    return row


def _explanation(**overrides: object) -> ScoreExplanation:
    fields: dict[str, object] = {
        "model_id": "synthetic",
        "explanation_space": LOG_ODDS_SPACE,
        "base_value": 0.1,
        "raw_score": 6.85,
        "output_link": SIGMOID_LINK,
        "contributions": {
            "x": FeatureContribution(value=3.0, contribution=6.25, observed=True),
            "cat": FeatureContribution(value=1.0, contribution=0.5, observed=False),
        },
    }
    fields.update(overrides)
    return ScoreExplanation(**fields)  # type: ignore[arg-type] # словник зібраних полів для варіацій фікстури


def test_additive_explanation_when_row_explained_then_contributions_match_hand_computed_sums() -> None:
    explainer = _explainer()

    explanation = explainer.explain(_row())

    # 2,0*3,0 + 0,25*1,0 = 6,25 для x; -1,0*0,0 + 0,5*1,0 - 0,5*0,0 = 0,5 для cat
    assert explanation.contributions["x"].contribution == pytest.approx(6.25, abs=1e-12)
    assert explanation.contributions["cat"].contribution == pytest.approx(0.5, abs=1e-12)


def test_additive_explanation_when_row_explained_then_raw_score_is_base_plus_contributions() -> None:
    explainer = _explainer()

    explanation = explainer.explain(_row())

    assert explanation.base_value == pytest.approx(0.1, abs=1e-12)
    assert explanation.raw_score == pytest.approx(6.85, abs=1e-12)


def test_additive_explanation_when_row_explained_then_space_and_link_are_log_odds_and_sigmoid() -> None:
    explainer = _explainer()

    explanation = explainer.explain(_row())

    assert explanation.explanation_space == "log_odds"
    assert explanation.output_link == "sigmoid"


def test_additive_explanation_when_presence_flag_is_zero_then_feature_marked_not_observed() -> None:
    explainer = _explainer()

    explanation = explainer.explain(_row())

    assert explanation.contributions["x"].observed is True
    assert explanation.contributions["cat"].observed is False


def test_additive_explanation_when_categorical_level_active_then_value_is_its_code() -> None:
    explainer = _explainer()

    explanation = explainer.explain(_row(**{"cat==0": 1.0, "cat==1": 0.0}))

    assert explanation.contributions["cat"].value == 0.0


def test_additive_explanation_when_no_categorical_level_active_then_value_is_none() -> None:
    explainer = _explainer()

    explanation = explainer.explain(_row(**{"cat==0": 0.0, "cat==1": 0.0}))

    assert explanation.contributions["cat"].value is None


def test_additive_explanation_when_contributions_read_then_keys_follow_feature_order() -> None:
    explainer = _explainer()

    explanation = explainer.explain(_row())

    assert tuple(explanation.contributions) == _FEATURE_NAMES


def test_additive_explanation_when_row_lacks_model_column_then_scoring_error() -> None:
    explainer = _explainer()
    row = _row()
    del row["cat==1"]

    with pytest.raises(ScoringError, match="cat==1"):
        explainer.explain(row)


def test_additive_explanation_when_row_value_is_not_finite_then_scoring_error() -> None:
    explainer = _explainer()

    with pytest.raises(ScoringError, match="скінченн"):
        explainer.explain(_row(x=math.nan))


def test_additive_explainer_when_layout_names_unknown_column_then_scoring_error() -> None:
    layout = (FeatureLayout(name="x", value_column="ghost", category_columns=(), presence_column=None),)

    with pytest.raises(ScoringError, match="ghost"):
        _explainer(layout=layout)


def test_additive_explainer_when_feature_repeats_in_layout_then_scoring_error() -> None:
    layout = (*_LAYOUT, _LAYOUT[0])

    with pytest.raises(ScoringError, match="повторю"):
        _explainer(layout=layout)


def test_verify_explanation_when_invariant_holds_then_returns_none() -> None:
    explanation = _explanation()

    result = verify_explanation(explanation, feature_names=_FEATURE_NAMES, score=0.9989416655655341)

    assert result is None


def test_verify_explanation_when_contribution_column_unassigned_then_scoring_error() -> None:
    # Колонка cat==1 не належить жодній ознаці розкладки: raw_score моделі лишається повним,
    # а сума внесків - ні; саме цей розрив має ловити інваріант
    explainer = _explainer(
        layout=(_LAYOUT[0], FeatureLayout(name="cat", value_column=None, category_columns=(), presence_column=None))
    )
    explanation = explainer.explain(_row())

    with pytest.raises(ScoringError, match="сум"):
        verify_explanation(explanation, feature_names=_FEATURE_NAMES, score=explanation_probability(explanation))


def test_verify_explanation_when_contribution_is_not_finite_then_scoring_error() -> None:
    explanation = _explanation(
        contributions={
            "x": FeatureContribution(value=3.0, contribution=math.inf, observed=True),
            "cat": FeatureContribution(value=1.0, contribution=0.5, observed=False),
        }
    )

    with pytest.raises(ScoringError, match="скінченн"):
        verify_explanation(explanation, feature_names=_FEATURE_NAMES, score=0.9989416655655341)


def test_verify_explanation_when_feature_missing_from_contributions_then_scoring_error() -> None:
    explanation = _explanation(contributions={"x": FeatureContribution(value=3.0, contribution=6.75, observed=True)})

    with pytest.raises(ScoringError, match="cat"):
        verify_explanation(explanation, feature_names=_FEATURE_NAMES, score=0.9989416655655341)


def test_verify_explanation_when_score_differs_from_linked_raw_score_then_scoring_error() -> None:
    explanation = _explanation()

    with pytest.raises(ScoringError, match="посилан"):
        verify_explanation(explanation, feature_names=_FEATURE_NAMES, score=0.5)


def test_verify_explanation_when_space_is_not_log_odds_then_scoring_error() -> None:
    explanation = _explanation(explanation_space="probability")

    with pytest.raises(ScoringError, match="probability"):
        verify_explanation(explanation, feature_names=_FEATURE_NAMES, score=0.9989416655655341)


def test_explanation_probability_when_raw_score_is_zero_then_one_half() -> None:
    explanation = _explanation(base_value=0.0, raw_score=0.0, contributions={})

    probability = explanation_probability(explanation)

    assert probability == 0.5


def test_explanation_probability_when_raw_score_negative_then_below_one_half() -> None:
    explanation = _explanation(base_value=0.0, raw_score=-1.5, contributions={})

    probability = explanation_probability(explanation)

    assert probability == pytest.approx(0.18242552380635635, abs=1e-12)


def test_explanation_probability_when_link_unknown_then_scoring_error() -> None:
    explanation = _explanation(output_link="identity")

    with pytest.raises(ScoringError, match="identity"):
        explanation_probability(explanation)


def test_explanation_to_dict_when_serialized_then_holds_contract_keys_and_values() -> None:
    explanation = _explanation()

    payload = explanation_to_dict(explanation)

    assert payload == {
        "model_id": "synthetic",
        "explanation_space": "log_odds",
        "base_value": 0.1,
        "raw_score": 6.85,
        "output_link": "sigmoid",
        "contributions": {
            "x": {"value": 3.0, "contribution": 6.25, "observed": True},
            "cat": {"value": 1.0, "contribution": 0.5, "observed": False},
        },
    }
