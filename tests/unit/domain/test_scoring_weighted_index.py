import numpy as np
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.scoring.weighted_index import WeightedIndexScorer

# Три синтетичні ознаки: додатна вага, від'ємна вага (напрям lower_is_riskier) і одинична вага.
_NAMES = ("alpha", "beta", "gamma")
_WEIGHTS = {"alpha": 0.5, "beta": -0.25, "gamma": 1.0}

# Рядок 1: 2*0.5 + 4*(-0.25) + 1*1.0 = 1.0; рядок 2: нулі; рядок 3: 1*0.5 + (-2)*(-0.25) + 0.5*1.0 = 1.5.
_X = np.array([[2.0, 4.0, 1.0], [0.0, 0.0, 0.0], [1.0, -2.0, 0.5]], dtype=np.float64)


def test_weighted_index_when_known_weights_and_rows_then_score_equals_hand_computed_sum():
    # Arrange
    scorer = WeightedIndexScorer(_NAMES, _WEIGHTS)

    # Act
    scores = scorer.fit(_X).score(_X)

    # Assert
    assert scores.tolist() == pytest.approx([1.0, 0.0, 1.5])


def test_weighted_index_when_weights_mapping_reordered_then_score_unchanged():
    # Arrange
    reordered = {"gamma": 1.0, "alpha": 0.5, "beta": -0.25}
    scorer = WeightedIndexScorer(_NAMES, reordered)

    # Act
    scores = scorer.score(_X)

    # Assert
    assert scores.tolist() == pytest.approx([1.0, 0.0, 1.5])


def test_weighted_index_when_weights_mapping_has_extra_names_then_extras_ignored():
    # Arrange
    with_extras = {**_WEIGHTS, "delta": 99.0}
    scorer = WeightedIndexScorer(_NAMES, with_extras)

    # Act
    scores = scorer.score(_X)

    # Assert
    assert scores.tolist() == pytest.approx([1.0, 0.0, 1.5])


def test_weighted_index_when_feature_names_reordered_then_score_follows_column_order():
    # Arrange: та сама матриця, але колонки тепер названі у зворотному порядку.
    scorer = WeightedIndexScorer(("gamma", "beta", "alpha"), _WEIGHTS)

    # Act
    scores = scorer.score(_X)

    # Assert: 2*1.0 + 4*(-0.25) + 1*0.5 = 1.5; 0.0; 1*1.0 + (-2)*(-0.25) + 0.5*0.5 = 1.75.
    assert scores.tolist() == pytest.approx([1.5, 0.0, 1.75])


def test_weighted_index_when_negative_weight_feature_grows_then_score_drops():
    # Arrange
    scorer = WeightedIndexScorer(_NAMES, _WEIGHTS)
    low = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    high = np.array([[0.0, 4.0, 0.0]], dtype=np.float64)

    # Act
    delta = float(scorer.score(high)[0] - scorer.score(low)[0])

    # Assert
    assert delta == pytest.approx(-1.0)


def test_weighted_index_when_no_rows_then_score_is_empty_array():
    # Arrange
    scorer = WeightedIndexScorer(_NAMES, _WEIGHTS)
    empty = np.empty((0, 3), dtype=np.float64)

    # Act
    scores = scorer.score(empty)

    # Assert
    assert scores.shape == (0,)


def test_weighted_index_when_fit_called_then_score_identical_to_unfitted():
    # Arrange
    scorer = WeightedIndexScorer(_NAMES, _WEIGHTS)
    before = scorer.score(_X)

    # Act
    after = scorer.fit(_X).score(_X)

    # Assert
    assert after.tolist() == pytest.approx(before.tolist())


def test_weighted_index_when_fit_called_then_returns_self():
    # Arrange
    scorer = WeightedIndexScorer(_NAMES, _WEIGHTS)

    # Act
    fitted = scorer.fit(_X)

    # Assert
    assert fitted is scorer


def test_weighted_index_when_weight_missing_for_feature_then_scoring_error():
    # Arrange
    incomplete = {"alpha": 0.5, "gamma": 1.0}

    # Act / Assert
    with pytest.raises(ScoringError, match="beta"):
        WeightedIndexScorer(_NAMES, incomplete)


def test_weighted_index_when_fit_matrix_has_extra_column_then_scoring_error():
    # Arrange
    scorer = WeightedIndexScorer(_NAMES, _WEIGHTS)
    wide = np.zeros((3, 4), dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(wide)


def test_weighted_index_when_score_matrix_has_missing_column_then_scoring_error():
    # Arrange
    scorer = WeightedIndexScorer(_NAMES, _WEIGHTS)
    narrow = np.zeros((3, 2), dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.score(narrow)


def test_weighted_index_when_matrix_is_one_dimensional_then_scoring_error():
    # Arrange
    scorer = WeightedIndexScorer(_NAMES, _WEIGHTS)
    flat = np.zeros(3, dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.score(flat)
