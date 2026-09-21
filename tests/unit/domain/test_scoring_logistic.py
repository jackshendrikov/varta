import numpy as np
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.scoring.logistic import LearnedAdditiveIndexScorer

_NAMES = ("a", "b")


def _matrix() -> np.ndarray:
    # Перша колонка розділяє класи, друга - стала і змісту не несе
    return np.array([[-2.0, 1.0], [-1.0, 1.0], [1.0, 1.0], [2.0, 1.0]], dtype=np.float64)


def _labels() -> np.ndarray:
    return np.array([0, 0, 1, 1], dtype=np.int8)


def test_learned_additive_index_when_feature_separates_classes_then_positives_rank_higher() -> None:
    scorer = LearnedAdditiveIndexScorer(_NAMES, c=1.0)

    scores = scorer.fit(_matrix(), _labels()).score(_matrix())

    assert scores[2] > scores[1]
    assert scores[3] > scores[0]


def test_learned_additive_index_when_scored_twice_then_values_bitwise_identical() -> None:
    scorer = LearnedAdditiveIndexScorer(_NAMES, c=1.0).fit(_matrix(), _labels())

    first, second = scorer.score(_matrix()), scorer.score(_matrix())

    assert first.tolist() == second.tolist()


def test_learned_additive_index_when_fitted_twice_with_same_input_then_coefficients_identical() -> None:
    first = LearnedAdditiveIndexScorer(_NAMES, c=0.5).fit(_matrix(), _labels())
    second = LearnedAdditiveIndexScorer(_NAMES, c=0.5).fit(_matrix(), _labels())

    assert first.coefficients_ == second.coefficients_


def test_learned_additive_index_when_fit_completes_then_iterations_and_convergence_are_reported() -> None:
    scorer = LearnedAdditiveIndexScorer(_NAMES, c=1.0).fit(_matrix(), _labels())

    assert scorer.n_iter_ > 0
    assert scorer.converged_ is True


def test_learned_additive_index_when_coefficients_read_then_named_by_feature_order() -> None:
    scorer = LearnedAdditiveIndexScorer(_NAMES, c=1.0).fit(_matrix(), _labels())

    coefficients = scorer.coefficients_

    assert tuple(coefficients) == _NAMES


def test_learned_additive_index_when_column_count_differs_from_names_then_scoring_error() -> None:
    scorer = LearnedAdditiveIndexScorer(_NAMES, c=1.0)

    with pytest.raises(ScoringError, match="2 колонок"):
        scorer.fit(np.array([[1.0, 2.0, 3.0]], dtype=np.float64), np.array([1], dtype=np.int8))


def test_learned_additive_index_when_labels_missing_then_scoring_error() -> None:
    scorer = LearnedAdditiveIndexScorer(_NAMES, c=1.0)

    with pytest.raises(ScoringError, match="мітк"):
        scorer.fit(_matrix(), None)


def test_learned_additive_index_when_matrix_has_missing_value_then_scoring_error() -> None:
    scorer = LearnedAdditiveIndexScorer(_NAMES, c=1.0)
    matrix = _matrix()
    matrix[0, 0] = np.nan

    with pytest.raises(ScoringError, match="пропуск"):
        scorer.fit(matrix, _labels())


def test_learned_additive_index_when_regularization_strength_is_not_positive_then_scoring_error() -> None:
    with pytest.raises(ScoringError, match="додатн"):
        LearnedAdditiveIndexScorer(_NAMES, c=0.0)


def test_learned_additive_index_when_class_weight_balanced_then_minority_class_ranked_higher() -> None:
    # Arrange: один позитивний на сім негативних; ознака розділяє класи
    matrix = np.array([[float(i)] for i in range(8)], dtype=np.float64)
    labels = np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.int8)

    balanced = LearnedAdditiveIndexScorer(("a",), c=1.0, balanced=True).fit(matrix, labels).score(matrix)
    plain = LearnedAdditiveIndexScorer(("a",), c=1.0, balanced=False).fit(matrix, labels).score(matrix)

    assert balanced[7] > plain[7]
