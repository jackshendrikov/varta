import numpy as np
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.scoring.isolation import IsolationForestScorer

_NAMES = ("alpha", "beta", "gamma")


def _cluster_with_outlier():
    """30 щільно розташованих рядків і один свідомий викид останнім рядком."""
    rng = np.random.default_rng(20221019)
    dense = rng.normal(loc=0.0, scale=0.1, size=(30, 3))
    outlier = np.array([[50.0, -50.0, 50.0]])
    return np.vstack([dense, outlier])


def test_isolation_forest_when_fitted_on_cluster_then_outlier_gets_highest_score():
    # Arrange
    x = _cluster_with_outlier()
    scorer = IsolationForestScorer(_NAMES, random_state=42)

    # Act
    scores = scorer.fit(x).score(x)

    # Assert: конвенція протоколу - вищий бал означає вищий ризик, тож викид має бути першим.
    assert int(np.argmax(scores)) == 30


def test_isolation_forest_when_same_random_state_then_scores_identical():
    # Arrange
    x = _cluster_with_outlier()
    first = IsolationForestScorer(_NAMES, random_state=42).fit(x)
    second = IsolationForestScorer(_NAMES, random_state=42).fit(x)

    # Act
    scores_first, scores_second = first.score(x), second.score(x)

    # Assert
    assert np.array_equal(scores_first, scores_second)


def _normal_rows(n_rows: int):
    """n_rows рядків з одного нормального розподілу - без структури, щоб предметом лишався лише порядок."""
    return np.random.default_rng(20221019).normal(size=(n_rows, 3))


def test_isolation_forest_when_rows_reordered_within_max_samples_then_scores_identical():
    # Arrange: 256 рядків - рівно max_samples="auto" = min(256, n), тож кожне дерево бере всю вибірку
    # і перестановка не змінює жодного розбиття
    x = _normal_rows(256)
    order = np.random.default_rng(7).permutation(256)

    straight = IsolationForestScorer(_NAMES, random_state=42).fit(x).score(x)
    shuffled = IsolationForestScorer(_NAMES, random_state=42).fit(x[order]).score(x)

    # Assert
    assert np.array_equal(straight, shuffled)


def test_isolation_forest_when_rows_reordered_above_max_samples_then_scores_differ():
    # Arrange: 257 рядків - на один більше за max_samples, тож дерева семплять ПОЗИЦІЇ, і той самий
    # набір рядків у різному порядку дає інші дерева. Саме через це сервісний шар сортує навчальну
    # популяцію повним ключем (regime_date, tender_id) перед фітом - scoring.compute_scoring.
    x = _normal_rows(257)
    order = np.random.default_rng(7).permutation(257)

    straight = IsolationForestScorer(_NAMES, random_state=42).fit(x).score(x)
    shuffled = IsolationForestScorer(_NAMES, random_state=42).fit(x[order]).score(x)

    # Assert: розбіжність не на рівні машинного епсилона, а в третьому знаку бала
    assert float(np.max(np.abs(straight - shuffled))) > 1e-3


def test_isolation_forest_when_labels_passed_then_scores_unchanged():
    # Arrange
    x = _cluster_with_outlier()
    labels = np.zeros(31, dtype=np.int8)
    labels[30] = 1
    supervised_attempt = IsolationForestScorer(_NAMES, random_state=42).fit(x, labels)
    unsupervised = IsolationForestScorer(_NAMES, random_state=42).fit(x)

    # Act
    scores_with_labels, scores_without = supervised_attempt.score(x), unsupervised.score(x)

    # Assert
    assert np.array_equal(scores_with_labels, scores_without)


def test_isolation_forest_when_fit_called_then_returns_self():
    # Arrange
    x = _cluster_with_outlier()
    scorer = IsolationForestScorer(_NAMES, random_state=42)

    # Act
    fitted = scorer.fit(x)

    # Assert
    assert fitted is scorer


def test_isolation_forest_when_scored_then_one_value_per_row():
    # Arrange
    x = _cluster_with_outlier()
    scorer = IsolationForestScorer(_NAMES, random_state=42).fit(x)

    # Act
    scores = scorer.score(x)

    # Assert
    assert scores.shape == (31,)


def test_isolation_forest_when_fit_matrix_has_extra_column_then_scoring_error():
    # Arrange
    scorer = IsolationForestScorer(_NAMES, random_state=42)
    wide = np.zeros((10, 4), dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(wide)


def test_isolation_forest_when_score_matrix_has_missing_column_then_scoring_error():
    # Arrange
    scorer = IsolationForestScorer(_NAMES, random_state=42).fit(_cluster_with_outlier())
    narrow = np.zeros((10, 2), dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.score(narrow)


def test_isolation_forest_when_matrix_is_one_dimensional_then_scoring_error():
    # Arrange
    scorer = IsolationForestScorer(_NAMES, random_state=42)
    flat = np.zeros(3, dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(flat)
