from datetime import date

import numpy as np

from varta.domain.features import FEATURES, LabelProvenance, feature_space
from varta.domain.scoring.gbm import GBMScorer
from varta.domain.scoring.isolation import IsolationForestScorer
from varta.domain.scoring.protocol import Scorer
from varta.domain.scoring.weighted_index import WeightedIndexScorer

_EXTERNAL = feature_space(LabelProvenance.EXTERNAL, registry=FEATURES)
_NAMES = _EXTERNAL[:3]
_SIGNED_WEIGHTS = {_NAMES[0]: 0.5, _NAMES[1]: -0.25, _NAMES[2]: 1.0}


def _matrix(n_rows: int, n_cols: int, *, seed: int):
    """Детермінована числова матриця ознак заданої форми."""
    return np.random.default_rng(seed).normal(size=(n_rows, n_cols))


class _NoScore:
    """Об'єкт із fit, але без score: структурно не Scorer."""

    def fit(self, x, y=None):
        return self


def test_scorer_protocol_when_weighted_index_then_isinstance_true():
    # Arrange
    scorer = WeightedIndexScorer(_NAMES, _SIGNED_WEIGHTS)

    # Act
    conforms = isinstance(scorer, Scorer)

    # Assert
    assert conforms is True


def test_scorer_protocol_when_isolation_forest_then_isinstance_true():
    # Arrange
    scorer = IsolationForestScorer(_NAMES, random_state=7)

    # Act
    conforms = isinstance(scorer, Scorer)

    # Assert
    assert conforms is True


def test_scorer_protocol_when_gbm_then_isinstance_true():
    # Arrange
    scorer = GBMScorer(_NAMES, random_state=7)

    # Act
    conforms = isinstance(scorer, Scorer)

    # Assert
    assert conforms is True


def test_scorer_protocol_when_score_method_missing_then_isinstance_false():
    # Arrange
    incomplete = _NoScore()

    # Act
    conforms = isinstance(incomplete, Scorer)

    # Assert
    assert conforms is False


def test_scorer_protocol_when_weighted_index_fitted_then_score_is_one_value_per_row():
    # Arrange
    x = _matrix(12, len(_NAMES), seed=1)
    scorer = WeightedIndexScorer(_NAMES, _SIGNED_WEIGHTS)

    # Act
    scores = scorer.fit(x).score(x)

    # Assert
    assert scores.shape == (12,)


def test_scorer_protocol_when_isolation_forest_fitted_then_score_is_one_value_per_row():
    # Arrange
    x = _matrix(12, len(_NAMES), seed=2)
    scorer = IsolationForestScorer(_NAMES, random_state=7)

    # Act
    scores = scorer.fit(x).score(x)

    # Assert
    assert scores.shape == (12,)


def test_scorer_protocol_when_gbm_fitted_then_score_is_one_value_per_row():
    # Arrange
    x = _matrix(40, len(_NAMES), seed=3)
    y = (x[:, 0] > 0).astype(np.int8)
    dates = [date(2023, 1, 10)] * 40
    scorer = GBMScorer(_NAMES, random_state=7)

    # Act
    scores = scorer.fit(x, y, dates=dates).score(x)

    # Assert
    assert scores.shape == (40,)
