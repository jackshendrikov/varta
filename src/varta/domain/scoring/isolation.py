from collections.abc import Sequence
from typing import Final, Self

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import IsolationForest

from varta.core.exceptions import ScoringError

_MATRIX_NDIM: Final = 2
_N_ESTIMATORS: Final = 200
# "auto" дає min(256, n_rows): фіксоване число більше за вибірку змусило б sklearn попереджати й урізати його.
_MAX_SAMPLES: Final = "auto"
_CONTAMINATION: Final = "auto"
# Одне ядро: паралельна побудова дерев не гарантує того самого результату при тому самому random_state.
_N_JOBS: Final = 1


class IsolationForestScorer:
    """Непідконтрольована аномальність: бал процедури - глибина її ізоляції в ансамблі випадкових дерев."""

    def __init__(self, feature_names: Sequence[str], random_state: int) -> None:
        self._feature_names = tuple(feature_names)
        self._forest = IsolationForest(
            n_estimators=_N_ESTIMATORS,
            max_samples=_MAX_SAMPLES,
            contamination=_CONTAMINATION,
            n_jobs=_N_JOBS,
            random_state=random_state,
        )

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.int8] | None = None) -> Self:  # noqa: ARG002
        """Навчання без міток: y приймається заради єдиного протоколу й ігнорується."""
        self._check_shape(X)
        self._forest.fit(X)
        return self

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Інвертована decision_function: вищий бал означає вищий ризик."""
        self._check_shape(X)
        # decision_function зростає в бік нормальності, тож мінус приводить її до конвенції протоколу.
        decision: npt.NDArray[np.float64] = np.asarray(self._forest.decision_function(X), dtype=np.float64)
        return -decision

    def _check_shape(self, X: npt.NDArray[np.float64]) -> None:
        """Кількість колонок має збігатися з переліком ознак, інакше ліс навчиться не на тих вимірах."""
        if X.ndim != _MATRIX_NDIM or X.shape[1] != len(self._feature_names):
            raise ScoringError(
                f"scoring: ліс очікує матрицю з {len(self._feature_names)} колонок, отримано форму {X.shape}"
            )
