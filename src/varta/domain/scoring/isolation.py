from collections.abc import Sequence
from typing import Final, Self

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import IsolationForest

from varta.core.exceptions import ScoringError

_MATRIX_NDIM: Final = 2
_N_ESTIMATORS: Final = 200
# "auto" адаптивно встановлює min(256, n_rows), запобігаючи попередженням sklearn на малих вибірках
_MAX_SAMPLES: Final = "auto"
_CONTAMINATION: Final = "auto"
# Одне ядро для детермінізму результатів при фіксованому random_state
_N_JOBS: Final = 1


class IsolationForestScorer:
    """Оцінює аномальність процедур за глибиною ізоляції в ансамблі випадкових дерев."""

    def __init__(self, feature_names: Sequence[str], random_state: int) -> None:
        """Ініціалізує ліс ізоляції зі збереженням очікуваного порядку ознак."""
        self._feature_names = tuple(feature_names)
        self._forest = IsolationForest(
            n_estimators=_N_ESTIMATORS,
            max_samples=_MAX_SAMPLES,
            contamination=_CONTAMINATION,
            n_jobs=_N_JOBS,
            random_state=random_state,
        )

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.int8] | None = None) -> Self:  # noqa: ARG002
        """Навчає ансамбль дерев без використання міток цільової змінної."""
        self._check_shape(X)
        self._forest.fit(X)
        return self

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Обчислює бал ризику шляхом інверсії знака стандартної decision_function."""
        self._check_shape(X)
        # Інверсія знака узгоджує оцінку з конвенцією «вищий бал — вищий ризик»
        decision: npt.NDArray[np.float64] = np.asarray(self._forest.decision_function(X), dtype=np.float64)
        return -decision

    def _check_shape(self, X: npt.NDArray[np.float64]) -> None:
        """Перевіряє розмірність матриці та відповідність кількості колонок зареєстрованим ознакам."""
        if X.ndim != _MATRIX_NDIM or X.shape[1] != len(self._feature_names):
            raise ScoringError(
                f"scoring: ліс очікує матрицю з {len(self._feature_names)} колонок, отримано форму {X.shape}"
            )
