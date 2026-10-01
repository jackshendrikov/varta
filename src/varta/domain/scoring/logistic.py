from collections.abc import Mapping, Sequence
from typing import Final, Self

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression

from varta.core.exceptions import ScoringError

_MATRIX_NDIM: Final = 2
# Збільшений ліміт ітерацій для гарантування збіжності за наявності розділюваних ознак
_MAX_ITER: Final = 5000
_SOLVER: Final = "lbfgs"
# l1_ratio=0.0 відповідає чистій L2-регуляризації в сучасних версіях scikit-learn
_L1_RATIO: Final = 0.0
_BALANCED: Final = "balanced"
_POSITIVE_CLASS_COLUMN: Final = 1


class LearnedAdditiveIndexScorer:
    """Оцінює процедури за допомогою адитивного лінійного індексу з L2-регуляризацією."""

    def __init__(self, feature_names: Sequence[str], *, c: float, balanced: bool = False) -> None:
        """Ініціалізує лінійну модель зі збереженням структури ознак та параметрів регуляризації."""
        if c <= 0.0:
            raise ScoringError(f"scoring: сила регуляризації C має бути додатною, отримано {c}")
        self._feature_names = tuple(feature_names)
        self._c = c
        self._model = LogisticRegression(
            l1_ratio=_L1_RATIO, C=c, solver=_SOLVER, max_iter=_MAX_ITER, class_weight=_BALANCED if balanced else None
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Повертає очікувану послідовність імен колонок матриці ознак."""
        return self._feature_names

    @property
    def c_(self) -> float:
        """Повертає фактично застосовану силу регуляризації C."""
        return self._c

    @property
    def n_iter_(self) -> int:
        """Повертає кількість ітерацій, виконаних оптимізатором під час навчання."""
        return int(self._model.n_iter_[0])

    @property
    def converged_(self) -> bool:
        """Перевіряє, чи зійшовся оптимізатор до вичерпання ліміту ітерацій."""
        return self.n_iter_ < _MAX_ITER

    @property
    def coefficients_(self) -> Mapping[str, float]:
        """Повертає словник коефіцієнтів моделі, зіставлених з іменами ознак."""
        return dict(zip(self._feature_names, self._model.coef_[0].tolist(), strict=True))

    @property
    def intercept_(self) -> float:
        """Повертає базове зміщення моделі (вільний член)."""
        return float(self._model.intercept_[0])

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.int8] | None = None) -> Self:
        """Навчає параметри моделі на попередньо масштабованій матриці ознак без пропусків."""
        self._check_matrix(X)
        if y is None:
            raise ScoringError("scoring: адитивний індекс навчається на мітках, вибірка без міток неприйнятна")
        self._model.fit(X, y)
        return self

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Обчислює прогнозовану ймовірність ризику для кожного рядка матриці ознак."""
        self._check_matrix(X)
        proba: npt.NDArray[np.float64] = np.asarray(self._model.predict_proba(X), dtype=np.float64)
        return proba[:, _POSITIVE_CLASS_COLUMN]

    def raw_score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Повертає лінійну комбінацію ознак у шкалі log-odds для перевірки адитивності."""
        self._check_matrix(X)
        # Використовує decision_function для узгодженості порядку операцій float64 із розкладкою
        return np.asarray(self._model.decision_function(X), dtype=np.float64)

    def _check_matrix(self, X: npt.NDArray[np.float64]) -> None:
        """Перевіряє відповідність розмірності матриці та відсутність нескінченних значень і пропусків."""
        if X.ndim != _MATRIX_NDIM or X.shape[1] != len(self._feature_names):
            raise ScoringError(
                f"scoring: адитивний індекс очікує матрицю з {len(self._feature_names)} колонок, "
                f"отримано форму {X.shape}"
            )
        if not bool(np.isfinite(X).all()):
            raise ScoringError("scoring: адитивний індекс не приймає пропуск - імпутація належить сервісному шару")
