from collections.abc import Mapping, Sequence
from typing import Final, Self

import numpy as np
import numpy.typing as npt

from varta.core.exceptions import ScoringError

_MATRIX_NDIM: Final = 2


class WeightedIndexScorer:
    """Обчислює зважений детермінований індекс ризику як лінійну комбінацію ознак."""

    def __init__(self, feature_names: Sequence[str], signed_weights: Mapping[str, float]) -> None:
        """Ініціалізує скорер перевіркою повноти ваг і фіксацією позиційного вектора коефіцієнтів."""
        names = tuple(feature_names)
        missing = [name for name in names if name not in signed_weights]
        if missing:
            raise ScoringError(f"scoring: ваги індексу не задані для ознак {', '.join(missing)}")
        self._feature_names = names
        # Знак ваги вже інкапсулює напрям ризику ознаки (зокрема від'ємний для lower_is_riskier)
        self._weights = np.array([float(signed_weights[name]) for name in names], dtype=np.float64)

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.int8] | None = None) -> Self:  # noqa: ARG002
        """Валідує геометрію матриці без підбору коефіцієнтів та використання цільових міток."""
        self._check_shape(X)
        return self

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Обчислює вектор оцінок ризику шляхом зваженого підсумовування колонок матриці."""
        self._check_shape(X)
        # Матриця на вході очікується вже нормалізованою робастним скейлером
        return np.asarray(X, dtype=np.float64) @ self._weights

    def _check_shape(self, X: npt.NDArray[np.float64]) -> None:
        """Перевіряє розмірність матриці та строгу відповідність кількості колонок зареєстрованим ознакам."""
        if X.ndim != _MATRIX_NDIM or X.shape[1] != len(self._feature_names):
            raise ScoringError(
                f"scoring: індекс очікує матрицю з {len(self._feature_names)} колонок, отримано форму {X.shape}"
            )
