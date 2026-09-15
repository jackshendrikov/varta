from collections.abc import Mapping, Sequence
from typing import Self

import numpy as np
import numpy.typing as npt

from varta.core.exceptions import ScoringError

_MATRIX_NDIM = 2


class WeightedIndexScorer:
    """Детермінований зважений індекс у стилі CRI: бал процедури - зважена сума її нормалізованих ознак."""

    def __init__(self, feature_names: Sequence[str], signed_weights: Mapping[str, float]) -> None:
        names = tuple(feature_names)
        missing = [name for name in names if name not in signed_weights]
        if missing:
            raise ScoringError(f"scoring: ваги індексу не задані для ознак {', '.join(missing)}")
        self._feature_names = names
        # Знак ваги вже містить напрям ознаки (lower_is_riskier дає мінус), тож домен лише множить.
        self._weights = np.array([float(signed_weights[name]) for name in names], dtype=np.float64)

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.int8] | None = None) -> Self:  # noqa: ARG002
        """Індекс нічого не підбирає: fit лише звіряє форму матриці, мітки не використовуються."""
        self._check_shape(X)
        return self

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Зважена сума колонок у порядку feature_names; вищий бал означає вищий ризик."""
        self._check_shape(X)
        # Нормалізації тут немає: матриця приходить уже нормалізованою робастним скейлером IND-5.
        return np.asarray(X, dtype=np.float64) @ self._weights

    def _check_shape(self, X: npt.NDArray[np.float64]) -> None:
        """Кількість колонок має збігатися з переліком ознак, інакше ваги ляжуть не на ті колонки."""
        if X.ndim != _MATRIX_NDIM or X.shape[1] != len(self._feature_names):
            raise ScoringError(
                f"scoring: індекс очікує матрицю з {len(self._feature_names)} колонок, отримано форму {X.shape}"
            )
