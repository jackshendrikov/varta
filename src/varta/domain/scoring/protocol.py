from typing import Protocol, Self, runtime_checkable

import numpy as np
import numpy.typing as npt


@runtime_checkable
class Scorer(Protocol):
    """Визначає уніфікований інтерфейс оцінювання."""

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.int8] | None = None) -> Self:
        """Навчає параметри моделі на переданій матриці ознак та мітках."""
        ...

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Обчислює вектор оцінок ризику для переданої матриці ознак."""
        ...
