from typing import Protocol, Self, runtime_checkable

import numpy as np
import numpy.typing as npt


@runtime_checkable
class Scorer(Protocol):
    """Спільний контракт трьох моделей згортання: вищий бал score() завжди означає вищий ризик."""

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.int8] | None = None) -> Self: ...

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
