from collections.abc import Sequence
from typing import Final

import numpy as np

CARDINAL_R018_SOURCE: Final = "https://cardinal.readthedocs.io/en/latest/cli/indicators/R/018.html"
CARDINAL_R048_SOURCE: Final = "https://cardinal.readthedocs.io/en/latest/cli/indicators/R/048.html"

_COMPETITIVE_METHODS: Final = frozenset({"open", "selective"})
_QUANTILES: Final = (0.25, 0.75)
_IQR_MULTIPLIER: Final = 1.5


def r018_single_bid(procurement_method: str | None, number_of_tenderers: int | None) -> int | None:
    """Обчислює бінарний прапорець єдиного учасника для конкурентних методів закупівлі."""
    if procurement_method not in _COMPETITIVE_METHODS or number_of_tenderers is None:
        return None
    return int(number_of_tenderers == 1)


def r048_upper_fence(varieties: Sequence[int]) -> float | None:
    """Обчислює верхню межу діапазону Тьюкі (Q3 + 1.5*IQR) для розподілу кількості категорій."""
    if not varieties:
        return None
    values = np.asarray(varieties, dtype=np.float64)
    # Повертає None за нульової дисперсії для запобігання хибним спрацюванням
    if np.all(values == values[0]):
        return None
    q1, q3 = np.quantile(values, _QUANTILES)
    return float(q3 + _IQR_MULTIPLIER * (q3 - q1))


def r048_proxy_flag(variety: int | None, fence: float | None) -> int | None:
    """Визначає аномальне перевищення межі різноманіття профілю постачальника."""
    if variety is None or fence is None:
        return None
    return int(variety > fence)
