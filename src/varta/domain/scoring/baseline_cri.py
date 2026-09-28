import numpy as np

CARDINAL_R018_SOURCE = "https://cardinal.readthedocs.io/en/latest/cli/indicators/R/018.html"
CARDINAL_R048_SOURCE = "https://cardinal.readthedocs.io/en/latest/cli/indicators/R/048.html"


def r018_single_bid(procurement_method: str | None, number_of_tenderers: int | None) -> int | None:
    """Повертає R018 лише для конкурентного методу з відомою кількістю учасників."""
    if procurement_method not in {"open", "selective"} or number_of_tenderers is None:
        return None
    return int(number_of_tenderers == 1)


def r048_upper_fence(varieties: list[int]) -> float | None:
    """Рахує верхню межу Тьюкі для постачальників із достатньою історією."""
    if not varieties:
        return None
    values = np.asarray(varieties, dtype=np.float64)
    q1, q3 = np.quantile(values, [0.25, 0.75])
    if np.all(values == values[0]):
        return None
    return float(q3 + 1.5 * (q3 - q1))


def r048_proxy_flag(variety: int | None, fence: float | None) -> int | None:
    """Позначає відхилення за CPV-проксі; невідому історію не підміняє нулем."""
    if variety is None or fence is None:
        return None
    return int(variety > fence)
