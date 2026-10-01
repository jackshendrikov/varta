import math
from typing import Any, Final

from varta.core.math_utils import safe_share as _share
from varta.domain.constants import Z_95_PRECISE

Z_95: Final = Z_95_PRECISE


def wilson_interval(successes: float, total: float, z: float = Z_95) -> tuple[float, float]:
    """Обчислює двобічний інтервал оцінки пропорції Вілсона, обмежуючи межі інтервалом [0.0, 1.0]."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    z_sq = z * z
    inv_total = 1.0 / total
    denominator = 1.0 + z_sq * inv_total
    centre = (p + 0.5 * z_sq * inv_total) / denominator
    margin = z * math.sqrt(p * (1.0 - p) * inv_total + 0.25 * z_sq * inv_total * inv_total) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _share_block(part: int, whole: int) -> dict[str, Any]:
    """Формує словник метрик частки із довірчим інтервалом Вілсона."""
    low, high = wilson_interval(part, whole)
    return {"n": part, "total": whole, "share": _share(part, whole), "ci_low": low, "ci_high": high}


def _optional_int(value: Any) -> int | None:
    """Конвертує значення в int або повертає None для порожніх значень."""
    return None if value is None else int(value)


def _optional_float(value: Any) -> float | None:
    """Конвертує значення в float або повертає None для порожніх значень."""
    return None if value is None else float(value)
