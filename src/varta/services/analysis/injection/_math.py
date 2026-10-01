import math
from collections.abc import Sequence

from varta.core.exceptions import SchemaError
from varta.services.analysis.injection._constants import _BASIS_POINTS, _PERCENT, MAD_SCALE, Z_MAD_LIMIT


def split_amount(total_kop: int, n_parts: int) -> tuple[int, ...]:
    """Ділить суму договору на n рівних частин із додаванням залишку копійок до останньої частини."""
    if total_kop <= 0:
        raise SchemaError(f"injection: сума договору має бути додатною, отримано {total_kop}")
    if n_parts < 2:
        raise SchemaError(f"injection: дроблення потребує щонайменше двох частин, отримано {n_parts}")
    base, remainder = divmod(total_kop, n_parts)
    return (base,) * (n_parts - 1) + (base + remainder,)


def shifted_amount(threshold_kop: int, delta_bp: int) -> int:
    """Обчислює суму, зменшену на delta_bp базисних пунктів від порога, у цілих копійках."""
    if threshold_kop <= 0:
        raise SchemaError(f"injection: поріг має бути додатним, отримано {threshold_kop}")
    if not 0 < delta_bp < _BASIS_POINTS:
        raise SchemaError(f"injection: зсув у базисних пунктах має лежати в (0, {_BASIS_POINTS}), отримано {delta_bp}")
    return threshold_kop - threshold_kop * delta_bp // _BASIS_POINTS


def marked_up_amount(price_kop: int, markup_pct: int) -> int:
    """Обчислює ціну з урахуванням націнки markup_pct у цілих копійках."""
    if price_kop <= 0:
        raise SchemaError(f"injection: ціна має бути додатною, отримано {price_kop}")
    if markup_pct <= 0:
        raise SchemaError(f"injection: націнка у відсотках має бути додатною, отримано {markup_pct}")
    return price_kop * (_PERCENT + markup_pct) // _PERCENT


def robust_center(values: Sequence[float]) -> float:
    """Повертає нижню медіану вибірки чисел."""
    if not values:
        raise SchemaError("injection: медіана порожньої вибірки не визначена")
    ordered = sorted(values)
    return ordered[(len(ordered) - 1) // 2]


def robust_dispersion(values: Sequence[float]) -> float:
    """Обчислює медіану абсолютних відхилень (MAD) від нижньої медіани вибірки."""
    center = robust_center(values)
    return robust_center([abs(value - center) for value in values])


def modified_z_score(value: float, center: float, dispersion: float) -> float | None:
    """Обчислює модифікований z-показник за медіаною та MAD або повертає None для непозитивної дисперсії."""
    if dispersion <= 0.0:
        return None
    return MAD_SCALE * (value - center) / dispersion


def detectable_dispersion(markup_pct: int) -> float:
    """Повертає граничне значення MAD логарифма ціни для виявлення заданої націнки за порогом |z_MAD| > 3."""
    return MAD_SCALE * _log_shift(markup_pct) / Z_MAD_LIMIT


def _log_shift(markup_pct: int) -> float:
    """Обчислює зсув натурального логарифма ціни для відсоткової націнки."""
    return math.log1p(markup_pct / _PERCENT)
