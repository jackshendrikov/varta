from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Final

from varta.core.exceptions import SchemaError, ScoringError
from varta.domain.enums import DisclosureRegime
from varta.domain.features import FEATURES, FIRST_FITTED_CATEGORY_CODE, FeatureDtype, FeatureSetVersion
from varta.domain.indicators.context import log_amount
from varta.domain.scoring.artifact import category_column_name

__all__ = [
    "SUBJECT_INDICATOR_FEATURES",
    "SUPPORT_FEATURE_SET_VERSION",
    "SUPPORT_MODEL_FEATURES",
    "SUPPORT_MODEL_ID",
    "THRESHOLD_BAND_FEATURES",
    "THRESHOLD_RATIO_BAND_EDGES",
    "ModelSupport",
    "ScoreUnavailableReason",
    "score_unavailable_reason",
    "support_design_columns",
    "support_exclusion",
    "threshold_band",
    "threshold_band_indicators",
    "winsorize_value_kop",
    "winsorized_log_amount",
]

SUPPORT_MODEL_ID: Final = "additive_context_support_v2"
SUPPORT_FEATURE_SET_VERSION: Final = FeatureSetVersion.V4

# Смуги дрібніші біля 1,0: скупчення сум під порогом і одразу над ним - предмет оцінки, а не масштаб суми.
THRESHOLD_RATIO_BAND_EDGES: Final[tuple[Fraction, ...]] = (
    Fraction(9, 10),
    Fraction(1),
    Fraction(11, 10),
    Fraction(5, 4),
    Fraction(3, 2),
)
THRESHOLD_BAND_FEATURES: Final[tuple[str, ...]] = (
    "threshold_band_lt_0_90",
    "threshold_band_0_90_1_00",
    "threshold_band_1_00_1_10",
    "threshold_band_1_10_1_25",
    "threshold_band_1_25_1_50",
    "threshold_band_ge_1_50",
)
# Предметні сигнали зафіксовані до прогонів, щоб склад моделі не підганявся під результат на фолдах.
SUBJECT_INDICATOR_FEATURES: Final[tuple[str, ...]] = (
    "in_salient_band_1pct",
    "distance_to_salient_threshold",
    "series_length",
    "series_sum_crosses_threshold",
    "buyer_hhi_window",
    "top_supplier_share_window",
    "pair_first_time",
    "pair_prior_count_365d",
)
# disclosure_code не входить: у підтримці режим завжди mandatory, тож код сталий і дублює вільний член.
SUPPORT_MODEL_FEATURES: Final[tuple[str, ...]] = (
    "log_amount",
    *THRESHOLD_BAND_FEATURES,
    "category_code",
    "cpv2_code",
    "cpv4_code",
    "method_code",
    "entity_kind_code",
    "buyer_region_code",
    "audit_known_outcomes_365d",
    "audit_positive_outcomes_365d",
    "audit_laplace_rate_365d",
    "audit_published_conclusions_365d",
    "audit_days_since_last_conclusion",
    *SUBJECT_INDICATOR_FEATURES,
)


class ScoreUnavailableReason(StrEnum):
    """Причина, з якої модель не видає бал процедурі."""

    OUTSIDE_MODEL_SUPPORT = "outside_model_support"
    INSUFFICIENT_INPUTS = "insufficient_inputs"


@dataclass(slots=True, frozen=True)
class ModelSupport:
    """Межі очікуваної вартості навчальних даних (p1 і p99), у яких бал моделі визначений."""

    min_value_kop: int
    max_value_kop: int

    def __post_init__(self) -> None:
        """Відхиляє межі, що не утворюють непорожній відрізок невід'ємних сум."""
        if self.min_value_kop < 0 or self.min_value_kop > self.max_value_kop:
            raise ScoringError(
                f"scoring: межі підтримки [{self.min_value_kop}, {self.max_value_kop}] копійок не утворюють відрізок"
            )


def support_exclusion(
    value_kop: int | None, currency: str | None, disclosure: str | None, support: ModelSupport
) -> ScoreUnavailableReason | None:
    """Повертає причину, з якої процедура лежить поза областю підтримки моделі, або None, якщо бал визначений.

    Підтримка - обов'язкове розкриття й гривнева сума в межах навчальних даних: поза ними бал
    екстраполював би лінійну ознаку суми на процедури, яких модель не бачила.
    """
    if value_kop is None or disclosure != DisclosureRegime.MANDATORY:
        return ScoreUnavailableReason.OUTSIDE_MODEL_SUPPORT
    # Сума не в гривні не має ознаки log_amount; від'ємну суму log_amount відхиляє як помилку схеми
    if log_amount(value_kop, currency) is None or not support.min_value_kop <= value_kop <= support.max_value_kop:
        return ScoreUnavailableReason.OUTSIDE_MODEL_SUPPORT
    return None


def score_unavailable_reason(
    value_kop: int | None, currency: str | None, disclosure: str | None, support: ModelSupport
) -> ScoreUnavailableReason | None:
    """Повертає причину відсутності балу в порядку перевірок продуктової вітрини або None, якщо бал визначений.

    Відома нестача обов'язкових вхідних (розкриття, сума, валюта) відрізняється від виходу за область
    підтримки, але необов'язкове розкриття сильніше за нестачу: добровільні процедури лежать поза областю.
    """
    if disclosure is not None and disclosure != DisclosureRegime.MANDATORY:
        return ScoreUnavailableReason.OUTSIDE_MODEL_SUPPORT
    if disclosure is None or value_kop is None or currency is None:
        return ScoreUnavailableReason.INSUFFICIENT_INPUTS
    return support_exclusion(value_kop, currency, disclosure, support)


def winsorize_value_kop(value_kop: int, support: ModelSupport) -> int:
    """Обрізає суму до меж підтримки, щоб крайні суми навчальних даних не задавали нахил ознаки."""
    _check_amount(value_kop)
    return min(max(value_kop, support.min_value_kop), support.max_value_kop)


def winsorized_log_amount(value_kop: int | None, currency: str | None, support: ModelSupport) -> float | None:
    """Обчислює log_amount від суми, обрізаної до меж підтримки."""
    if value_kop is None:
        return None
    return log_amount(winsorize_value_kop(value_kop, support), currency)


def threshold_band(value_kop: int | None, threshold_kop: int | None, *, applicable: bool) -> str | None:
    """Повертає ім'я смуги відношення суми до порога або None, якщо поріг невідомий чи незастосовний."""
    if value_kop is None:
        return None
    _check_amount(value_kop)
    if not applicable or threshold_kop is None or threshold_kop <= 0:
        return None
    # Точний раціональний дріб: межа смуги на рівно 0,9 порога не зсувається похибкою float
    return THRESHOLD_BAND_FEATURES[bisect_right(THRESHOLD_RATIO_BAND_EDGES, Fraction(value_kop, threshold_kop))]


def threshold_band_indicators(value_kop: int | None, threshold_kop: int | None, *, applicable: bool) -> dict[str, int]:
    """Кодує смугу one-hot; невідомий поріг дає нулі в усіх смугах, а не власний коефіцієнт."""
    band = threshold_band(value_kop, threshold_kop, applicable=applicable)
    return {name: int(name == band) for name in THRESHOLD_BAND_FEATURES}


def support_design_columns(category_levels: Mapping[str, Iterable[int]]) -> tuple[str, ...]:
    """Перелічує колонки матриці моделі: числові ознаки й рівні категорій зі словника, без індикаторів пропуску.

    Зарезервовані коди (невідомо, не збагачено, відсутнє) власної колонки не мають, тож відсутність
    значення не стає ризиком і не відокремлює збагачені рядки від незбагачених.
    """
    categorical = tuple(name for name in SUPPORT_MODEL_FEATURES if FEATURES[name].dtype is FeatureDtype.CATEGORICAL)
    if set(category_levels) != set(categorical):
        raise ScoringError(
            f"scoring: словники категорій {sorted(category_levels)} не збігаються з категорійними ознаками моделі "
            f"{sorted(categorical)}"
        )
    numeric = tuple(name for name in SUPPORT_MODEL_FEATURES if name not in category_levels)
    levels = tuple(
        category_column_name(name, code)
        for name in categorical
        for code in sorted({code for code in category_levels[name] if code >= FIRST_FITTED_CATEGORY_CODE})
    )
    return (*numeric, *levels)


def _check_amount(value_kop: int) -> None:
    """Перевіряє невід'ємність суми в копійках."""
    if value_kop < 0:
        raise SchemaError(f"support: сума в копійках має бути невід'ємною, отримано {value_kop}")
