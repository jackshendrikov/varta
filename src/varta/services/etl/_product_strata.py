from decimal import Decimal
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Аналітичні смуги очікуваної вартості в гривнях (нижня межа включна); це не правові пороги.
AMOUNT_BAND_EDGES_UAH: Final = (Decimal(50_000), Decimal(100_000), Decimal(200_000), Decimal(1_000_000))
AMOUNT_BAND_LABELS: Final = ("lt_50k", "50k_100k", "100k_200k", "200k_1m", "ge_1m")
# Страта без гривневої суми не має смуги, тому ранжується лише в межах сегмента.
UNKNOWN_BAND_LABEL: Final = "unknown_amount"

# Межі груп пріоритету в базисних пунктах частки страти: A - верхній 1 %, A+B - верхні 5 %.
BAND_A_EDGE_BP: Final = 100
BAND_B_EDGE_BP: Final = 500

# Згладжена частка (n_top + a) / (n_scored + b) стягує малі вибірки до 1 % очікуваної частки верхньої групи:
# b = 100 псевдоспостережень при a = 1 дають апріорну частку a / b = 1 %.
BUYER_SMOOTHING_A: Final = 1.0
BUYER_SMOOTHING_B: Final = 100.0
# Нижче 20 оцінених процедур одна верхня процедура дає ≥ 5 % сирої частки, тож порядок визначає шум.
BUYER_MIN_SCORED: Final = 20


def amount_bands() -> list[tuple[str, Decimal | None, Decimal | None]]:
    """Повертає смуги як (мітка, включна нижня межа, виключна верхня межа)."""
    lower = (None, *AMOUNT_BAND_EDGES_UAH)
    upper = (*AMOUNT_BAND_EDGES_UAH, None)
    return list(zip(AMOUNT_BAND_LABELS, lower, upper, strict=True))


class Stratification(BaseModel):
    """Параметри області підтримки, груп пріоритету й рейтингу замовників, що фіксуються при публікації."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    support_amount_min: Decimal | None = Field(default=None, ge=0, max_digits=18, decimal_places=2)
    support_amount_max: Decimal | None = Field(default=None, ge=0, max_digits=18, decimal_places=2)
    band_a_edge_bp: int = Field(default=BAND_A_EDGE_BP, ge=1, le=10_000)
    band_b_edge_bp: int = Field(default=BAND_B_EDGE_BP, ge=1, le=10_000)
    buyer_smoothing_a: float = Field(default=BUYER_SMOOTHING_A, ge=0, allow_inf_nan=False)
    buyer_smoothing_b: float = Field(default=BUYER_SMOOTHING_B, gt=0, allow_inf_nan=False)
    buyer_min_scored: int = Field(default=BUYER_MIN_SCORED, ge=1)

    @model_validator(mode="after")
    def _check_edges(self) -> Self:
        if self.band_a_edge_bp > self.band_b_edge_bp:
            raise ValueError("Межа групи A не може перевищувати межу групи B")
        if self.buyer_smoothing_a > self.buyer_smoothing_b:
            raise ValueError("Згладжена частка не може перевищувати 1")
        if (
            self.support_amount_min is not None
            and self.support_amount_max is not None
            and self.support_amount_min > self.support_amount_max
        ):
            raise ValueError("Нижня межа підтримки перевищує верхню")
        return self
