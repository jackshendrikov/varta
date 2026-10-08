from datetime import date
from typing import Literal, Self

from pydantic import ConfigDict, model_validator

from varta.core.read_contract import (
    CONCENTRATION_WINDOW_DAYS,
    MAX_UNATTRIBUTED_EXAMPLES,
    SERIES_WINDOW_DAYS,
    ConcentrationWindowDays,
    SeriesWindowDays,
)
from varta.models.api.common import ApiModel, Count, Coverage, Identifier, Money, Page
from varta.models.api.data import Exclusion, MonthlyPoint, Ratio, Score


class BuyerSummary(ApiModel):
    """Показує агрегати відбору за весь каталог, окремо від валідованої моделі процедури."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "11111111",
                    "name": "Синтетичний замовник",
                    "region": None,
                    "n_catalog": 2,
                    "n_scored": 0,
                    "n_top_1pct": 0,
                    "top_share": None,
                    "max_score": None,
                    "top_amounts": [],
                    "total_amounts": [{"amount": "100.00", "currency": "UAH"}],
                    "coverage": {
                        "observed": 0,
                        "eligible": 2,
                        "unit": "procedures",
                        "status": "partial",
                        "reason": "Бал не опубліковано",
                    },
                    "first_date": "2023-11-01",
                    "last_date": "2023-11-10",
                }
            ]
        }
    )

    id: Identifier
    name: str | None
    region: str | None
    n_catalog: Count
    n_scored: Count
    n_top_1pct: Count
    top_share: Ratio | None
    smoothed_top_share: Ratio | None = None
    max_score: Score | None
    top_amounts: list[Money]
    total_amounts: list[Money]
    coverage: Coverage
    first_date: date | None
    last_date: date | None
    scope: Literal["published_catalog_all_currencies", "filtered_catalog"] = "published_catalog_all_currencies"
    date_from: date | None = None
    date_to: date | None = None
    currency: str | None = None
    cpv: str | None = None

    @model_validator(mode="after")
    def _check_counts(self) -> Self:
        if not self.n_top_1pct <= self.n_scored <= self.n_catalog:
            raise ValueError("Кількості мають належати каталогу")
        expected = self.n_top_1pct / self.n_scored if self.n_scored else None
        if self.top_share != expected:
            raise ValueError("Частка має відповідати опублікованому знаменнику")
        return self


class BuyerActivity(ApiModel):
    """Зберігає disclosure-партиції та невідомі місяці окремими станами."""

    points: list[MonthlyPoint]
    exclusions: list[Exclusion]
    currency: str
    date_from: date
    date_to: date


class ConcentrationPoint(ApiModel):
    """Віддає готовий trailing-портфель зі спостереженнями та цензуруванням."""

    as_of: date
    window_start: date
    window_days: ConcentrationWindowDays = CONCENTRATION_WINDOW_DAYS
    date_field: Literal["regime_date"] = "regime_date"
    hhi: Ratio | None
    top_supplier_share: Ratio | None
    support: Count
    state: Literal["observed", "censored", "missing"]
    reason: str | None
    coverage: Coverage
    award_dates_observed: Count
    left_censored: bool
    deferred_censored: bool


class BuyerConcentration(ApiModel):
    """Називає proxy-атрибуцію та одиницю портфеля без перерахунку індикатора."""

    points: list[ConcentrationPoint]
    attribution_policy: Literal["primary_supplier_proxy"] = "primary_supplier_proxy"
    currency: Literal["UAH"] = "UAH"
    amount_field: Literal["award_value"] = "award_value"
    date_from: date
    date_to: date


class SupplierSummary(ApiModel):
    """Відділяє участь постачальника від доведеного розподілу суми."""

    id_hash: Identifier
    name: str | None
    n_tenders: Count
    amount: Money | None
    share: Ratio | None
    attribution: Literal["known", "unattributed"]
    coverage: Coverage


class SupplierAmounts(ApiModel):
    """Описує весь валютний портфель незалежно від сторінки постачальників."""

    buyer_id: Identifier
    n_procedures: Count
    procedure_amount: Money | None
    attributed_amount: Money | None
    unattributed_amount: Money | None
    unattributed_n_procedures: Count
    unattributed_tender_ids: list[Identifier]
    coverage: Coverage
    money_coverage: Coverage

    @model_validator(mode="after")
    def _check_amounts(self) -> Self:
        amounts = self.procedure_amount, self.attributed_amount, self.unattributed_amount
        if all(value is not None for value in amounts):
            assert self.procedure_amount and self.attributed_amount and self.unattributed_amount
            if (
                len({value.currency for value in amounts if value}) != 1
                or self.procedure_amount.amount != self.attributed_amount.amount + self.unattributed_amount.amount
            ):
                raise ValueError("Розподілені та нерозподілені суми мають відтворювати портфель")
        elif any(value is not None for value in amounts):
            raise ValueError("Невідомий портфель має явні null-суми")
        if len(self.unattributed_tender_ids) > MAX_UNATTRIBUTED_EXAMPLES:
            raise ValueError(f"Дозволено не більше {MAX_UNATTRIBUTED_EXAMPLES} прикладів")
        return self


class SupplierPage(Page[SupplierSummary]):
    """Поєднує сторінку участі з незмінним підсумком портфеля."""

    summary: SupplierAmounts


class Series(ApiModel):
    """Передає опубліковане focal-вікно, яке може перетинатись з іншими серіями."""

    id: Identifier
    buyer_id: Identifier
    supplier_id_hash: Identifier
    cpv: str
    currency: str
    focal_date: date
    window_start: date
    window_days: SeriesWindowDays = SERIES_WINDOW_DAYS
    bounds: Literal["inclusive"] = "inclusive"
    rule_version: str
    n_members: Count
    amount: Money | None
    crosses_threshold: bool | None
    exclusions: list[str]
    coverage: Coverage
