from datetime import date
from typing import Self

from pydantic import ConfigDict, Field, model_validator

from varta.models.api.common import ApiModel, Count, Identifier, Money, Page
from varta.models.api.data import BuyerRef
from varta.models.api.indicators import (
    IndicatorLevel,
    IndicatorLevelLabel,
    Ratio,
    RuleCode,
    WatchlistRule,
    WatchlistRuleStates,
)


class WatchlistRef(ApiModel):
    """Прив'язує відповідь до опублікованої вітрини предметних індикаторів та версії правил."""

    dataset_id: Identifier = Field(description="Набір даних, до якого прив'язано вітрину")
    watchlist_id: Identifier = Field(description="Ідентифікатор опублікованої збірки вітрини")
    rules_version: Identifier = Field(description="Версія набору предметних правил I1-I4")


class WatchlistItem(ApiModel):
    """Процедура з черги перевірки: рівень, спрацьовані предметні індикатори та базові реквізити."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "tender_id": "00000000000000000000000000000001",
                    "tender_code": "SYNTHETIC-1",
                    "level": 2,
                    "level_label": "I-2",
                    "fired_count": 1,
                    "rule_states": {"i1": "not_fired", "i2": "fired", "i3": "unknown", "i4": "not_fired"},
                    "rules": [
                        {
                            "code": "I2",
                            "name": "Очікувана вартість у смузі 1 % під порогом",
                            "state": "fired",
                            "summary": "Очікувана вартість 99500.00 грн становить 0.995 порога 100000.00 грн",
                            "threshold": {
                                "threshold": {"amount": "100000.00", "currency": "UAH"},
                                "basis": "band",
                                "value_to_threshold_ratio": 0.995,
                            },
                            "series": None,
                            "buyer": None,
                            "pair": None,
                        }
                    ],
                    "amount": {"amount": "99500.00", "currency": "UAH"},
                    "regime_date": "2024-03-01",
                    "buyer": {"id": "11111111", "name": "Синтетичний замовник"},
                    "region": "Київ",
                    "cpv2": "09",
                    "amount_band": "50k_100k",
                    "buyer_rank": 1,
                    "queue_position": 1,
                }
            ]
        }
    )

    tender_id: Identifier
    tender_code: str | None = Field(description="Публічний код процедури; null, якщо каталог його не містить")
    level: IndicatorLevel = Field(description="Рівень черги: 1 (I-1) найвищий пріоритет перевірки")
    level_label: IndicatorLevelLabel
    fired_count: Count = Field(description="Кількість спрацьованих правил I1-I4")
    rule_states: WatchlistRuleStates
    rules: list[WatchlistRule] = Field(description="Спрацьовані правила з даними пояснення")
    amount: Money = Field(description="Очікувана вартість як опубліковано")
    regime_date: date
    buyer: BuyerRef | None
    region: str | None
    cpv2: str | None
    amount_band: str = Field(description="Смуга очікуваної вартості вітрини")
    buyer_rank: Count | None = Field(description="Порядковий номер процедури замовника в типовому переліку I-1/I-2")
    queue_position: Count = Field(description="Позиція в повній черзі за фіксованим порядком")

    @model_validator(mode="after")
    def _check_level(self) -> Self:
        if self.level_label != f"I-{self.level}":
            raise ValueError("Мітка рівня має відповідати його номеру")
        return self


class WatchlistPage(Page[WatchlistItem]):
    """Сторінка черги перевірки з посиланням на опубліковану вітрину."""

    watchlist: WatchlistRef

    @model_validator(mode="after")
    def _check_watchlist(self) -> Self:
        if self.watchlist.dataset_id != self.dataset_id:
            raise ValueError("Вітрина й сторінка мають належати одному набору даних")
        return self


class WatchlistLevelCount(ApiModel):
    """Кількість процедур одного рівня черги серед усіх кандидатів вітрини."""

    level: IndicatorLevel
    level_label: IndicatorLevelLabel
    count: Count
    share: Ratio | None = Field(description="Частка від усіх кандидатів вітрини; null, якщо знаменник нульовий")


class WatchlistRuleCount(ApiModel):
    """Розподіл станів одного предметного правила серед кандидатів вітрини."""

    code: RuleCode
    name: str
    fired: Count
    not_fired: Count
    unknown: Count


class WatchlistCoverage(ApiModel):
    """Покриття вітрини з маніфесту: що розглянуто, що потрапило в чергу і чого не вистачає."""

    candidates: Count = Field(description="Кандидатів, до яких застосовано правила")
    queue_rows: Count = Field(description="Процедур у черзі (рівні I-1, I-2, I-3)")
    default_list_rows: Count | None = Field(
        description="Процедур у типовому переліку (I-1 та I-2, не більше трьох на замовника)"
    )
    buyers: Count | None = Field(description="Замовників у черзі")
    without_features_row: Count = Field(description="Кандидатів без рядка опублікованих ознак")
    without_value: Count = Field(description="Кандидатів без очікуваної вартості")
    i1_without_series: Count = Field(description="Спрацювань I1, для яких серію не знайдено")
    funnel: dict[str, Count] = Field(description="Воронка відбору кандидатів за кроками")


class WatchlistSummary(ApiModel):
    """Зведення черги предметних індикаторів для огляду: кількості за рівнями й правилами та покриття."""

    watchlist: WatchlistRef
    levels: list[WatchlistLevelCount]
    rules: list[WatchlistRuleCount]
    coverage: WatchlistCoverage
