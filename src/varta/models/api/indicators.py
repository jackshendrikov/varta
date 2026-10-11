from datetime import date
from typing import Annotated, Literal

from pydantic import Field

from varta.models.api.common import ApiModel, Count, Identifier, Money

type RuleCode = Literal["I1", "I2", "I3", "I4"]
type RuleState = Literal["fired", "not_fired", "unknown"]
type IndicatorLevel = Literal[1, 2, 3]
type IndicatorLevelLabel = Literal["I-1", "I-2", "I-3"]
type ThresholdBasis = Literal["band", "series"]
type Disclosure = Literal["mandatory", "voluntary", "deferred"]
type FiniteNumber = Annotated[float, Field(allow_inf_nan=False)]
type Ratio = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class WatchlistRuleStates(ApiModel):
    """Стани всіх чотирьох правил; невідомий стан не прирівнюється до неспрацювання."""

    i1: RuleState = Field(description="I1: сума серії процедур перетинає поріг")
    i2: RuleState = Field(description="I2: очікувана вартість у смузі 1 % під порогом")
    i3: RuleState = Field(description="I3: висока концентрація витрат замовника")
    i4: RuleState = Field(description="I4: повторна взаємодія пари замовник-постачальник")


class ThresholdEvidence(ApiModel):
    """Поріг, до якого віднесено правило, і відношення відповідної суми до нього."""

    threshold: Money = Field(description="Поріг у гривнях, як у довіднику норм")
    basis: ThresholdBasis = Field(description="band: очікувана вартість процедури; series: сума серії")
    value_to_threshold_ratio: FiniteNumber | None = Field(
        description="Відношення суми (процедури або серії залежно від основи) до порога"
    )


class SeriesEvidence(ApiModel):
    """Серія процедур, сума якої перетинає поріг."""

    series_id: Identifier
    total: Money | None = Field(description="Сума очікуваної вартості процедур серії")
    n_members: Count | None = Field(description="Кількість процедур серії")
    member_ids: list[str] = Field(description="Ідентифікатори процедур серії")


class BuyerEvidence(ApiModel):
    """Концентрація витрат замовника за річне вікно до дати процедури."""

    hhi: Ratio | None = Field(description="Індекс Герфіндаля-Гіршмана за вікном")
    top_supplier_share: Ratio | None = Field(description="Частка найбільшого постачальника за вікном")
    procedures_365d: Count | None = Field(description="Кількість процедур замовника у вікні 365 днів")


class PairEvidence(ApiModel):
    """Попередня взаємодія пари замовник-постачальник."""

    prior_count_365d: Count | None = Field(description="Кількість попередніх договорів пари у вікні 365 днів")
    censored: bool | None = Field(description="Вікно пари обрізане відкладеним розкриттям: лічильник є нижньою оцінкою")


class WatchlistRule(ApiModel):
    """Спрацьоване предметне правило з назвою, коротким поясненням і даними, на яких воно ґрунтується."""

    code: RuleCode
    name: str = Field(description="Назва правила українською")
    state: RuleState
    summary: str = Field(description="Коротке пояснення спрацювання українською")
    threshold: ThresholdEvidence | None = None
    series: SeriesEvidence | None = None
    buyer: BuyerEvidence | None = None
    pair: PairEvidence | None = None


class AmountRange(ApiModel):
    """Діапазон сум правила: нижня межа входить, верхня (наступний поріг) не входить."""

    lower: Money
    upper: Money | None = Field(description="Наступний поріг тієї ж категорії; null, якщо діапазон необмежений")


class LegalContext(ApiModel):
    """Норма, що діє для діапазону сум процедури на її дату, з джерелом і режимом оприлюднення."""

    threshold: Money = Field(description="Поріг діапазону (нижня межа), у гривнях як у довіднику норм")
    range: AmountRange
    obligation: str = Field(description="Код вимоги з довідника: report, simplified, open_tender, law_applies")
    obligation_label: str = Field(description="Вимога до закупівлі українською; для невідомого коду - код дослівно")
    disclosure: Disclosure
    disclosure_label: str
    value_to_threshold_ratio: FiniteNumber | None = Field(
        description=(
            "Підготовлене відношення вартості процедури до застосованого правового порога; "
            "null для нульового або невідомого порога"
        )
    )
    ratio_threshold: Money | None = Field(description="Поріг, до якого віднесено відношення")
    valid_from: date
    valid_to: date | None = Field(description="Кінець дії правила; null, якщо діє досі")
    legal_source: str = Field(description="Нормативний акт")
    legal_article: str | None = Field(description="Стаття, частина чи пункт акта; null, якщо не вказано")
    rule_version: Identifier = Field(description="Контрольна сума довідника порогів, з якого взято правило")


class CardIndicators(ApiModel):
    """Предметні індикатори процедури для картки: рівень, спрацьовані правила й правовий контекст із причиною."""

    indicator_level: IndicatorLevel | None = None
    watchlist_rules: list[WatchlistRule] = Field(default_factory=list)
    legal_context: LegalContext | None = None
    legal_context_unavailable_reason: str | None = None
