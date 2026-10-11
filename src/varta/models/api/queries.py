from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from varta.core.read_contract import (
    CURSOR_MAX_LENGTH,
    DEFAULT_PAGE_SIZE,
    DEFAULT_SERIES_VIEW_DAYS,
    GLOBAL_SEARCH_MAX_LENGTH,
    GLOBAL_SEARCH_MIN_LENGTH,
    IDENTIFIER_MAX_LENGTH,
    MAX_PAGE_SIZE,
    QUERY_TEXT_MAX_LENGTH,
    SeriesViewDays,
)
from varta.repository.models import (
    DEFAULT_PER_BUYER,
    MAX_PER_BUYER,
    BuyerQuery,
    Probability,
    QueryAmount,
    StatsQuery,
    TenderQuery,
    TextFilter,
    WatchlistAmountBand,
    WatchlistQuery,
)


class DatasetQuery(BaseModel):
    """Відхиляє невідомі параметри та дозволяє закріпити версію публікації."""

    model_config = ConfigDict(extra="forbid")
    dataset_id: Annotated[str, Field(min_length=1, max_length=IDENTIFIER_MAX_LENGTH)] | None = None


class TenderFilterParams(DatasetQuery):
    """Описує HTTP-фільтри процедур у погоджених зовнішніх назвах."""

    population: Literal["scored", "catalog"] = Field(
        default="scored", description="Оцінена когорта або весь каталог завершених процедур"
    )
    sort: Literal["score_desc", "percentile_desc", "date_desc"] | None = Field(
        default=None, description="Для оцінених: бал або процентиль у страті; для каталогу: дата"
    )
    diversify: Literal["none", "buyer"] | None = Field(
        default=None, description="Типово buyer для оцінених процедур і none для каталогу"
    )
    per_buyer: int = Field(
        default=DEFAULT_PER_BUYER, ge=1, le=MAX_PER_BUYER, description="Найбільше процедур одного замовника при buyer"
    )
    buyer_id: TextFilter | None = None
    q: Annotated[str, Field(min_length=1, max_length=QUERY_TEXT_MAX_LENGTH)] | None = None
    date_from: date | None = Field(default=None, description="Включна початкова дата regime_date за Europe/Kyiv")
    date_to: date | None = Field(default=None, description="Включна кінцева дата regime_date за Europe/Kyiv")
    region: TextFilter | None = None
    cpv: Annotated[str, Field(pattern=r"^[0-9]{5}$")] | None = None
    category: Literal["goods", "services", "works"] | None = None
    segment: Literal["A", "B"] | None = None
    procurement_method_type: TextFilter | None = None
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] = Field(
        default="UAH", description="Валюта вартості процедури; конвертація не виконується"
    )
    amount_min: QueryAmount | None = None
    amount_max: QueryAmount | None = None
    disclosure: Literal["mandatory", "voluntary", "deferred"] | None = None
    enriched: bool | None = None
    score_min: Probability | None = None
    top_1pct: bool | None = Field(default=None, description="Верхній 1 % у межах страти")
    priority_band: Literal["A", "B", "C"] | None = Field(
        default=None, description="Група пріоритету в межах страти; не є ймовірністю"
    )
    monitoring_status: TextFilter | None = None
    indicator: TextFilter | None = None
    indicator_state: Literal["observed", "missing", "signal", "no_signal"] | None = None

    def query(self) -> TenderQuery:
        values = self.model_dump(exclude={"dataset_id", "sort", "date_from", "date_to", "cpv"})
        return TenderQuery.model_validate(
            {
                **values,
                "sort": self.sort.removesuffix("_desc") if self.sort else None,
                "from_date": self.date_from,
                "to_date": self.date_to,
                "cpv5": self.cpv,
            }
        )


class TenderParams(TenderFilterParams):
    """Додає до фільтрів процедур розмір сторінки й підписаний курсор."""

    limit: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE)
    cursor: str | None = Field(default=None, min_length=1, max_length=CURSOR_MAX_LENGTH)


class NestedParams(DatasetQuery):
    """Обмежує розмір вкладеної сторінки й довжину непрозорого курсора."""

    limit: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE)
    cursor: str | None = Field(default=None, min_length=1, max_length=CURSOR_MAX_LENGTH)


class WatchlistParams(NestedParams):
    """Відбирає чергу предметних індикаторів; порядок фіксований: рівень, кількість правил, дата, ідентифікатор."""

    rule: Literal["i1", "i2", "i3", "i4"] | None = Field(
        default=None, description="Лише процедури, де вказане предметне правило спрацювало"
    )
    level: int | None = Field(
        default=None,
        ge=1,
        le=3,
        description="Рівень черги; без нього - I-1 та I-2 (не більше трьох процедур одного замовника), I-3 лише явно",
    )
    amount_band: WatchlistAmountBand | None = Field(default=None, description="Смуга очікуваної вартості")
    region: TextFilter | None = Field(default=None, description="Регіон замовника")
    cpv2: Annotated[str, Field(pattern=r"^[0-9]{2}$")] | None = Field(default=None, description="Розділ CPV (2 цифри)")

    def query(self) -> WatchlistQuery:
        return WatchlistQuery(
            limit=self.limit,
            cursor=self.cursor,
            rule=self.rule,
            level=self.level,
            amount_band=self.amount_band,
            region=self.region,
            cpv2=self.cpv2,
        )


class MonitoringParams(NestedParams):
    """Розділяє моніторинги процедури та історію її замовника."""

    scope: Literal["tender", "buyer_history"] = "tender"


class RelatedParams(NestedParams):
    """Вимагає явного типу зв'язку між процедурами."""

    relation: Literal["series_member", "prior_pair"] = "series_member"


class SearchParams(DatasetQuery):
    """Обмежує довжину пошукового запиту перед зверненням до вітрини."""

    q: Annotated[str, Field(min_length=GLOBAL_SEARCH_MIN_LENGTH, max_length=GLOBAL_SEARCH_MAX_LENGTH)]


class StatsFilters(DatasetQuery):
    """Дозволяє лише зрізи, підготовлені офлайновим макроагрегатом."""

    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] = "UAH"
    disclosure: Literal["mandatory", "voluntary", "deferred"] | None = None
    comparison: Literal["all", "comparable"] | None = Field(
        default=None,
        description="Для monthly default comparable: лише mandatory; all зберігає disclosure-партиції окремо",
    )

    def query(self, dimension: Literal["overview", "monthly", "cpv", "disclosure"]) -> StatsQuery:
        comparable = self.comparison == "comparable" or (dimension == "monthly" and self.comparison is None)
        return StatsQuery(
            dimension=dimension,
            currency=self.currency,
            disclosure=self.disclosure,
            comparable=True if comparable else None,
        )


class StatsParams(StatsFilters, NestedParams):
    """Додає пагінацію лише до переліків макростатистики."""

    def query(self, dimension: Literal["overview", "monthly", "cpv", "disclosure"]) -> StatsQuery:
        return super().query(dimension).model_copy(update={"limit": self.limit, "cursor": self.cursor})


class BuyerParams(NestedParams):
    """Ранжує замовників за опублікованим періодом без довільних перехресних зрізів."""

    population: Literal["scored", "catalog"] = "scored"
    sort: Literal["priority", "catalog"] | None = None
    q: Annotated[str, Field(min_length=1, max_length=QUERY_TEXT_MAX_LENGTH)] | None = None
    min_top_count: int | None = Field(default=None, ge=0)

    def query(self) -> BuyerQuery:
        return BuyerQuery(
            limit=self.limit,
            cursor=self.cursor,
            population=self.population,
            sort=self.sort or ("priority" if self.population == "scored" else "catalog"),
            q=self.q,
            min_top_count=self.min_top_count,
        )


class BuyerChartParams(DatasetQuery):
    """Обмежує перегляд готових місячних партицій; CPV-зріз не підготовлено."""

    date_from: date | None = None
    date_to: date | None = None
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] = "UAH"


class BuyerProfileParams(DatasetQuery):
    """Відбирає профіль за календарним періодом, CPV5 та явною валютою."""

    date_from: date | None = None
    date_to: date | None = None
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] | None = None
    cpv: Annotated[str, Field(pattern=r"^[0-9]{5}$")] | None = None


class BuyerActivityParams(BuyerChartParams):
    """Розділяє всі режими розкриття та порівнювану mandatory-сукупність."""

    comparison: Literal["all", "comparable"] = "comparable"


class SupplierParams(NestedParams):
    """Відбирає підготовлений портфель однієї валюти за весь опублікований період."""

    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] = "UAH"


def _query_int(value: object) -> object:
    """Перетворює цифровий рядок запиту на ціле: Literal із цілих рядків не приводить."""
    return int(value) if isinstance(value, str) and value.isdecimal() else value


class BuyerSeriesParams(SupplierParams):
    """Змінює лише видиме вікно focal dates, зберігаючи правила членства серії."""

    view_days: Annotated[SeriesViewDays, BeforeValidator(_query_int)] = DEFAULT_SERIES_VIEW_DAYS
    as_of: date | None = None
    cpv: Annotated[str, Field(pattern=r"^[0-9]{5}$")] | None = None
