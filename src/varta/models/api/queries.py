from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from varta.repository.models import Probability, QueryAmount, StatsQuery, TenderQuery, TextFilter


class DatasetQuery(BaseModel):
    """Відхиляє невідомі параметри та дозволяє закріпити версію публікації."""

    model_config = ConfigDict(extra="forbid")
    dataset_id: Annotated[str, Field(min_length=1, max_length=256)] | None = None


class TenderParams(DatasetQuery):
    """Описує HTTP-фільтри процедур у погоджених зовнішніх назвах."""

    limit: int = Field(default=50, ge=1, le=100)
    cursor: str | None = Field(default=None, min_length=1, max_length=4096)
    population: Literal["scored", "catalog"] = Field(
        default="scored", description="Оцінена когорта або весь каталог завершених процедур"
    )
    sort: Literal["score_desc", "date_desc"] | None = None
    diversify: Literal["none", "buyer"] = "none"
    buyer_id: TextFilter | None = None
    q: Annotated[str, Field(min_length=1, max_length=200)] | None = None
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
    top_1pct: bool | None = None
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


class NestedParams(DatasetQuery):
    """Обмежує розмір вкладеної сторінки й довжину непрозорого курсора."""

    limit: int = Field(default=50, ge=1, le=100)
    cursor: str | None = Field(default=None, min_length=1, max_length=4096)


class MonitoringParams(NestedParams):
    """Розділяє моніторинги процедури та історію її замовника."""

    scope: Literal["tender", "buyer_history"] = "tender"


class RelatedParams(NestedParams):
    """Вимагає явного типу зв'язку між процедурами."""

    relation: Literal["series_member", "prior_pair"] = "series_member"


class SearchParams(DatasetQuery):
    """Обмежує довжину пошукового запиту перед зверненням до вітрини."""

    q: Annotated[str, Field(min_length=2, max_length=120)]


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
