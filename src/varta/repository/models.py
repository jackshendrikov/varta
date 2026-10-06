from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from varta.core.read_contract import (
    CURSOR_MAX_LENGTH,
    DEFAULT_PAGE_SIZE,
    IDENTIFIER_MAX_LENGTH,
    MAX_PAGE_SIZE,
    MONEY_PRECISION,
    MONEY_SCALE,
    QUERY_TEXT_MAX_LENGTH,
)
from varta.domain.features import FEATURES, FeatureDtype, FeatureSetVersion, FeatureSource

PUBLISHED_INDICATORS: Final = frozenset(
    name
    for name, spec in FEATURES.items()
    if spec.source is not FeatureSource.PRECOMPUTED
    and spec.since in {FeatureSetVersion.V1, FeatureSetVersion.V2, FeatureSetVersion.V3}
)

type Record = dict[str, object]
type CursorKey = tuple[str | None, ...]
type TextFilter = Annotated[str, Field(min_length=1, max_length=IDENTIFIER_MAX_LENGTH)]
type Probability = Annotated[Decimal, Field(ge=0, le=1, allow_inf_nan=False)]
type QueryAmount = Annotated[
    Decimal, Field(ge=0, max_digits=MONEY_PRECISION, decimal_places=MONEY_SCALE, allow_inf_nan=False)
]


class ReadQuery(BaseModel):
    """Обмежує сторінку та відхиляє непідтримувані параметри читання."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE, strict=True)
    cursor: str | None = Field(default=None, min_length=1, max_length=CURSOR_MAX_LENGTH)

    def filters(self) -> Record:
        """Канонізує контекст вибірки незалежно від розміру сторінки."""
        return self.model_dump(mode="json", exclude={"limit", "cursor", "sort"})


class TenderQuery(ReadQuery):
    """Визначає дозволені фільтри та сумісне сортування процедур."""

    population: Literal["scored", "catalog"] = "scored"
    sort: Literal["score", "date"] | None = None
    diversify: Literal["none", "buyer"] = "none"
    buyer_id: TextFilter | None = None
    q: Annotated[str, Field(min_length=1, max_length=QUERY_TEXT_MAX_LENGTH)] | None = None
    from_date: date | None = None
    to_date: date | None = None
    region: TextFilter | None = None
    cpv5: Annotated[str, Field(pattern=r"^\d{5}$")] | None = None
    category: Literal["goods", "services", "works"] | None = None
    segment: Literal["A", "B"] | None = None
    procurement_method_type: TextFilter | None = None
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] | None = None
    amount_min: QueryAmount | None = None
    amount_max: QueryAmount | None = None
    disclosure: Literal["mandatory", "voluntary", "deferred"] | None = None
    enriched: bool | None = None
    score_min: Probability | None = None
    top_1pct: bool | None = None
    monitoring_status: TextFilter | None = None
    indicator: TextFilter | None = None
    indicator_state: Literal["observed", "missing", "signal", "no_signal"] | None = None

    @field_validator("indicator")
    @classmethod
    def _check_indicator(cls, value: str | None) -> str | None:
        if value is not None and value not in PUBLISHED_INDICATORS:
            raise ValueError("Індикатор не підтримується")
        return value

    @model_validator(mode="after")
    def _check_compatibility(self) -> Self:
        expected_sort = "score" if self.population == "scored" else "date"
        if self.sort is not None and self.sort != expected_sort:
            raise ValueError("Сортування несумісне з обраною сукупністю")
        if self.population == "catalog" and (
            self.score_min is not None or self.top_1pct is not None or self.diversify != "none"
        ):
            raise ValueError("Фільтри балів і різні замовники потребують оцінених процедур")
        if self.from_date is not None and self.to_date is not None and self.from_date > self.to_date:
            raise ValueError("Початок періоду має передувати його завершенню")
        if (self.amount_min is not None or self.amount_max is not None) and self.currency is None:
            raise ValueError("Фільтр суми потребує явної валюти")
        if self.amount_min is not None and self.amount_max is not None and self.amount_min > self.amount_max:
            raise ValueError("Мінімальна сума перевищує максимальну")
        if (self.indicator is None) != (self.indicator_state is None):
            raise ValueError("Фільтр індикатора потребує його назви та стану")
        if (
            self.indicator is not None
            and self.indicator_state in {"signal", "no_signal"}
            and FEATURES[self.indicator].dtype is not FeatureDtype.BINARY
        ):
            raise ValueError("Для неперервних індикаторів підтримується лише наявність спостереження")
        return self

    @property
    def ordering(self) -> str:
        """Повертає єдине підтримуване сортування обраної сукупності."""
        return "score" if self.population == "scored" else "date"


class BuyerQuery(ReadQuery):
    """Відбирає замовників за підготовленими агрегатами процедур."""

    sort: Literal["priority", "catalog"] = "priority"
    population: Literal["scored", "catalog"] = "scored"
    q: Annotated[str, Field(min_length=1, max_length=QUERY_TEXT_MAX_LENGTH)] | None = None
    min_top_count: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def _check_sort(self) -> Self:
        if self.sort != ("priority" if self.population == "scored" else "catalog"):
            raise ValueError("Сортування несумісне з обраною сукупністю")
        if self.population == "catalog" and self.min_top_count is not None:
            raise ValueError("Відбір за пріоритетом потребує оціненої сукупності")
        return self


class BuyerTabQuery(ReadQuery):
    """Прив'язує вкладені переліки до замовника, валюти та фіксованого вікна серії."""

    buyer_id: TextFilter
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] | None = "UAH"
    date_from: date | None = None
    date_to: date | None = None
    cpv: Annotated[str, Field(pattern=r"^[0-9]{5}$")] | None = None


class SeriesMemberQuery(ReadQuery):
    """Закріплює пагінацію точного складу опублікованої серії."""

    series_id: TextFilter


class StatsQuery(ReadQuery):
    """Відбирає наявні макровітрини без довільної зміни їх знаменників."""

    dimension: Literal["overview", "monthly", "cpv", "disclosure"] = "overview"
    sort: Literal["key"] = "key"
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] | None = None
    disclosure: Literal["mandatory", "voluntary", "deferred"] | None = None
    comparable: bool | None = None


class NestedQuery(ReadQuery):
    """Прив'язує курсор вкладеного переліку до процедури та типу зв'язку."""

    tender_id: str
    scope: Literal["tender", "buyer_history"] = "tender"
    relation: Literal["series_member", "prior_pair"] = "series_member"


@dataclass(frozen=True, slots=True)
class DatasetSnapshot:
    """Фіксує походження всіх читань у межах однієї транзакції."""

    dataset_id: str
    manifest: Record
    model_artifact: Record
    category_vocabulary: Record


@dataclass(frozen=True, slots=True)
class ReadPage:
    """Повертає обмежену сторінку та курсор без повного COUNT."""

    items: list[Record]
    next_cursor: str | None
    dataset_id: str

    @property
    def has_more(self) -> bool:
        return self.next_cursor is not None
