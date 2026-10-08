from datetime import UTC, date
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)

from varta.core.read_contract import (
    CURSOR_MAX_LENGTH,
    IDENTIFIER_MAX_LENGTH,
    JSON_SAFE_INTEGER_MAX,
    MONEY_PRECISION,
    MONEY_SCALE,
)

type Count = Annotated[int, Field(strict=True, ge=0, le=JSON_SAFE_INTEGER_MAX)]
type Identifier = Annotated[str, Field(min_length=1, max_length=IDENTIFIER_MAX_LENGTH)]
type Instant = Annotated[AwareDatetime, AfterValidator(lambda value: value.astimezone(UTC))]


def _decimal_input(value: object) -> object:
    """Не допускає втрати точності через двійкове представлення грошових сум."""
    if not isinstance(value, (str, Decimal)):
        raise ValueError("Сума має бути десятковим рядком або Decimal")
    return value


type Amount = Annotated[
    Decimal,
    BeforeValidator(_decimal_input),
    Field(ge=0, max_digits=MONEY_PRECISION, decimal_places=MONEY_SCALE, allow_inf_nan=False),
    PlainSerializer(lambda value: format(value, f".{MONEY_SCALE}f"), return_type=str, when_used="json"),
]


class ApiModel(BaseModel):
    """Валідує публічний контракт без неоголошених полів."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Money(ApiModel):
    """Зберігає опубліковану суму з точністю вітрини без конвертації валюти."""

    amount: Amount
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]


class Coverage(ApiModel):
    """Описує відомий обсяг даних і знаменник покриття."""

    observed: Count
    eligible: Count
    unit: Identifier
    status: Literal["complete", "partial", "unknown"]
    reason: str | None

    @model_validator(mode="after")
    def _check_counts(self) -> Self:
        if self.observed > self.eligible:
            raise ValueError("Спостережень не може бути більше за доступну сукупність")
        if self.status == "complete" and self.observed != self.eligible:
            raise ValueError("Повне покриття потребує всіх спостережень")
        if self.status != "complete" and not self.reason:
            raise ValueError("Неповне або невідоме покриття потребує пояснення")
        return self


class SourceTime(ApiModel):
    """Відокремлює час отримання джерела від дати актуальності даних."""

    observed_at: Instant | None
    as_of: Instant | None
    source: Identifier
    unknown_reason: str | None


class Period(ApiModel):
    """Визначає включні календарні межі опублікованої сукупності."""

    from_date: date = Field(alias="from")
    to: date
    date_field: Literal["regime_date"] = "regime_date"
    timezone: Literal["Europe/Kyiv"] = "Europe/Kyiv"

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        if self.from_date > self.to:
            raise ValueError("Початок періоду має передувати його завершенню")
        return self


class Ranking(ApiModel):
    """Каже клієнту, чи доступні страти, яку версію балів показано і яку частку каталогу оцінено."""

    stratified: bool
    score_revision: Identifier | None
    scored_share: Annotated[float, Field(ge=0, le=1)] | None


class Meta(ApiModel):
    """Прив'язує відповідь до набору даних, моделі й відомого покриття."""

    dataset_id: Identifier
    model_id: Identifier
    model_artifact_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    reference_id: Identifier
    reference_n: Count
    period: Period
    built_at: Instant
    source_time: SourceTime
    coverage: Coverage
    ranking: Ranking
    demo: bool


class DataResponse[T](ApiModel):
    """Поєднує дані з метаданими їх походження."""

    data: T
    meta: Meta


class Page[T](ApiModel):
    """Описує сторінку без підрахунку повного розміру вибірки."""

    items: list[T]
    next_cursor: Annotated[str, Field(min_length=1, max_length=CURSOR_MAX_LENGTH)] | None
    has_more: bool
    dataset_id: Identifier
    meta: Meta

    @model_validator(mode="after")
    def _check_page(self) -> Self:
        if self.has_more != (self.next_cursor is not None):
            raise ValueError("Наступна сторінка потребує курсора")
        if self.dataset_id != self.meta.dataset_id:
            raise ValueError("Сторінка й метадані мають належати одному набору даних")
        return self


class ErrorDetail(ApiModel):
    """Позначає поле й безпечну причину помилки без вхідних значень."""

    field: str | None = None
    reason: str | None = None


class ErrorResponse(ApiModel):
    """Повертає стабільний код помилки та ідентифікатор звернення."""

    code: str
    message: str
    details: list[ErrorDetail]
    correlation_id: str
