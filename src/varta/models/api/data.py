from datetime import date
from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from varta.models.api.common import ApiModel, Count, Coverage, Identifier, Instant, Meta, Money, Page, SourceTime
from varta.models.api.indicators import IndicatorLevel, LegalContext, WatchlistRule

type Ratio = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
type Finite = Annotated[float, Field(allow_inf_nan=False)]
type Score = Annotated[str, Field(pattern=r"^(?:0\.\d{9}|1\.000000000)$")]
type ScoreReason = Literal[
    "outside_model_support", "outside_published_cohort", "insufficient_inputs", "not_in_snapshot", "unknown"
]
type PriorityBand = Literal["A", "B", "C"]


class BuyerRef(ApiModel):
    """Ідентифікує замовника зі збереженням початкових нулів."""

    id: Identifier
    name: str | None


class SubjectSignals(ApiModel):
    """Предметні сигнали з опублікованих ознак; відсутнє значення лишається null, а не нулем."""

    threshold_band: bool | None = None
    series_sum_crosses_threshold: bool | None = None
    buyer_hhi_window: Ratio | None = None
    top_supplier_share_window: Ratio | None = None
    pair_first_time: bool | None = None


class TenderSummary(ApiModel):
    """Показує процедуру з пріоритетом відносно страти, а без страти - відносно референтної сукупності."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "00000000000000000000000000000001",
                    "code": "SYNTHETIC-1",
                    "title": None,
                    "buyer": {"id": "11111111", "name": "Синтетичний замовник"},
                    "regime_date": "2023-11-01",
                    "cpv": "09130",
                    "region": None,
                    "category": "goods",
                    "segment": "A",
                    "procurement_method_type": "reporting",
                    "tender_value": {"amount": "60000.00", "currency": "UAH"},
                    "disclosure": "mandatory",
                    "enriched": True,
                    "score": "0.500000000",
                    "score_unavailable_reason": None,
                    "tail_count": 3,
                    "reference_n": 3,
                    "tail_share": 1.0,
                    "top_1pct": False,
                }
            ]
        }
    )

    id: Identifier
    code: str
    title: str | None
    buyer: BuyerRef | None
    regime_date: date
    cpv: str | None
    region: str | None
    category: str | None
    segment: str
    procurement_method_type: str
    tender_value: Money | None
    disclosure: Literal["mandatory", "voluntary", "deferred", "unknown"]
    enriched: bool
    score: Score | None
    score_unavailable_reason: ScoreReason | None
    tail_count: Count | None
    reference_n: Count
    tail_share: Ratio | None
    top_1pct: bool | None
    stratum: str | None = None
    stratum_n: Count | None = None
    stratum_percentile: Ratio | None = None
    priority_band: PriorityBand | None = None
    subject_signals: SubjectSignals | None = None

    @model_validator(mode="after")
    def _check_reference(self) -> Self:
        stratified = (self.stratum, self.stratum_n, self.stratum_percentile, self.priority_band)
        if self.score is None:
            if self.score_unavailable_reason is None or any(
                value is not None for value in (self.tail_count, self.tail_share, self.top_1pct, *stratified)
            ):
                raise ValueError("Неоцінена процедура потребує причини без рейтингових показників")
            return self
        if any(value is None for value in stratified) and any(value is not None for value in stratified):
            raise ValueError("Страта, її обсяг, процентиль і група мають бути задані разом")
        # Хвіст рахується в межах страти; без неї - у межах усієї референтної сукупності.
        denominator = self.stratum_n if self.stratum_n is not None else self.reference_n
        if (
            self.score_unavailable_reason is not None
            or self.tail_count is None
            or self.tail_share is None
            or denominator == 0
            or self.tail_count > denominator
            or abs(self.tail_share - self.tail_count / denominator) > 1e-9
            or self.top_1pct != (self.tail_count * 100 <= denominator)
        ):
            raise ValueError("Рейтинг не узгоджений із референтною сукупністю")
        return self


class Threshold(ApiModel):
    """Показує застосований офлайновим правилом поріг або причину його відсутності."""

    value: Money | None
    rule_version: str
    unavailable_reason: str | None


class Signal(ApiModel):
    """Описує окремий підготовлений сигнал з його станом і походженням."""

    key: str
    label: str
    value: Finite | None
    unit: str
    state: Literal["observed", "missing", "censored", "not_applicable"]
    reason: str | None
    window_days: int | None
    as_of: date
    support: Count | None
    source_artifact: str
    rule_version: str


class TenderDetail(TenderSummary):
    """Відділяє опубліковані реквізити й додаткові сигнали від пояснення бала."""

    model_config = ConfigDict(json_schema_extra={})

    award_value: Money | None
    published_at: Instant | None
    source_time: SourceTime
    threshold: Threshold
    signals: list[Signal]
    coverage: Coverage
    prozorro_url: str | None
    indicator_level: IndicatorLevel | None = Field(
        default=None, description="Рівень черги предметних індикаторів; null, якщо процедури немає у вітрині"
    )
    watchlist_rules: list[WatchlistRule] = Field(
        default_factory=list, description="Спрацьовані предметні правила з даними пояснення"
    )
    legal_context: LegalContext | None = Field(
        default=None, description="Норма для діапазону суми процедури; null, якщо її не визначено"
    )
    legal_context_unavailable_reason: str | None = Field(
        default=None, description="Причина відсутності правового контексту"
    )


class Contribution(ApiModel):
    """Відділяє сире спостереження від імпутованого значення та внеску моделі."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "feature": "amount",
                    "label": "Синтетичний фактор",
                    "model_value": 2.0,
                    "raw_value": None,
                    "contribution": 0.0,
                    "observed": False,
                    "raw_unavailable_reason": "Сире значення не збережено",
                }
            ]
        }
    )

    feature: str
    label: str
    model_value: Finite | None
    raw_value: Finite | str | None
    contribution: Finite
    observed: bool
    raw_unavailable_reason: str | None


class Explanation(ApiModel):
    """Зберігає повну адитивну розкладку прийнятої моделі без повторного скорингу."""

    model_id: str
    model_artifact_sha256: str
    explanation_space: Literal["log_odds"]
    base_value: Finite
    raw_score: Finite
    output_link: Literal["sigmoid"]
    score: Score
    contributions: list[Contribution]


class ExplanationData(ApiModel):
    """Повертає пояснення або явну причину його недоступності."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"explanation": None, "unavailable_reason": "outside_published_cohort"}]}
    )

    explanation: Explanation | None
    unavailable_reason: str | None


class PublishedContribution(ApiModel):
    """Валідує внесок без підміни невідомої спостережуваності логічним значенням."""

    value: Finite | None
    contribution: Finite
    observed: Annotated[bool, Field(strict=True)]


class PublishedExplanation(ApiModel):
    """Перевіряє збережену структуру пояснення до його публічного представлення."""

    model_id: str
    explanation_space: Literal["log_odds"]
    base_value: Finite
    raw_score: Finite
    output_link: Literal["sigmoid"]
    contributions: dict[str, PublishedContribution]


class MonitoringConclusion(ApiModel):
    """Зберігає фактичні поля висновку незалежно від статусу моніторингу."""

    violation_occurred: bool | None
    violation_types: list[str]


class Monitoring(ApiModel):
    """Розділяє статус моніторингу, висновок і часову доступність для моделі."""

    id: str
    tender_id: str
    # Публічний код закупівлі (UA-...), за яким Prozorro показує її моніторинги
    tender_code: str | None = None
    scope: Literal["tender", "buyer_history"]
    raw_status: str | None
    status: Literal[
        "active", "addressed", "declined", "completed", "closed", "stopped", "cancelled", "draft", "unknown"
    ]
    conclusion: MonitoringConclusion | None
    conclusion_published_at: Instant | None
    observed_at: Instant | None
    modified_at: Instant | None
    focal_date: date
    temporal_relation: Literal["before_focal", "on_or_after_focal", "unknown"]
    available_to_model: bool | None
    coverage: Coverage


class RelatedTender(ApiModel):
    """Називає доказаний тип зв'язку з іншою процедурою."""

    tender: TenderSummary
    relation: Literal["series_member", "prior_pair"]
    series_id: str | None


class SearchData(ApiModel):
    """Обмежує результати пошуку двома групами сутностей."""

    tenders: list[TenderSummary]
    buyers: list[BuyerRef]


type SortApplied = Literal["score_desc", "percentile_desc", "date_desc"]


class TenderPage(Page[TenderSummary]):
    """Додає до сторінки процедур сортування, яке справді застосовано до публікації."""

    sort_applied: SortApplied


class DatasetMeta(Meta):
    """Уточнює джерела й область застосування опублікованого набору."""

    scope_description: str
    completed_only: bool
    sources: list[str]


class ModelMeta(ApiModel):
    """Описує прийняту модель без розкриття її внутрішніх параметрів."""

    model_id: str
    artifact_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    feature_names: list[str]
    explanation_space: Literal["log_odds"] = "log_odds"
    output_link: Literal["sigmoid"] = "sigmoid"
    training_period: dict[str, date]
    limitations: list[str]


class FilterValue(ApiModel):
    """Пов'язує значення довідника з відомою назвою та її покриттям."""

    value: str
    label: str
    coverage: Coverage


class FilterDimension(ApiModel):
    """Групує допустимі значення одного виміру відбору."""

    id: str
    label: str
    values: list[FilterValue]


class FiltersData(ApiModel):
    """Оголошує довідники, підтримувані фільтри й сортування."""

    dimensions: list[FilterDimension]
    supported_filters: dict[str, list[str]]
    supported_sorts: dict[str, list[str]]


class Exclusion(ApiModel):
    """Називає виключену сукупність та одиницю її підрахунку."""

    reason: str
    count: Count
    unit: str = "procedures"


class StatsOverview(ApiModel):
    """Повертає кількість процедур і суми лише однієї обраної валюти."""

    n_catalog: Count
    n_scored: Count
    n_top_1pct: Count
    amounts: list[Money]
    money_coverage: Coverage
    exclusions: list[Exclusion]

    @model_validator(mode="after")
    def _check_counts(self) -> Self:
        if not self.n_top_1pct <= self.n_scored <= self.n_catalog:
            raise ValueError("Кількості пріоритетних та оцінених процедур мають належати каталогу")
        return self


class RegionStats(StatsOverview):
    """Регіон замовника; невідомий регіон зберігається окремо від географічних областей."""

    region: str | None


class MonthlyPoint(ApiModel):
    """Відділяє спостережений місяць від цензурованого проміжку."""

    month: str
    count: Count | None
    amount: Money | None
    disclosure: str
    state: Literal["observed", "unobserved", "censored"]
    reason: str | None
    coverage: Coverage


class StatsGroup(ApiModel):
    """Зберігає чисельник та повний знаменник опублікованого зрізу."""

    key: str
    label: str
    disclosure: str
    numerator: Count
    denominator: Count
    count: Count
    amount: Money | None
    coverage: Coverage

    @model_validator(mode="after")
    def _check_denominator(self) -> Self:
        if self.numerator != self.count or self.numerator > self.denominator:
            raise ValueError("Група має належати опублікованому знаменнику")
        return self


class StatsData(ApiModel):
    """Пагінує макрозрізи зі знаменником повного відбору, незалежним від сторінки."""

    points: list[MonthlyPoint]
    groups: list[StatsGroup]
    exclusions: list[Exclusion]
    next_cursor: str | None
    has_more: bool

    @model_validator(mode="after")
    def _check_cursor(self) -> Self:
        if self.has_more != (self.next_cursor is not None):
            raise ValueError("Наступна сторінка потребує курсора")
        return self
