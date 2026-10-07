from typing import Annotated, Literal, Self
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BeforeValidator, Field, StrictBool, StrictStr, field_validator, model_validator

from varta.core.read_contract import CURSOR_MAX_LENGTH, DEFAULT_PAGE_SIZE, IDENTIFIER_MAX_LENGTH, MAX_PAGE_SIZE
from varta.core.workspace_contract import (
    EVIDENCE_MAX_COUNT,
    EVIDENCE_REFERENCE_MAX_LENGTH,
    SAVED_SEARCH_NAME_MAX_LENGTH,
    WORKSPACE_TEXT_MAX_LENGTH,
    CaseStatus,
    ReviewCategory,
    ReviewVerdict,
    RubricVersion,
)
from varta.models.api.common import ApiModel, Count, Identifier, Instant
from varta.models.api.data import ExplanationData, TenderDetail
from varta.models.api.queries import TenderParams

type ShortText = Annotated[str, Field(min_length=1, max_length=IDENTIFIER_MAX_LENGTH)]
type WorkspaceText = Annotated[str, Field(max_length=WORKSPACE_TEXT_MAX_LENGTH)]
type SearchName = Annotated[str, Field(min_length=1, max_length=SAVED_SEARCH_NAME_MAX_LENGTH)]
type SearchFilters = dict[StrictStr, StrictStr | StrictBool]


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("Текст не може бути порожнім")
    return value.strip()


def _search_filters(value: SearchFilters) -> SearchFilters:
    """Перевіряє лише відбір процедур без курсора, нотаток та прив'язки до публікації."""
    allowed = TenderParams.model_fields.keys() - {"dataset_id", "cursor", "limit"}
    if value.keys() - allowed:
        raise ValueError("Збережений запит містить непідтримувані поля")
    TenderParams.model_validate(value).query()
    return value


class SavedSearchInput(ApiModel):
    """Зберігає відтворюваний відбір без приватної чернетки чи курсора."""

    name: SearchName
    filters: SearchFilters
    _name = field_validator("name")(_nonblank)
    _filters = field_validator("filters")(_search_filters)


class SavedSearchUpdate(ApiModel):
    """Змінює лише передані поля з перевіркою очікуваної редакції."""

    name: SearchName | None = None
    filters: SearchFilters | None = None
    expected_revision: Count

    @model_validator(mode="after")
    def _check_patch(self) -> Self:
        if not self.model_fields_set - {"expected_revision"}:
            raise ValueError("Потрібно передати зміну")
        for name in self.model_fields_set - {"expected_revision"}:
            if getattr(self, name) is None:
                raise ValueError("Поле зміни не може бути null")
        if self.name is not None:
            self.name = _nonblank(self.name)
        if self.filters is not None:
            _search_filters(self.filters)
        return self


class SavedSearch(SavedSearchInput):
    """Передає власний запит з версією конкурентного редагування."""

    id: UUID
    revision: Count
    updated_at: Instant


class FrozenArtifact(ApiModel):
    """Зберігає дозволені продуктові поля й пояснення на момент початку перевірки."""

    tender: TenderDetail
    explanation: ExplanationData


class EvidenceSnapshot(ApiModel):
    """Зберігає походження доказів незалежно від поточної публікації каталогу."""

    tender_code: str
    score: str | None
    model_id: Identifier
    model_artifact_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    artifact: FrozenArtifact


class CaseInput(ApiModel):
    """Прив'язує початок власної перевірки до явно обраної публікації."""

    tender_id: Identifier
    dataset_id: Identifier


class CaseUpdate(ApiModel):
    """Редагує робочий стан та звичайний текст нотатки без зміни доказів."""

    status: CaseStatus | None = None
    note: WorkspaceText | None = None
    expected_revision: Count

    @model_validator(mode="after")
    def _check_patch(self) -> Self:
        changed = self.model_fields_set - {"expected_revision"}
        if not changed or any(getattr(self, name) is None for name in changed):
            raise ValueError("Потрібно передати непорожню зміну без null")
        return self


class Case(CaseInput):
    """Передає власну перевірку з незмінним набором доказів."""

    id: UUID
    status: CaseStatus
    note: WorkspaceText
    revision: Count
    updated_at: Instant
    evidence_snapshot: EvidenceSnapshot


class EvidenceRef(ApiModel):
    """Дозволяє безпечне посилання або JSON Pointer у зафіксованому артефакті."""

    kind: Literal["url", "field"]
    reference: Annotated[str, Field(min_length=1, max_length=EVIDENCE_REFERENCE_MAX_LENGTH)]
    description: Annotated[str, Field(min_length=1, max_length=WORKSPACE_TEXT_MAX_LENGTH)]
    _description = field_validator("description")(_nonblank)

    @model_validator(mode="after")
    def _check_reference(self) -> Self:
        value = self.reference
        if any(ord(char) < ord(" ") or char == "\\" for char in value) or value != value.strip():
            raise ValueError("Посилання містить неприпустимі символи")
        if self.kind == "field":
            if not value.startswith("/") or any(
                "~" in part.replace("~0", "").replace("~1", "") for part in value.split("/")
            ):
                raise ValueError("Поле має бути JSON Pointer у зафіксованому артефакті")
        else:
            parsed = urlsplit(value)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
            ):
                raise ValueError("Дозволено лише HTTP(S) без облікових даних")
            if any(char.isspace() for char in value) or parsed.port == 0:
                raise ValueError("Посилання має бути коректною HTTP(S) адресою")
        return self


class ReviewBase(ApiModel):
    """Задає спільні правила обґрунтування для нової та збереженої редакції висновку."""

    verdict: ReviewVerdict
    reason: Annotated[str, Field(min_length=1, max_length=WORKSPACE_TEXT_MAX_LENGTH)]
    evidence: Annotated[list[EvidenceRef], Field(max_length=EVIDENCE_MAX_COUNT)]
    supersedes_id: UUID | None
    expected_revision: Count
    _texts = field_validator("reason")(_nonblank)

    @model_validator(mode="after")
    def _check_evidence(self) -> Self:
        if self.verdict == "risk_confirmed" and not self.evidence:
            raise ValueError("Підтверджений ризик потребує хоча б одного доказу")
        return self


def _unchanged(value: object) -> object:
    return value


class ReviewInput(ReviewBase):
    """Фіксує обґрунтовану думку експерта як нову редакцію без перезапису історії."""

    # Схема публікує чинний словник, а звіряє з ним лише новий запис, щоб повтор давнього запиту не відхилявся.
    category: Annotated[ShortText, BeforeValidator(_unchanged, json_schema_input_type=ReviewCategory)]
    rubric_version: Annotated[ShortText, BeforeValidator(_unchanged, json_schema_input_type=RubricVersion)]


class Review(ReviewBase):
    """Передає історичний висновок з автором і походженням без включення до навчання."""

    category: ShortText
    rubric_version: ShortText
    id: UUID
    author_id: UUID
    created_at: Instant
    dataset_id: Identifier
    model_id: Identifier
    model_artifact_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    label_origin: Literal["expert_review"]
    score_visible: Literal[True]


class WorkspaceParams(ApiModel):
    """Обмежує особистий список без прив'язки до активного аналітичного набору."""

    limit: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE)
    cursor: Annotated[str, Field(min_length=1, max_length=CURSOR_MAX_LENGTH)] | None = None


class CaseParams(WorkspaceParams):
    """Відбирає чергу за власним робочим статусом або знаходить перевірку процедури в публікації."""

    status: CaseStatus | None = None
    tender_id: Identifier | None = None
    dataset_id: Identifier | None = None

    @model_validator(mode="after")
    def _check_lookup(self) -> Self:
        # Процедура однозначна лише в межах публікації, тож неповний ключ не звужує чергу.
        if (self.tender_id is None) != (self.dataset_id is None):
            raise ValueError("Процедуру й набір даних потрібно передати разом")
        return self


class RubricCategory(ApiModel):
    """Підписує тему перевірки для форми висновку."""

    code: ReviewCategory
    label: str


class RubricVerdict(ApiModel):
    """Підписує висновок і пояснює вимоги до його обґрунтування."""

    code: ReviewVerdict
    label: str
    rule: str


class RubricResponse(ApiModel):
    """Передає єдиний словник експертного висновку для форми й перевірки входу."""

    version: RubricVersion
    categories: list[RubricCategory]
    verdicts: list[RubricVerdict]
    reason_rule: str
    evidence_rule: str
    category_note: str


class WorkspacePage[T](ApiModel):
    """Передає особисті записи без метаданих іншої чи новішої публікації."""

    items: list[T]
    next_cursor: Annotated[str, Field(min_length=1, max_length=CURSOR_MAX_LENGTH)] | None
    has_more: bool

    @model_validator(mode="after")
    def _check_cursor(self) -> Self:
        if self.has_more != (self.next_cursor is not None):
            raise ValueError("Наступна сторінка потребує курсора")
        return self
