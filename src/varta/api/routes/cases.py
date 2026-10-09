from typing import TYPE_CHECKING, Annotated
from uuid import UUID

from fastapi import APIRouter, Header, Query, Response

from varta.api.workspace import CurrentUser, Snapshot, Workspace
from varta.core.exceptions import ApiError
from varta.core.read_contract import JSON_SAFE_INTEGER_MAX
from varta.core.workspace_contract import (
    IDEMPOTENCY_KEY_MAX_LENGTH,
    REVIEW_CATEGORY_LABELS,
    REVIEW_CATEGORY_NOTE,
    REVIEW_EVIDENCE_RULE,
    REVIEW_REASON_RULE,
    REVIEW_VERDICT_LABELS,
    REVIEW_VERDICT_RULES,
    REVISION_HEADER_MAX_LENGTH,
    RUBRIC_VERSION,
)
from varta.models.api.workspace import (
    Case,
    CaseInput,
    CaseParams,
    CaseUpdate,
    Review,
    ReviewInput,
    RubricCategory,
    RubricResponse,
    RubricVerdict,
    WorkspacePage,
    WorkspaceParams,
)
from varta.repository.workspace_models import CaseData, CasePatch, ReviewData, WorkspaceQuery

if TYPE_CHECKING:
    from varta.repository.models import Record

router = APIRouter(tags=["Workspace"])
type IdempotencyKey = Annotated[
    str, Header(min_length=1, max_length=IDEMPOTENCY_KEY_MAX_LENGTH, pattern=r"^[\x21-\x7e]+$")
]


@router.get("/cases", response_model=WorkspacePage[Case])
async def list_cases(
    params: Annotated[CaseParams, Query()], user: CurrentUser, repository: Workspace
) -> WorkspacePage[Case]:
    """Відбирає лише власну чергу незалежно від активної публікації каталогу."""
    page = await repository.list_cases(user.id, WorkspaceQuery(**params.model_dump()))
    return WorkspacePage(
        items=[Case.model_validate(row) for row in page.items], next_cursor=page.next_cursor, has_more=page.has_more
    )


@router.post("/cases", status_code=201, response_model=Case)
async def create_case(
    body: CaseInput, idempotency_key: IdempotencyKey, user: CurrentUser, repository: Workspace, snapshot: Snapshot
) -> Case:
    """Починає власну перевірку та атомарно зберігає докази й повторювану відповідь."""
    row = await repository.create_case(user.id, idempotency_key, CaseData(**body.model_dump()), snapshot)
    return Case.model_validate(row)


@router.get("/cases/{id}", response_model=Case)
async def get_case(id: UUID, user: CurrentUser, repository: Workspace) -> Case:
    """Віддає власний історичний запис без звернення до нового набору даних."""
    return Case.model_validate(await repository.get_case(user.id, id))


@router.patch("/cases/{id}", response_model=Case)
async def update_case(id: UUID, body: CaseUpdate, user: CurrentUser, repository: Workspace) -> Case:
    """Змінює нотатку й стан лише за збігу очікуваної редакції."""
    return Case.model_validate(
        await repository.update_case(user.id, id, CasePatch(status=body.status, note=body.note), body.expected_revision)
    )


@router.delete("/cases/{id}", status_code=204)
async def delete_case(
    id: UUID,
    if_match: Annotated[str, Header(pattern=r'^"[0-9]+"$', max_length=REVISION_HEADER_MAX_LENGTH)],
    user: CurrentUser,
    repository: Workspace,
) -> Response:
    """Видаляє власну перевірку разом із нотаткою, знімком та історією висновків."""
    revision = int(if_match.strip('"'))
    if revision > JSON_SAFE_INTEGER_MAX:
        raise ApiError(422, "validation_error", "Редакція виходить за підтримувану межу")
    await repository.delete_case(user.id, id, revision)
    return Response(status_code=204)


@router.get("/cases/{id}/reviews", response_model=WorkspacePage[Review])
async def list_reviews(
    id: UUID, params: Annotated[WorkspaceParams, Query()], user: CurrentUser, repository: Workspace
) -> WorkspacePage[Review]:
    """Передає незмінну історію власних обґрунтованих висновків."""
    page = await repository.list_reviews(user.id, id, WorkspaceQuery(**params.model_dump()))
    return WorkspacePage(
        items=[Review.model_validate(row) for row in page.items], next_cursor=page.next_cursor, has_more=page.has_more
    )


@router.get("/reviews/rubric", response_model=RubricResponse)
async def get_rubric() -> RubricResponse:
    """Віддає словник висновку з того самого джерела, що й перевірка вхідної редакції."""
    return RubricResponse(
        version=RUBRIC_VERSION,
        categories=[RubricCategory(code=code, label=label) for code, label in REVIEW_CATEGORY_LABELS.items()],
        verdicts=[
            RubricVerdict(code=code, label=label, rule=REVIEW_VERDICT_RULES[code])
            for code, label in REVIEW_VERDICT_LABELS.items()
        ],
        reason_rule=REVIEW_REASON_RULE,
        evidence_rule=REVIEW_EVIDENCE_RULE,
        category_note=REVIEW_CATEGORY_NOTE,
    )


@router.post("/cases/{id}/reviews", status_code=201, response_model=Review)
async def create_review(
    id: UUID, body: ReviewInput, idempotency_key: IdempotencyKey, user: CurrentUser, repository: Workspace
) -> Review:
    """Додає нову авторську редакцію без зміни scorer чи історичних наукових міток."""
    evidence: tuple[Record, ...] = tuple(item.model_dump() for item in body.evidence)
    data = ReviewData(
        verdict=body.verdict,
        reason=body.reason,
        category=body.category,
        evidence=evidence,
        rubric_version=body.rubric_version,
        supersedes_id=body.supersedes_id,
        expected_revision=body.expected_revision,
    )
    return Review.model_validate(await repository.create_review(user.id, id, idempotency_key, data))
