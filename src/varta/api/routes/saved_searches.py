from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, Query, Response

from varta.api.workspace import CurrentUser, Workspace
from varta.core.exceptions import ApiError
from varta.core.read_contract import JSON_SAFE_INTEGER_MAX
from varta.core.workspace_contract import REVISION_HEADER_MAX_LENGTH
from varta.models.api.workspace import SavedSearch, SavedSearchInput, SavedSearchUpdate, WorkspacePage, WorkspaceParams
from varta.repository.workspace_models import SavedSearchData, SearchPatch, WorkspaceQuery

router = APIRouter(tags=["Workspace"])


@router.get("/saved-searches", response_model=WorkspacePage[SavedSearch])
async def list_searches(
    params: Annotated[WorkspaceParams, Query()], user: CurrentUser, repository: Workspace
) -> WorkspacePage[SavedSearch]:
    """Відбирає лише власні збережені запити з підписаним курсором."""
    page = await repository.list_searches(user.id, WorkspaceQuery(**params.model_dump()))
    return WorkspacePage(
        items=[SavedSearch.model_validate(row) for row in page.items],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
    )


@router.post("/saved-searches", status_code=201, response_model=SavedSearch)
async def create_search(body: SavedSearchInput, user: CurrentUser, repository: Workspace) -> SavedSearch:
    """Зберігає назву й валідований відбір без курсора або приватних нотаток."""
    return SavedSearch.model_validate(
        await repository.create_search(user.id, SavedSearchData(body.name, dict(body.filters)))
    )


@router.patch("/saved-searches/{id}", response_model=SavedSearch)
async def update_search(id: UUID, body: SavedSearchUpdate, user: CurrentUser, repository: Workspace) -> SavedSearch:
    """Змінює передані поля лише за збігу редакції власного запиту."""
    patch = SearchPatch(body.name, dict(body.filters) if body.filters is not None else None)
    return SavedSearch.model_validate(await repository.update_search(user.id, id, patch, body.expected_revision))


@router.delete("/saved-searches/{id}", status_code=204)
async def delete_search(
    id: UUID,
    if_match: Annotated[str, Header(pattern=r'^"[0-9]+"$', max_length=REVISION_HEADER_MAX_LENGTH)],
    user: CurrentUser,
    repository: Workspace,
) -> Response:
    """Видаляє власний запит лише за сильною ETag-редакцією в If-Match."""
    revision = int(if_match.strip('"'))
    if revision > JSON_SAFE_INTEGER_MAX:
        raise ApiError(422, "validation_error", "Редакція виходить за підтримувану межу")
    await repository.delete_search(user.id, id, revision)
    return Response(status_code=204)
