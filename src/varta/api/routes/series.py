from typing import Annotated

from fastapi import APIRouter, Query

from varta.api.dependencies import ReadContext
from varta.api.presenters import metadata, tender_summary
from varta.api.routes.buyers import BuyerId, Buyers
from varta.core.exceptions import ApiError
from varta.models.api.common import Page
from varta.models.api.data import TenderSummary
from varta.models.api.queries import NestedParams
from varta.repository.models import SeriesMemberQuery

router = APIRouter(tags=["Series"])


@router.get("/series/{id}/members", response_model=Page[TenderSummary])
async def get_members(
    id: BuyerId, params: Annotated[NestedParams, Query()], repository: Buyers, context: ReadContext
) -> Page[TenderSummary]:
    """Пагінує точний склад серії без повторної класифікації процедур."""
    if await repository.get_series(id) is None:
        raise ApiError(404, "resource_not_found", "Серію не знайдено в опублікованому наборі")
    page = await repository.members(SeriesMemberQuery(series_id=id, limit=params.limit, cursor=params.cursor))
    meta = metadata(context[1])
    return Page(
        items=[tender_summary(row, meta) for row in page.items],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
        dataset_id=page.dataset_id,
        meta=meta,
    )
