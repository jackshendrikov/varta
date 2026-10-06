from typing import Annotated

from fastapi import APIRouter, Depends, Query

from varta.api.dependencies import ReadContext, get_detail_repository
from varta.api.presenters import metadata, tender_summary
from varta.models.api.common import DataResponse
from varta.models.api.data import BuyerRef, SearchData
from varta.models.api.queries import SearchParams
from varta.repository.protocols import DetailRepository

router = APIRouter(tags=["Search"])


@router.get("/search", response_model=DataResponse[SearchData])
async def search(
    params: Annotated[SearchParams, Query()],
    context: ReadContext,
    repository: Annotated[DetailRepository, Depends(get_detail_repository)],
) -> DataResponse[SearchData]:
    """Повертає до п'яти процедур і замовників із пріоритетом точного ідентифікатора."""
    tenders, buyers = await repository.search(params.q)
    meta = metadata(context[1])
    return DataResponse(
        data=SearchData(
            tenders=[tender_summary(row, meta) for row in tenders],
            buyers=[BuyerRef.model_validate({"id": row["buyer_id"], "name": row["buyer_name"]}) for row in buyers],
        ),
        meta=meta,
    )
