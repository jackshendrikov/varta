from fastapi import APIRouter, Depends

from varta.api.dependencies import require_session
from varta.api.routes import buyers, cases, filters, meta, saved_searches, search, series, stats, tenders, watchlist
from varta.models.api.common import ErrorResponse

router = APIRouter(
    prefix="/api/v1",
    dependencies=[Depends(require_session)],
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse, "headers": {"Retry-After": {"schema": {"type": "integer", "minimum": 1}}}},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)

for data_router in (
    tenders.router,
    stats.router,
    meta.router,
    search.router,
    filters.router,
    buyers.router,
    series.router,
    cases.router,
    saved_searches.router,
    watchlist.router,
):
    router.include_router(data_router)
