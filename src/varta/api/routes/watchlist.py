from typing import Annotated

from fastapi import APIRouter, Depends, Query

from varta.api.dependencies import ReadContext, get_watchlist_repository
from varta.api.presenters import metadata
from varta.api.watchlist_presenters import (
    NO_PUBLICATION_REASON,
    card_indicators,
    legal_key,
    watchlist_item,
    watchlist_ref,
    watchlist_summary,
)
from varta.models.api.common import DataResponse
from varta.models.api.indicators import CardIndicators
from varta.models.api.queries import DatasetQuery, WatchlistParams
from varta.models.api.watchlist import WatchlistPage, WatchlistSummary
from varta.repository.models import Record
from varta.repository.protocols import WatchlistRepository
from varta.repository.watchlist_repo import unavailable

router = APIRouter(tags=["Watchlist"])
type Watchlist = Annotated[WatchlistRepository, Depends(get_watchlist_repository)]


async def load_card_indicators(repository: WatchlistRepository, row: Record) -> CardIndicators:
    """Читає вітринний рядок процедури за ключем і норму довідника; без вітрини повертає порожній блок із причиною."""
    publication = await repository.publication()
    if publication is None:
        return CardIndicators(legal_context_unavailable_reason=NO_PUBLICATION_REASON)
    entry = await repository.get(str(row["tender_id"]))
    key = legal_key(row)
    if isinstance(key, str):
        return card_indicators(entry, None, key)
    return card_indicators(entry, await repository.legal_rule(*key), None)


@router.get("/watchlist", response_model=WatchlistPage)
async def list_watchlist(
    params: Annotated[WatchlistParams, Query()], repository: Watchlist, context: ReadContext
) -> WatchlistPage:
    """Віддає чергу перевірки у фіксованому порядку зі стабільним підписаним курсором."""
    page = await repository.list(params.query())
    publication = await repository.publication()
    if publication is None:
        raise unavailable()
    return WatchlistPage(
        items=[watchlist_item(row) for row in page.items],
        next_cursor=page.next_cursor,
        has_more=page.has_more,
        dataset_id=page.dataset_id,
        meta=metadata(context[1]),
        watchlist=watchlist_ref(publication),
    )


@router.get("/watchlist/summary", response_model=DataResponse[WatchlistSummary])
async def get_watchlist_summary(
    _params: Annotated[DatasetQuery, Query()], repository: Watchlist, context: ReadContext
) -> DataResponse[WatchlistSummary]:
    """Зводить кількості за рівнями й правилами та покриття вітрини з її маніфесту."""
    publication = await repository.publication()
    if publication is None:
        raise unavailable()
    return DataResponse(data=watchlist_summary(publication), meta=metadata(context[1]))
