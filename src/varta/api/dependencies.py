from collections.abc import AsyncIterator
from typing import Annotated, NoReturn, cast

from fastapi import Depends, Request, Security
from fastapi.security import APIKeyCookie

from varta.core.exceptions import ApiError
from varta.repository._read import ReadConnection, read_dataset
from varta.repository.buyer_repo import PostgresBuyerRepository
from varta.repository.health import DatabasePool, ReadinessRepository
from varta.repository.models import DatasetSnapshot
from varta.repository.protocols import BuyerRepository, CursorCodec, StatsRepository, TenderRepository
from varta.repository.stats_repo import PostgresStatsRepository
from varta.repository.tender_repo import PostgresTenderRepository

_session_cookie = APIKeyCookie(name="varta_session", auto_error=False, scheme_name="SessionCookie")


async def require_session(_token: Annotated[str | None, Security(_session_cookie)]) -> NoReturn:
    """Забороняє доступ, доки серверна сесія не пройшла перевірку."""
    raise ApiError(401, "session_required", "Увійдіть, щоб продовжити")


def get_pool(request: Request) -> DatabasePool:
    """Повертає єдиний пул, відкритий життєвим циклом застосунку."""
    pool = getattr(request.app.state, "pool", None)
    if pool is None:
        raise ApiError(503, "database_unavailable", "Сховище тимчасово недоступне")
    return cast("DatabasePool", pool)


def get_readiness_repository(request: Request) -> ReadinessRepository:
    """Передає перевірку готовності, створену разом із пулом."""
    repository = getattr(request.app.state, "readiness", None)
    if repository is None:
        raise ApiError(503, "database_unavailable", "Сховище тимчасово недоступне")
    return cast("ReadinessRepository", repository)


def get_cursor_codec(request: Request) -> CursorCodec:
    """Передає підписувач без доступу репозиторіїв до серверного секрету."""
    codec = getattr(request.app.state, "cursor_codec", None)
    if codec is None:
        raise ApiError(503, "pagination_unavailable", "Сервіс читання тимчасово недоступний")
    return cast("CursorCodec", codec)


async def get_read_context(
    _session: Annotated[None, Depends(require_session)], pool: Annotated[DatabasePool, Depends(get_pool)]
) -> AsyncIterator[tuple[ReadConnection, DatasetSnapshot]]:
    """Спільно використовує одну транзакцію читання після перевірки сесії."""
    async with read_dataset(pool) as context:
        yield context


type ReadContext = Annotated[tuple[ReadConnection, DatasetSnapshot], Depends(get_read_context)]
type SignedCursors = Annotated[CursorCodec, Depends(get_cursor_codec)]


def get_tender_repository(context: ReadContext, codec: SignedCursors) -> TenderRepository:
    """Підставляє адаптер процедур у межах транзакції запиту."""
    return PostgresTenderRepository(*context, codec)


def get_buyer_repository(context: ReadContext, codec: SignedCursors) -> BuyerRepository:
    """Підставляє адаптер агрегатів замовників у межах транзакції запиту."""
    return PostgresBuyerRepository(*context, codec)


def get_stats_repository(context: ReadContext, codec: SignedCursors) -> StatsRepository:
    """Підставляє адаптер макростатистики у межах транзакції запиту."""
    return PostgresStatsRepository(*context, codec)
