from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, cast

from fastapi import Depends, Request, Security
from fastapi.security import APIKeyCookie

from varta.api.export import ExportLimits, ExportSessions
from varta.core.config import AuthSettings
from varta.core.exceptions import ApiError
from varta.repository._read import ReadConnection, read_dataset
from varta.repository.auth_repo import PostgresAuthRepository
from varta.repository.buyer_repo import PostgresBuyerRepository
from varta.repository.detail_repo import PostgresDetailRepository
from varta.repository.health import DatabasePool, ReadinessRepository
from varta.repository.models import DatasetSnapshot
from varta.repository.protocols import (
    BuyerRepository,
    CursorCodec,
    DetailRepository,
    StatsRepository,
    TenderRepository,
    WatchlistRepository,
)
from varta.repository.stats_repo import PostgresStatsRepository
from varta.repository.tender_repo import PostgresTenderRepository
from varta.repository.watchlist_repo import PostgresWatchlistRepository
from varta.services.auth.models import AuthUser
from varta.services.auth.security import AuthSecurity

_session_cookie = APIKeyCookie(name="varta_session", auto_error=False, scheme_name="SessionCookie")


def get_auth_settings(request: Request) -> AuthSettings:
    """Віддає конфігурацію входу без повторного читання середовища."""
    settings = cast("AuthSettings", request.app.state.auth_settings)
    if settings.secret is None:
        raise ApiError(503, "auth_unavailable", "Вхід тимчасово недоступний")
    return settings


def get_auth_security(request: Request) -> AuthSecurity:
    settings = get_auth_settings(request)
    assert settings.secret is not None
    return AuthSecurity(settings.secret.get_secret_value().encode())


def get_auth_repository(request: Request) -> PostgresAuthRepository:
    """Передає сховище входу через спільний керований пул."""
    return PostgresAuthRepository(get_pool(request), get_auth_settings(request), get_auth_security(request))


def csrf_binding(request: Request) -> str:
    session = request.cookies.get("varta_session")
    browser = request.cookies.get("varta_browser")
    if session and len(session) <= 128:
        return f"session:{session}"
    if browser and len(browser) <= 128:
        return f"browser:{browser}"
    raise ApiError(403, "csrf_invalid", "Перевірте захист запиту та повторіть спробу")


def require_csrf(request: Request) -> None:
    """Перевіряє явний Origin та підписаний токен навіть до входу."""
    settings = get_auth_settings(request)
    if request.headers.get("origin") != settings.origin:
        raise ApiError(403, "origin_invalid", "Джерело запиту не дозволено")
    get_auth_security(request).check_csrf(
        request.headers.get("x-csrf-token", ""), csrf_binding(request), datetime.now(UTC)
    )


async def require_session(request: Request, _token: Annotated[str | None, Security(_session_cookie)]) -> AuthUser:
    """Перевіряє строк, відкликання, allowlist та захист записів серверної сесії."""
    if not _token or len(_token) != 43 or request.app.state.auth_settings.secret is None:
        raise ApiError(401, "session_required", "Увійдіть, щоб продовжити")
    user = await get_auth_repository(request).session(_token)
    if user is None:
        raise ApiError(401, "session_required", "Увійдіть, щоб продовжити")
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        require_csrf(request)
    return user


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


def reject_repeated_params(request: Request) -> None:
    """Відхиляє повторювані параметри, бо різні шари могли б прочитати різні значення."""
    if len(request.query_params) != len(request.query_params.multi_items()):
        raise ApiError(422, "invalid_query", "Параметри запиту не можуть повторюватися")


async def get_read_context(
    request: Request,
    _session: Annotated[AuthUser, Depends(require_session)],
    pool: Annotated[DatabasePool, Depends(get_pool)],
) -> AsyncIterator[tuple[ReadConnection, DatasetSnapshot]]:
    """Спільно використовує одну транзакцію читання після перевірки сесії."""
    requested = request.query_params.get("dataset_id")
    if requested is not None and not 1 <= len(requested) <= 256:
        raise ApiError(422, "invalid_query", "Перевірте ідентифікатор набору даних")
    reject_repeated_params(request)
    async with read_dataset(pool) as context:
        if requested is not None and requested != context[1].dataset_id:
            raise ApiError(409, "dataset_changed", "Набір даних оновлено; почніть вибірку заново")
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


def get_detail_repository(context: ReadContext, codec: SignedCursors) -> DetailRepository:
    """Передає підготовлені вкладені дані без нового підключення чи транзакції."""
    return PostgresDetailRepository(*context, codec)


def get_watchlist_repository(context: ReadContext, codec: SignedCursors) -> WatchlistRepository:
    """Підставляє адаптер вітрини предметних індикаторів у межах транзакції запиту."""
    return PostgresWatchlistRepository(*context, codec)


def get_export_limits(request: Request) -> ExportLimits:
    """Віддає спільні для процесу межі вивантаження, створені разом із застосунком."""
    limits = getattr(request.app.state, "export_limits", None)
    if limits is None:
        raise ApiError(503, "export_unavailable", "Вивантаження тимчасово недоступне")
    return cast("ExportLimits", limits)


def get_export_sessions(pool: Annotated[DatabasePool, Depends(get_pool)], codec: SignedCursors) -> ExportSessions:
    """Дає фабрику коротких транзакцій читання: кожна сторінка вивантаження бере з'єднання окремо."""

    @asynccontextmanager
    async def session() -> AsyncIterator[tuple[TenderRepository, DatasetSnapshot]]:
        async with read_dataset(pool) as (connection, snapshot):
            yield PostgresTenderRepository(connection, snapshot, codec), snapshot

    return session
