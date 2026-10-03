from typing import Annotated, NoReturn, cast

from fastapi import Request, Security
from fastapi.security import APIKeyCookie

from varta.core.exceptions import ApiError
from varta.repository.health import DatabasePool, ReadinessRepository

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
