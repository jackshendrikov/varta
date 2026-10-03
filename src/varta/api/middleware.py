from time import perf_counter
from uuid import uuid4

import structlog
from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from varta.api.errors import unexpected_error
from varta.core.logger import correlation_id

_log = structlog.get_logger(__name__)


class SafeErrorMiddleware:
    """Зупиняє витік неочікуваних помилок у traceback ASGI-сервера."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def track_response(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, track_response)
        except Exception as exc:
            # Єдина межа неочікуваних HTTP-збоїв: текст винятку не передається ASGI-серверу.
            response = await unexpected_error(Request(scope), exc)
            if response_started:
                raise RuntimeError("HTTP response interrupted") from None
            await response(scope, receive, send)


class RequestContextMiddleware:
    """Ізолює кореляцію запитів і забороняє кешування приватних відповідей."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = str(uuid4())
        scope.setdefault("state", {})["correlation_id"] = request_id
        token = correlation_id.set(request_id)
        started_at = perf_counter()
        status = 500

        async def send_response(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Correlation-ID"] = request_id
                headers["Cache-Control"] = "no-store"
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        finally:
            # Шаблон маршруту не містить ідентифікаторів, пошукових рядків або cookie.
            _log.info(
                "request_completed",
                method=scope["method"],
                route=getattr(scope.get("route"), "path", None),
                status=status,
                duration_ms=round((perf_counter() - started_at) * 1000, 3),
            )
            correlation_id.reset(token)
