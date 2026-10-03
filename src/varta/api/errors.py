from collections.abc import Mapping

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

from varta.core.exceptions import ApiError
from varta.models.api.common import ErrorDetail, ErrorResponse

_HTTP_ERRORS = {
    400: ("bad_request", "Некоректний запит"),
    401: ("session_required", "Увійдіть, щоб продовжити"),
    403: ("forbidden", "Доступ заборонено"),
    404: ("resource_not_found", "Ресурс не знайдено"),
    405: ("method_not_allowed", "Метод не підтримується"),
    409: ("conflict", "Стан ресурсу змінився"),
    422: ("validation_error", "Перевірте параметри запиту"),
    429: ("rate_limited", "Забагато запитів"),
    503: ("service_unavailable", "Сервіс тимчасово недоступний"),
}
_log = structlog.get_logger(__name__)


def _response(
    request: Request,
    status: int,
    code: str,
    message: str,
    details: list[ErrorDetail] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    request_id: str = getattr(request.state, "correlation_id", "")
    error = ErrorResponse(code=code, message=message, details=details or [], correlation_id=request_id)
    return JSONResponse(
        error.model_dump(exclude_none=True),
        status_code=status,
        headers={**(headers or {}), "X-Correlation-ID": request_id, "Cache-Control": "no-store"},
    )


async def _api_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ApiError)
    return _response(request, exc.status_code, exc.code, exc.message)


async def _http_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, HTTPException)
    code, message = _HTTP_ERRORS.get(exc.status_code, ("http_error", "Не вдалося виконати запит"))
    return _response(request, exc.status_code, code, message, headers=exc.headers)


async def _validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    details = [
        ErrorDetail(field=".".join(str(part) for part in error["loc"]), reason=error["type"]) for error in exc.errors()
    ]
    return _response(request, 422, "validation_error", "Перевірте параметри запиту", details)


async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """Фіксує лише тип збою та повертає безпечне повідомлення клієнтові."""
    # Текст винятку може містити SQL, параметри підключення або персональні дані.
    _log.error("request_failed", error_type=type(exc).__name__, correlation_id=request.state.correlation_id)
    return _response(request, 500, "internal_error", "Не вдалося виконати запит")


def register_error_handlers(app: FastAPI) -> None:
    """Уніфікує очікувані помилки та приховує деталі неочікуваних збоїв."""
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
