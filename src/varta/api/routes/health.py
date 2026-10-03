from asyncio import timeout
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request

from varta.api.dependencies import get_readiness_repository
from varta.core.exceptions import ApiError
from varta.models.api.common import ApiModel, ErrorResponse
from varta.repository.health import ReadinessRepository, ReadinessStatus

router = APIRouter(tags=["Health"])


class HealthResponse(ApiModel):
    """Підтверджує доступність без розкриття конфігурації сервісу."""

    status: Literal["ok"] = "ok"


@router.get("/healthz", operation_id="health", summary="Перевірка процесу")
async def health() -> HealthResponse:
    return HealthResponse()


@router.get(
    "/readyz",
    operation_id="readiness",
    summary="Готовність до читання даних",
    responses={503: {"model": ErrorResponse}},
)
async def readiness(
    request: Request, repository: Annotated[ReadinessRepository, Depends(get_readiness_repository)]
) -> HealthResponse:
    try:
        async with timeout(request.app.state.readiness_timeout_s):
            result = await repository.check()
    except TimeoutError:
        result = ReadinessStatus.DATABASE_UNAVAILABLE
    if result is not ReadinessStatus.READY:
        raise ApiError(503, result.value, "Сервіс ще не готовий до читання даних")
    return HealthResponse()
