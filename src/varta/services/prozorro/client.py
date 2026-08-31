import asyncio
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from http import HTTPStatus
from types import TracebackType
from typing import Any, Self

import httpx
import structlog
from tenacity import AsyncRetrying, RetryCallState, RetryError, retry_if_exception_type, stop_after_attempt
from tenacity.wait import wait_exponential_jitter

from varta.core.config import ProzorroSettings
from varta.core.exceptions import ProzorroRequestError, SchemaError
from varta.models.prozorro import RawTender

_TOO_MANY_REQUESTS = 429
_SERVER_ERROR_MIN = 500
_BACKOFF_INITIAL_S = 1.0
_BACKOFF_MAX_S = 60.0

_log = structlog.get_logger("varta.prozorro")


def _is_retryable_status(status_code: int) -> bool:
    """Перевіряє, чи потрібно повторити запит для статусу."""
    return status_code == _TOO_MANY_REQUESTS or status_code >= _SERVER_ERROR_MIN


class _RetryableStatusError(Exception):
    """Представляє HTTP-статус, для якого потрібен повтор."""

    def __init__(self, status_code: int, retry_after: float | None) -> None:
        super().__init__(f"retryable status {status_code}")
        self.status_code = status_code
        self.retry_after = retry_after


class _RateLimiter:
    """Обмежує частоту запитів до заданого значення RPS."""

    def __init__(self, rps: int) -> None:
        self._min_interval = 1.0 / rps
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def acquire(self) -> None:
        """Очікує дозволу на виконання наступного запиту."""
        async with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                await asyncio.sleep(wait)
                self._next_allowed += self._min_interval
            else:
                self._next_allowed = now + self._min_interval


def _parse_retry_after(value: str | None) -> float | None:
    """Перетворює Retry-After у невід’ємну кількість секунд."""
    if value is None:
        return None
    try:
        seconds = int(value)
    except ValueError:
        return None
    return float(seconds) if seconds >= 0 else None


class ProzorroClient:
    """Надає асинхронний доступ до Prozorro API з повторами та лімітом."""

    def __init__(
        self,
        settings: ProzorroSettings,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._max_retries = settings.max_retries
        self._http = httpx.AsyncClient(
            base_url=settings.base_url,
            http2=True,
            headers={"User-Agent": settings.user_agent},
            timeout=httpx.Timeout(settings.timeout_s, connect=settings.connect_timeout_s),
        )
        self._semaphore = asyncio.Semaphore(settings.concurrency)
        self._limiter = _RateLimiter(settings.rps)
        self._sleep = sleep
        self._backoff = wait_exponential_jitter(initial=_BACKOFF_INITIAL_S, max=_BACKOFF_MAX_S)

    async def __aenter__(self) -> Self:
        """Повертає клієнт для використання в async-контексті."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Закриває HTTP-клієнт після завершення контексту."""
        await self._http.aclose()

    async def get_tender(self, tender_id: str) -> RawTender:
        """Отримує тендер за ID або повертає результат із NOT_FOUND."""
        try:
            response = await self._request("GET", f"/tenders/{tender_id}")
        except RetryError as exc:
            last = exc.last_attempt.exception()
            cause = f"HTTP {last.status_code}" if isinstance(last, _RetryableStatusError) else type(last).__name__
            _log.warning("prozorro.request_failed", tender_id=tender_id, attempts=self._max_retries, cause=cause)
            raise ProzorroRequestError(f"процедура {tender_id}: спроби вичерпано ({cause})") from exc

        fetched_at = datetime.now(UTC)
        if response.status_code == HTTPStatus.NOT_FOUND:
            return RawTender(id=tender_id, status_code=HTTPStatus.NOT_FOUND, body=None, fetched_at=fetched_at)
        if response.status_code != HTTPStatus.OK:
            raise ProzorroRequestError(f"процедура {tender_id}: несподіваний код {response.status_code}")

        try:
            payload: dict[str, Any] = response.json()
        except ValueError as exc:
            raise SchemaError(f"процедура {tender_id}: відповідь не є JSON") from exc
        if "data" not in payload:
            raise SchemaError(f"процедура {tender_id}: у відповіді немає ключа 'data'")

        return RawTender(
            id=tender_id,
            status_code=HTTPStatus.OK,
            body=payload["data"],
            fetched_at=fetched_at,
        )

    async def _request(self, method: str, url: str) -> httpx.Response:
        """Виконує HTTP-запит із повторами та експоненційною затримкою."""
        retrying = AsyncRetrying(
            sleep=self._sleep,
            stop=stop_after_attempt(self._max_retries),
            wait=self._wait,
            retry=retry_if_exception_type((_RetryableStatusError, httpx.TransportError)),
            reraise=False,
        )
        return await retrying(self._send, method, url)

    async def _send(self, method: str, url: str) -> httpx.Response:
        """Відправляє один запит із дотриманням ліміту та concurrency."""
        async with self._semaphore:
            await self._limiter.acquire()
            response = await self._http.request(method, url)

        if _is_retryable_status(response.status_code):
            raise _RetryableStatusError(
                response.status_code,
                _parse_retry_after(response.headers.get("Retry-After")),
            )
        return response

    def _wait(self, retry_state: RetryCallState) -> float:
        """Обчислює затримку перед наступною спробою запиту."""
        outcome = retry_state.outcome
        exc = outcome.exception() if outcome is not None else None
        if isinstance(exc, _RetryableStatusError) and exc.retry_after is not None:
            return min(exc.retry_after, _BACKOFF_MAX_S)
        return self._backoff(retry_state)
