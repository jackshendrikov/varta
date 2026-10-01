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
    """Визначає, чи є HTTP-статус підставою для повторення запиту."""
    return status_code == _TOO_MANY_REQUESTS or status_code >= _SERVER_ERROR_MIN


class _RetryableStatusError(Exception):
    """Позначає HTTP-відповідь із кодом, що дозволяє повторний запит."""

    def __init__(self, status_code: int, retry_after: float | None) -> None:
        super().__init__(f"retryable status {status_code}")
        self.status_code = status_code
        self.retry_after = retry_after


class _RateLimiter:
    """Обмежує частоту викликів відповідно до заданого RPS."""

    def __init__(self, rps: int) -> None:
        self._min_interval = 1.0 / rps
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def acquire(self) -> None:
        """Очікує настання дозволеного моменту для виконання наступного запиту."""
        async with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                await asyncio.sleep(wait)
            # Запобігає спалахам запитів через накопичення застарілих слотів
            self._next_allowed = time.monotonic() + self._min_interval


def _parse_retry_after(value: str | None) -> float | None:
    """Парсить заголовок Retry-After у секунди затримки або повертає `None`."""
    if value is None:
        return None
    try:
        seconds = int(value)
    except ValueError:
        return None
    return float(seconds) if seconds >= 0 else None


class ProzorroClient:
    """Виконує асинхронні запити до Prozorro API з підтримкою rate limiting та ретраїв."""

    def __init__(
        self,
        settings: ProzorroSettings,
        *,
        base_url: str | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._max_retries = settings.max_retries
        self._http = httpx.AsyncClient(
            base_url=base_url or settings.base_url,
            http2=True,
            headers={"User-Agent": settings.user_agent},
            timeout=httpx.Timeout(settings.timeout_s, connect=settings.connect_timeout_s),
            # Синхронізація ліміту пулу з семафором для уникнення блокувань при concurrency > 100
            limits=httpx.Limits(max_connections=settings.concurrency, max_keepalive_connections=settings.concurrency),
        )
        self._semaphore = asyncio.Semaphore(settings.concurrency)
        self._limiter = _RateLimiter(settings.rps)
        self._sleep = sleep
        self._backoff = wait_exponential_jitter(initial=_BACKOFF_INITIAL_S, max=_BACKOFF_MAX_S)
        self._request_count = 0

    @property
    def request_count(self) -> int:
        """Повертає загальну кількість виконаних HTTP-запитів з урахуванням ретраїв."""
        return self._request_count

    async def __aenter__(self) -> Self:
        """Відкриває асинхронний контекст клієнта."""
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """Закриває базову HTTP-сесію при виході з асинхронного контексту."""
        await self._http.aclose()

    async def get_tender(self, tender_id: str) -> RawTender:
        """Завантажує дані тендера за його ідентифікатором або повертає 404-заглушку."""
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

        return RawTender(id=tender_id, status_code=HTTPStatus.OK, body=payload["data"], fetched_at=fetched_at)

    async def get_feed_page(self, params: dict[str, str], path: str = "/tenders") -> dict[str, Any]:
        """Отримує та валідує одну сторінку стрічки змін за вказаним ендпоінтом."""
        try:
            response = await self._request("GET", path, params=params)
        except RetryError as exc:
            last = exc.last_attempt.exception()
            cause = f"HTTP {last.status_code}" if isinstance(last, _RetryableStatusError) else type(last).__name__
            _log.warning("prozorro.feed_failed", attempts=self._max_retries, cause=cause)
            raise ProzorroRequestError(f"стрічка: спроби вичерпано ({cause})") from exc

        if response.status_code != HTTPStatus.OK:
            raise ProzorroRequestError(f"стрічка: несподіваний код {response.status_code}")

        try:
            payload: dict[str, Any] = response.json()
        except ValueError as exc:
            raise SchemaError("стрічка: відповідь не є JSON") from exc
        if "data" not in payload:
            raise SchemaError("стрічка: у відповіді немає ключа 'data'")
        return payload

    async def _request(self, method: str, url: str, *, params: dict[str, str] | None = None) -> httpx.Response:
        """Виконує HTTP-запит з автоматичними повторами при збоях транспорту чи статусах ретраю."""
        retrying = AsyncRetrying(
            sleep=self._sleep,
            stop=stop_after_attempt(self._max_retries),
            wait=self._wait,
            retry=retry_if_exception_type((_RetryableStatusError, httpx.TransportError)),
            reraise=False,
        )
        return await retrying(self._send, method, url, params=params)

    async def _send(self, method: str, url: str, params: dict[str, str] | None = None) -> httpx.Response:
        """Надсилає одиничний HTTP-запит через пул з обмеженням паралелізму та частоти."""
        async with self._semaphore:
            await self._limiter.acquire()
            self._request_count += 1
            response = await self._http.request(method, url, params=params)
            if _is_retryable_status(response.status_code):
                raise _RetryableStatusError(
                    response.status_code, _parse_retry_after(response.headers.get("Retry-After"))
                )
            return response

    def _wait(self, retry_state: RetryCallState) -> float:
        """Визначає час очікування перед наступною спробою з урахуванням Retry-After."""
        outcome = retry_state.outcome
        exc = outcome.exception() if outcome is not None else None
        if isinstance(exc, _RetryableStatusError) and exc.retry_after is not None:
            return min(exc.retry_after, _BACKOFF_MAX_S)
        return self._backoff(retry_state)
