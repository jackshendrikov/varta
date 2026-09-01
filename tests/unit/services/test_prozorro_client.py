import asyncio
import time
from datetime import UTC

import httpx
import pytest
import respx

from varta.core.config import ProzorroSettings
from varta.core.exceptions import ProzorroRequestError, SchemaError
from varta.services.prozorro.client import ProzorroClient

_BASE_URL = "https://api.test"


def _settings(**overrides: object) -> ProzorroSettings:
    values: dict[str, object] = {
        "base_url": _BASE_URL,
        "audit_base_url": "https://audit.test",
        "user_agent": "varta/test",
        "rps": 50,
        "concurrency": 8,
        "timeout_s": 5,
        "connect_timeout_s": 5,
        "max_retries": 3,
    }
    values.update(overrides)
    return ProzorroSettings(**values)  # type: ignore[arg-type]


def _tender_url(tender_id: str) -> str:
    return f"{_BASE_URL}/tenders/{tender_id}"


def _ok_body(tender_id: str) -> dict[str, object]:
    return {"data": {"id": tender_id, "procurementMethodType": "reporting"}}


class _SleepRecorder:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


# ── Happy path ─────────────────────────────────────────────────────────────


@respx.mock
async def test_get_tender_when_200_then_returns_body_from_data_key() -> None:
    respx.get(_tender_url("t1")).mock(return_value=httpx.Response(200, json=_ok_body("t1")))

    async with ProzorroClient(_settings()) as client:
        result = await client.get_tender("t1")

    assert result.status_code == 200
    assert result.id == "t1"
    assert result.body == {"id": "t1", "procurementMethodType": "reporting"}


@respx.mock
async def test_get_tender_when_200_then_fetched_at_is_utc_aware() -> None:
    respx.get(_tender_url("t1")).mock(return_value=httpx.Response(200, json=_ok_body("t1")))

    async with ProzorroClient(_settings()) as client:
        result = await client.get_tender("t1")

    assert result.fetched_at.tzinfo is UTC


@respx.mock
async def test_get_tender_when_request_sent_then_user_agent_header_taken_from_settings() -> None:
    route = respx.get(_tender_url("t1")).mock(return_value=httpx.Response(200, json=_ok_body("t1")))

    async with ProzorroClient(_settings(user_agent="varta/9.9 (+test)")) as client:
        await client.get_tender("t1")

    assert route.calls.last.request.headers["user-agent"] == "varta/9.9 (+test)"


@respx.mock
async def test_client_when_used_as_context_manager_then_http_client_closed_on_exit() -> None:
    respx.get(_tender_url("t1")).mock(return_value=httpx.Response(200, json=_ok_body("t1")))

    client = ProzorroClient(_settings())
    async with client:
        await client.get_tender("t1")

    assert client._http.is_closed


@respx.mock
async def test_get_tender_when_429_then_retries_and_returns_success() -> None:
    sleep = _SleepRecorder()
    respx.get(_tender_url("t1")).mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(200, json=_ok_body("t1")),
        ]
    )

    async with ProzorroClient(_settings(), sleep=sleep) as client:
        result = await client.get_tender("t1")

    assert result.status_code == 200
    assert len(sleep.calls) == 1


# ── Негативні ──────────────────────────────────────────────────────────────


@respx.mock
async def test_get_tender_when_three_500_and_max_retries_3_then_raises_prozorro_request_error() -> None:
    sleep = _SleepRecorder()
    route = respx.get(_tender_url("t1")).mock(
        side_effect=[httpx.Response(500), httpx.Response(500), httpx.Response(500)]
    )

    async with ProzorroClient(_settings(max_retries=3), sleep=sleep) as client:
        with pytest.raises(ProzorroRequestError):
            await client.get_tender("t1")

    assert route.call_count == 3
    assert len(sleep.calls) == 2
    assert client.request_count == 3  # кожна спроба tenacity видима для actual_rps


@respx.mock
async def test_request_count_when_success_after_one_retry_then_counts_both_attempts() -> None:
    sleep = _SleepRecorder()
    respx.get(_tender_url("t1")).mock(side_effect=[httpx.Response(503), httpx.Response(200, json=_ok_body("t1"))])

    async with ProzorroClient(_settings(max_retries=3), sleep=sleep) as client:
        await client.get_tender("t1")

    assert client.request_count == 2


@respx.mock
async def test_get_tender_when_timeout_then_retries_and_raises_after_exhaustion() -> None:
    sleep = _SleepRecorder()
    route = respx.get(_tender_url("t1")).mock(side_effect=httpx.ConnectTimeout("boom"))

    async with ProzorroClient(_settings(max_retries=3), sleep=sleep) as client:
        with pytest.raises(ProzorroRequestError):
            await client.get_tender("t1")

    assert route.call_count == 3
    assert len(sleep.calls) == 2


@respx.mock
async def test_get_tender_when_200_without_data_key_then_raises_schema_error() -> None:
    respx.get(_tender_url("t1")).mock(return_value=httpx.Response(200, json={"foo": 1}))

    async with ProzorroClient(_settings()) as client:
        with pytest.raises(SchemaError):
            await client.get_tender("t1")


@respx.mock
async def test_get_tender_when_400_then_raises_without_retry() -> None:
    route = respx.get(_tender_url("t1")).mock(return_value=httpx.Response(400))

    async with ProzorroClient(_settings()) as client:
        with pytest.raises(ProzorroRequestError):
            await client.get_tender("t1")

    assert route.call_count == 1


# ── Граничні ───────────────────────────────────────────────────────────────


@respx.mock
async def test_get_tender_when_404_then_returns_status_404_and_none_body() -> None:
    respx.get(_tender_url("gone")).mock(return_value=httpx.Response(404))

    async with ProzorroClient(_settings()) as client:
        result = await client.get_tender("gone")

    assert result.status_code == 404
    assert result.body is None


@respx.mock
async def test_get_tender_when_404_then_makes_exactly_one_request() -> None:
    sleep = _SleepRecorder()
    route = respx.get(_tender_url("gone")).mock(return_value=httpx.Response(404))

    async with ProzorroClient(_settings(), sleep=sleep) as client:
        await client.get_tender("gone")

    assert route.call_count == 1
    assert sleep.calls == []


@respx.mock
async def test_get_tender_when_retry_after_header_present_then_waits_exactly_that_many_seconds() -> None:
    sleep = _SleepRecorder()
    respx.get(_tender_url("t1")).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, json=_ok_body("t1")),
        ]
    )

    async with ProzorroClient(_settings(), sleep=sleep) as client:
        await client.get_tender("t1")

    assert sleep.calls == [7.0]


@respx.mock
async def test_get_tender_when_retry_after_is_http_date_then_falls_back_to_backoff() -> None:
    sleep = _SleepRecorder()
    respx.get(_tender_url("t1")).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),
            httpx.Response(200, json=_ok_body("t1")),
        ]
    )

    async with ProzorroClient(_settings(), sleep=sleep) as client:
        result = await client.get_tender("t1")

    assert result.status_code == 200
    # Перший повтор wait_exponential_jitter(initial=1.0) лежить у [1.0, 2.0)
    assert sleep.calls == pytest.approx([1.5], abs=0.5)


@respx.mock
async def test_get_tender_when_retry_after_exceeds_backoff_max_then_capped() -> None:
    sleep = _SleepRecorder()
    respx.get(_tender_url("t1")).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "3600"}),
            httpx.Response(200, json=_ok_body("t1")),
        ]
    )

    async with ProzorroClient(_settings(), sleep=sleep) as client:
        await client.get_tender("t1")

    assert sleep.calls == [60.0]


@respx.mock
async def test_get_tender_when_520_from_cdn_then_retries() -> None:
    route = respx.get(_tender_url("t1")).mock(
        side_effect=[httpx.Response(520), httpx.Response(200, json=_ok_body("t1"))]
    )

    async with ProzorroClient(_settings(), sleep=_SleepRecorder()) as client:
        result = await client.get_tender("t1")

    assert result.status_code == 200
    assert route.call_count == 2


@respx.mock
async def test_get_tender_when_200_but_not_json_then_raises_schema_error() -> None:
    route = respx.get(_tender_url("t1")).mock(
        return_value=httpx.Response(200, text="<html>502 Bad Gateway</html>", headers={"Content-Type": "text/html"})
    )

    async with ProzorroClient(_settings()) as client:
        with pytest.raises(SchemaError):
            await client.get_tender("t1")

    assert route.call_count == 1


@respx.mock
async def test_get_feed_page_when_params_given_then_forwarded_as_query() -> None:
    route = respx.get(f"{_BASE_URL}/tenders").mock(
        return_value=httpx.Response(200, json={"data": [], "next_page": {"offset": "x"}})
    )

    async with ProzorroClient(_settings()) as client:
        await client.get_feed_page({"descending": "1", "limit": "1000", "opt_fields": "tenderID"})

    sent = route.calls.last.request.url
    assert sent.params["descending"] == "1"
    assert sent.params["limit"] == "1000"
    assert sent.params["opt_fields"] == "tenderID"


@respx.mock
async def test_get_feed_page_when_base_url_has_api_prefix_then_no_path_doubling() -> None:
    base = "https://public-api.prozorro.gov.ua/api/2.5"
    opaque = "2025-03-14T10:22:31.123456|abc123"
    route = respx.get(f"{base}/tenders").mock(
        return_value=httpx.Response(200, json={"data": [], "next_page": {"offset": "y"}})
    )

    async with ProzorroClient(_settings(base_url=base)) as client:
        await client.get_feed_page({"descending": "1", "offset": opaque})

    sent = route.calls.last.request.url
    assert sent.path == "/api/2.5/tenders"
    assert "/api/2.5/api/2.5/" not in str(sent)
    assert sent.params["offset"] == opaque


async def test_client_when_built_then_timeouts_taken_from_settings() -> None:
    async with ProzorroClient(_settings(timeout_s=30, connect_timeout_s=10)) as client:
        timeout = client._http.timeout

    assert timeout.read == 30
    assert timeout.connect == 10


@respx.mock
async def test_client_when_rps_5_and_20_requests_then_elapsed_at_least_3_8_seconds() -> None:
    respx.get(url__regex=rf"{_BASE_URL}/tenders/t\d+").mock(return_value=httpx.Response(200, json={"data": {}}))

    async with ProzorroClient(_settings(rps=5, concurrency=8)) as client:
        started = time.monotonic()
        await asyncio.gather(*(client.get_tender(f"t{i}") for i in range(20)))
        elapsed = time.monotonic() - started

    assert 3.8 <= elapsed < 6.0


@respx.mock
async def test_client_when_api_recovers_from_slowdown_then_rate_stays_under_rps() -> None:
    starts: list[float] = []
    calls = 0

    async def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        starts.append(time.monotonic())
        calls += 1
        # Перші виклики повільні (деградація API), решта - миттєві (відновлення)
        await asyncio.sleep(0.5 if calls <= 6 else 0.0)
        return httpx.Response(200, json={"data": {}})

    respx.get(url__regex=rf"{_BASE_URL}/tenders/t\d+").mock(side_effect=_handler)

    async with ProzorroClient(_settings(rps=5, concurrency=3)) as client:
        await asyncio.gather(*(client.get_tender(f"t{i}") for i in range(15)))

    starts.sort()
    # У жодному односекундному вікні не більше ніж rps запитів
    assert all(starts[i + 5] - starts[i] >= 0.9 for i in range(len(starts) - 5))


@respx.mock
async def test_get_tender_when_concurrency_2_then_never_more_than_2_requests_in_flight() -> None:
    in_flight = 0
    peak = 0

    async def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        return httpx.Response(200, json={"data": {}})

    respx.get(url__regex=rf"{_BASE_URL}/tenders/t\d+").mock(side_effect=_handler)

    async with ProzorroClient(_settings(rps=100, concurrency=2)) as client:
        await asyncio.gather(*(client.get_tender(f"t{i}") for i in range(6)))

    assert peak == 2
