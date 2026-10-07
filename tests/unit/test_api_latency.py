import asyncio
import json
import ssl

import httpx
import pytest
import tools.api_latency as benchmark
from tools.api_latency import (
    BenchmarkError,
    BenchmarkOptions,
    Scenario,
    discover,
    distribution,
    local_session,
    measure,
    run_benchmark,
)

from varta.core.config import AuthSettings


def test_quantiles_when_small_sample_then_nearest_rank_and_empty_null():
    assert distribution(list(range(1, 101))) == {"p50_ms": 50, "p95_ms": 95, "p99_ms": 99}
    assert distribution([]) == {"p50_ms": None, "p95_ms": None, "p99_ms": None}


@pytest.mark.parametrize("changes", [{"samples": 0}, {"samples": 1001}, {"concurrency": (11,)}, {"depths": (2,)}])
def test_options_when_unbounded_then_rejected(changes):
    with pytest.raises(ValueError):
        BenchmarkOptions(**changes)


async def test_discovery_when_deep_page_then_reaches_actual_cursors_and_binds_dataset():
    calls = []

    def handler(request):
        calls.append(request)
        position = int(request.url.params.get("cursor", "0"))
        return httpx.Response(
            200,
            json={
                "dataset_id": "synthetic",
                "meta": {"model_id": "model", "coverage": {"eligible": 10000}, "reference_n": 5000, "period": {}},
                "items": [{"id": "tender", "buyer": {"id": "buyer"}}],
                "next_cursor": str(position + 1),
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test") as client:
        scenarios, metadata = await discover(client, BenchmarkOptions(depths=(1, 100)))

    deep = next(scenario for scenario in scenarios if scenario.name == "tenders_scored_depth_100")
    assert deep.params["cursor"] == "99" and deep.params["dataset_id"] == "synthetic"
    first = next(scenario for scenario in scenarios if scenario.name == "tenders_scored_depth_1")
    assert first.params["dataset_id"] == "synthetic" and "cursor" not in first.params
    assert metadata["cursor_discovery_requests"] == len(calls) == 200
    assert metadata["catalog_rows"] == 10000 and metadata["scored_rows"] == 5000
    assert all(call.url.params["dataset_id"] == "synthetic" for call in calls[1:])


async def test_discovery_when_unauthorized_then_stops_without_private_error():
    def handler(request):
        return httpx.Response(401, json={"private": "must-not-leak"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test") as client:
        with pytest.raises(BenchmarkError) as error:
            await discover(client, BenchmarkOptions(depths=(1,)))
    assert "must-not-leak" not in str(error.value)


async def test_measure_when_errors_then_count_and_percentiles_only_successes():
    active, peak, calls = 0, 0, 0

    async def handler(request):
        nonlocal active, peak, calls
        active += 1
        peak = max(peak, active)
        calls += 1
        number = calls
        await asyncio.sleep(0)
        active -= 1
        return httpx.Response(500 if number % 2 else 200, json={"private": "unrecorded"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test") as client:
        result = await measure(client, Scenario("synthetic", "/tenders", {}, 300), 20, 10)

    assert peak <= 10 and calls == 20
    assert result["successes"] == 10 and result["errors"] == {"http_error": 10}
    assert result["statuses"] == {"200": 10, "500": 10}
    assert result["target_passed"] is False
    assert "unrecorded" not in json.dumps(result)


async def test_benchmark_when_session_valid_then_fresh_clients_and_report_without_identifiers(monkeypatch, tmp_path):
    original = httpx.AsyncClient
    clients = []
    contexts = []
    events: list[dict[str, object]] = []

    def handler(request):
        assert "synthetic-private-cookie" in request.headers["cookie"]
        return httpx.Response(
            200,
            json={
                "dataset_id": "dataset",
                "meta": {"model_id": "model", "coverage": {"eligible": 2000}, "reference_n": 1000, "period": {}},
                "items": [{"id": "private-tender-id", "buyer": {"id": "private-buyer-id"}}],
                "next_cursor": "opaque",
            },
        )

    def factory(**kwargs):
        contexts.append(kwargs["verify"])
        client = original(transport=httpx.MockTransport(handler), **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    output = tmp_path / "report.json"
    report = await run_benchmark(
        "http://test",
        "synthetic-private-cookie",
        BenchmarkOptions(samples=2, concurrency=(1,), depths=(1,)),
        output=output,
        progress=events.append,
    )

    assert report["complete"] is True and report["auth_override"] is False
    assert len(clients) > 1
    assert all(context is contexts[0] for context in contexts)
    assert contexts[0].verify_mode == ssl.CERT_REQUIRED and contexts[0].check_hostname is True
    assert events[0]["phase"] == "discovery_complete"
    completed_cells = report["completed_cells"]
    duration = report["duration_s"]
    discovery_duration = report["discovery_duration_s"]
    measurements = report["measurements"]
    assert isinstance(completed_cells, int)
    assert isinstance(duration, float) and isinstance(discovery_duration, float)
    assert isinstance(measurements, list)
    assert len(events) == completed_cells + 1
    assert duration >= discovery_duration >= 0
    assert all(cell["requests"] == 2 for cell in measurements)
    serialized = output.read_text()
    for private in ("synthetic-private-cookie", "private-tender-id", "private-buyer-id", "opaque"):
        assert private not in serialized


async def test_benchmark_when_only_cold_requests_fail_then_api5_decision_does_not_claim_success(monkeypatch, tmp_path):
    async def discover_one(client, options):
        return [Scenario("synthetic", "/tenders", {}, 300)], {"dataset_id": "synthetic"}

    async def measured(client, scenario, samples, concurrency, *, fresh_connections=False):
        return {
            "requests": samples,
            "successes": 0 if fresh_connections else samples,
            "statuses": {"500" if fresh_connections else "200": samples},
            "errors": {"http_error": samples} if fresh_connections else {},
            "target_passed": not fresh_connections,
        }

    original = httpx.AsyncClient
    monkeypatch.setattr(benchmark, "discover", discover_one)
    monkeypatch.setattr(benchmark, "measure", measured)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(lambda request: httpx.Response(200)), **kwargs),
    )
    report = await run_benchmark(
        "http://test",
        "synthetic-session",
        BenchmarkOptions(samples=2, concurrency=(1,), depths=(1,)),
        output=tmp_path / "cold.json",
    )

    assert report["complete"] is True and report["warm_targets_passed"] is True
    assert report["overall_errors"] == 2
    assert report["api5_decision"] == "investigate_errors_and_query_plans_before_cache"


async def test_benchmark_when_deadline_then_failure_type_and_duration_saved_without_private_error(
    monkeypatch, tmp_path
):
    async def expired(client, options):
        raise TimeoutError("private-cookie-must-not-leak")

    monkeypatch.setattr(benchmark, "discover", expired)
    output = tmp_path / "timeout.json"
    report = await run_benchmark("http://test", "synthetic-session", BenchmarkOptions(depths=(1,)), output=output)

    assert report["complete"] is False and report["failure_type"] == "TimeoutError"
    assert report["completed_cells"] == 0
    duration = report["duration_s"]
    assert isinstance(duration, float) and duration >= 0
    assert "private-cookie-must-not-leak" not in output.read_text()


async def test_local_session_when_smtp_remote_then_rejected_before_network():
    auth = AuthSettings(_env_file=None, smtp_host="smtp.example.test", allowed_emails=["one@example.test"])
    with pytest.raises(BenchmarkError):
        await local_session(settings=auth)


async def test_local_session_when_mailpit_then_uses_only_new_matching_message_and_csrf(monkeypatch):
    original = httpx.AsyncClient
    started = False
    auth = AuthSettings(_env_file=None, allowed_emails=["one@example.test"])

    def handler(request):
        nonlocal started
        path = request.url.path
        if path == "/api/v1/messages":
            messages = [{"ID": "old", "To": [{"Address": "one@example.test"}]}]
            if started:
                messages.append({"ID": "new", "To": [{"Address": "one@example.test"}]})
            return httpx.Response(200, json={"messages": messages})
        if path == "/api/v1/auth/csrf":
            return httpx.Response(200, json={"csrf_token": "synthetic-csrf"})
        if path == "/api/v1/auth/email/start":
            assert request.headers["origin"] == auth.origin
            assert request.headers["x-csrf-token"] == "synthetic-csrf"
            started = True
            return httpx.Response(202, json={"challenge_id": "synthetic-challenge"})
        if path == "/api/v1/message/new":
            return httpx.Response(200, json={"Text": "Ваш код входу: 123456\n"})
        if path == "/api/v1/auth/email/verify":
            assert json.loads(request.content) == {"challenge_id": "synthetic-challenge", "code": "123456"}
            return httpx.Response(200, json={}, headers={"set-cookie": "varta_session=synthetic-session; Path=/"})
        raise AssertionError("unexpected synthetic request")

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs)
    )
    assert await local_session(settings=auth) == "synthetic-session"
