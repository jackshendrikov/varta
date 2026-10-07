"""Запускає явно дозволений live benchmark лише з чинною серверною сесією."""

import os

import pytest
from tools.api_latency import DEFAULT_ORIGIN, SESSION_ENV, BenchmarkOptions, run_benchmark

pytestmark = pytest.mark.integration


async def test_live_api_latency():
    if os.environ.get("VARTA_RUN_API_BENCHMARK") != "1":
        pytest.skip("Live benchmark потребує окремого явного запуску")
    token = os.environ.pop(SESSION_ENV, None)
    if not token:
        pytest.fail("Передайте чинну серверну сесію через захищене середовище")
    api_pid = os.environ.get("VARTA_BENCHMARK_API_PID")
    report = await run_benchmark(DEFAULT_ORIGIN, token, BenchmarkOptions(api_pid=int(api_pid) if api_pid else None))
    assert report["complete"] is True
    measurements = report["measurements"]
    assert isinstance(measurements, list)
    names = {cell["name"] for cell in measurements}
    for population in ("scored", "catalog"):
        for depth in BenchmarkOptions().depths:
            assert f"tenders_{population}_depth_{depth}" in names
    for name in names:
        cells = [cell for cell in measurements if cell["name"] == name]
        assert {(cell["phase"], cell["concurrency"]) for cell in cells} == {
            (phase, concurrency)
            for phase in ("warm", "cold_client_connection")
            for concurrency in BenchmarkOptions().concurrency
        }
        for cell in cells:
            assert cell["requests"] == BenchmarkOptions().samples
            assert cell["successes"] + sum(cell["errors"].values()) == cell["requests"]
            assert all(cell[key] is None or cell[key] >= 0 for key in ("p50_ms", "p95_ms", "p99_ms"))
