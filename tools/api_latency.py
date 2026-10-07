"""Вимірює обмежену матрицю справжніх HTTP-запитів без збереження приватних даних."""

import argparse
import asyncio
import getpass
import json
import math
import os
import platform
import re
import ssl
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import httpx
import psutil

from varta.core.config import AuthSettings
from varta.core.read_contract import DEFAULT_PAGE_SIZE

DEFAULT_SAMPLES: Final = 100
MAX_SAMPLES: Final = 1000
CONCURRENCY_LEVELS: Final = (1, 10)
TENDER_DEPTHS: Final = (1, 100, 1000)
READ_TARGET_MS: Final = 300
PROFILE_TARGET_MS: Final = 800
REQUEST_TIMEOUT_S: Final = 5
DEADLINE_S: Final = 20 * 60
MEMORY_INTERVAL_S: Final = 0.1
MILLISECONDS_PER_SECOND: Final = 1000
SESSION_ENV: Final = "VARTA_BENCHMARK_SESSION"
SESSION_COOKIE: Final = "varta_session"
DEFAULT_ORIGIN: Final = "http://127.0.0.1:8000"
DEFAULT_OUTPUT: Final = Path("reports/metrics/api_latency.json")
QUANTILES: Final = {"p50_ms": 0.50, "p95_ms": 0.95, "p99_ms": 0.99}
LOOPBACK_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1"})
MAILPIT_ORIGIN: Final = "http://127.0.0.1:18025"
MAILPIT_SMTP_PORT: Final = 2525
MAILPIT_MESSAGE_LIMIT: Final = 100
MAILPIT_LOGIN_TIMEOUT_S: Final = 30
MAILPIT_POLL_INTERVAL_S: Final = 0.25
OTP_LENGTH: Final = 6


class BenchmarkError(Exception):
    """Позначає зупинку вимірювання без URL, cookies чи вмісту відповіді."""


@cache
def _tls_context() -> ssl.SSLContext:
    """Один раз завантажує системні CA без вимкнення перевірки HTTPS."""
    return ssl.create_default_context()


@dataclass(frozen=True, slots=True)
class BenchmarkOptions:
    """Обмежує обсяг, паралельність і час вимірювання."""

    samples: int = DEFAULT_SAMPLES
    concurrency: tuple[int, ...] = CONCURRENCY_LEVELS
    depths: tuple[int, ...] = TENDER_DEPTHS
    api_pid: int | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.samples <= MAX_SAMPLES:
            raise ValueError("Кількість повторів поза допустимими межами")
        if not self.concurrency or any(value not in CONCURRENCY_LEVELS for value in self.concurrency):
            raise ValueError("Паралельність має дорівнювати 1 або 10")
        if not self.depths or any(value not in TENDER_DEPTHS for value in self.depths):
            raise ValueError("Потрібні глибини 1, 100 або 1000")


@dataclass(frozen=True, slots=True)
class Scenario:
    """Тримає адресу й непрозорі параметри лише в пам'яті клієнта."""

    name: str
    path: str
    params: dict[str, str | int]
    target_ms: int


async def local_session(origin: str = DEFAULT_ORIGIN, settings: AuthSettings | None = None) -> str:
    """Входить через локальний Mailpit і повертає серверну cookie лише в пам'яті."""
    auth = settings or AuthSettings()
    if (
        urlsplit(origin).hostname not in LOOPBACK_HOSTS
        or urlsplit(auth.origin).hostname not in LOOPBACK_HOSTS
        or auth.smtp_host not in LOOPBACK_HOSTS
        or auth.smtp_port != MAILPIT_SMTP_PORT
        or auth.smtp_security != "plain"
        or auth.smtp_username is not None
        or auth.smtp_password is not None
        or not auth.allowed_emails
    ):
        raise BenchmarkError("Локальний вхід потребує loopback API, Mailpit SMTP та налаштованого allowlist")
    email = auth.allowed_emails[0]
    async with (
        httpx.AsyncClient(base_url=origin, timeout=REQUEST_TIMEOUT_S, trust_env=False, verify=_tls_context()) as client,
        httpx.AsyncClient(
            base_url=MAILPIT_ORIGIN, timeout=REQUEST_TIMEOUT_S, trust_env=False, verify=_tls_context()
        ) as mailpit,
    ):
        before = await mailpit.get("/api/v1/messages", params={"limit": MAILPIT_MESSAGE_LIMIT})
        if before.status_code != httpx.codes.OK:
            raise BenchmarkError("Локальний Mailpit недоступний")
        previous = {message["ID"] for message in before.json()["messages"]}
        csrf = await client.get("/api/v1/auth/csrf")
        if csrf.status_code != httpx.codes.OK:
            raise BenchmarkError("Сервер не видав захист локального входу")
        headers = {"Origin": auth.origin, "X-CSRF-Token": csrf.json()["csrf_token"]}
        started = await client.post("/api/v1/auth/email/start", json={"email": email}, headers=headers)
        if started.status_code != httpx.codes.ACCEPTED:
            raise BenchmarkError("Локальний OTP-вхід недоступний або обмежений")
        challenge = started.json()["challenge_id"]
        code: str | None = None
        async with asyncio.timeout(MAILPIT_LOGIN_TIMEOUT_S):
            while code is None:
                response = await mailpit.get("/api/v1/messages", params={"limit": MAILPIT_MESSAGE_LIMIT})
                if response.status_code != httpx.codes.OK:
                    raise BenchmarkError("Не вдалося прочитати локальний Mailpit")
                for message in response.json()["messages"]:
                    if message["ID"] in previous or not any(
                        recipient["Address"] == email for recipient in message["To"]
                    ):
                        continue
                    detail = await mailpit.get(f"/api/v1/message/{message['ID']}")
                    if detail.status_code != httpx.codes.OK:
                        continue
                    match = re.search(rf"Ваш код входу: ([0-9]{{{OTP_LENGTH}}})\b", detail.json()["Text"])
                    if match is not None:
                        code = match.group(1)
                        break
                if code is None:
                    await asyncio.sleep(MAILPIT_POLL_INTERVAL_S)
        verified = await client.post(
            "/api/v1/auth/email/verify", json={"challenge_id": challenge, "code": code}, headers=headers
        )
        token = client.cookies.get(SESSION_COOKIE)
        if verified.status_code != httpx.codes.OK or token is None:
            raise BenchmarkError("Не вдалося завершити локальний OTP-вхід")
        return token


def distribution(values: list[float]) -> dict[str, float | None]:
    """Обчислює квантилі nearest-rank без змішування успішних відповідей і помилок."""
    ordered = sorted(values)
    return {
        name: ordered[math.ceil(fraction * len(ordered)) - 1] if ordered else None
        for name, fraction in QUANTILES.items()
    }


async def discover(client: httpx.AsyncClient, options: BenchmarkOptions) -> tuple[list[Scenario], dict[str, object]]:
    """Досягає потрібних сторінок лише справжніми курсорами й тримає набір незмінним."""
    scenarios: list[Scenario] = []
    dataset: str | None = None
    tender: str | None = None
    buyer: str | None = None
    metadata: dict[str, object] = {}
    requests = 0
    for population in ("scored", "catalog"):
        cursor: str | None = None
        for depth in range(1, max(options.depths) + 1):
            params: dict[str, str | int] = {"population": population, "limit": DEFAULT_PAGE_SIZE}
            if dataset is not None:
                params["dataset_id"] = dataset
            if cursor is not None:
                params["cursor"] = cursor
            if depth in options.depths:
                scenarios.append(Scenario(f"tenders_{population}_depth_{depth}", "/tenders", params, READ_TARGET_MS))
            response = await client.get("/api/v1/tenders", params=params)
            requests += 1
            if response.status_code != httpx.codes.OK:
                raise BenchmarkError("Не вдалося пройти сторінки каталогу з чинною сесією")
            body = response.json()
            current_dataset = body["dataset_id"]
            if dataset is not None and current_dataset != dataset:
                raise BenchmarkError("Публікацію змінено під час підготовки")
            dataset = current_dataset
            if not metadata:
                meta = body["meta"]
                metadata = {
                    "dataset_id": dataset,
                    "model_id": meta["model_id"],
                    "catalog_rows": meta["coverage"]["eligible"],
                    "scored_rows": meta["reference_n"],
                    "period": meta["period"],
                }
            items = body["items"]
            if items and tender is None:
                tender = items[0]["id"]
            if buyer is None:
                buyer = next((row["buyer"]["id"] for row in items if row["buyer"] is not None), None)
            cursor = body.get("next_cursor")
            if depth < max(options.depths) and cursor is None:
                raise BenchmarkError("Каталог закінчився раніше потрібної глибини")
    if dataset is None or tender is None or buyer is None:
        raise BenchmarkError("Недостатньо опублікованих даних для матриці")
    scenarios = [replace(scenario, params={**scenario.params, "dataset_id": dataset}) for scenario in scenarios]
    for name, path, target in (
        ("buyers_scored", "/buyers", READ_TARGET_MS),
        ("buyers_catalog", "/buyers", READ_TARGET_MS),
        ("tender_detail", f"/tenders/{tender}", READ_TARGET_MS),
        ("tender_explanation", f"/tenders/{tender}/explanation", READ_TARGET_MS),
        ("buyer_profile", f"/buyers/{buyer}", PROFILE_TARGET_MS),
        ("buyer_activity", f"/buyers/{buyer}/activity", PROFILE_TARGET_MS),
        ("buyer_concentration", f"/buyers/{buyer}/concentration", PROFILE_TARGET_MS),
        ("buyer_suppliers", f"/buyers/{buyer}/suppliers", PROFILE_TARGET_MS),
        ("buyer_series", f"/buyers/{buyer}/series", PROFILE_TARGET_MS),
        ("buyer_monitorings", f"/buyers/{buyer}/monitorings", PROFILE_TARGET_MS),
        ("stats_overview", "/stats/overview", PROFILE_TARGET_MS),
        ("stats_monthly", "/stats/monthly", PROFILE_TARGET_MS),
        ("stats_disclosure", "/stats/disclosure", PROFILE_TARGET_MS),
        ("stats_cpv", "/stats/cpv", PROFILE_TARGET_MS),
    ):
        params = {"dataset_id": dataset}
        if name == "buyers_catalog":
            params["population"] = "catalog"
        scenarios.append(Scenario(name, path, params, target))
    metadata["cursor_discovery_requests"] = requests
    return scenarios, metadata


async def measure(
    client: httpx.AsyncClient, scenario: Scenario, samples: int, concurrency: int, *, fresh_connections: bool = False
) -> dict[str, object]:
    """Вимірює запити через обмежену кількість працівників без запису їхніх тіл."""
    durations: list[float] = []
    statuses: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    pending = iter(range(samples))
    cell_started = time.perf_counter()

    async def request(active: httpx.AsyncClient) -> None:
        started = time.perf_counter()
        try:
            response = await active.get("/api/v1" + scenario.path, params=scenario.params)
            elapsed = (time.perf_counter() - started) * MILLISECONDS_PER_SECOND
            statuses[str(response.status_code)] += 1
            if response.status_code == httpx.codes.OK:
                durations.append(elapsed)
            else:
                errors["http_error"] += 1
        except httpx.HTTPError as exc:
            errors[type(exc).__name__] += 1

    async def worker() -> None:
        for _ in pending:
            if fresh_connections:
                async with httpx.AsyncClient(
                    base_url=client.base_url,
                    cookies=client.cookies,
                    timeout=REQUEST_TIMEOUT_S,
                    trust_env=False,
                    verify=_tls_context(),
                ) as fresh:
                    await request(fresh)
            else:
                await request(client)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    quantiles = distribution(durations)
    p95 = quantiles["p95_ms"]
    return {
        "name": scenario.name,
        "concurrency": concurrency,
        "requests": samples,
        "successes": len(durations),
        "statuses": dict(statuses),
        "errors": dict(errors),
        **quantiles,
        "warm_target_ms": scenario.target_ms,
        "target_passed": not errors and p95 is not None and p95 <= scenario.target_ms,
        "wall_time_ms": (time.perf_counter() - cell_started) * MILLISECONDS_PER_SECOND,
    }


async def run_benchmark(
    origin: str,
    session_token: str,
    options: BenchmarkOptions,
    *,
    output: Path = DEFAULT_OUTPUT,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Запускає вимірювання через серверну сесію та зберігає лише агреговані докази."""
    benchmark_started = time.perf_counter()
    _tls_context()
    report: dict[str, object] = {
        "captured_at": datetime.now(UTC).isoformat(),
        "auth": "server_session_cookie",
        "auth_override": False,
        "quantile_method": "nearest_rank_successful_requests",
        "samples_per_cell": options.samples,
        "hardware": {
            "system": platform.system(),
            "cpu": platform.processor(),
            "logical_cpus": psutil.cpu_count(),
            "physical_ram_bytes": psutil.virtual_memory().total,
        },
        "cache_state": "OS/PostgreSQL caches were not reset; discovery warms visited data",
        "cold_definition": "first request on a fresh HTTP client/TCP connection; not cold server or database",
        "smtp": "outside measurement",
        "tls_context": "shared system CA context; setup excluded from request latency; HTTPS verification enabled",
        "measurements": [],
        "complete": False,
    }
    cells: list[dict[str, object]] = []
    report["measurements"] = cells
    memory = {"client_peak_rss_bytes": 0, "api_peak_rss_bytes": None, "api_pid_observed": options.api_pid is not None}
    stop = asyncio.Event()

    async def sample_memory() -> None:
        while not stop.is_set():
            memory["client_peak_rss_bytes"] = max(
                int(memory["client_peak_rss_bytes"] or 0), psutil.Process().memory_info().rss
            )
            if options.api_pid is not None:
                try:
                    process = psutil.Process(options.api_pid)
                    rss = sum(item.memory_info().rss for item in [process, *process.children(recursive=True)])
                    memory["api_peak_rss_bytes"] = max(int(memory["api_peak_rss_bytes"] or 0), rss)
                except psutil.Error:
                    memory["api_pid_observed"] = False
            await asyncio.sleep(MEMORY_INTERVAL_S)

    monitor = asyncio.create_task(sample_memory())
    try:
        async with (
            asyncio.timeout(DEADLINE_S),
            httpx.AsyncClient(
                base_url=origin,
                cookies={SESSION_COOKIE: session_token},
                timeout=REQUEST_TIMEOUT_S,
                limits=httpx.Limits(
                    max_connections=max(options.concurrency), max_keepalive_connections=max(options.concurrency)
                ),
                trust_env=False,
                verify=_tls_context(),
            ) as client,
        ):
            scenarios, metadata = await discover(client, options)
            report["dataset"] = metadata
            report["discovery_duration_s"] = time.perf_counter() - benchmark_started
            if progress is not None:
                progress({"phase": "discovery_complete", "requests": metadata["cursor_discovery_requests"]})
            for scenario in scenarios:
                for concurrency in options.concurrency:
                    cold = await measure(client, scenario, options.samples, concurrency, fresh_connections=True)
                    cold["phase"] = "cold_client_connection"
                    cold["target_passed"] = None
                    cells.append(cold)
                    if progress is not None:
                        progress(dict(cold))
                    await asyncio.gather(
                        *(client.get("/api/v1" + scenario.path, params=scenario.params) for _ in range(concurrency))
                    )
                    cell = await measure(client, scenario, options.samples, concurrency)
                    cell["phase"] = "warm"
                    cells.append(cell)
                    if progress is not None:
                        progress(dict(cell))
                    statuses = cell["statuses"]
                    assert isinstance(statuses, dict)
                    if any(code in statuses for code in ("401", "403", "409")):
                        raise BenchmarkError("Сесію або публікацію змінено під час вимірювання")
            report["complete"] = True
            overall_errors = 0
            for cell in cells:
                errors = cell["errors"]
                assert isinstance(errors, dict)
                overall_errors += sum(errors.values())
            report["overall_errors"] = overall_errors
            report["warm_targets_passed"] = all(cell["target_passed"] for cell in cells if cell["phase"] == "warm")
            report["api5_decision"] = (
                "not_needed_for_measured_matrix"
                if report["warm_targets_passed"] and not overall_errors
                else "investigate_errors_and_query_plans_before_cache"
            )
    except (BenchmarkError, TimeoutError, httpx.HTTPError) as exc:
        report["failure"] = "benchmark_incomplete; check service/session/dataset and rerun"
        report["failure_type"] = type(exc).__name__
    finally:
        stop.set()
        await monitor
        report["memory"] = memory
        report["duration_s"] = time.perf_counter() - benchmark_started
        report["completed_cells"] = len(cells)
        output.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(
            output.write_text, json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report


def main() -> None:
    """Отримує секрет сесії без аргументів командного рядка чи виводу."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", default=DEFAULT_ORIGIN)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--api-pid", type=int)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--local-mailpit-login", action="store_true")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    token = (
        None
        if args.local_mailpit_login
        else (os.environ.pop(SESSION_ENV, None) or getpass.getpass("Чинна cookie varta_session (ввід прихований): "))
    )
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        if token is None:
            try:
                token = runner.run(local_session(args.origin))
            except (BenchmarkError, httpx.HTTPError, TimeoutError):
                print("Локальний вхід не виконано; перевірте API, Mailpit і налаштування")
                raise SystemExit(1) from None
        report = runner.run(
            run_benchmark(
                args.origin,
                token,
                BenchmarkOptions(samples=args.samples, api_pid=args.api_pid),
                output=args.output,
                progress=(lambda event: print(json.dumps(event), flush=True)) if args.progress else None,
            )
        )
    print(json.dumps({"complete": report["complete"], "api5_decision": report.get("api5_decision")}))
    if not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
