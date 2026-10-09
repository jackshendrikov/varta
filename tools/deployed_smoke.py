import argparse
import json
import re
import socket
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import httpx

REPORT_PATH: Final[str] = "reports/metrics/deployed_smoke.json"
REQUIRED_HEADERS: Final[tuple[str, ...]] = (
    "content-security-policy",
    "strict-transport-security",
    "x-content-type-options",
    "referrer-policy",
    "permissions-policy",
)
HIDDEN_PATHS: Final[tuple[str, ...]] = (
    "/docs",
    "/openapi.json",
    "/api/v1/docs",
    "/api/v1/openapi.json",
    "/adminer",
    "/mailpit",
)
EXPOSURE_MARKERS: Final[tuple[str, ...]] = ("swagger", '"openapi"', "adminer", "mailpit")
SECRET_MARKERS: Final[tuple[str, ...]] = (
    "AUTH_SECRET",
    "API_CURSOR_SECRET",
    "POSTGRES_PASSWORD",
    "AUTH_SMTP_PASSWORD",
    "TUNNEL_TOKEN",
    "BEGIN PRIVATE KEY",
)
ORIGIN_SERVER_MARKERS: Final[tuple[str, ...]] = ("caddy", "uvicorn", "nginx", "python")
EXTERNAL_PORTS: Final[tuple[int, ...]] = (80, 443, 5432, 8000, 8080)
_ASSET_PATTERN: Final[re.Pattern[str]] = re.compile(r"""(?:src|href)=["'](/assets/[^"']+)["']""")


@dataclass(slots=True, frozen=True)
class SmokeOptions:
    base_url: str
    allow_unready: bool = False
    check_redirect: bool = False
    secret_values: Mapping[str, str] = field(default_factory=dict)
    deep_link: str = "/tenders/abc"
    timeout_s: float = 10.0


def _check(name: str, ok: bool, detail: str, *, skipped: bool = False) -> dict[str, object]:
    return {"name": name, "ok": ok, "skipped": skipped, "detail": detail}


def _is_json(response: httpx.Response) -> bool:
    return "json" in response.headers.get("content-type", "")


def _healthz(client: httpx.Client) -> dict[str, object]:
    response = client.get("/healthz")
    return _check("healthz", response.status_code == 200, f"status {response.status_code}")


def _readyz(client: httpx.Client, options: SmokeOptions) -> dict[str, object]:
    response = client.get("/readyz")
    accepted = {200, 503} if options.allow_unready else {200}
    return _check("readyz", response.status_code in accepted, f"status {response.status_code}")


def _https_redirect(options: SmokeOptions, transport: httpx.BaseTransport | None) -> dict[str, object]:
    parts = urlsplit(options.base_url)
    if parts.scheme != "https" or not options.check_redirect:
        return _check("https_redirect", True, "пропущено: перевірка вимкнена або URL не https", skipped=True)
    with httpx.Client(transport=transport, follow_redirects=False, timeout=options.timeout_s) as client:
        response = client.get(f"http://{parts.netloc}/")
    location = response.headers.get("location", "")
    ok = response.status_code in {301, 302, 307, 308} and location.startswith("https://")
    return _check("https_redirect", ok, f"status {response.status_code}")


def _security_headers(client: httpx.Client) -> dict[str, object]:
    headers = client.get("/").headers
    missing = [f"немає {name}" for name in REQUIRED_HEADERS if name not in headers]
    server = headers.get("server", "").lower()
    leaked = ["server розкриває origin"] if any(marker in server for marker in ORIGIN_SERVER_MARKERS) else []
    problems = [*missing, *leaked]
    return _check("security_headers", not problems, "; ".join(problems) or "усі заголовки на місці")


def _deep_link(client: httpx.Client, options: SmokeOptions) -> dict[str, object]:
    response = client.get(options.deep_link)
    ok = response.status_code == 200 and 'id="root"' in response.text
    return _check("deep_link_fallback", ok, f"status {response.status_code}")


def _api_docs_hidden(client: httpx.Client) -> dict[str, object]:
    exposed = [
        path for path in HIDDEN_PATHS if any(marker in client.get(path).text.lower() for marker in EXPOSURE_MARKERS)
    ]
    return _check("api_docs_hidden", not exposed, ", ".join(exposed) or "службові маршрути не віддаються")


def _auth_cookie_flags(client: httpx.Client, options: SmokeOptions) -> dict[str, object]:
    response = client.get("/api/v1/auth/csrf")
    cookies = response.headers.get_list("set-cookie")
    secure_required = urlsplit(options.base_url).scheme == "https"
    problems: list[str] = []
    if response.status_code != 200:
        problems.append(f"status {response.status_code}")
    if response.headers.get("cache-control") != "no-store":
        problems.append("немає Cache-Control: no-store")
    if not cookies:
        problems.append("немає Set-Cookie")
    for cookie in cookies:
        lowered = cookie.lower()
        if "httponly" not in lowered:
            problems.append("cookie без HttpOnly")
        if "samesite=lax" not in lowered:
            problems.append("cookie без SameSite=Lax")
        if secure_required and "secure" not in lowered:
            problems.append("cookie без Secure")
    return _check("auth_cookie_flags", not problems, "; ".join(problems) or "прапорці cookie коректні")


def _private_requires_session(client: httpx.Client) -> dict[str, object]:
    response = client.get("/api/v1/me")
    return _check("private_requires_session", response.status_code == 401, f"status {response.status_code}")


def _unknown_api_path(client: httpx.Client) -> dict[str, object]:
    response = client.get("/api/v1/missing")
    ok = response.status_code == 404 and _is_json(response)
    return _check("api_unknown_path", ok, f"status {response.status_code}")


def _bundle_secrets(client: httpx.Client, options: SmokeOptions) -> dict[str, object]:
    assets = _ASSET_PATTERN.findall(client.get("/").text)
    bodies = [client.get(asset).text for asset in assets]
    # Назви перевіряються завжди; значення секретів (VITE_* підставляються літералом) лише якщо їх передано
    found = {marker for body in bodies for marker in SECRET_MARKERS if marker in body}
    found |= {name for name, value in options.secret_values.items() if any(value in body for body in bodies)}
    found = sorted(found)
    detail = f"маркери: {', '.join(found)}" if found else f"перевірено файлів: {len(assets)}"
    return _check("bundle_has_no_secrets", not found, detail)


def run_smoke(options: SmokeOptions, transport: httpx.BaseTransport | None = None) -> dict[str, object]:
    """Виконує перевірки проти одного origin; звіт не містить тіл відповідей і значень cookie."""
    with httpx.Client(
        base_url=options.base_url, transport=transport, follow_redirects=False, timeout=options.timeout_s
    ) as client:
        checks = [
            _healthz(client),
            _readyz(client, options),
            _https_redirect(options, transport),
            _security_headers(client),
            _deep_link(client, options),
            _api_docs_hidden(client),
            _auth_cookie_flags(client, options),
            _private_requires_session(client),
            _unknown_api_path(client),
            _bundle_secrets(client, options),
        ]
    failed = [row["name"] for row in checks if not row["ok"]]
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": urlsplit(options.base_url).hostname,
        "status": "fail" if failed else "pass",
        "failed": failed,
        "checks": checks,
    }


def _tcp_connect(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=3):
            return True
    except OSError:
        return False


def scan_ports(
    host: str, ports: Sequence[int] = EXTERNAL_PORTS, connect: Callable[[str, int], bool] = _tcp_connect
) -> list[int]:
    """Повертає порти, що приймають з'єднання ззовні; для релізу очікується порожній список."""
    return [port for port in ports if connect(host, port)]


def _secret_values(env_file: Path) -> dict[str, str]:
    """Читає з env-файлу значення секретів; короткі значення пропускаються, щоб не ловити випадкові збіги."""
    values: dict[str, str] = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if any(word in name for word in ("SECRET", "PASSWORD", "TOKEN")) and len(value.strip()) >= 12:
            values[name.strip()] = value.strip()
    return values


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-перевірка розгорнутого релізу")
    parser.add_argument("base_url")
    parser.add_argument("--allow-unready", action="store_true", help="допустити 503 на /readyz (БД без даних)")
    parser.add_argument("--check-redirect", action="store_true", help="перевірити перенаправлення http -> https")
    parser.add_argument("--vm-ip", help="зовнішній IP VM: перевірити, що службові порти закриті")
    parser.add_argument("--env-file", help="файл змінних: значення секретів шукаються в JS-бандлі")
    parser.add_argument("--output", default=REPORT_PATH)
    args = parser.parse_args(argv)

    secrets = _secret_values(Path(args.env_file)) if args.env_file else {}
    report = run_smoke(SmokeOptions(args.base_url, args.allow_unready, args.check_redirect, secrets))
    if args.vm_ip:
        open_ports = scan_ports(args.vm_ip)
        report["open_ports"] = open_ports
        if open_ports:
            report["status"] = "fail"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    checks = report["checks"]
    assert isinstance(checks, list)
    for row in checks:
        print(f"{'OK  ' if row['ok'] else 'FAIL'} {row['name']}: {row['detail']}")
    print(f"status: {report['status']}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
