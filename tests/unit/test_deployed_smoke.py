import json

import httpx
import pytest
from tools.deployed_smoke import SmokeOptions, run_smoke, scan_ports

_SECURITY_HEADERS = {
    "content-security-policy": "default-src 'self'",
    "strict-transport-security": "max-age=31536000",
    "x-content-type-options": "nosniff",
    "referrer-policy": "strict-origin-when-cross-origin",
    "permissions-policy": "camera=()",
}
_SPA = b'<html><div id="root"></div><script type="module" src="/assets/app.js"></script></html>'


def _release(overrides: dict[str, httpx.Response] | None = None) -> httpx.MockTransport:
    """Імітує коректний реліз; overrides підміняють окремі шляхи для негативних сценаріїв."""
    routes = {
        "/": httpx.Response(200, headers=_SECURITY_HEADERS, content=_SPA),
        "/healthz": httpx.Response(200, json={"status": "ok"}),
        "/readyz": httpx.Response(200, json={"status": "ok"}),
        "/tenders/abc": httpx.Response(200, headers=_SECURITY_HEADERS, content=_SPA),
        "/docs": httpx.Response(200, content=_SPA),
        "/openapi.json": httpx.Response(200, content=_SPA),
        "/assets/app.js": httpx.Response(200, content=b"console.log('ok')"),
        "/api/v1/auth/csrf": httpx.Response(
            200,
            headers=[
                ("cache-control", "no-store"),
                ("set-cookie", "varta_browser=x; HttpOnly; Secure; SameSite=lax; Path=/"),
            ],
            json={"csrf_token": "t"},
        ),
        "/api/v1/me": httpx.Response(401, json={"code": "unauthorized"}),
        "/api/v1/missing": httpx.Response(404, json={"code": "not_found"}),
    }
    routes.update(overrides or {})

    def handler(request: httpx.Request) -> httpx.Response:
        return routes.get(request.url.path, httpx.Response(404, json={"code": "not_found"}))

    return httpx.MockTransport(handler)


def _failed(report: dict[str, object]) -> set[str]:
    checks = report["checks"]
    assert isinstance(checks, list)
    return {row["name"] for row in checks if not row["ok"]}


def test_run_smoke_when_release_correct_then_all_checks_pass() -> None:
    report = run_smoke(SmokeOptions(base_url="https://varta.example.test"), transport=_release())

    assert report["status"] == "pass"
    assert _failed(report) == set()


def test_run_smoke_when_readyz_unavailable_then_fail_unless_allowed() -> None:
    transport = _release({"/readyz": httpx.Response(503, json={"code": "dataset_unavailable"})})

    strict = run_smoke(SmokeOptions(base_url="https://varta.example.test"), transport=transport)
    relaxed = run_smoke(SmokeOptions(base_url="https://varta.example.test", allow_unready=True), transport=transport)

    assert _failed(strict) == {"readyz"}
    assert relaxed["status"] == "pass"


def test_run_smoke_when_deep_link_returns_404_then_fail() -> None:
    transport = _release({"/tenders/abc": httpx.Response(404, json={"code": "not_found"})})

    assert "deep_link_fallback" in _failed(run_smoke(SmokeOptions(base_url="https://v.test"), transport=transport))


@pytest.mark.parametrize("missing", sorted(_SECURITY_HEADERS))
def test_run_smoke_when_security_header_missing_then_fail(missing: str) -> None:
    headers = {key: value for key, value in _SECURITY_HEADERS.items() if key != missing}
    transport = _release({"/": httpx.Response(200, headers=headers, content=_SPA)})

    assert "security_headers" in _failed(run_smoke(SmokeOptions(base_url="https://v.test"), transport=transport))


def test_run_smoke_when_server_header_leaks_then_fail() -> None:
    headers = {**_SECURITY_HEADERS, "server": "Caddy"}
    transport = _release({"/": httpx.Response(200, headers=headers, content=_SPA)})

    assert "security_headers" in _failed(run_smoke(SmokeOptions(base_url="https://v.test"), transport=transport))


@pytest.mark.parametrize("path", ["/docs", "/openapi.json"])
def test_run_smoke_when_api_docs_exposed_then_fail(path: str) -> None:
    transport = _release({path: httpx.Response(200, content=b'<div id="swagger-ui"></div> openapi')})

    assert "api_docs_hidden" in _failed(run_smoke(SmokeOptions(base_url="https://v.test"), transport=transport))


def test_run_smoke_when_session_cookie_not_httponly_then_fail() -> None:
    cookie = httpx.Response(
        200, headers=[("cache-control", "no-store"), ("set-cookie", "varta_browser=x; Secure; Path=/")], json={}
    )

    transport = _release({"/api/v1/auth/csrf": cookie})

    assert "auth_cookie_flags" in _failed(run_smoke(SmokeOptions(base_url="https://v.test"), transport=transport))


def test_run_smoke_when_private_endpoint_open_without_session_then_fail() -> None:
    transport = _release({"/api/v1/me": httpx.Response(200, json={"id": "x"})})

    assert "private_requires_session" in _failed(
        run_smoke(SmokeOptions(base_url="https://v.test"), transport=transport)
    )


def test_run_smoke_when_bundle_contains_secret_marker_then_fail_without_value() -> None:
    leaked = httpx.Response(200, content=b"x AUTH_SECRET=abc123 y")
    transport = _release({"/assets/app.js": leaked})

    report = run_smoke(SmokeOptions(base_url="https://v.test"), transport=transport)

    assert "bundle_has_no_secrets" in _failed(report)
    assert "abc123" not in json.dumps(report)


def test_run_smoke_when_plain_http_url_then_redirect_check_skipped_for_loopback() -> None:
    report = run_smoke(SmokeOptions(base_url="http://127.0.0.1:8081", allow_unready=True), transport=_release())

    checks = {row["name"]: row for row in report["checks"]}
    assert checks["https_redirect"]["skipped"] is True


def test_run_smoke_when_redirect_checked_and_http_served_then_fail() -> None:
    options = SmokeOptions(base_url="https://v.test", check_redirect=True)

    assert "https_redirect" in _failed(run_smoke(options, transport=_release()))


def test_scan_ports_when_connect_succeeds_then_port_reported_open() -> None:
    result = scan_ports("203.0.113.1", (80, 5432), connect=lambda host, port: port == 5432)

    assert result == [5432]


def test_run_smoke_when_cloudflare_server_header_then_pass() -> None:
    headers = {**_SECURITY_HEADERS, "server": "cloudflare"}
    transport = _release({"/": httpx.Response(200, headers=headers, content=_SPA)})

    assert "security_headers" not in _failed(run_smoke(SmokeOptions(base_url="https://v.test"), transport=transport))


def test_run_smoke_when_secret_value_in_bundle_then_fail_without_value() -> None:
    value = "s3cr3t-value-0123456789"
    transport = _release({"/assets/app.js": httpx.Response(200, content=f"x={value};".encode())})
    options = SmokeOptions(base_url="https://v.test", secret_values={"VITE_KEY": value})

    report = run_smoke(options, transport=transport)

    assert "bundle_has_no_secrets" in _failed(report)
    assert value not in json.dumps(report)


def test_run_smoke_when_unknown_api_path_served_html_then_fail() -> None:
    transport = _release({"/api/v1/missing": httpx.Response(200, content=_SPA)})

    assert "api_unknown_path" in _failed(run_smoke(SmokeOptions(base_url="https://v.test"), transport=transport))


def test_run_smoke_when_http_redirects_to_https_then_redirect_check_passes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.scheme == "http":
            return httpx.Response(301, headers={"location": "https://v.test/"})
        return _release().handle_request(request)

    options = SmokeOptions(base_url="https://v.test", check_redirect=True)

    assert "https_redirect" not in _failed(run_smoke(options, transport=httpx.MockTransport(handler)))
