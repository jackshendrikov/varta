import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from varta.api.app import create_app
from varta.api.settings import ApiSettings
from varta.core.config import AuthSettings
from varta.core.exceptions import ConfigError


@pytest.mark.parametrize("origin,security", [("http://varta.test", "starttls"), ("https://varta.test", "plain")])
def test_production_when_insecure_auth_configuration_then_rejected(origin, security):
    with pytest.raises(ConfigError):
        create_app(
            ApiSettings(_env_file=None),
            auth_settings=AuthSettings(
                _env_file=None, secret=SecretStr("x" * 32), origin=origin, smtp_security=security
            ),
        )


async def test_auth_when_secret_absent_then_disabled_and_health_available():
    app = create_app(ApiSettings(_env_file=None), auth_settings=AuthSettings(_env_file=None))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="https://varta.test") as client:
        assert (await client.get("/healthz")).status_code == 200
        assert (await client.get("/api/v1/auth/csrf")).status_code == 503
        assert (await client.get("/api/v1/me")).status_code == 401


def test_openapi_when_auth_contract_then_routes_and_cookie_schema_present():
    app = create_app(ApiSettings(_env_file=None), auth_settings=AuthSettings(_env_file=None))
    schema = app.openapi()

    assert set(schema["paths"]) >= {
        "/api/v1/auth/csrf",
        "/api/v1/auth/email/start",
        "/api/v1/auth/email/verify",
        "/api/v1/auth/logout",
        "/api/v1/me",
        "/api/v1/me/preferences",
    }
    assert schema["paths"]["/api/v1/me"]["get"]["security"] == [{"SessionCookie": []}]
