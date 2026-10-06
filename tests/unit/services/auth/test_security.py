from datetime import UTC, datetime, timedelta

import pytest

from varta.core.exceptions import ApiError
from varta.services.auth.security import AuthSecurity

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def test_csrf_when_bound_to_browser_then_wrong_binding_and_expiry_rejected():
    security = AuthSecurity(b"synthetic-auth-secret-at-least-32-bytes")
    token = security.csrf("browser-a", NOW, 600)

    security.check_csrf(token, "browser-a", NOW)
    for binding, time in [("browser-b", NOW), ("browser-a", NOW + timedelta(seconds=601))]:
        with pytest.raises(ApiError, match="Перевір"):
            security.check_csrf(token, binding, time)


@pytest.mark.parametrize("token", ["", "broken", "1.bad", "0." + "0" * 64, "9" * 400])
def test_csrf_when_malformed_then_safe_error(token):
    with pytest.raises(ApiError):
        AuthSecurity(b"x" * 32).check_csrf(token, "browser", NOW)


def test_digest_when_same_value_in_different_context_then_hashes_differ():
    security = AuthSecurity(b"x" * 32)

    assert security.digest("otp", "123456") != security.digest("session", "123456")
    assert security.digest("otp", "challenge-a", "123456") != security.digest("otp", "challenge-b", "123456")
