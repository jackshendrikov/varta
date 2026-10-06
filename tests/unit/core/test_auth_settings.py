import pytest
from pydantic import ValidationError

from varta.core.config import AuthSettings


def test_allowlist_when_empty_then_no_registration_enabled():
    assert AuthSettings(_env_file=None).allowed_emails == []


def test_allowlist_when_csv_then_normalized(monkeypatch):
    monkeypatch.setenv("AUTH_ALLOWED_EMAILS", " Analyst@Example.test , analyst@example.test")

    assert AuthSettings(_env_file=None).allowed_emails == ["analyst@example.test"]


@pytest.mark.parametrize("origin", ["*", "https://host/path", "https://user:pass@host", "null"])
def test_origin_when_invalid_then_configuration_rejected(origin):
    with pytest.raises(ValidationError):
        AuthSettings(_env_file=None, origin=origin)


def test_secret_when_short_then_configuration_rejected():
    with pytest.raises(ValidationError):
        AuthSettings(_env_file=None, secret="short")
