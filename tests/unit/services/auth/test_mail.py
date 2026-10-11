from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pydantic import SecretStr
from structlog.testing import capture_logs

from varta.core.config import AuthSettings
from varta.services.auth.mail import SmtpOtpMailer, build_login_message
from varta.services.auth.service import AuthDelivery


@pytest.mark.parametrize("security", ["plain", "starttls", "tls"])
async def test_smtp_when_configured_then_transport_and_timeout_used(monkeypatch, security):
    client = MagicMock()
    client.__enter__.return_value = client
    constructor = MagicMock(return_value=client)
    monkeypatch.setattr(
        "varta.services.auth.mail.smtplib.SMTP_SSL" if security == "tls" else "varta.services.auth.mail.smtplib.SMTP",
        constructor,
    )
    settings = AuthSettings(
        _env_file=None,
        smtp_security=security,
        smtp_username="synthetic",
        smtp_password=SecretStr("synthetic"),
        smtp_timeout_s=2,
    )

    await SmtpOtpMailer(settings).send("synthetic@example.test", "012345", 600)

    assert constructor.call_args.kwargs["timeout"] == 2
    assert client.starttls.called == (security == "starttls")
    assert client.login.called
    message = client.send_message.call_args.args[0]
    assert message["To"] == "synthetic@example.test" and "012345" in message.get_body(("plain",)).get_content()


def _message(code: str = "012345", ttl_s: int = 600):
    return build_login_message("noreply@example.test", "synthetic@example.test", code, ttl_s)


def test_message_when_built_then_plain_text_keeps_parsable_code_line():
    # Arrange / Act
    text = _message().get_body(("plain",)).get_content()

    # Assert
    assert text.startswith("Ваш код входу: 012345\n")
    assert "Код діє 10 хв." in text


def test_message_when_built_then_html_alternative_has_code_ttl_language_and_inline_logo():
    # Arrange / Act
    message = _message()
    html = message.get_body(("html",)).get_content()

    # Assert
    assert 'lang="uk"' in html
    assert "012345" in html and "10 хв" in html
    assert 'src="cid:varta-mark"' in html and 'alt="Varta"' in html
    images = [part for part in message.walk() if part.get_content_type() == "image/png"]
    assert len(images) == 1
    assert images[0]["Content-ID"] == "<varta-mark>"
    assert images[0].get_content().startswith(b"\x89PNG\r\n\x1a\n")


def test_message_when_built_then_marked_as_automatic_and_subject_unchanged():
    # Arrange / Act
    message = _message()

    # Assert
    assert message["Auto-Submitted"] == "auto-generated"
    assert message["Subject"] == "Код входу до Varta"


def test_message_when_code_contains_markup_then_html_escapes_it():
    # Arrange / Act
    html = _message(code="<b>1</b>").get_body(("html",)).get_content()

    # Assert
    assert "<b>1</b>" not in html
    assert "&lt;b&gt;1&lt;/b&gt;" in html


def test_message_when_ttl_not_whole_minutes_then_rounded_down_but_at_least_one_minute():
    # Arrange / Act
    short = _message(ttl_s=30).get_body(("plain",)).get_content()

    # Assert
    assert "Код діє 1 хв." in short


async def test_delivery_when_smtp_fails_then_code_inactive_and_logs_redacted():
    class Repository:
        activated = False

        async def delivered(self, identifier):
            self.activated = True

    class Mailer:
        async def send(self, email, code, ttl_s):
            raise TimeoutError("private-email@example.test 123456 secret")

    repository = Repository()
    with capture_logs() as logs:
        await AuthDelivery(repository, Mailer()).deliver(uuid4(), "private-email@example.test", "123456", 600)

    assert not repository.activated
    assert logs == [{"event": "auth_delivery_failed", "error_type": "TimeoutError", "log_level": "warning"}]
