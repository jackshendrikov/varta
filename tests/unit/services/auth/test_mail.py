from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pydantic import SecretStr
from structlog.testing import capture_logs

from varta.core.config import AuthSettings
from varta.services.auth.mail import SmtpOtpMailer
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
    assert message["To"] == "synthetic@example.test" and "012345" in message.get_content()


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
