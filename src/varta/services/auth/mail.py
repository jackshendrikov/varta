import asyncio
import smtplib
import ssl
from email.message import EmailMessage
from functools import cache
from importlib.resources import files
from typing import Final

from varta.core.config import AuthSettings
from varta.services.auth.mail_template import LOGO_CID, render_login_html

_SUBJECT: Final = "Код входу до Varta"


@cache
def _logo_png() -> bytes:
    """Читає логотип із ресурсів пакета один раз: файл незмінний між запусками."""
    return files("varta.services.auth").joinpath("assets", "varta-mark.png").read_bytes()


def build_login_message(sender: str, email: str, code: str, ttl_s: int) -> EmailMessage:
    """Лист із кодом: текст лишається запасною частиною, HTML несе логотип як вбудоване зображення."""
    minutes = max(ttl_s // 60, 1)
    message = EmailMessage()
    message["From"] = sender
    message["To"] = email
    message["Subject"] = _SUBJECT
    message["Auto-Submitted"] = "auto-generated"
    # Рядок із кодом читають приймальні тести й засоби перевірки, тому формат тексту не змінюється
    message.set_content(f"Ваш код входу: {code}\nКод діє {minutes} хв. Якщо ви не запитували його, ігноруйте лист.")
    message.add_alternative(render_login_html(code, minutes), subtype="html")
    html_part = message.get_body(("html",))
    assert html_part is not None  # частину щойно додано
    html_part.add_related(
        _logo_png(), "image", "png", cid=f"<{LOGO_CID}>", disposition="inline", filename="varta-mark.png"
    )
    return message


class SmtpOtpMailer:
    """Виконує обмежене за часом SMTP-надсилання поза циклом HTTP-запитів."""

    def __init__(self, settings: AuthSettings) -> None:
        self._settings = settings

    async def send(self, email: str, code: str, ttl_s: int) -> None:
        await asyncio.to_thread(self._send, email, code, ttl_s)

    def _send(self, email: str, code: str, ttl_s: int) -> None:
        settings = self._settings
        message = build_login_message(settings.smtp_sender, email, code, ttl_s)
        client: smtplib.SMTP
        if settings.smtp_security == "tls":
            client = smtplib.SMTP_SSL(
                settings.smtp_host,
                settings.smtp_port,
                timeout=settings.smtp_timeout_s,
                context=ssl.create_default_context(),
            )
        else:
            client = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=settings.smtp_timeout_s)
        with client:
            if settings.smtp_security == "starttls":
                client.starttls(context=ssl.create_default_context())
            if settings.smtp_username and settings.smtp_password:
                client.login(settings.smtp_username, settings.smtp_password.get_secret_value())
            client.send_message(message)
