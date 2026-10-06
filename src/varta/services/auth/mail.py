import asyncio
import smtplib
import ssl
from email.message import EmailMessage

from varta.core.config import AuthSettings


class SmtpOtpMailer:
    """Виконує обмежене за часом SMTP-надсилання поза циклом HTTP-запитів."""

    def __init__(self, settings: AuthSettings) -> None:
        self._settings = settings

    async def send(self, email: str, code: str, ttl_s: int) -> None:
        await asyncio.to_thread(self._send, email, code, ttl_s)

    def _send(self, email: str, code: str, ttl_s: int) -> None:
        settings = self._settings
        message = EmailMessage()
        message["From"] = settings.smtp_sender
        message["To"] = email
        message["Subject"] = "Код входу до Varta"
        message.set_content(
            f"Ваш код входу: {code}\nКод діє {ttl_s // 60} хв. Якщо ви не запитували його, ігноруйте лист."
        )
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
