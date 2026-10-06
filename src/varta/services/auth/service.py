import smtplib
from uuid import UUID

import structlog

from varta.core.exceptions import ApiError
from varta.services.auth.models import ChallengeDeliveryRepository, OtpMailer

_log = structlog.get_logger(__name__)


class AuthDelivery:
    """Активує код лише після успішного надсилання, не розкриваючи адресу в логах."""

    def __init__(self, repository: ChallengeDeliveryRepository, mailer: OtpMailer) -> None:
        self._repository = repository
        self._mailer = mailer

    async def deliver(self, identifier: UUID, email: str, code: str, ttl_s: int) -> None:
        try:
            await self._mailer.send(email, code, ttl_s)
            await self._repository.delivered(identifier)
        except (OSError, smtplib.SMTPException, ApiError) as exc:
            _log.warning("auth_delivery_failed", error_type=type(exc).__name__)
