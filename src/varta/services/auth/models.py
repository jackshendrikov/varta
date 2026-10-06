from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True, slots=True)
class AuthUser:
    """Передає власника сесії та версію його приватних налаштувань."""

    id: UUID
    email: str
    onboarding_completed: bool
    preferences_revision: int


@dataclass(frozen=True, slots=True)
class Challenge:
    """Описує відповідь входу без розкриття дозволеності адреси."""

    id: UUID
    expires_at: datetime
    retry_after_seconds: int


class OtpMailer(Protocol):
    """Надсилає код через замінний транспорт без журналювання листа."""

    async def send(self, email: str, code: str, ttl_s: int) -> None: ...


class ChallengeDeliveryRepository(Protocol):
    """Активує доставлений код без залежності транспорту від реалізації БД."""

    async def delivered(self, identifier: UUID) -> None: ...
