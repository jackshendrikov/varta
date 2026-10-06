from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import AfterValidator, Field

from varta.core.config import normalize_email
from varta.models.api.common import ApiModel, Instant


class EmailStart(ApiModel):
    """Приймає поштову адресу без SMTP-заголовків і зайвих полів."""

    email: Annotated[str, Field(max_length=254), AfterValidator(normalize_email)]


class EmailVerify(ApiModel):
    """Приймає одноразовий шестизначний код як рядок зі збереженням нулів."""

    challenge_id: UUID
    code: Annotated[str, Field(pattern=r"^[0-9]{6}$", strict=True)]


class ChallengeResponse(ApiModel):
    """Повертає однаковий контракт незалежно від дозволеності адреси."""

    challenge_id: UUID
    expires_at: Instant
    retry_after_seconds: int


class CsrfResponse(ApiModel):
    """Передає браузеру короткоживучий токен захисту записів."""

    csrf_token: str
    expires_at: datetime


class UserIdentity(ApiModel):
    """Передає підтвердженого власника без токена сесії."""

    id: UUID


class VerifyResponse(ApiModel):
    """Підтверджує вхід; секрет сесії передається лише через HttpOnly cookie."""

    user: UserIdentity
    onboarding_completed: bool


class UserProfile(ApiModel):
    """Віддає приватний профіль лише його власнику."""

    id: UUID
    email: str
    onboarding_completed: bool
    preferences_revision: int


class PreferenceUpdate(ApiModel):
    """Змінює onboarding із перевіркою версії налаштувань."""

    onboarding_completed: Annotated[bool, Field(strict=True)]
    expected_revision: Annotated[int, Field(strict=True, ge=0, le=2_147_483_646)]
