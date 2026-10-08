import base64
import binascii
import hashlib
import hmac
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from varta.core.exceptions import ApiError
from varta.repository.models import CursorKey, Record


class _CursorPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1]
    dataset_id: str = Field(min_length=1, max_length=256)
    sort: str = Field(min_length=1, max_length=64)
    score_revision: str | None = Field(default=None, max_length=256)
    filters_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    key: list[str | None] = Field(min_length=1, max_length=8)


def invalid_cursor() -> ApiError:
    """Повертає безпечну помилку без вмісту курсора чи підпису."""
    return ApiError(422, "invalid_cursor", "Курсор недійсний; почніть вибірку з першої сторінки")


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode(value: str) -> bytes:
    decoded = base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
    if _encode(decoded) != value:
        raise ValueError("Неканонічне кодування")
    return decoded


class HmacCursorCodec:
    """Захищає курсори окремим серверним ключем HMAC-SHA256."""

    def __init__(self, secret: bytes) -> None:
        if len(secret) < 32:
            raise ValueError("Ключ підпису курсорів має містити щонайменше 32 байти")
        self._secret = secret

    def encode(
        self, dataset_id: str, sort: str, filters: Record, key: CursorKey, *, score_revision: str | None = None
    ) -> str:
        payload = _CursorPayload(
            version=1,
            dataset_id=dataset_id,
            score_revision=score_revision,
            sort=sort,
            filters_sha256=hashlib.sha256(_canonical(filters)).hexdigest(),
            key=list(key),
        )
        body = _canonical(payload.model_dump())
        signature = hmac.digest(self._secret, b"varta:cursor:v1\0" + body, "sha256")
        token = _encode(body) + "." + _encode(signature)
        if len(token) > 4096:
            raise invalid_cursor()
        return token

    def decode(
        self, token: str, dataset_id: str, sort: str, filters: Record, *, score_revision: str | None = None
    ) -> CursorKey:
        if not 1 <= len(token) <= 4096:
            raise invalid_cursor()
        try:
            body_encoded, signature_encoded = token.split(".")
            body, signature = _decode(body_encoded), _decode(signature_encoded)
            expected = hmac.digest(self._secret, b"varta:cursor:v1\0" + body, "sha256")
            if not hmac.compare_digest(signature, expected):
                raise ValueError("Невірний підпис")
            payload = _CursorPayload.model_validate_json(body)
        except (ValueError, binascii.Error, ValidationError):
            raise invalid_cursor() from None
        if payload.sort != sort or payload.filters_sha256 != hashlib.sha256(_canonical(filters)).hexdigest():
            raise invalid_cursor()
        # Оновлення балів на місці змінює порядок за незмінного dataset_id, тож курсор прив'язано й до версії
        if payload.dataset_id != dataset_id or payload.score_revision != score_revision:
            raise ApiError(409, "dataset_changed", "Дані оновлено; почніть вибірку з першої сторінки")
        return tuple(payload.key)
