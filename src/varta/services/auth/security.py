import hashlib
import hmac
import secrets
from datetime import datetime

from varta.core.exceptions import ApiError


class AuthSecurity:
    """Підписує коди та CSRF із розділенням призначень серверного ключа."""

    def __init__(self, secret: bytes) -> None:
        self._secret = secret

    def digest(self, purpose: str, *values: str) -> str:
        payload = "".join(f"{len(value)}:{value}" for value in (purpose, *values))
        return hmac.new(self._secret, payload.encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def token() -> str:
        return secrets.token_urlsafe(32)

    @staticmethod
    def code() -> str:
        return f"{secrets.randbelow(1_000_000):06d}"

    def csrf(self, binding: str, now: datetime, ttl_s: int) -> str:
        expires = str(int(now.timestamp()) + ttl_s)
        return f"{expires}.{self.digest('csrf', binding, expires)}"

    def check_csrf(self, token: str, binding: str, now: datetime) -> None:
        """Відхиляє підроблений, прострочений або прив'язаний до іншого браузера токен."""
        expires, separator, signature = token.partition(".")
        if (
            not separator
            or len(expires) > 12
            or not expires.isascii()
            or not expires.isdecimal()
            or int(expires) <= now.timestamp()
            or not hmac.compare_digest(signature, self.digest("csrf", binding, expires))
        ):
            raise ApiError(403, "csrf_invalid", "Перевірте захист запиту та повторіть спробу")
