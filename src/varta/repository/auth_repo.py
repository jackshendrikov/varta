import hmac
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from uuid import UUID, uuid4

from psycopg import AsyncConnection, Error
from psycopg_pool import PoolClosed, PoolTimeout, TooManyRequests

from varta.core.config import AuthSettings
from varta.core.exceptions import ApiError
from varta.repository.health import DatabasePool
from varta.services.auth.models import AuthUser, Challenge
from varta.services.auth.security import AuthSecurity

type AuthConnection = AsyncConnection[tuple[object, ...]]


def _user(row: tuple[object, ...]) -> AuthUser:
    assert isinstance(row[0], UUID) and isinstance(row[1], str)
    assert isinstance(row[2], bool) and isinstance(row[3], int)
    return AuthUser(row[0], row[1], row[2], row[3])


async def _now(connection: AuthConnection) -> datetime:
    row = await (await connection.execute("SELECT clock_timestamp()")).fetchone()
    assert row is not None and isinstance(row[0], datetime)
    return row[0]


class PostgresAuthRepository:
    """Виконує атомарні записи входу та ізолює ліміти між web-процесами."""

    def __init__(self, pool: DatabasePool, settings: AuthSettings, security: AuthSecurity) -> None:
        self._pool = pool
        self._settings = settings
        self._security = security

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[AuthConnection]:
        try:
            async with self._pool.connection() as connection, connection.transaction():
                yield connection
        except (Error, PoolClosed, PoolTimeout, TooManyRequests) as exc:
            raise ApiError(503, "database_unavailable", "Сховище тимчасово недоступне") from exc

    async def _reserve(self, connection: AuthConnection, key: str, limit: int, *, cooldown: int = 0) -> int:
        """Блокує лише ключ ліміту й повертає час очікування без відкату невдалих спроб."""
        await connection.execute(
            "INSERT INTO auth_rate_limit (key, window_started, last_attempt, attempts) "
            "VALUES (%s,clock_timestamp(),clock_timestamp() - %s * interval '1 second',0) ON CONFLICT DO NOTHING",
            (key, cooldown),
        )
        row = await (
            await connection.execute(
                "SELECT window_started,last_attempt,attempts FROM auth_rate_limit WHERE key=%s FOR UPDATE", (key,)
            )
        ).fetchone()
        assert row is not None and isinstance(row[0], datetime) and isinstance(row[1], datetime)
        assert isinstance(row[2], int)
        started, last, attempts = row[0], row[1], row[2]
        now = await _now(connection)
        if now >= started + timedelta(seconds=self._settings.rate_window_s):
            started, attempts = now, 0
        retry = max(0, math.ceil((last + timedelta(seconds=cooldown) - now).total_seconds()))
        if attempts >= limit:
            retry = max(
                retry, math.ceil((started + timedelta(seconds=self._settings.rate_window_s) - now).total_seconds())
            )
        if not retry:
            await connection.execute(
                "UPDATE auth_rate_limit SET window_started=%s,last_attempt=%s,attempts=%s WHERE key=%s",
                (started, now, attempts + 1, key),
            )
        return retry

    async def start(self, email: str, ip: str, browser: str, code: str) -> tuple[Challenge, bool, int]:
        """Серіалізує повтори адреси та відкликає старі коди до надсилання нового."""
        settings, security = self._settings, self._security
        identifier = uuid4()
        permitted = email in settings.allowed_emails
        async with self._transaction() as connection:
            email_key = security.digest("email", email)
            # Порядок блокувань однаковий для всіх запитів: IP, потім адреса.
            retry = await self._reserve(connection, security.digest("start-ip", ip), settings.start_ip_limit)
            if not retry:
                retry = await self._reserve(
                    connection, email_key, settings.start_email_limit, cooldown=settings.resend_s
                )
            now = await _now(connection)
            expires = now + timedelta(seconds=settings.otp_ttl_s)
            if not retry:
                await connection.execute(
                    "UPDATE auth_challenge SET consumed_at=%s WHERE email_key=%s AND consumed_at IS NULL",
                    (now, email_key),
                )
                await connection.execute(
                    "INSERT INTO auth_challenge (id,email_key,email,code_hash,browser_hash,expires_at) "
                    "VALUES (%s,%s,%s,%s,%s,%s)",
                    (
                        identifier,
                        email_key,
                        email if permitted else None,
                        security.digest("otp", str(identifier), code),
                        security.digest("browser", browser),
                        expires,
                    ),
                )
        return Challenge(identifier, expires, settings.resend_s), permitted and not retry, retry

    async def delivered(self, identifier: UUID) -> None:
        async with self._transaction() as connection:
            await connection.execute(
                "UPDATE auth_challenge SET delivered=true WHERE id=%s AND consumed_at IS NULL AND expires_at>now()",
                (identifier,),
            )

    async def verify(
        self, identifier: UUID, code: str, browser: str, ip: str, token: str, old_token: str | None
    ) -> tuple[AuthUser | None, int]:
        """Споживає код під блокуванням рядка й створює сесію в тій самій транзакції."""
        security, settings = self._security, self._settings
        user = None
        async with self._transaction() as connection:
            retry = await self._reserve(connection, security.digest("verify-ip", ip), settings.verify_ip_limit)
            if not retry:
                row = await (
                    await connection.execute(
                        "SELECT email,code_hash,browser_hash,expires_at,attempts,delivered,consumed_at "
                        "FROM auth_challenge WHERE id=%s FOR UPDATE",
                        (identifier,),
                    )
                ).fetchone()
                if row is not None:
                    now = await _now(connection)
                    email, code_hash, browser_hash, expires, attempts, delivered, consumed = row
                    assert isinstance(expires, datetime) and isinstance(attempts, int)
                    assert isinstance(code_hash, str) and isinstance(browser_hash, str)
                    eligible = consumed is None and expires > now and attempts < settings.otp_attempts
                    if eligible:
                        await connection.execute(
                            "UPDATE auth_challenge SET attempts=attempts+1 WHERE id=%s", (identifier,)
                        )
                    valid = (
                        eligible
                        and delivered
                        and isinstance(email, str)
                        and email in settings.allowed_emails
                        and hmac.compare_digest(code_hash, security.digest("otp", str(identifier), code))
                        and hmac.compare_digest(browser_hash, security.digest("browser", browser))
                    )
                    if valid:
                        await connection.execute(
                            "UPDATE auth_challenge SET consumed_at=%s WHERE id=%s", (now, identifier)
                        )
                        user = await self._create_session(connection, str(email), token, old_token, now)
        return user, retry

    async def _create_session(
        self, connection: AuthConnection, email: str, token: str, old_token: str | None, now: datetime
    ) -> AuthUser:
        row = await (
            await connection.execute(
                "INSERT INTO app_user (id,email) VALUES (%s,%s) ON CONFLICT (email) "
                "DO UPDATE SET email=EXCLUDED.email RETURNING id",
                (uuid4(), email),
            )
        ).fetchone()
        assert row is not None and isinstance(row[0], UUID)
        user_id = row[0]
        await connection.execute("INSERT INTO user_preference (user_id) VALUES (%s) ON CONFLICT DO NOTHING", (user_id,))
        if old_token:
            await connection.execute(
                "UPDATE auth_session SET revoked_at=%s WHERE token_hash=%s AND revoked_at IS NULL",
                (now, self._security.digest("session", old_token)),
            )
        await connection.execute(
            "INSERT INTO auth_session (token_hash,user_id,expires_at) VALUES (%s,%s,%s)",
            (self._security.digest("session", token), user_id, now + timedelta(seconds=self._settings.session_ttl_s)),
        )
        profile = await (
            await connection.execute(
                "SELECT u.id,u.email,p.onboarding_completed,p.revision FROM app_user u "
                "JOIN user_preference p ON p.user_id=u.id WHERE u.id=%s",
                (user_id,),
            )
        ).fetchone()
        assert profile is not None
        return _user(profile)

    async def session(self, token: str) -> AuthUser | None:
        async with self._transaction() as connection:
            row = await (
                await connection.execute(
                    "SELECT u.id,u.email,p.onboarding_completed,p.revision FROM auth_session s "
                    "JOIN app_user u ON u.id=s.user_id JOIN user_preference p ON p.user_id=u.id "
                    "WHERE s.token_hash=%s AND s.revoked_at IS NULL AND s.expires_at>now()",
                    (self._security.digest("session", token),),
                )
            ).fetchone()
        if row is None or row[1] not in self._settings.allowed_emails:
            return None
        return _user(row)

    async def logout(self, token: str) -> None:
        async with self._transaction() as connection:
            await connection.execute(
                "UPDATE auth_session SET revoked_at=now() WHERE token_hash=%s AND revoked_at IS NULL",
                (self._security.digest("session", token),),
            )

    async def preferences(self, user: AuthUser, onboarding: bool, revision: int) -> AuthUser:
        async with self._transaction() as connection:
            row = await (
                await connection.execute(
                    "UPDATE user_preference SET onboarding_completed=%s,revision=revision+1 "
                    "WHERE user_id=%s AND revision=%s RETURNING revision",
                    (onboarding, user.id, revision),
                )
            ).fetchone()
        if row is None:
            raise ApiError(409, "preferences_conflict", "Налаштування вже змінено; оновіть сторінку")
        assert isinstance(row[0], int)
        return AuthUser(user.id, user.email, onboarding, row[0])
