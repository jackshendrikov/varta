import asyncio
from collections.abc import Iterator

import pytest
from fastapi import Depends
from httpx import ASGITransport, AsyncClient
from psycopg_pool import AsyncConnectionPool
from pydantic import SecretStr

from tests.integration.test_product_publication import publication_database as publication_database  # noqa: PLC0414
from varta.api.app import create_app
from varta.api.dependencies import require_session
from varta.api.settings import ApiSettings
from varta.core.config import AuthSettings

pytestmark = pytest.mark.integration
ORIGIN = "https://varta.test"


@pytest.fixture(autouse=True)
def connection_timeout(monkeypatch):
    monkeypatch.setenv("PGCONNECT_TIMEOUT", "10")


class MailSink:
    def __init__(self, *, fail=False):
        self.messages = []
        self.fail = fail

    async def send(self, email, code, ttl_s):
        if self.fail:
            raise TimeoutError("synthetic SMTP timeout with private detail")
        self.messages.append((email, code, ttl_s))


@pytest.fixture
def auth_database(publication_database: str) -> Iterator[SecretStr]:
    yield SecretStr(publication_database)


@pytest.fixture
def run_auth(auth_database):
    def run(exercise, *, mailer=None, **limits):
        async def main():
            settings = AuthSettings(
                _env_file=None,
                secret=SecretStr("synthetic-auth-secret-at-least-32-bytes"),
                origin=ORIGIN,
                smtp_security="starttls",
                allowed_emails=["one@example.test", "two@example.test"],
                **limits,
            )
            app = create_app(ApiSettings(_env_file=None), auth_settings=settings)
            app.state.otp_mailer = mailer or MailSink()

            @app.get("/api/v1/private", dependencies=[Depends(require_session)])
            async def private():
                return {"private": True}

            async with AsyncConnectionPool(
                auth_database.get_secret_value(), kwargs={"autocommit": True}, min_size=0, max_size=4
            ) as pool:
                app.state.pool = pool
                async with AsyncClient(transport=ASGITransport(app=app), base_url=ORIGIN) as client:
                    await exercise(client, app.state.otp_mailer, pool, app)

        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(main())

    return run


async def headers(client):
    response = await client.get("/api/v1/auth/csrf")
    assert response.status_code == 200
    return {"Origin": ORIGIN, "X-CSRF-Token": response.json()["csrf_token"]}


async def start(client, email="one@example.test"):
    protection = await headers(client)
    response = await client.post("/api/v1/auth/email/start", json={"email": email}, headers=protection)
    assert response.status_code == 202
    return response.json(), protection


async def login(client, sink, email="one@example.test"):
    challenge, protection = await start(client, email)
    response = await client.post(
        "/api/v1/auth/email/verify",
        json={"challenge_id": challenge["challenge_id"], "code": sink.messages[-1][1]},
        headers=protection,
    )
    assert response.status_code == 200
    return response


def test_login_when_valid_then_private_profile_preferences_and_logout(run_auth):
    async def exercise(client, sink, pool, app):
        assert (await client.get("/api/v1/private")).status_code == 401
        response = await login(client, sink)
        cookie = response.headers["set-cookie"]
        assert "HttpOnly" in cookie and "Secure" in cookie and "SameSite=lax" in cookie
        assert "token" not in response.json()
        assert (await client.get("/api/v1/private")).status_code == 200
        profile = (await client.get("/api/v1/me")).json()
        assert profile["email"] == "one@example.test"
        protection = await headers(client)
        payload = {"onboarding_completed": True, "expected_revision": profile["preferences_revision"]}
        updated = await client.patch("/api/v1/me/preferences", json=payload, headers=protection)
        assert updated.status_code == 200 and updated.json()["onboarding_completed"]
        assert (await client.patch("/api/v1/me/preferences", json=payload, headers=protection)).status_code == 409
        assert (await client.post("/api/v1/auth/logout", headers=protection)).status_code == 204
        assert (await client.get("/api/v1/me")).status_code == 401
        async with pool.connection() as connection:
            assert (
                await (
                    await connection.execute("SELECT count(*) FROM auth_session WHERE revoked_at IS NULL")
                ).fetchone()
            )[0] == 0

    run_auth(exercise)


@pytest.mark.parametrize("email", ["denied@example.test", "one@example.test"])
def test_start_when_new_or_denied_email_then_same_contract_no_account_created(run_auth, email):
    async def exercise(client, sink, pool, app):
        challenge, protection = await start(client, email)
        assert set(challenge) == {"challenge_id", "expires_at", "retry_after_seconds"}
        assert bool(sink.messages) == (email == "one@example.test")
        async with pool.connection() as connection:
            assert (await (await connection.execute("SELECT count(*) FROM app_user")).fetchone())[0] == 0
        if not sink.messages:
            response = await client.post(
                "/api/v1/auth/email/verify",
                json={"challenge_id": challenge["challenge_id"], "code": "123456"},
                headers=protection,
            )
            assert response.status_code == 401

    run_auth(exercise)


def test_verify_when_parallel_then_exactly_one_session_and_replay_denied(run_auth):
    async def exercise(client, sink, pool, app):
        challenge, protection = await start(client)
        payload = {"challenge_id": challenge["challenge_id"], "code": sink.messages[-1][1]}
        responses = await asyncio.gather(
            *[client.post("/api/v1/auth/email/verify", json=payload, headers=protection) for _ in range(2)]
        )
        assert sorted(response.status_code for response in responses) == [200, 401]
        assert (await client.post("/api/v1/auth/email/verify", json=payload, headers=protection)).status_code in {
            401,
            403,
        }
        async with pool.connection() as connection:
            assert (await (await connection.execute("SELECT count(*) FROM auth_session")).fetchone())[0] == 1

    run_auth(exercise)


def test_verify_when_expired_or_attempts_exhausted_then_never_creates_session(run_auth):
    async def exercise(client, sink, pool, app):
        challenge, protection = await start(client)
        payload = {
            "challenge_id": challenge["challenge_id"],
            "code": "000000" if sink.messages[-1][1] != "000000" else "000001",
        }
        for _ in range(5):
            assert (await client.post("/api/v1/auth/email/verify", json=payload, headers=protection)).status_code == 401
        payload["code"] = sink.messages[-1][1]
        assert (await client.post("/api/v1/auth/email/verify", json=payload, headers=protection)).status_code == 401
        async with pool.connection() as connection:
            await connection.execute("UPDATE auth_challenge SET attempts=0, expires_at=now()-interval '1 second'")
        assert (await client.post("/api/v1/auth/email/verify", json=payload, headers=protection)).status_code == 401

    run_auth(exercise)


def test_csrf_when_missing_wrong_origin_or_other_browser_then_rejected(run_auth):
    async def exercise(client, sink, pool, app):
        challenge, protection = await start(client)
        payload = {"challenge_id": challenge["challenge_id"], "code": sink.messages[-1][1]}
        for bad in [{}, {**protection, "Origin": "https://evil.test"}, {"Origin": ORIGIN}]:
            assert (await client.post("/api/v1/auth/email/verify", json=payload, headers=bad)).status_code == 403
        async with AsyncClient(transport=ASGITransport(app=app), base_url=ORIGIN) as other:
            own = await headers(other)
            assert (await other.post("/api/v1/auth/email/verify", json=payload, headers=own)).status_code == 401
        assert (await client.post("/api/v1/auth/email/verify", json=payload, headers=protection)).status_code == 200
        assert (await client.post("/api/v1/auth/logout", headers=protection)).status_code == 403

    run_auth(exercise)


def test_smtp_when_timeout_then_no_session_and_no_details_exposed(run_auth):
    async def exercise(client, sink, pool, app):
        challenge, protection = await start(client)
        response = await client.post(
            "/api/v1/auth/email/verify",
            json={"challenge_id": challenge["challenge_id"], "code": "123456"},
            headers=protection,
        )
        assert response.status_code == 401 and "SMTP" not in response.text
        async with pool.connection() as connection:
            assert (await (await connection.execute("SELECT count(*) FROM auth_session")).fetchone())[0] == 0

    run_auth(exercise, mailer=MailSink(fail=True))


def test_limits_when_resend_then_persist_across_service_recreation(run_auth):
    async def exercise(client, sink, pool, app):
        await start(client)
        protection = await headers(client)
        restarted = create_app(ApiSettings(_env_file=None), auth_settings=app.state.auth_settings)
        restarted.state.pool = pool
        restarted.state.otp_mailer = sink
        async with AsyncClient(transport=ASGITransport(app=restarted), base_url=ORIGIN) as new_client:
            new_client.cookies.update(client.cookies)
            response = await new_client.post(
                "/api/v1/auth/email/start", json={"email": "one@example.test"}, headers=protection
            )
        assert response.status_code == 429 and int(response.headers["Retry-After"]) > 0
        assert len(sink.messages) == 1

    run_auth(exercise)


def test_profiles_when_two_users_then_preferences_are_isolated(run_auth):
    async def exercise(client, sink, pool, app):
        await login(client, sink)
        first = (await client.get("/api/v1/me")).json()
        async with AsyncClient(transport=ASGITransport(app=app), base_url=ORIGIN) as other:
            await login(other, sink, "two@example.test")
            second = (await other.get("/api/v1/me")).json()
            assert first["id"] != second["id"]
            response = await other.patch(
                "/api/v1/me/preferences",
                json={"onboarding_completed": True, "expected_revision": 0, "user_id": first["id"]},
                headers=await headers(other),
            )
            assert response.status_code == 422
            response = await other.patch(
                "/api/v1/me/preferences",
                json={"onboarding_completed": True, "expected_revision": 0},
                headers=await headers(other),
            )
            assert response.status_code == 200
        assert not (await client.get("/api/v1/me")).json()["onboarding_completed"]

    run_auth(exercise)


def test_start_when_ip_exhausted_then_other_email_limits_not_changed(run_auth):
    async def exercise(client, sink, pool, app):
        await start(client)
        async with pool.connection() as connection:
            before = await (
                await connection.execute("SELECT key,attempts FROM auth_rate_limit ORDER BY key")
            ).fetchall()
        response = await client.post(
            "/api/v1/auth/email/start", json={"email": "two@example.test"}, headers=await headers(client)
        )
        assert response.status_code == 429
        async with pool.connection() as connection:
            after = await (await connection.execute("SELECT key,attempts FROM auth_rate_limit ORDER BY key")).fetchall()
        assert after == before

    run_auth(exercise, start_ip_limit=1)


def test_verify_when_code_expires_during_lock_wait_then_rejected(run_auth):
    async def exercise(client, sink, pool, app):
        challenge, protection = await start(client)
        payload = {"challenge_id": challenge["challenge_id"], "code": sink.messages[-1][1]}
        async with pool.connection() as connection, connection.transaction():
            await connection.execute(
                "UPDATE auth_challenge SET expires_at=clock_timestamp()+interval '0.3 seconds' WHERE id=%s",
                (challenge["challenge_id"],),
            )
            pending = asyncio.create_task(client.post("/api/v1/auth/email/verify", json=payload, headers=protection))
            await asyncio.sleep(0.5)
            assert not pending.done()
        assert (await pending).status_code == 401

    run_auth(exercise)


def test_resend_when_cooldown_elapsed_then_previous_code_is_revoked(run_auth):
    async def exercise(client, sink, pool, app):
        old, protection = await start(client)
        old_code = sink.messages[-1][1]
        async with pool.connection() as connection:
            await connection.execute("UPDATE auth_rate_limit SET last_attempt=now()-interval '2 minutes'")
        new, _ = await start(client)
        response = await client.post(
            "/api/v1/auth/email/verify",
            json={"challenge_id": old["challenge_id"], "code": old_code},
            headers=protection,
        )
        assert response.status_code == 401
        response = await client.post(
            "/api/v1/auth/email/verify",
            json={"challenge_id": new["challenge_id"], "code": sink.messages[-1][1]},
            headers=protection,
        )
        assert response.status_code == 200

    run_auth(exercise)


@pytest.mark.parametrize("condition", ["expired", "revoked", "removed_from_allowlist"])
def test_session_when_no_longer_valid_then_private_access_denied(run_auth, condition):
    async def exercise(client, sink, pool, app):
        await login(client, sink)
        if condition == "removed_from_allowlist":
            app.state.auth_settings.allowed_emails = []
        else:
            async with pool.connection() as connection:
                if condition == "expired":
                    await connection.execute("UPDATE auth_session SET expires_at=now()-interval '1 second'")
                else:
                    await connection.execute("UPDATE auth_session SET revoked_at=now()")
        assert (await client.get("/api/v1/private")).status_code == 401

    run_auth(exercise)


def test_verify_when_ip_limit_then_survives_restart_and_returns_retry_after(run_auth):
    async def exercise(client, sink, pool, app):
        challenge, protection = await start(client)
        payload = {
            "challenge_id": challenge["challenge_id"],
            "code": "000000" if sink.messages[-1][1] != "000000" else "000001",
        }
        assert (await client.post("/api/v1/auth/email/verify", json=payload, headers=protection)).status_code == 401
        restarted = create_app(ApiSettings(_env_file=None), auth_settings=app.state.auth_settings)
        restarted.state.pool = pool
        async with AsyncClient(transport=ASGITransport(app=restarted), base_url=ORIGIN) as other:
            other.cookies.update(client.cookies)
            response = await other.post("/api/v1/auth/email/verify", json=payload, headers=protection)
        assert response.status_code == 429 and int(response.headers["Retry-After"]) > 0

    run_auth(exercise, verify_ip_limit=1)


def test_email_limit_when_different_ip_then_shared_across_processes(run_auth):
    async def exercise(client, sink, pool, app):
        await start(client)
        async with pool.connection() as connection:
            await connection.execute("UPDATE auth_rate_limit SET last_attempt=now()-interval '2 minutes'")
        async with AsyncClient(transport=ASGITransport(app=app, client=("127.0.0.2", 1234)), base_url=ORIGIN) as other:
            response = await other.post(
                "/api/v1/auth/email/start", json={"email": "one@example.test"}, headers=await headers(other)
            )
        assert response.status_code == 429
        assert len(sink.messages) == 1

    run_auth(exercise, start_email_limit=1)


def test_login_when_existing_session_then_rotated_cookie_and_old_token_revoked(run_auth):
    async def exercise(client, sink, pool, app):
        await login(client, sink)
        old = client.cookies.get("varta_session")
        async with pool.connection() as connection:
            await connection.execute("UPDATE auth_rate_limit SET last_attempt=now()-interval '2 minutes'")
        await login(client, sink)
        assert client.cookies.get("varta_session") != old
        async with AsyncClient(transport=ASGITransport(app=app), base_url=ORIGIN) as stale:
            stale.cookies.set("varta_session", old)
            assert (await stale.get("/api/v1/me")).status_code == 401
        async with pool.connection() as connection:
            rows = await (await connection.execute("SELECT token_hash FROM auth_session")).fetchall()
            assert all(row[0] != old for row in rows)

    run_auth(exercise)
