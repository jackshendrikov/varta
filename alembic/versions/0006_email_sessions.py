"""Додає приватні email-сесії та стійкі ліміти входу."""

from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    op.execute("""CREATE TABLE app_user (
        id uuid PRIMARY KEY, email text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
        CONSTRAINT uq_app_user_email UNIQUE (email))""")
    op.execute("""CREATE TABLE user_preference (
        user_id uuid PRIMARY KEY REFERENCES app_user(id) ON DELETE CASCADE,
        onboarding_completed boolean NOT NULL DEFAULT false, revision integer NOT NULL DEFAULT 0,
        CONSTRAINT ck_user_preference_revision CHECK (revision >= 0))""")
    op.execute("""CREATE TABLE auth_challenge (
        id uuid PRIMARY KEY, email_key varchar(64) NOT NULL, email text,
        code_hash varchar(64) NOT NULL, browser_hash varchar(64) NOT NULL, expires_at timestamptz NOT NULL,
        attempts integer NOT NULL DEFAULT 0, delivered boolean NOT NULL DEFAULT false, consumed_at timestamptz,
        CONSTRAINT ck_auth_challenge_attempts CHECK (attempts >= 0))""")
    op.execute("CREATE INDEX ix_auth_challenge_email ON auth_challenge (email_key)")
    op.execute("CREATE INDEX ix_auth_challenge_expiry ON auth_challenge (expires_at)")
    op.execute("""CREATE TABLE auth_session (
        token_hash varchar(64) PRIMARY KEY, user_id uuid NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
        expires_at timestamptz NOT NULL, revoked_at timestamptz)""")
    op.execute("CREATE INDEX ix_auth_session_expiry ON auth_session (expires_at)")
    op.execute("CREATE INDEX ix_auth_session_user ON auth_session (user_id)")
    op.execute("""CREATE TABLE auth_rate_limit (
        key varchar(64) PRIMARY KEY, window_started timestamptz NOT NULL, last_attempt timestamptz NOT NULL,
        attempts integer NOT NULL, CONSTRAINT ck_auth_rate_limit_attempts CHECK (attempts >= 0))""")
    op.execute("CREATE INDEX ix_auth_rate_limit_updated ON auth_rate_limit (last_attempt)")


def downgrade() -> None:
    for table in ("auth_rate_limit", "auth_session", "auth_challenge", "user_preference", "app_user"):
        op.drop_table(table)
