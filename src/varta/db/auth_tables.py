from datetime import datetime
from uuid import UUID

from sqlalchemy import CheckConstraint, ForeignKey, Index, String, Text, Uuid, text
from sqlalchemy.dialects.postgresql import TIMESTAMP
from sqlalchemy.orm import Mapped, mapped_column

from varta.db.base import Base


class AppUser(Base):
    """Зберігає підтверджену адресу власника приватного простору."""

    __tablename__ = "app_user"
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    email: Mapped[str] = mapped_column(Text, unique=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), server_default=text("now()"))


class UserPreference(Base):
    """Зберігає налаштування з оптимістичним контролем конкурентних змін."""

    __tablename__ = "user_preference"
    __table_args__ = (CheckConstraint("revision >= 0", name="revision"),)
    user_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id", ondelete="CASCADE"), primary_key=True)
    onboarding_completed: Mapped[bool] = mapped_column(server_default=text("false"))
    revision: Mapped[int] = mapped_column(server_default=text("0"))


class AuthChallenge(Base):
    """Зберігає одноразовий keyed hash без відкритого коду."""

    __tablename__ = "auth_challenge"
    __table_args__ = (
        Index("ix_auth_challenge_email", "email_key"),
        Index("ix_auth_challenge_expiry", "expires_at"),
        CheckConstraint("attempts >= 0", name="attempts"),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    email_key: Mapped[str] = mapped_column(String(64))
    email: Mapped[str | None] = mapped_column(Text)
    code_hash: Mapped[str] = mapped_column(String(64))
    browser_hash: Mapped[str] = mapped_column(String(64))
    expires_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True))
    attempts: Mapped[int] = mapped_column(server_default=text("0"))
    delivered: Mapped[bool] = mapped_column(server_default=text("false"))
    consumed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))


class AuthSession(Base):
    """Зберігає hash непрозорої сесії та її відкликання."""

    __tablename__ = "auth_session"
    __table_args__ = (Index("ix_auth_session_expiry", "expires_at"), Index("ix_auth_session_user", "user_id"))
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id", ondelete="CASCADE"))
    expires_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))


class AuthRateLimit(Base):
    """Координує ліміти між процесами без зберігання відкритих email або IP."""

    __tablename__ = "auth_rate_limit"
    __table_args__ = (
        Index("ix_auth_rate_limit_updated", "last_attempt"),
        CheckConstraint("attempts >= 0", name="attempts"),
    )
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    window_started: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True))
    last_attempt: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True))
    attempts: Mapped[int]
