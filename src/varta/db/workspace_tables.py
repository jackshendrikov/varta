from datetime import datetime
from uuid import UUID

from sqlalchemy import CheckConstraint, ForeignKey, Index, Text, UniqueConstraint, Uuid, text
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP
from sqlalchemy.orm import Mapped, mapped_column

from varta.db.base import Base


class SavedSearch(Base):
    """Зберігає власний запит незалежно від аналітичної публікації."""

    __tablename__ = "saved_search"
    __table_args__ = (
        CheckConstraint("revision >= 0", name="revision"),
        Index("ix_saved_search_owner_keyset", "owner_id", text("updated_at DESC"), text("id DESC")),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id", ondelete="CASCADE"))
    content: Mapped[dict[str, object]] = mapped_column(JSONB)
    revision: Mapped[int] = mapped_column(server_default=text("0"))
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), server_default=text("clock_timestamp()"))


class ReviewCase(Base):
    """Зберігає стан перевірки та незмінні докази без зв'язку з таблицями завантаження."""

    __tablename__ = "review_case"
    __table_args__ = (
        UniqueConstraint("owner_id", "tender_id", "dataset_id", name="uq_review_case_owner_tender_dataset"),
        CheckConstraint("revision >= 0", name="revision"),
        CheckConstraint("status IN ('saved','in_progress','completed')", name="status"),
        Index("ix_review_case_owner_keyset", "owner_id", text("updated_at DESC"), text("id DESC")),
        Index("ix_review_case_owner_status_keyset", "owner_id", "status", text("updated_at DESC"), text("id DESC")),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id", ondelete="CASCADE"))
    tender_id: Mapped[str] = mapped_column(Text)
    dataset_id: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default="saved")
    note: Mapped[str] = mapped_column(Text, server_default="")
    evidence_snapshot: Mapped[dict[str, object]] = mapped_column(JSONB)
    revision: Mapped[int] = mapped_column(server_default=text("0"))
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), server_default=text("clock_timestamp()"))


class ReviewRevision(Base):
    """Зберігає незмінний авторський висновок і ланцюг його виправлень."""

    __tablename__ = "review_revision"
    __table_args__ = (
        UniqueConstraint("supersedes_id", name="uq_review_revision_supersedes"),
        Index(
            "ix_review_revision_case_author_keyset", "case_id", "author_id", text("created_at DESC"), text("id DESC")
        ),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    case_id: Mapped[UUID] = mapped_column(ForeignKey("review_case.id", ondelete="CASCADE"))
    author_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id", ondelete="CASCADE"))
    supersedes_id: Mapped[UUID | None] = mapped_column(ForeignKey("review_revision.id"))
    content: Mapped[dict[str, object]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), server_default=text("clock_timestamp()"))


class WorkspaceIdempotency(Base):
    """Зберігає початкову відповідь повторюваного запису в межах власника й операції."""

    __tablename__ = "workspace_idempotency"
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id", ondelete="CASCADE"), primary_key=True)
    operation: Mapped[str] = mapped_column(Text, primary_key=True)
    key: Mapped[str] = mapped_column(Text, primary_key=True)
    payload_hash: Mapped[str] = mapped_column(Text)
    response: Mapped[dict[str, object] | None] = mapped_column(JSONB)
