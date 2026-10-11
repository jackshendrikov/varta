import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    CHAR,
    TIMESTAMP,
    BigInteger,
    Boolean,
    Computed,
    Date,
    Float,
    Index,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from varta.db import (  # noqa: F401 - реєструє спільні метадані.
    auth_tables,
    product_tables,
    watchlist_tables,
    workspace_tables,
)
from varta.db.base import Base


class FactTender(Base):
    """Денормалізована таблиця тендерів для читання з PostgreSQL."""

    __tablename__ = "fact_tender"
    __table_args__ = (
        Index(
            "ix_fact_tender_score_keyset",
            "dataset_id",
            text("score_final DESC"),
            text("tender_id DESC"),
            postgresql_where=text("score_final IS NOT NULL"),
        ),
        Index(
            "ix_fact_tender_percentile_keyset",
            "dataset_id",
            text("stratum_percentile DESC"),
            text("score_final DESC"),
            text("tender_id DESC"),
            postgresql_where=text("score_final IS NOT NULL AND stratum_percentile IS NOT NULL"),
        ),
        Index(
            "ix_fact_tender_percentile_selection",
            "dataset_id",
            text("stratum_percentile DESC"),
            text("score_final DESC"),
            text("tender_id DESC"),
            postgresql_include=[
                "buyer_id",
                "regime_date",
                "region",
                "cpv5",
                "category",
                "segment",
                "procurement_method_type",
                "currency",
                "disclosure",
                "enriched",
                "top_1pct",
                "priority_band",
                "tender_value",
                "buyer_rank",
            ],
            postgresql_where=text("score_final IS NOT NULL AND stratum_percentile IS NOT NULL"),
        ),
        Index(
            "ix_fact_tender_score_selection",
            "dataset_id",
            text("score_final DESC"),
            text("tender_id DESC"),
            postgresql_include=[
                "stratum_percentile",
                "buyer_id",
                "regime_date",
                "region",
                "cpv5",
                "category",
                "segment",
                "procurement_method_type",
                "currency",
                "disclosure",
                "enriched",
                "top_1pct",
                "priority_band",
                "tender_value",
                "buyer_rank",
            ],
            postgresql_where=text("score_final IS NOT NULL"),
        ),
        Index(
            "ix_fact_tender_band_keyset",
            "dataset_id",
            "priority_band",
            text("score_final DESC"),
            text("tender_id DESC"),
            postgresql_where=text("priority_band IN ('A', 'B')"),
        ),
        Index("ix_fact_tender_catalog_keyset", "dataset_id", text("regime_date DESC"), text("tender_id DESC")),
        Index(
            "ix_fact_tender_catalog_selection",
            "dataset_id",
            "disclosure",
            "procurement_method_type",
            text("regime_date DESC"),
            text("tender_id DESC"),
            postgresql_include=["buyer_id", "score_final", "stratum_percentile", "enriched", "currency"],
        ),
        Index("ix_fact_tender_code", "dataset_id", "tender_code", "tender_id"),
        Index("ix_fact_tender_buyer_date", "dataset_id", "buyer_id", text("regime_date DESC"), text("tender_id DESC")),
        Index(
            "ix_fact_tender_buyer_score",
            "dataset_id",
            "buyer_id",
            text("score_final DESC"),
            text("tender_id DESC"),
            postgresql_where=text("score_final IS NOT NULL"),
        ),
        Index("ix_fact_tender_cpv5", "cpv5"),
        Index("ix_fact_tender_region", "region"),
        Index("ix_fact_tender_segment", "segment"),
        Index("ix_fact_tender_regime_date", "regime_date"),
        Index("ix_fact_tender_search", "search_tsv", postgresql_using="gin"),
    )

    dataset_id: Mapped[str] = mapped_column(Text, primary_key=True, server_default="legacy")
    tender_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    tender_code: Mapped[str] = mapped_column(Text, nullable=False)
    year: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    published_date: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    regime_date: Mapped[date] = mapped_column(Date, nullable=False)
    procurement_method_type: Mapped[str] = mapped_column(Text, nullable=False)
    segment: Mapped[str] = mapped_column(CHAR(1), nullable=False)
    cpv2: Mapped[str | None] = mapped_column(Text)
    cpv4: Mapped[str | None] = mapped_column(Text)
    cpv5: Mapped[str | None] = mapped_column(Text)
    category: Mapped[str | None] = mapped_column(Text)
    buyer_id: Mapped[str | None] = mapped_column(Text)
    buyer_name: Mapped[str | None] = mapped_column(Text)
    procuring_entity_id: Mapped[str | None] = mapped_column(Text)
    procuring_entity_kind: Mapped[str | None] = mapped_column(Text)
    region: Mapped[str | None] = mapped_column(Text)
    supplier_id_hash: Mapped[str | None] = mapped_column(Text)
    supplier_name: Mapped[str | None] = mapped_column(Text)
    tender_value: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    award_value: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    contract_amount_net: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    currency: Mapped[str | None] = mapped_column(Text)
    value_vat_included: Mapped[bool | None] = mapped_column(Boolean)
    n_lots: Mapped[int | None] = mapped_column(SmallInteger)
    cause_code: Mapped[str | None] = mapped_column(Text)
    cause_title: Mapped[str | None] = mapped_column(Text)
    threshold_applied: Mapped[Decimal | None] = mapped_column(Numeric(18, 2))
    is_above_salient_threshold: Mapped[bool | None] = mapped_column(Boolean)
    is_above_open_tender: Mapped[bool | None] = mapped_column(Boolean)
    disclosure: Mapped[str | None] = mapped_column(Text)
    enriched: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # Дев'ять знаків після коми зберігають шкалу ймовірності від 0 до 1.
    score_final: Mapped[Decimal | None] = mapped_column(Numeric(10, 9))
    tail_share: Mapped[float | None] = mapped_column(Float)
    tail_count: Mapped[int | None] = mapped_column(BigInteger)
    top_1pct: Mapped[bool | None] = mapped_column(Boolean)
    score_unavailable_reason: Mapped[str | None] = mapped_column(Text)
    supplier_attribution_known: Mapped[bool | None] = mapped_column(Boolean)
    stratum: Mapped[str | None] = mapped_column(Text)
    stratum_n: Mapped[int | None] = mapped_column(BigInteger)
    stratum_percentile: Mapped[float | None] = mapped_column(Float)
    priority_band: Mapped[str | None] = mapped_column(Text)
    # Ранг серед процедур замовника за порядком percentile-видачі (процентиль, бал, id); NULL, якщо замовник невідомий.
    buyer_rank: Mapped[int | None] = mapped_column(BigInteger)
    indicators: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    search_tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('simple', coalesce(buyer_name,'') || ' ' || coalesce(supplier_name,'') || "
            "' ' || coalesce(tender_code,''))",
            persisted=True,
        ),
    )


class DimCpv(Base):
    """Довідник назв і категорій для п'ятизначних кодів CPV."""

    __tablename__ = "dim_cpv"

    cpv5: Mapped[str] = mapped_column(Text, primary_key=True)
    cpv4: Mapped[str | None] = mapped_column(Text)
    cpv2: Mapped[str | None] = mapped_column(Text)
    name_uk: Mapped[str | None] = mapped_column(Text)
    category: Mapped[str | None] = mapped_column(Text)


class DimRegion(Base):
    """Довідник назв регіонів за їхніми кодами."""

    __tablename__ = "dim_region"

    region: Mapped[str] = mapped_column(Text, primary_key=True)
    name_uk: Mapped[str | None] = mapped_column(Text)


class MetaPipelineRun(Base):
    """Журнал кроків, статусів і параметрів прогонів конвеєра."""

    __tablename__ = "meta_pipeline_run"
    __table_args__ = (
        UniqueConstraint("run_id", "step", name="uq_meta_pipeline_run_run_id_step"),
        Index("ix_meta_pipeline_run_run_id", "run_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    step: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    duration_s: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    git_sha: Mapped[str] = mapped_column(Text, nullable=False)
    git_dirty: Mapped[bool] = mapped_column(Boolean, nullable=False)
    params: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    error: Mapped[str | None] = mapped_column(Text)
