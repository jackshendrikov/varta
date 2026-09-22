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

from varta.db.base import Base


class FactTender(Base):
    """Єдина денормалізована вітрина тендерів: у Postgres тільки віддача, join'ів на читанні немає."""

    __tablename__ = "fact_tender"
    __table_args__ = (
        Index(
            "ix_fact_tender_score_keyset",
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
    supplier_name: Mapped[str | None] = mapped_column(Text)  # те саме застереження, що й buyer_name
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
    # Numeric(10, 9): весь діапазон ймовірності [0;1] і межа 1.0 включно, 9 знаків після коми -
    # на noncompetitive_test_population = 3 173 379 (reports/metrics/scoring_models.json)
    # колізії двох різних тендерів на один бал практично неможливі, keyset-пагінація лишається
    # впорядкованою за ризиком, а не за tender_id усередині зв'язки (ADR-029)
    score_final: Mapped[Decimal | None] = mapped_column(Numeric(10, 9))
    # Розкладка скорингу в шкалі log_odds (ADR-029, docs/DATA_DICTIONARY.md): поля model_id,
    # explanation_space, base_value, raw_score, output_link і contributions, де кожен внесок -
    # об'єкт з полями value, contribution, observed
    indicators: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    # Матеріалізована обчислювана колонка повнотекстового пошуку, оновлюється Postgres на запис
    search_tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('simple', coalesce(buyer_name,'') || ' ' || coalesce(supplier_name,'') || "
            "' ' || coalesce(tender_code,''))",
            persisted=True,
        ),
    )


class DimCpv(Base):
    """Довідник CPV: назва й категорія за 5-значним кодом для збагачення вітрини."""

    __tablename__ = "dim_cpv"

    cpv5: Mapped[str] = mapped_column(Text, primary_key=True)
    cpv4: Mapped[str | None] = mapped_column(Text)
    cpv2: Mapped[str | None] = mapped_column(Text)
    name_uk: Mapped[str | None] = mapped_column(Text)
    category: Mapped[str | None] = mapped_column(Text)


class DimRegion(Base):
    """Довідник регіонів: людночитана назва за кодом регіону."""

    __tablename__ = "dim_region"

    region: Mapped[str] = mapped_column(Text, primary_key=True)
    name_uk: Mapped[str | None] = mapped_column(Text)


class MetaPipelineRun(Base):
    """Дзеркало журналу прогонів конвеєра (INF-4) у БД: крок, статус, git SHA, параметри."""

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
