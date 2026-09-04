"""initial

Revision ID: 0001
Revises:
Create Date: 2026-09-04

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "fact_tender",
        sa.Column("tender_id", sa.String(32), nullable=False),
        sa.Column("tender_code", sa.Text(), nullable=False),
        sa.Column("year", sa.SmallInteger(), nullable=False),
        sa.Column("published_date", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("regime_date", sa.Date(), nullable=False),
        sa.Column("procurement_method_type", sa.Text(), nullable=False),
        sa.Column("segment", sa.CHAR(1), nullable=False),
        sa.Column("cpv2", sa.Text(), nullable=True),
        sa.Column("cpv4", sa.Text(), nullable=True),
        sa.Column("cpv5", sa.Text(), nullable=True),
        sa.Column("category", sa.Text(), nullable=True),
        sa.Column("buyer_id", sa.Text(), nullable=True),
        sa.Column("buyer_name", sa.Text(), nullable=True),
        sa.Column("procuring_entity_id", sa.Text(), nullable=True),
        sa.Column("procuring_entity_kind", sa.Text(), nullable=True),
        sa.Column("region", sa.Text(), nullable=True),
        sa.Column("supplier_id_hash", sa.Text(), nullable=True),
        sa.Column("supplier_name", sa.Text(), nullable=True),
        sa.Column("tender_value", sa.Numeric(18, 2), nullable=True),
        sa.Column("award_value", sa.Numeric(18, 2), nullable=True),
        sa.Column("contract_amount_net", sa.Numeric(18, 2), nullable=True),
        sa.Column("currency", sa.Text(), nullable=True),
        sa.Column("value_vat_included", sa.Boolean(), nullable=True),
        sa.Column("n_lots", sa.SmallInteger(), nullable=True),
        sa.Column("cause_code", sa.Text(), nullable=True),
        sa.Column("cause_title", sa.Text(), nullable=True),
        sa.Column("threshold_applied", sa.Numeric(18, 2), nullable=True),
        sa.Column("is_above_salient_threshold", sa.Boolean(), nullable=True),
        sa.Column("is_above_open_tender", sa.Boolean(), nullable=True),
        sa.Column("disclosure", sa.Text(), nullable=True),
        sa.Column("enriched", sa.Boolean(), nullable=False),
        sa.Column("score_final", sa.Numeric(6, 3), nullable=True),
        sa.Column("indicators", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        # Матеріалізована обчислювана колонка повнотекстового пошуку, оновлюється Postgres на запис
        sa.Column(
            "search_tsv",
            postgresql.TSVECTOR(),
            sa.Computed(
                "to_tsvector('simple', coalesce(buyer_name,'') || ' ' || coalesce(supplier_name,'') || "
                "' ' || coalesce(tender_code,''))",
                persisted=True,
            ),
            nullable=True,
        ),
        sa.PrimaryKeyConstraint("tender_id", name="pk_fact_tender"),
    )

    op.create_table(
        "dim_cpv",
        sa.Column("cpv5", sa.Text(), nullable=False),
        sa.Column("cpv4", sa.Text(), nullable=True),
        sa.Column("cpv2", sa.Text(), nullable=True),
        sa.Column("name_uk", sa.Text(), nullable=True),
        sa.Column("category", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("cpv5", name="pk_dim_cpv"),
    )

    op.create_table(
        "dim_region",
        sa.Column("region", sa.Text(), nullable=False),
        sa.Column("name_uk", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("region", name="pk_dim_region"),
    )

    op.create_table(
        "meta_pipeline_run",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("step", sa.Text(), nullable=False),
        sa.Column("started_at", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("finished_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("duration_s", sa.Float(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("git_sha", sa.Text(), nullable=False),
        sa.Column("git_dirty", sa.Boolean(), nullable=False),
        sa.Column("params", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_meta_pipeline_run"),
        sa.UniqueConstraint("run_id", "step", name="uq_meta_pipeline_run_run_id_step"),
    )


def downgrade() -> None:
    op.drop_table("meta_pipeline_run")
    op.drop_table("dim_region")
    op.drop_table("dim_cpv")
    op.drop_table("fact_tender")
