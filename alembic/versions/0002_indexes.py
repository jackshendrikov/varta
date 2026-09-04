"""indexes

Revision ID: 0002
Revises: 0001
Create Date: 2026-09-04

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "ix_fact_tender_score_keyset",
        "fact_tender",
        [sa.text("score_final DESC"), sa.text("tender_id DESC")],
        postgresql_where=sa.text("score_final IS NOT NULL"),
    )
    op.create_index("ix_fact_tender_cpv5", "fact_tender", ["cpv5"])
    op.create_index("ix_fact_tender_region", "fact_tender", ["region"])
    op.create_index("ix_fact_tender_segment", "fact_tender", ["segment"])
    op.create_index("ix_fact_tender_regime_date", "fact_tender", ["regime_date"])
    op.create_index("ix_fact_tender_search", "fact_tender", ["search_tsv"], postgresql_using="gin")
    op.create_index("ix_meta_pipeline_run_run_id", "meta_pipeline_run", ["run_id"])


def downgrade() -> None:
    op.drop_index("ix_meta_pipeline_run_run_id", table_name="meta_pipeline_run")
    op.drop_index("ix_fact_tender_search", table_name="fact_tender")
    op.drop_index("ix_fact_tender_regime_date", table_name="fact_tender")
    op.drop_index("ix_fact_tender_segment", table_name="fact_tender")
    op.drop_index("ix_fact_tender_region", table_name="fact_tender")
    op.drop_index("ix_fact_tender_cpv5", table_name="fact_tender")
    op.drop_index("ix_fact_tender_score_keyset", table_name="fact_tender")
