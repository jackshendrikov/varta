"""Додає індекс відбору процедур замовника за балом."""

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX ix_fact_tender_buyer_score ON fact_tender "
        "(dataset_id, buyer_id, score_final DESC, tender_id DESC) WHERE score_final IS NOT NULL"
    )


def downgrade() -> None:
    op.drop_index("ix_fact_tender_buyer_score", table_name="fact_tender")
