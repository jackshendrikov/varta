"""Індекс стабільного ранжування каталогу замовників."""

from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE INDEX ix_buyer_summary_catalog ON buyer_summary (dataset_id, n_catalog DESC, buyer_id DESC)")


def downgrade() -> None:
    op.drop_index("ix_buyer_summary_catalog", table_name="buyer_summary")
