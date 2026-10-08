"""Додає страти, групи пріоритету, ранг у замовника та згладжену частку замовників."""

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    # Усі колонки нульовані: набори, опубліковані до цієї версії, лишаються читабельними без перепублікації.
    op.add_column("fact_tender", sa.Column("stratum", sa.Text()))
    op.add_column("fact_tender", sa.Column("stratum_n", sa.BigInteger()))
    op.add_column("fact_tender", sa.Column("stratum_percentile", sa.Float()))
    op.add_column("fact_tender", sa.Column("priority_band", sa.Text()))
    op.add_column("fact_tender", sa.Column("buyer_rank", sa.BigInteger()))
    op.add_column("buyer_summary", sa.Column("priority_rate", sa.Float()))
    # Предикати виключають рядки старих наборів, тож індекс на таблиці з даними будується майже миттєво.
    op.execute(
        "CREATE INDEX ix_fact_tender_percentile_keyset ON fact_tender "
        "(dataset_id, stratum_percentile DESC, score_final DESC, tender_id DESC) "
        "WHERE score_final IS NOT NULL AND stratum_percentile IS NOT NULL"
    )
    op.execute(
        "CREATE INDEX ix_fact_tender_band_keyset ON fact_tender "
        "(dataset_id, priority_band, score_final DESC, tender_id DESC) WHERE priority_band IN ('A', 'B')"
    )
    op.execute(
        "CREATE INDEX ix_buyer_summary_priority ON buyer_summary "
        "(dataset_id, priority_rate DESC NULLS LAST, buyer_id DESC)"
    )


def downgrade() -> None:
    op.drop_index("ix_buyer_summary_priority", table_name="buyer_summary")
    op.drop_index("ix_fact_tender_band_keyset", table_name="fact_tender")
    op.drop_index("ix_fact_tender_percentile_keyset", table_name="fact_tender")
    op.drop_column("buyer_summary", "priority_rate")
    for column in ("buyer_rank", "priority_band", "stratum_percentile", "stratum_n", "stratum"):
        op.drop_column("fact_tender", column)
