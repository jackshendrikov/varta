"""Індексує пошук та вкладені читання опублікованих процедур."""

from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    op.execute("CREATE INDEX ix_series_members_tender ON series_members (dataset_id, tender_id, series_id)")
    op.execute(
        "CREATE INDEX ix_tender_suppliers_supplier ON tender_suppliers (dataset_id, supplier_id, tender_id) "
        "WHERE attribution_known"
    )
    op.execute("CREATE INDEX ix_fact_tender_code ON fact_tender (dataset_id, tender_code, tender_id)")
    op.execute(
        "CREATE INDEX ix_fact_tender_buyer_date ON fact_tender (dataset_id, buyer_id, regime_date DESC, tender_id DESC)"
    )
    op.execute(
        "CREATE INDEX ix_buyer_summary_search ON buyer_summary "
        "USING gin (to_tsvector('simple', coalesce(buyer_name, '')))"
    )


def downgrade() -> None:
    op.drop_index("ix_buyer_summary_search", table_name="buyer_summary")
    op.drop_index("ix_fact_tender_buyer_date", table_name="fact_tender")
    op.drop_index("ix_fact_tender_code", table_name="fact_tender")
    op.drop_index("ix_tender_suppliers_supplier", table_name="tender_suppliers")
    op.drop_index("ix_series_members_tender", table_name="series_members")
