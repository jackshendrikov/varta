"""Покриває відбір оцінених процедур без читання широких рядків каталогу."""

from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None

_FILTER_COLUMNS = (
    "buyer_id, regime_date, region, cpv5, category, segment, procurement_method_type, "
    "currency, disclosure, enriched, top_1pct, priority_band, tender_value, buyer_rank"
)


def upgrade() -> None:
    # Старі індекси залишаються доступними під час побудови нових на вже опублікованих даних.
    op.execute(
        "CREATE INDEX ix_fact_tender_percentile_selection ON fact_tender "
        "(dataset_id, stratum_percentile DESC, score_final DESC, tender_id DESC) "
        f"INCLUDE ({_FILTER_COLUMNS}) WHERE score_final IS NOT NULL AND stratum_percentile IS NOT NULL"
    )
    op.execute(
        "CREATE INDEX ix_fact_tender_score_selection ON fact_tender "
        "(dataset_id, score_final DESC, tender_id DESC) "
        f"INCLUDE (stratum_percentile, {_FILTER_COLUMNS}) WHERE score_final IS NOT NULL"
    )
    op.execute(
        "CREATE INDEX ix_fact_tender_catalog_selection ON fact_tender "
        "(dataset_id, disclosure, procurement_method_type, regime_date DESC, tender_id DESC) "
        "INCLUDE (buyer_id, score_final, stratum_percentile, enriched, currency)"
    )
    op.execute(
        "CREATE INDEX ix_tender_features_indicator_values ON tender_features USING gin ((features->'indicator_values'))"
    )


def downgrade() -> None:
    op.drop_index("ix_tender_features_indicator_values", table_name="tender_features")
    op.drop_index("ix_fact_tender_catalog_selection", table_name="fact_tender")
    op.drop_index("ix_fact_tender_score_selection", table_name="fact_tender")
    op.drop_index("ix_fact_tender_percentile_selection", table_name="fact_tender")
