"""Готує регіональні агрегати для інтерактивної карти без сканування каталогу в API."""

from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE region_summary (
            dataset_id text NOT NULL REFERENCES dataset_publication(dataset_id) ON DELETE CASCADE,
            region text NOT NULL, currency text NOT NULL, disclosure text NOT NULL,
            n_catalog bigint NOT NULL, n_scored bigint NOT NULL, n_top_1pct bigint NOT NULL,
            n_amount bigint NOT NULL, total_value numeric,
            PRIMARY KEY (dataset_id, region, currency, disclosure)
        )
    """)
    op.execute("""
        INSERT INTO region_summary
        SELECT dataset_id, COALESCE(NULLIF(btrim(region), ''), ''), currency, COALESCE(disclosure, 'unknown'),
               COUNT(*), COUNT(score_final), COUNT(*) FILTER (WHERE top_1pct),
               COUNT(tender_value), SUM(tender_value)
        FROM fact_tender WHERE currency IS NOT NULL
        GROUP BY dataset_id, COALESCE(NULLIF(btrim(region), ''), ''), currency, COALESCE(disclosure, 'unknown')
    """)


def downgrade() -> None:
    op.drop_table("region_summary")
