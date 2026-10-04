"""Versioned product projections and atomic publication."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None

_TABLES = {
    "product_cpv": "cpv5 text NOT NULL, name_uk text, known boolean NOT NULL, PRIMARY KEY (dataset_id, cpv5)",
    "product_region": "region text NOT NULL, name_uk text, known boolean NOT NULL, PRIMARY KEY (dataset_id, region)",
    "tender_features": """tender_id varchar(32) NOT NULL, features jsonb NOT NULL,
        PRIMARY KEY (dataset_id, tender_id),
        FOREIGN KEY (dataset_id, tender_id) REFERENCES fact_tender(dataset_id, tender_id)""",
    "tender_suppliers": """tender_id varchar(32) NOT NULL, supplier_id text NOT NULL, attribution_known boolean NOT NULL,
        award_value numeric(18,2), PRIMARY KEY (dataset_id, tender_id, supplier_id),
        FOREIGN KEY (dataset_id, tender_id) REFERENCES fact_tender(dataset_id, tender_id)""",
    "buyer_summary": """buyer_id text NOT NULL, buyer_name text, n_catalog bigint NOT NULL,
        n_scored bigint NOT NULL, n_top_1pct bigint NOT NULL, top_share double precision,
        max_score numeric(10,9), first_date date, last_date date, n_enriched bigint NOT NULL,
        PRIMARY KEY (dataset_id, buyer_id),
        CONSTRAINT ck_buyer_summary_counts CHECK (n_top_1pct <= n_scored AND n_scored <= n_catalog)""",
    "buyer_activity_monthly": """buyer_id text NOT NULL, month date NOT NULL, currency text NOT NULL,
        disclosure text NOT NULL, n_catalog bigint NOT NULL, n_scored bigint NOT NULL,
        n_top_1pct bigint NOT NULL, n_amount bigint NOT NULL, total_value numeric(18,2),
        top_value numeric(18,2), comparable boolean NOT NULL,
        PRIMARY KEY (dataset_id, buyer_id, month, currency, disclosure),
        FOREIGN KEY (dataset_id, buyer_id) REFERENCES buyer_summary(dataset_id, buyer_id)""",
    "buyer_supplier_summary": """buyer_id text NOT NULL, supplier_id text NOT NULL, currency text NOT NULL,
        n_tenders bigint NOT NULL, n_attributed bigint NOT NULL, award_value numeric(18,2), first_date date,
        last_date date, PRIMARY KEY (dataset_id, buyer_id, supplier_id, currency),
        FOREIGN KEY (dataset_id, buyer_id) REFERENCES buyer_summary(dataset_id, buyer_id)""",
    "buyer_supplier_amounts": """buyer_id text NOT NULL, currency text NOT NULL, n_procedures bigint NOT NULL,
        n_amount bigint NOT NULL, procedure_amount numeric(18,2), attributed_amount numeric(18,2),
        unattributed_amount numeric(18,2), unattributed_n_procedures bigint NOT NULL, unattributed_tender_ids jsonb,
        PRIMARY KEY (dataset_id, buyer_id, currency),
        FOREIGN KEY (dataset_id, buyer_id) REFERENCES buyer_summary(dataset_id, buyer_id),
        CONSTRAINT ck_buyer_supplier_amounts_amounts CHECK (procedure_amount = attributed_amount + unattributed_amount)""",
    "buyer_concentration_monthly": """buyer_id text NOT NULL, as_of date NOT NULL, window_start date NOT NULL,
        hhi double precision, top_supplier_share double precision, n_candidates bigint NOT NULL,
        n_observed bigint NOT NULL, coverage double precision, left_censored boolean NOT NULL,
        deferred_censored boolean NOT NULL, award_dates_observed bigint NOT NULL, award_value numeric(18,2),
        PRIMARY KEY (dataset_id, buyer_id, as_of),
        FOREIGN KEY (dataset_id, buyer_id) REFERENCES buyer_summary(dataset_id, buyer_id),
        CONSTRAINT ck_buyer_concentration_monthly_hhi CHECK (hhi BETWEEN 0 AND 1),
        CONSTRAINT ck_buyer_concentration_monthly_support CHECK (n_observed <= n_candidates)""",
    "tender_series": """series_id text NOT NULL, buyer_id text NOT NULL, supplier_id text NOT NULL,
        cpv5 text NOT NULL, currency text NOT NULL, as_of date NOT NULL, start_date date NOT NULL,
        n_members bigint NOT NULL, total_value numeric(18,2), max_value numeric(18,2), threshold_value numeric(18,2),
        crosses_threshold boolean, exclusions jsonb NOT NULL, attribution_known boolean NOT NULL,
        PRIMARY KEY (dataset_id, series_id), CONSTRAINT ck_tender_series_members CHECK (n_members >= 2),
        FOREIGN KEY (dataset_id, buyer_id) REFERENCES buyer_summary(dataset_id, buyer_id)""",
    "series_members": """series_id text NOT NULL, tender_id varchar(32) NOT NULL,
        PRIMARY KEY (dataset_id, series_id, tender_id),
        FOREIGN KEY (dataset_id, series_id) REFERENCES tender_series(dataset_id, series_id),
        FOREIGN KEY (dataset_id, tender_id) REFERENCES fact_tender(dataset_id, tender_id)""",
    "tender_monitorings": """monitoring_id text NOT NULL, tender_id varchar(32) NOT NULL, status text,
        violation_occurred boolean, violation_types jsonb, conclusion_published_at timestamptz,
        api_date_modified timestamptz, api_observed_at timestamptz, available_before_tender boolean,
        exclusion_reason text, PRIMARY KEY (dataset_id, monitoring_id, tender_id),
        FOREIGN KEY (dataset_id, tender_id) REFERENCES fact_tender(dataset_id, tender_id)""",
    "macro_summary": """dimension text NOT NULL, key text NOT NULL, currency text NOT NULL, disclosure text NOT NULL,
        n_catalog bigint NOT NULL, n_scored bigint NOT NULL, n_top_1pct bigint NOT NULL,
        n_enriched bigint NOT NULL, n_amount bigint NOT NULL,
        total_value numeric(18,2), first_date date, last_date date, comparable boolean NOT NULL,
        PRIMARY KEY (dataset_id, dimension, key, currency, disclosure)""",
}


def upgrade() -> None:
    op.execute("""CREATE TABLE dataset_publication (
        dataset_id text PRIMARY KEY, manifest jsonb NOT NULL, model_artifact jsonb NOT NULL,
        category_vocabulary jsonb NOT NULL, published_at timestamptz NOT NULL DEFAULT now()
    )""")
    op.execute("""CREATE TABLE active_dataset (
        singleton boolean PRIMARY KEY DEFAULT true CONSTRAINT ck_active_dataset_singleton CHECK (singleton),
        dataset_id text NOT NULL REFERENCES dataset_publication(dataset_id)
    )""")
    op.execute("CREATE VIEW api_active_dataset AS SELECT dataset_id FROM active_dataset WHERE singleton")
    op.add_column("fact_tender", sa.Column("dataset_id", sa.Text(), nullable=False, server_default="legacy"))
    op.add_column("fact_tender", sa.Column("tail_share", sa.Float()))
    op.add_column("fact_tender", sa.Column("tail_count", sa.BigInteger()))
    op.add_column("fact_tender", sa.Column("top_1pct", sa.Boolean()))
    op.add_column("fact_tender", sa.Column("score_unavailable_reason", sa.Text()))
    op.add_column("fact_tender", sa.Column("supplier_attribution_known", sa.Boolean()))
    op.drop_constraint("pk_fact_tender", "fact_tender", type_="primary")
    op.create_primary_key("pk_fact_tender", "fact_tender", ["dataset_id", "tender_id"])
    op.drop_index("ix_fact_tender_score_keyset", table_name="fact_tender")
    op.execute("""CREATE INDEX ix_fact_tender_score_keyset ON fact_tender
        (dataset_id, score_final DESC, tender_id DESC) WHERE score_final IS NOT NULL""")
    op.execute("""CREATE INDEX ix_fact_tender_catalog_keyset ON fact_tender
        (dataset_id, regime_date DESC, tender_id DESC)""")
    for name, definition in _TABLES.items():
        op.execute(f"CREATE TABLE {name} (dataset_id text NOT NULL REFERENCES dataset_publication(dataset_id), {definition})")
    op.execute("""CREATE INDEX ix_buyer_summary_keyset ON buyer_summary
        (dataset_id, n_top_1pct DESC, max_score DESC NULLS LAST, buyer_id DESC)""")
    op.execute("CREATE INDEX ix_tender_series_buyer ON tender_series (dataset_id, buyer_id, as_of DESC, series_id)")
    op.execute("CREATE INDEX ix_monitorings_tender ON tender_monitorings (dataset_id, tender_id, monitoring_id)")


def downgrade() -> None:
    # Кілька версій можуть мати однакові tender_id: downgrade потребує явного попереднього очищення оператором.
    connection = op.get_bind()
    duplicates = connection.execute(sa.text(
        "SELECT EXISTS (SELECT 1 FROM fact_tender GROUP BY tender_id HAVING COUNT(*) > 1)"
    )).scalar()
    if duplicates:
        raise RuntimeError("Cannot downgrade while multiple tender versions exist")
    for name in reversed(_TABLES):
        op.drop_table(name)
    op.drop_index("ix_fact_tender_catalog_keyset", table_name="fact_tender")
    op.drop_index("ix_fact_tender_score_keyset", table_name="fact_tender")
    op.drop_constraint("pk_fact_tender", "fact_tender", type_="primary")
    op.create_primary_key("pk_fact_tender", "fact_tender", ["tender_id"])
    for column in ("supplier_attribution_known", "score_unavailable_reason", "top_1pct", "tail_share", "tail_count", "dataset_id"):
        op.drop_column("fact_tender", column)
    op.execute("""CREATE INDEX ix_fact_tender_score_keyset ON fact_tender
        (score_final DESC, tender_id DESC) WHERE score_final IS NOT NULL""")
    op.execute("DROP VIEW api_active_dataset")
    op.drop_table("active_dataset")
    op.drop_table("dataset_publication")
