"""Створює вітрину індикаторів, її публікацію та довідник правових норм без зміни наявних таблиць."""

from alembic import op

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None

_STATES = "('fired', 'not_fired', 'unknown')"


def upgrade() -> None:
    op.execute(f"""
        CREATE TABLE indicator_watchlist (
            dataset_id text NOT NULL REFERENCES dataset_publication(dataset_id) ON DELETE CASCADE,
            tender_id varchar(32) NOT NULL,
            buyer_id text, regime_date date NOT NULL, region text, cpv2 text, amount_band text NOT NULL,
            tender_value numeric(18,2) NOT NULL, level smallint NOT NULL, fired_count smallint NOT NULL,
            i1_state text NOT NULL, i2_state text NOT NULL, i3_state text NOT NULL, i4_state text NOT NULL,
            fired_rules jsonb NOT NULL, threshold_amount numeric(18,2), threshold_basis text,
            value_to_threshold_ratio double precision, series_id text, series_total numeric(18,2),
            series_n_members bigint, series_member_ids jsonb, buyer_hhi_window double precision,
            top_supplier_share_window double precision, buyer_procedures_365d bigint,
            pair_prior_count_365d bigint, pair_censored_365d boolean, buyer_rank bigint,
            queue_position bigint NOT NULL,
            CONSTRAINT pk_indicator_watchlist PRIMARY KEY (dataset_id, tender_id),
            CONSTRAINT ck_indicator_watchlist_level CHECK (level BETWEEN 1 AND 3),
            CONSTRAINT ck_indicator_watchlist_fired_count CHECK (fired_count BETWEEN 0 AND 4),
            CONSTRAINT ck_indicator_watchlist_states CHECK (
                i1_state IN {_STATES} AND i2_state IN {_STATES} AND i3_state IN {_STATES} AND i4_state IN {_STATES}
            ),
            CONSTRAINT ck_indicator_watchlist_threshold_basis CHECK (threshold_basis IN ('band', 'series')),
            CONSTRAINT ck_indicator_watchlist_buyer_rank CHECK (buyer_rank >= 1)
        )
    """)
    op.execute("""
        CREATE TABLE indicator_watchlist_publication (
            dataset_id text PRIMARY KEY REFERENCES dataset_publication(dataset_id) ON DELETE CASCADE,
            watchlist_id text NOT NULL, rules_version text NOT NULL, manifest jsonb NOT NULL,
            published_at timestamptz NOT NULL DEFAULT now()
        )
    """)
    op.execute("""
        CREATE TABLE legal_rule (
            rule_version text NOT NULL, row_no integer NOT NULL, valid_from date NOT NULL, valid_to date,
            category text NOT NULL, buyer_kind text NOT NULL, threshold numeric(18,2) NOT NULL,
            obligation text NOT NULL, disclosure text NOT NULL, legal_source text NOT NULL,
            legal_article text NOT NULL DEFAULT '',
            CONSTRAINT pk_legal_rule PRIMARY KEY (rule_version, row_no)
        )
    """)


def downgrade() -> None:
    op.drop_table("legal_rule")
    op.drop_table("indicator_watchlist_publication")
    op.drop_table("indicator_watchlist")
