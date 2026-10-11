"""Додає підготовлені предметні індикатори й правове відношення карток без зміни каталогу."""

from alembic import op

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    """Створює таблицю точкового читання за ключем набору й процедури."""
    op.execute("""
        CREATE TABLE tender_indicator_context (
            dataset_id text NOT NULL REFERENCES dataset_publication(dataset_id) ON DELETE CASCADE,
            tender_id varchar(32) NOT NULL, tender_value numeric(18,2), level smallint,
            fired_count smallint NOT NULL, i1_state text NOT NULL, i2_state text NOT NULL,
            i3_state text NOT NULL, i4_state text NOT NULL, fired_rules jsonb NOT NULL,
            threshold_amount numeric(18,2), threshold_basis text, value_to_threshold_ratio double precision,
            series_id text, series_total numeric(18,2), series_n_members bigint, series_member_ids jsonb,
            buyer_hhi_window double precision, top_supplier_share_window double precision,
            buyer_procedures_365d bigint, pair_prior_count_365d bigint, pair_censored_365d boolean,
            series_threshold numeric(18,2), series_value_to_threshold_ratio double precision,
            category text, legal_threshold numeric(18,2), legal_value_to_threshold_ratio double precision,
            CONSTRAINT pk_tender_indicator_context PRIMARY KEY (dataset_id, tender_id),
            CONSTRAINT ck_tender_indicator_context_level CHECK (level BETWEEN 1 AND 3),
            CONSTRAINT ck_tender_indicator_context_fired_count CHECK (fired_count BETWEEN 0 AND 4),
            CONSTRAINT ck_tender_indicator_context_states CHECK (
                i1_state IN ('fired', 'not_fired', 'unknown') AND i2_state IN ('fired', 'not_fired', 'unknown') AND
                i3_state IN ('fired', 'not_fired', 'unknown') AND i4_state IN ('fired', 'not_fired', 'unknown')
            ),
            CONSTRAINT ck_tender_indicator_context_threshold_basis CHECK (threshold_basis IN ('band', 'series'))
        )
    """)


def downgrade() -> None:
    """Видаляє лише похідний контекст карток."""
    op.drop_table("tender_indicator_context")
