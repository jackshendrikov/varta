from sqlalchemy import (
    TIMESTAMP,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Date,
    Float,
    ForeignKeyConstraint,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Table,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB

from varta.db.base import Base
from varta.db.watchlist_schema import (
    CONTEXT_TABLE,
    CONTEXT_TARGET_COLUMNS,
    LEGAL_RULE_TABLE,
    PUBLICATION_TABLE,
    WATCHLIST_TABLE,
)

_STATES = "('fired', 'not_fired', 'unknown')"

indicator_watchlist = Table(
    WATCHLIST_TABLE,
    Base.metadata,
    Column("dataset_id", Text, primary_key=True),
    Column("tender_id", String(32), primary_key=True),
    Column("buyer_id", Text, nullable=True),
    Column("regime_date", Date, nullable=False),
    Column("region", Text, nullable=True),
    Column("cpv2", Text, nullable=True),
    Column("amount_band", Text, nullable=False),
    Column("tender_value", Numeric(18, 2), nullable=False),
    Column("level", SmallInteger, nullable=False),
    Column("fired_count", SmallInteger, nullable=False),
    Column("i1_state", Text, nullable=False),
    Column("i2_state", Text, nullable=False),
    Column("i3_state", Text, nullable=False),
    Column("i4_state", Text, nullable=False),
    Column("fired_rules", JSONB, nullable=False),
    Column("threshold_amount", Numeric(18, 2), nullable=True),
    Column("threshold_basis", Text, nullable=True),
    Column("value_to_threshold_ratio", Float, nullable=True),
    Column("series_id", Text, nullable=True),
    Column("series_total", Numeric(18, 2), nullable=True),
    Column("series_n_members", BigInteger, nullable=True),
    Column("series_member_ids", JSONB, nullable=True),
    Column("buyer_hhi_window", Float, nullable=True),
    Column("top_supplier_share_window", Float, nullable=True),
    Column("buyer_procedures_365d", BigInteger, nullable=True),
    Column("pair_prior_count_365d", BigInteger, nullable=True),
    Column("pair_censored_365d", Boolean, nullable=True),
    Column("buyer_rank", BigInteger, nullable=True),
    Column("queue_position", BigInteger, nullable=False),
    ForeignKeyConstraint(["dataset_id"], ["dataset_publication.dataset_id"], ondelete="CASCADE"),
    CheckConstraint("level BETWEEN 1 AND 3", name="level"),
    CheckConstraint("fired_count BETWEEN 0 AND 4", name="fired_count"),
    CheckConstraint(
        f"i1_state IN {_STATES} AND i2_state IN {_STATES} AND i3_state IN {_STATES} AND i4_state IN {_STATES}",
        name="states",
    ),
    CheckConstraint("threshold_basis IN ('band', 'series')", name="threshold_basis"),
    CheckConstraint("buyer_rank >= 1", name="buyer_rank"),
)

indicator_watchlist_publication = Table(
    PUBLICATION_TABLE,
    Base.metadata,
    Column("dataset_id", Text, primary_key=True),
    Column("watchlist_id", Text, nullable=False),
    Column("rules_version", Text, nullable=False),
    Column("manifest", JSONB, nullable=False),
    Column("published_at", TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")),
    ForeignKeyConstraint(["dataset_id"], ["dataset_publication.dataset_id"], ondelete="CASCADE"),
)

tender_indicator_context = Table(
    CONTEXT_TABLE,
    Base.metadata,
    Column("dataset_id", Text, primary_key=True),
    *(
        Column(
            c.name,
            c.type,
            primary_key=c.name == "tender_id",
            nullable=c.name
            not in {"tender_id", "fired_count", "fired_rules", "i1_state", "i2_state", "i3_state", "i4_state"},
        )
        for c in indicator_watchlist.columns
        if c.name in CONTEXT_TARGET_COLUMNS
    ),
    Column("series_threshold", Numeric(18, 2), nullable=True),
    Column("series_value_to_threshold_ratio", Float, nullable=True),
    Column("category", Text, nullable=True),
    Column("legal_threshold", Numeric(18, 2), nullable=True),
    Column("legal_value_to_threshold_ratio", Float, nullable=True),
    ForeignKeyConstraint(["dataset_id"], ["dataset_publication.dataset_id"], ondelete="CASCADE"),
    CheckConstraint("level BETWEEN 1 AND 3", name="level"),
    CheckConstraint("fired_count BETWEEN 0 AND 4", name="fired_count"),
    CheckConstraint(
        f"i1_state IN {_STATES} AND i2_state IN {_STATES} AND i3_state IN {_STATES} AND i4_state IN {_STATES}",
        name="states",
    ),
    CheckConstraint("threshold_basis IN ('band', 'series')", name="threshold_basis"),
)

legal_rule = Table(
    LEGAL_RULE_TABLE,
    Base.metadata,
    Column("rule_version", Text, primary_key=True),
    Column("row_no", Integer, primary_key=True),
    Column("valid_from", Date, nullable=False),
    Column("valid_to", Date, nullable=True),
    Column("category", Text, nullable=False),
    Column("buyer_kind", Text, nullable=False),
    Column("threshold", Numeric(18, 2), nullable=False),
    Column("obligation", Text, nullable=False),
    Column("disclosure", Text, nullable=False),
    Column("legal_source", Text, nullable=False),
    Column("legal_article", Text, nullable=False, server_default=text("''")),
)
