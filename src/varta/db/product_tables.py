from decimal import Decimal

from sqlalchemy import (
    TIMESTAMP,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Date,
    Float,
    ForeignKeyConstraint,
    Index,
    Numeric,
    String,
    Table,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB

from varta.db.base import Base
from varta.db.product_schema import PRODUCT_TABLES

type ProductColumnType = (
    Text | String | BigInteger | Float[float] | Boolean | Date | Numeric[Decimal] | JSONB | TIMESTAMP
)

Table(
    "region_summary",
    Base.metadata,
    Column("dataset_id", Text, primary_key=True),
    Column("region", Text, primary_key=True),
    Column("currency", Text, primary_key=True),
    Column("disclosure", Text, primary_key=True),
    Column("n_catalog", BigInteger, nullable=False),
    Column("n_scored", BigInteger, nullable=False),
    Column("n_top_1pct", BigInteger, nullable=False),
    Column("n_amount", BigInteger, nullable=False),
    Column("total_value", Numeric, nullable=True),
    ForeignKeyConstraint(["dataset_id"], ["dataset_publication.dataset_id"], ondelete="CASCADE"),
)

_TYPES: dict[str, ProductColumnType] = {
    "text": Text(),
    "varchar": String(32),
    "int8": BigInteger(),
    "float8": Float(),
    "bool": Boolean(),
    "date": Date(),
    "numeric": Numeric(18, 2),
    "jsonb": JSONB(),
    "timestamptz": TIMESTAMP(timezone=True),
}
_NULLABLE_COLUMNS: dict[str, frozenset[str]] = {
    "product_cpv": frozenset({"name_uk"}),
    "product_region": frozenset({"name_uk"}),
    "tender_features": frozenset(),
    "tender_suppliers": frozenset({"award_value"}),
    "buyer_summary": frozenset({"buyer_name", "top_share", "max_score", "first_date", "last_date", "priority_rate"}),
    "buyer_activity_monthly": frozenset({"total_value", "top_value"}),
    "buyer_supplier_summary": frozenset({"award_value", "first_date", "last_date"}),
    "buyer_supplier_amounts": frozenset(
        {"procedure_amount", "attributed_amount", "unattributed_amount", "unattributed_tender_ids"}
    ),
    "buyer_concentration_monthly": frozenset({"hhi", "top_supplier_share", "coverage", "award_value"}),
    "tender_series": frozenset({"total_value", "max_value", "threshold_value", "crosses_threshold"}),
    "series_members": frozenset(),
    "tender_monitorings": frozenset(
        {
            "status",
            "violation_occurred",
            "violation_types",
            "conclusion_published_at",
            "api_date_modified",
            "api_observed_at",
            "available_before_tender",
            "exclusion_reason",
        }
    ),
    "macro_summary": frozenset({"total_value", "first_date", "last_date"}),
}
_CHECKS = {
    "buyer_summary": {"counts": "n_top_1pct <= n_scored AND n_scored <= n_catalog"},
    "buyer_supplier_amounts": {"amounts": "procedure_amount = attributed_amount + unattributed_amount"},
    "buyer_concentration_monthly": {"hhi": "hhi BETWEEN 0 AND 1", "support": "n_observed <= n_candidates"},
    "tender_series": {"members": "n_members >= 2"},
}
_BUYER_TABLES = frozenset(
    {
        "buyer_activity_monthly",
        "buyer_supplier_summary",
        "buyer_supplier_amounts",
        "buyer_concentration_monthly",
        "tender_series",
    }
)
_TENDER_TABLES = frozenset({"tender_features", "tender_suppliers", "tender_monitorings", "series_members"})

dataset_publication = Table(
    "dataset_publication",
    Base.metadata,
    Column("dataset_id", Text, primary_key=True),
    Column("manifest", JSONB, nullable=False),
    Column("model_artifact", JSONB, nullable=False),
    Column("category_vocabulary", JSONB, nullable=False),
    Column("published_at", TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")),
)
active_dataset = Table(
    "active_dataset",
    Base.metadata,
    Column("singleton", Boolean, primary_key=True, server_default=text("true")),
    Column("dataset_id", Text, nullable=False),
    ForeignKeyConstraint(["dataset_id"], ["dataset_publication.dataset_id"]),
    CheckConstraint("singleton", name="singleton"),
)

for specification in PRODUCT_TABLES:
    contract = specification.copy
    if contract.name == "fact_tender":
        continue
    table = Table(
        contract.name,
        Base.metadata,
        Column("dataset_id", Text, primary_key=True),
        *(
            Column(
                name,
                Numeric(10, 9) if name == "max_score" else _TYPES[kind],
                primary_key=name in specification.key,
                nullable=name in _NULLABLE_COLUMNS[contract.name],
            )
            for name, kind in zip(contract.columns, contract.pg_types, strict=True)
        ),
        ForeignKeyConstraint(["dataset_id"], ["dataset_publication.dataset_id"]),
        *(CheckConstraint(expression, name=name) for name, expression in _CHECKS.get(contract.name, {}).items()),
    )
    if contract.name in _BUYER_TABLES:
        table.append_constraint(
            ForeignKeyConstraint(["dataset_id", "buyer_id"], ["buyer_summary.dataset_id", "buyer_summary.buyer_id"])
        )
    if contract.name in _TENDER_TABLES:
        table.append_constraint(
            ForeignKeyConstraint(["dataset_id", "tender_id"], ["fact_tender.dataset_id", "fact_tender.tender_id"])
        )
    if contract.name == "series_members":
        table.append_constraint(
            ForeignKeyConstraint(["dataset_id", "series_id"], ["tender_series.dataset_id", "tender_series.series_id"])
        )

Index(
    "ix_tender_features_indicator_values",
    Base.metadata.tables["tender_features"].c.features.op("->")(text("'indicator_values'")),
    postgresql_using="gin",
)

Index(
    "ix_buyer_summary_keyset",
    Base.metadata.tables["buyer_summary"].c.dataset_id,
    text("n_top_1pct DESC"),
    text("max_score DESC NULLS LAST"),
    text("buyer_id DESC"),
)
Index(
    "ix_buyer_summary_priority",
    Base.metadata.tables["buyer_summary"].c.dataset_id,
    text("priority_rate DESC NULLS LAST"),
    text("buyer_id DESC"),
)
Index(
    "ix_buyer_summary_catalog",
    Base.metadata.tables["buyer_summary"].c.dataset_id,
    text("n_catalog DESC"),
    text("buyer_id DESC"),
)
Index(
    "ix_tender_series_buyer",
    Base.metadata.tables["tender_series"].c.dataset_id,
    Base.metadata.tables["tender_series"].c.buyer_id,
    text("as_of DESC"),
    Base.metadata.tables["tender_series"].c.series_id,
)
Index(
    "ix_monitorings_tender",
    Base.metadata.tables["tender_monitorings"].c.dataset_id,
    Base.metadata.tables["tender_monitorings"].c.tender_id,
    Base.metadata.tables["tender_monitorings"].c.monitoring_id,
)

Index(
    "ix_series_members_tender",
    Base.metadata.tables["series_members"].c.dataset_id,
    Base.metadata.tables["series_members"].c.tender_id,
    Base.metadata.tables["series_members"].c.series_id,
)
Index(
    "ix_tender_suppliers_supplier",
    Base.metadata.tables["tender_suppliers"].c.dataset_id,
    Base.metadata.tables["tender_suppliers"].c.supplier_id,
    Base.metadata.tables["tender_suppliers"].c.tender_id,
    postgresql_where=text("attribution_known"),
)
Index(
    "ix_buyer_summary_search",
    func.to_tsvector(text("'simple'"), func.coalesce(Base.metadata.tables["buyer_summary"].c.buyer_name, text("''"))),
    postgresql_using="gin",
)
