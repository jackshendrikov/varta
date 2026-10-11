from typing import Final

from varta.db._copy_schema import CopyTable

WATCHLIST_TABLE: Final = "indicator_watchlist"
PUBLICATION_TABLE: Final = "indicator_watchlist_publication"
LEGAL_RULE_TABLE: Final = "legal_rule"
CONTEXT_TABLE: Final = "tender_indicator_context"
QUEUE_INDEX: Final = "ix_indicator_watchlist_queue"
INDEX_NAMES: Final = (QUEUE_INDEX,)

# Порядок і типи колонок збігаються з Parquet вітрини; суми в ньому лежать цілими копійками
WATCHLIST_COPY: Final = CopyTable(
    name=WATCHLIST_TABLE,
    file_name=f"{WATCHLIST_TABLE}.parquet",
    columns=(
        "tender_id",
        "buyer_id",
        "regime_date",
        "region",
        "cpv2",
        "amount_band",
        "tender_value_kop",
        "level",
        "fired_count",
        "i1_state",
        "i2_state",
        "i3_state",
        "i4_state",
        "fired_rules",
        "threshold_amount_kop",
        "threshold_basis",
        "value_to_threshold_ratio",
        "series_id",
        "series_total_kop",
        "series_n_members",
        "series_member_ids",
        "buyer_hhi_window",
        "top_supplier_share_window",
        "buyer_procedures_365d",
        "pair_prior_count_365d",
        "pair_censored_365d",
        "buyer_rank",
        "queue_position",
    ),
    type_overrides={
        "tender_id": "varchar",
        "regime_date": "date",
        "tender_value_kop": "int8",
        "level": "int2",
        "fired_count": "int2",
        "fired_rules": "jsonb",
        "threshold_amount_kop": "int8",
        "value_to_threshold_ratio": "float8",
        "series_total_kop": "int8",
        "series_n_members": "int8",
        "series_member_ids": "jsonb",
        "buyer_hhi_window": "float8",
        "top_supplier_share_window": "float8",
        "buyer_procedures_365d": "int8",
        "pair_prior_count_365d": "int8",
        "pair_censored_365d": "bool",
        "buyer_rank": "int8",
        "queue_position": "int8",
    },
)

# Картка потребує лише станів, доказів і підготовленого правового відношення.
_CONTEXT_EXCLUDED: Final = {"buyer_id", "regime_date", "region", "cpv2", "amount_band", "buyer_rank", "queue_position"}
CONTEXT_COPY: Final = CopyTable(
    name=CONTEXT_TABLE,
    file_name=f"{CONTEXT_TABLE}.parquet",
    columns=tuple(c for c in WATCHLIST_COPY.columns if c not in _CONTEXT_EXCLUDED)
    + (
        "series_threshold_kop",
        "series_value_to_threshold_ratio",
        "category",
        "legal_threshold_kop",
        "legal_value_to_threshold_ratio",
    ),
    type_overrides={
        **WATCHLIST_COPY.type_overrides,
        "series_threshold_kop": "int8",
        "series_value_to_threshold_ratio": "float8",
        "legal_threshold_kop": "int8",
        "legal_value_to_threshold_ratio": "float8",
    },
)

# Типи тимчасової таблиці: PostgreSQL-тип кожної колонки Parquet до перетворення копійок на NUMERIC
_STAGE_TYPES: Final = {
    "varchar": "varchar(32)",
    "int2": "smallint",
    "int8": "bigint",
    "float8": "double precision",
    "bool": "boolean",
    "jsonb": "jsonb",
    "date": "date",
    "text": "text",
}
STAGE_TABLE: Final = "stage_indicator_watchlist"
STAGE_DDL: Final = (
    f"CREATE TEMP TABLE {STAGE_TABLE} ("
    + ", ".join(
        f"{column} {_STAGE_TYPES[kind]}"
        for column, kind in zip(WATCHLIST_COPY.columns, WATCHLIST_COPY.pg_types, strict=True)
    )
    + ") ON COMMIT DROP"
)

# Копійки з Parquet стають NUMERIC(18,2) цілочисельним діленням без проміжного float
_MONEY_COLUMNS: Final = {
    "tender_value_kop": "tender_value",
    "threshold_amount_kop": "threshold_amount",
    "series_total_kop": "series_total",
    "series_threshold_kop": "series_threshold",
    "legal_threshold_kop": "legal_threshold",
}
TARGET_COLUMNS: Final = tuple(_MONEY_COLUMNS.get(column, column) for column in WATCHLIST_COPY.columns)
SOURCE_EXPRESSIONS: Final = tuple(
    f"{column}::numeric / 100" if column in _MONEY_COLUMNS else column for column in WATCHLIST_COPY.columns
)
CONTEXT_TARGET_COLUMNS: Final = tuple(_MONEY_COLUMNS.get(c, c) for c in CONTEXT_COPY.columns)
CONTEXT_SOURCE_EXPRESSIONS: Final = tuple(
    f"{c}::numeric / 100" if c in _MONEY_COLUMNS else c for c in CONTEXT_COPY.columns
)
CONTEXT_STAGE: Final = "stage_tender_indicator_context"
CONTEXT_STAGE_DDL: Final = (
    f"CREATE TEMP TABLE {CONTEXT_STAGE} ("
    + ", ".join(f"{c} {_STAGE_TYPES[t]}" for c, t in zip(CONTEXT_COPY.columns, CONTEXT_COPY.pg_types, strict=True))
    + ") ON COMMIT DROP"
)

QUEUE_INDEX_DDL: Final = (
    f"CREATE INDEX {QUEUE_INDEX} ON {WATCHLIST_TABLE} "
    "(dataset_id, level, fired_count DESC, regime_date DESC, tender_id) INCLUDE (buyer_rank)"
)

# Довідник норм малий, тож індекс лише забезпечує точковий пошук норми за версією, типом замовника, порогом і датою
LEGAL_RULE_INDEX: Final = "ix_legal_rule_lookup"
LEGAL_RULE_INDEX_DDL: Final = (
    f"CREATE INDEX IF NOT EXISTS {LEGAL_RULE_INDEX} ON {LEGAL_RULE_TABLE} "
    "(rule_version, buyer_kind, threshold, valid_from)"
)

LEGAL_RULE_COLUMNS: Final = (
    "rule_version",
    "row_no",
    "valid_from",
    "valid_to",
    "category",
    "buyer_kind",
    "threshold",
    "obligation",
    "disclosure",
    "legal_source",
    "legal_article",
)
LEGAL_RULE_TYPES: Final = ("text", "int4", "date", "date", "text", "text", "numeric", "text", "text", "text", "text")
