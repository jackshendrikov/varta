from dataclasses import dataclass
from typing import Final

from varta.db._copy_schema import FACT_TENDER, CopyTable


@dataclass(frozen=True, slots=True)
class ProductTable:
    """Задає явний контракт COPY та ключ у межах одного набору даних."""

    copy: CopyTable
    key: tuple[str, ...]


def _table(name: str, key: tuple[str, ...], fields: dict[str, str]) -> ProductTable:
    return ProductTable(CopyTable(name, f"{name}.parquet", tuple(fields), fields), key)


PRODUCT_TABLES: Final = (
    ProductTable(
        CopyTable(
            "fact_tender",
            "fact_tender.parquet",
            (
                *FACT_TENDER.columns,
                "tail_count",
                "tail_share",
                "top_1pct",
                "score_unavailable_reason",
                "supplier_attribution_known",
                "stratum",
                "stratum_n",
                "stratum_percentile",
                "priority_band",
                "buyer_rank",
            ),
            {
                **FACT_TENDER.type_overrides,
                "tail_count": "int8",
                "tail_share": "float8",
                "top_1pct": "bool",
                "supplier_attribution_known": "bool",
                "stratum_n": "int8",
                "stratum_percentile": "float8",
                "buyer_rank": "int8",
            },
        ),
        ("tender_id",),
    ),
    _table("product_cpv", ("cpv5",), {"cpv5": "text", "name_uk": "text", "known": "bool"}),
    _table("product_region", ("region",), {"region": "text", "name_uk": "text", "known": "bool"}),
    _table("tender_features", ("tender_id",), {"tender_id": "varchar", "features": "jsonb"}),
    _table(
        "tender_suppliers",
        ("tender_id", "supplier_id"),
        {"tender_id": "varchar", "supplier_id": "text", "attribution_known": "bool", "award_value": "numeric"},
    ),
    _table(
        "buyer_summary",
        ("buyer_id",),
        {
            "buyer_id": "text",
            "buyer_name": "text",
            "n_catalog": "int8",
            "n_scored": "int8",
            "n_top_1pct": "int8",
            "top_share": "float8",
            "max_score": "numeric",
            "first_date": "date",
            "last_date": "date",
            "n_enriched": "int8",
            "priority_rate": "float8",
        },
    ),
    _table(
        "buyer_activity_monthly",
        ("buyer_id", "month", "currency", "disclosure"),
        {
            "buyer_id": "text",
            "month": "date",
            "currency": "text",
            "disclosure": "text",
            "n_catalog": "int8",
            "n_scored": "int8",
            "n_top_1pct": "int8",
            "n_amount": "int8",
            "total_value": "numeric",
            "top_value": "numeric",
            "comparable": "bool",
        },
    ),
    _table(
        "buyer_supplier_summary",
        ("buyer_id", "supplier_id", "currency"),
        {
            "buyer_id": "text",
            "supplier_id": "text",
            "currency": "text",
            "n_tenders": "int8",
            "n_attributed": "int8",
            "award_value": "numeric",
            "first_date": "date",
            "last_date": "date",
        },
    ),
    _table(
        "buyer_supplier_amounts",
        ("buyer_id", "currency"),
        {
            "buyer_id": "text",
            "currency": "text",
            "n_procedures": "int8",
            "n_amount": "int8",
            "procedure_amount": "numeric",
            "attributed_amount": "numeric",
            "unattributed_amount": "numeric",
            "unattributed_n_procedures": "int8",
            "unattributed_tender_ids": "jsonb",
        },
    ),
    _table(
        "buyer_concentration_monthly",
        ("buyer_id", "as_of"),
        {
            "buyer_id": "text",
            "as_of": "date",
            "window_start": "date",
            "hhi": "float8",
            "top_supplier_share": "float8",
            "n_candidates": "int8",
            "n_observed": "int8",
            "coverage": "float8",
            "left_censored": "bool",
            "deferred_censored": "bool",
            "award_dates_observed": "int8",
            "award_value": "numeric",
        },
    ),
    _table(
        "tender_series",
        ("series_id",),
        {
            "series_id": "text",
            "buyer_id": "text",
            "supplier_id": "text",
            "cpv5": "text",
            "currency": "text",
            "as_of": "date",
            "start_date": "date",
            "n_members": "int8",
            "total_value": "numeric",
            "max_value": "numeric",
            "threshold_value": "numeric",
            "crosses_threshold": "bool",
            "exclusions": "jsonb",
            "attribution_known": "bool",
        },
    ),
    _table("series_members", ("series_id", "tender_id"), {"series_id": "text", "tender_id": "varchar"}),
    _table(
        "tender_monitorings",
        ("monitoring_id", "tender_id"),
        {
            "monitoring_id": "text",
            "tender_id": "varchar",
            "status": "text",
            "violation_occurred": "bool",
            "violation_types": "jsonb",
            "conclusion_published_at": "timestamptz",
            "api_date_modified": "timestamptz",
            "api_observed_at": "timestamptz",
            "available_before_tender": "bool",
            "exclusion_reason": "text",
        },
    ),
    _table(
        "macro_summary",
        ("dimension", "key", "currency", "disclosure"),
        {
            "dimension": "text",
            "key": "text",
            "currency": "text",
            "disclosure": "text",
            "n_catalog": "int8",
            "n_scored": "int8",
            "n_top_1pct": "int8",
            "n_enriched": "int8",
            "n_amount": "int8",
            "total_value": "numeric",
            "first_date": "date",
            "last_date": "date",
            "comparable": "bool",
        },
    ),
)
