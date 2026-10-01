from dataclasses import dataclass, field
from typing import Final


@dataclass(frozen=True, slots=True)
class CopyTable:
    """Опис файлу gold, колонок і типів PostgreSQL для COPY."""

    name: str
    file_name: str
    columns: tuple[str, ...]
    type_overrides: dict[str, str] = field(default_factory=dict)

    @property
    def pg_types(self) -> tuple[str, ...]:
        """Повертає типи PostgreSQL у порядку колонок із text за замовчуванням."""
        return tuple(self.type_overrides.get(column, "text") for column in self.columns)


FACT_TENDER: Final = CopyTable(
    name="fact_tender",
    file_name="mart_tender.parquet",
    columns=(
        "tender_id",
        "tender_code",
        "year",
        "published_date",
        "regime_date",
        "procurement_method_type",
        "segment",
        "cpv2",
        "cpv4",
        "cpv5",
        "category",
        "buyer_id",
        "buyer_name",
        "procuring_entity_id",
        "procuring_entity_kind",
        "region",
        "supplier_id_hash",
        "supplier_name",
        "tender_value",
        "award_value",
        "contract_amount_net",
        "currency",
        "value_vat_included",
        "n_lots",
        "cause_code",
        "cause_title",
        "threshold_applied",
        "is_above_salient_threshold",
        "is_above_open_tender",
        "disclosure",
        "enriched",
        "score_final",
        "indicators",
    ),
    type_overrides={
        "tender_id": "varchar",
        "year": "int2",
        "published_date": "timestamptz",
        "regime_date": "date",
        "tender_value": "numeric",
        "award_value": "numeric",
        "contract_amount_net": "numeric",
        "value_vat_included": "bool",
        "n_lots": "int2",
        "threshold_applied": "numeric",
        "is_above_salient_threshold": "bool",
        "is_above_open_tender": "bool",
        "enriched": "bool",
        "score_final": "numeric",
        "indicators": "jsonb",
    },
)

DIM_CPV: Final = CopyTable("dim_cpv", "dim_cpv.parquet", ("cpv5", "cpv4", "cpv2", "name_uk", "category"))
DIM_REGION: Final = CopyTable("dim_region", "dim_region.parquet", ("region", "name_uk"))
