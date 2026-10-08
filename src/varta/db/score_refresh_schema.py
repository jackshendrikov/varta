from dataclasses import dataclass
from typing import Final

from sqlalchemy.dialects.postgresql.base import PGDialect
from sqlalchemy.schema import DDLElement

from varta.db._copy_schema import CopyTable
from varta.db.product_schema import PRODUCT_TABLES, ProductTable

FILE_PREFIX: Final = "score_refresh_"
STAGE_PREFIX: Final = "score_refresh_stage_"

# Колонки fact_tender, значення яких залежать від бала моделі та страт; решта рядка від скорера не залежить.
FACT_REFRESHED: Final = (
    "score_final",
    "indicators",
    "score_unavailable_reason",
    "stratum",
    "stratum_n",
    "stratum_percentile",
    "priority_band",
    "buyer_rank",
    "tail_count",
    "tail_share",
    "top_1pct",
)
# Агрегати перераховуються цілком, але оновлюються лише ці колонки; решта мусить збігатися з уже завантаженими.
AGGREGATE_REFRESHED: Final = {
    "buyer_summary": ("n_scored", "n_top_1pct", "top_share", "max_score", "priority_rate"),
    "buyer_activity_monthly": ("n_scored", "n_top_1pct", "top_value"),
    "macro_summary": ("n_scored", "n_top_1pct"),
}


@dataclass(frozen=True, slots=True)
class RefreshTable:
    """Контракт однієї дельти: цільова таблиця, файл, ключ і колонки, що оновлюються."""

    target: str
    copy: CopyTable
    key: tuple[str, ...]
    refreshed: tuple[str, ...]
    batched: bool

    @property
    def stage(self) -> str:
        """Ім'я тимчасової (UNLOGGED) таблиці, що переживає перезапуск процесу."""
        return f"{STAGE_PREFIX}{self.target}"

    @property
    def static(self) -> tuple[str, ...]:
        """Колонки, які бал не змінює: для агрегатів вони слугують перевіркою тотожності сукупності."""
        skipped = {*self.key, *self.refreshed}
        return tuple(column for column in self.copy.columns if column not in skipped)


def _contract(product: ProductTable, columns: tuple[str, ...]) -> CopyTable:
    name = f"{FILE_PREFIX}{product.copy.name}"
    types = {column: product.copy.type_overrides[column] for column in columns if column in product.copy.type_overrides}
    return CopyTable(name, f"{name}.parquet", columns, types)


def _build() -> tuple[RefreshTable, ...]:
    products = {table.copy.name: table for table in PRODUCT_TABLES}
    fact = products["fact_tender"]
    features = products["tender_features"]
    tables = [
        RefreshTable("fact_tender", _contract(fact, ("tender_id", *FACT_REFRESHED)), fact.key, FACT_REFRESHED, True),
        RefreshTable("tender_features", _contract(features, features.copy.columns), features.key, ("features",), True),
    ]
    tables.extend(
        RefreshTable(name, _contract(products[name], products[name].copy.columns), products[name].key, refreshed, False)
        for name, refreshed in AGGREGATE_REFRESHED.items()
    )
    return tuple(tables)


REFRESH_TABLES: Final = _build()
ROW_TABLES: Final = tuple(table for table in REFRESH_TABLES if table.batched)
AGGREGATE_TABLES: Final = tuple(table for table in REFRESH_TABLES if not table.batched)


def compile_ddl(element: DDLElement) -> str:
    """Текст DDL діалектом PostgreSQL без підключення до БД."""
    return str(element.compile(dialect=PGDialect())).strip()  # type: ignore[no-untyped-call]  # конструктор діалекту SQLAlchemy без анотацій
