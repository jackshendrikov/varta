from pathlib import Path

import pytest
from sqlalchemy import Numeric

from varta.db import orm_models  # noqa: F401
from varta.db.base import Base
from varta.db.product_schema import PRODUCT_TABLES
from varta.db.watchlist_schema import (
    CONTEXT_COPY,
    CONTEXT_TARGET_COLUMNS,
    INDEX_NAMES,
    LEGAL_RULE_COLUMNS,
    LEGAL_RULE_TYPES,
    SOURCE_EXPRESSIONS,
    STAGE_DDL,
    TARGET_COLUMNS,
    WATCHLIST_COPY,
)

_ROOT = Path(__file__).resolve().parents[3]
_NEW_TABLES = ("indicator_watchlist", "indicator_watchlist_publication", "legal_rule")
_MIGRATION = _ROOT / "alembic" / "versions" / "0013_indicator_watchlist.py"


def test_orm_table_when_compared_with_copy_contract_then_columns_match_in_order() -> None:
    # Arrange
    table = Base.metadata.tables["indicator_watchlist"]

    # Act
    columns = [column.name for column in table.columns if column.name != "dataset_id"]

    # Assert
    assert columns == list(TARGET_COLUMNS)
    assert {column.name for column in table.primary_key.columns} == {"dataset_id", "tender_id"}


def test_orm_money_columns_when_inspected_then_numeric_18_2() -> None:
    # Arrange
    table = Base.metadata.tables["indicator_watchlist"]

    # Assert
    for name in ("tender_value", "threshold_amount", "series_total"):
        column_type = table.columns[name].type
        assert isinstance(column_type, Numeric)
        assert (column_type.precision, column_type.scale) == (18, 2)
    assert Base.metadata.tables["legal_rule"].columns["threshold"].type.precision == 18  # type: ignore[attr-defined]


def test_card_context_when_compared_with_copy_then_columns_money_and_primary_key_match() -> None:
    table = Base.metadata.tables["tender_indicator_context"]

    assert [c.name for c in table.columns if c.name != "dataset_id"] == list(CONTEXT_TARGET_COLUMNS)
    assert set(table.primary_key.columns.keys()) == {"dataset_id", "tender_id"}
    assert table.columns["level"].nullable
    assert dict(zip(CONTEXT_COPY.columns, CONTEXT_COPY.pg_types, strict=True))["legal_threshold_kop"] == "int8"
    for name in ("series_threshold", "legal_threshold"):
        kind = table.columns[name].type
        assert isinstance(kind, Numeric) and (kind.precision, kind.scale) == (18, 2)


def test_copy_contract_when_money_columns_then_kopecks_are_int8_and_divided_exactly() -> None:
    # Arrange
    types = dict(zip(WATCHLIST_COPY.columns, WATCHLIST_COPY.pg_types, strict=True))
    expressions = dict(zip(WATCHLIST_COPY.columns, SOURCE_EXPRESSIONS, strict=True))

    # Assert
    for name in ("tender_value_kop", "threshold_amount_kop", "series_total_kop"):
        assert types[name] == "int8"
        assert expressions[name] == f"{name}::numeric / 100"
        assert "float" not in STAGE_DDL.split(f"{name} ")[1].split(",")[0]


def test_stage_ddl_when_built_then_declares_every_parquet_column_once() -> None:
    # Assert
    for name in WATCHLIST_COPY.columns:
        assert STAGE_DDL.count(f" {name} ") + STAGE_DDL.count(f"({name} ") == 1
    assert STAGE_DDL.endswith("ON COMMIT DROP")


def test_legal_rule_when_compared_with_copy_contract_then_columns_and_types_agree() -> None:
    # Arrange
    table = Base.metadata.tables["legal_rule"]

    # Assert
    assert [column.name for column in table.columns] == list(LEGAL_RULE_COLUMNS)
    assert len(LEGAL_RULE_TYPES) == len(LEGAL_RULE_COLUMNS)


@pytest.mark.parametrize("table", _NEW_TABLES)
def test_migration_when_read_then_creates_every_orm_column(table: str) -> None:
    # Arrange
    source = _MIGRATION.read_text(encoding="utf-8")
    start = source.index(f"CREATE TABLE {table} (")
    body = source[start : source.index(')\n    """)', start)]

    # Assert
    for column in Base.metadata.tables[table].columns:
        assert column.name in body


def test_product_tables_when_listed_then_exclude_watchlist_tables() -> None:
    # Assert: PRODUCT_TABLES перебирає load-product, а manifest бази вимагає точного збігу файлів
    assert not set(_NEW_TABLES) & {table.copy.name for table in PRODUCT_TABLES}


@pytest.mark.parametrize("script", ("roles.sql", "verify_grants.sql"))
def test_grants_when_scripts_read_then_watchlist_tables_not_writable_by_api(script: str) -> None:
    # Arrange
    text = (_ROOT / "docker" / "postgres" / script).read_text(encoding="utf-8")

    # Assert: нові таблиці читаються за замовчуваними привілеями, а запис API лишається лише в auth/workspace
    for table in _NEW_TABLES:
        assert table not in text


def test_index_names_when_declared_then_use_prefix_ignored_by_autogenerate() -> None:
    # Arrange
    env = (_ROOT / "alembic" / "env.py").read_text(encoding="utf-8")

    # Assert
    assert all(name.startswith("ix_indicator_watchlist_") for name in INDEX_NAMES)
    assert "ix_indicator_watchlist_" in env
