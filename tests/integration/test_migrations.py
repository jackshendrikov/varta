import os
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from varta.core.config import get_settings

pytestmark = pytest.mark.integration

_ROOT = Path(__file__).resolve().parents[2]
_SCHEMA = "test_migrations"

_EXPECTED_TABLES = {"fact_tender", "dim_cpv", "dim_region", "meta_pipeline_run"}
_EXPECTED_INDEXES = {
    "ix_fact_tender_score_keyset",
    "ix_fact_tender_cpv5",
    "ix_fact_tender_region",
    "ix_fact_tender_segment",
    "ix_fact_tender_regime_date",
    "ix_fact_tender_search",
    "ix_meta_pipeline_run_run_id",
}


def _conninfo() -> str:
    db = get_settings().db
    return f"host={db.host} port={db.port} dbname={db.db} user={db.user} password={db.password.get_secret_value()}"


def _alembic_config() -> Config:
    """Конфіг Alembic, націлений на пакетний каталог міграцій; URL будує env.py із налаштувань."""
    cfg = Config(str(_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT / "alembic"))
    return cfg


@pytest.fixture
def migration_schema() -> Iterator[Config]:
    """Ізольована схема для прогону міграцій: downgrade base не чіпає робочі таблиці."""
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {_SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {_SCHEMA}")

    previous_pgoptions = os.environ.get("PGOPTIONS")
    os.environ["PGOPTIONS"] = f"-c search_path={_SCHEMA}"
    os.environ["ALEMBIC_VERSION_TABLE_SCHEMA"] = _SCHEMA
    try:
        yield _alembic_config()
    finally:
        if previous_pgoptions is None:
            os.environ.pop("PGOPTIONS", None)
        else:
            os.environ["PGOPTIONS"] = previous_pgoptions
        os.environ.pop("ALEMBIC_VERSION_TABLE_SCHEMA", None)
        with psycopg.connect(_conninfo(), autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {_SCHEMA} CASCADE")


def _tables() -> set[str]:
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = %s", (_SCHEMA,)
        ).fetchall()
    return {row[0] for row in rows}


def _indexes() -> set[str]:
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        rows = conn.execute("SELECT indexname FROM pg_indexes WHERE schemaname = %s", (_SCHEMA,)).fetchall()
    return {row[0] for row in rows}


def _index_def(name: str) -> str:
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        row = conn.execute(
            "SELECT pg_get_indexdef(c.oid) FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE c.relname = %s AND n.nspname = %s",
            (name, _SCHEMA),
        ).fetchone()
    assert row is not None
    return str(row[0])


def test_upgrade_head_when_applied_then_all_tables_and_indexes_exist(migration_schema: Config) -> None:
    # Act
    command.upgrade(migration_schema, "head")

    # Assert
    assert _tables() >= _EXPECTED_TABLES
    assert _indexes() >= _EXPECTED_INDEXES


def test_upgrade_head_when_applied_then_keyset_index_is_descending_on_both_columns(migration_schema: Config) -> None:
    # Act
    command.upgrade(migration_schema, "head")
    definition = _index_def("ix_fact_tender_score_keyset")

    # Assert
    assert "score_final DESC" in definition
    assert "tender_id DESC" in definition
    # Частковий індекс: неоцінені рядки (score_final IS NULL) виключені з keyset-обходу
    assert "WHERE" in definition
    assert "score_final IS NOT NULL" in definition


def test_downgrade_base_when_applied_then_tables_and_indexes_removed(migration_schema: Config) -> None:
    # Arrange
    command.upgrade(migration_schema, "head")

    # Act
    command.downgrade(migration_schema, "base")

    # Assert
    assert _EXPECTED_TABLES & _tables() == set()
    assert _EXPECTED_INDEXES & _indexes() == set()


def test_upgrade_when_stopped_at_0001_then_indexes_absent_then_added_by_0002(migration_schema: Config) -> None:
    # Act / Assert: голі таблиці до 0002 - завантаження може йти по них
    command.upgrade(migration_schema, "0001")
    assert _tables() >= _EXPECTED_TABLES
    assert _EXPECTED_INDEXES & _indexes() == set()

    command.upgrade(migration_schema, "0002")
    assert _indexes() >= _EXPECTED_INDEXES


def test_upgrade_0010_when_rows_exist_then_new_columns_null_and_partial_indexes_exclude_them(
    migration_schema: Config,
) -> None:
    # Arrange
    command.upgrade(migration_schema, "0009")
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        conn.execute(
            "INSERT INTO fact_tender (tender_id, tender_code, year, regime_date, procurement_method_type, segment, "
            "enriched, score_final) VALUES ('synthetic', 'SYNTHETIC', 2025, DATE '2025-01-01', 'reporting', 'A', "
            "true, 0.5)",
            prepare=False,
        )

    # Act
    command.upgrade(migration_schema, "head")

    # Assert
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        row = conn.execute(
            "SELECT stratum, stratum_n, stratum_percentile, priority_band, buyer_rank FROM fact_tender"
        ).fetchone()
    assert row == (None,) * 5
    percentile = _index_def("ix_fact_tender_percentile_keyset")
    assert "stratum_percentile DESC, score_final DESC, tender_id DESC" in percentile
    assert "stratum_percentile IS NOT NULL" in percentile
    assert "priority_band = ANY" in _index_def("ix_fact_tender_band_keyset")
    assert "priority_rate DESC NULLS LAST, buyer_id DESC" in _index_def("ix_buyer_summary_priority")


def test_downgrade_0010_when_applied_then_new_columns_and_indexes_removed(migration_schema: Config) -> None:
    command.upgrade(migration_schema, "head")

    command.downgrade(migration_schema, "0009")

    assert {
        "ix_fact_tender_percentile_keyset",
        "ix_fact_tender_band_keyset",
        "ix_buyer_summary_priority",
    } & _indexes() == set()
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        columns = {
            row[0]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_schema = %s", (_SCHEMA,)
            ).fetchall()
        }
    assert not {"stratum", "stratum_n", "stratum_percentile", "priority_band", "buyer_rank", "priority_rate"} & columns
