import json
import os
import random
import shutil
from collections.abc import Iterator
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import polars as pl
import psycopg
import pytest
from alembic import command
from alembic.config import Config

from varta.core.config import get_settings
from varta.core.exceptions import PipelineError, SchemaError
from varta.db.bulk_copy import build_conninfo, bulk_copy_gold

pytestmark = pytest.mark.integration

_ROOT = Path(__file__).resolve().parents[2]
_SCHEMA = "test_bulk_copy"
_FIXTURES = _ROOT / "tests" / "fixtures" / "gold"
_BATCH_SIZE = 40  # менше за 100 рядків фікстури - реально проганяє кілька батчів iter_slices


def _conninfo() -> str:
    return build_conninfo(get_settings().db)


def _alembic_config() -> Config:
    """Конфіг Alembic, націлений на пакетний каталог міграцій; URL будує env.py із налаштувань."""
    cfg = Config(str(_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT / "alembic"))
    return cfg


@pytest.fixture
def migration_schema() -> Iterator[Config]:
    """Ізольована схема з голими таблицями без індексів (0001, без 0002).

    У проді `just migrate` = `alembic upgrade head` = одразу 0002 з індексами - таблиці без
    індексів там не з'являються. Стан 0001 тут навмисний тестовий сценарій під ADR "індекси
    після bulk load": перевіряє, що bulk_copy_gold сам доводить схему до 0002, а не покладається
    на те, що індекси вже існують.
    """
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {_SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {_SCHEMA}")

    previous_pgoptions = os.environ.get("PGOPTIONS")
    os.environ["PGOPTIONS"] = f"-c search_path={_SCHEMA}"
    os.environ["ALEMBIC_VERSION_TABLE_SCHEMA"] = _SCHEMA
    try:
        cfg = _alembic_config()
        command.upgrade(cfg, "0001")
        yield cfg
    finally:
        if previous_pgoptions is None:
            os.environ.pop("PGOPTIONS", None)
        else:
            os.environ["PGOPTIONS"] = previous_pgoptions
        os.environ.pop("ALEMBIC_VERSION_TABLE_SCHEMA", None)
        with psycopg.connect(_conninfo(), autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {_SCHEMA} CASCADE")


@pytest.fixture
def bare_schema() -> Iterator[Config]:
    """Ізольована схема без жодної міграції - жодна з трьох таблиць fact_tender/dim_cpv/dim_region не існує."""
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


def _row_count(table: str) -> int:
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        row = conn.execute(f"SELECT count(*) FROM {table}").fetchone()
    assert row is not None
    return int(row[0])


def _indexes() -> set[str]:
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        rows = conn.execute("SELECT indexname FROM pg_indexes WHERE schemaname = %s", (_SCHEMA,)).fetchall()
    return {row[0] for row in rows}


def _explain_keyset() -> str:
    query = (
        "EXPLAIN SELECT tender_id FROM fact_tender WHERE score_final IS NOT NULL "
        "ORDER BY score_final DESC, tender_id DESC LIMIT 10"
    )
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        rows = conn.execute(query).fetchall()
    return "\n".join(row[0] for row in rows)


def _corrupted_gold_dir(tmp_path: Path) -> Path:
    """Копія фікстур із дубльованим tender_id у mart_tender - провал GOLD_CONTRACT (unique)."""
    directory = tmp_path / "gold"
    directory.mkdir()
    shutil.copy(_FIXTURES / "dim_cpv.parquet", directory / "dim_cpv.parquet")
    shutil.copy(_FIXTURES / "dim_region.parquet", directory / "dim_region.parquet")

    mart = pl.read_parquet(_FIXTURES / "mart_tender.parquet")
    # Рядок 1 отримує tender_id рядка 0 - другий рядок надалі відрізняється рештою колонок,
    # тож порушується лише unique, решта правил контракту лишаються дотриманими
    duplicated_id = mart[0, "tender_id"]
    corrupted = mart.with_columns(
        pl.when(pl.int_range(pl.len()) == 1)
        .then(pl.lit(duplicated_id))
        .otherwise(pl.col("tender_id"))
        .alias("tender_id")
    )
    corrupted.write_parquet(directory / "mart_tender.parquet")
    return directory


_FACT_TENDER_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "tender_code": pl.String,
    "year": pl.Int64,
    "published_date": pl.Datetime("us", "UTC"),
    "regime_date": pl.Date,
    "procurement_method_type": pl.String,
    "segment": pl.String,
    "cpv2": pl.String,
    "cpv4": pl.String,
    "cpv5": pl.String,
    "category": pl.String,
    "buyer_id": pl.String,
    "buyer_name": pl.String,
    "procuring_entity_id": pl.String,
    "procuring_entity_kind": pl.String,
    "region": pl.String,
    "supplier_id_hash": pl.String,
    "supplier_name": pl.String,
    "supplier_name_masked": pl.Boolean,
    "tender_value": pl.Decimal(18, 2),
    "award_value": pl.Decimal(18, 2),
    "contract_amount_net": pl.Decimal(18, 2),
    "currency": pl.String,
    "value_vat_included": pl.Boolean,
    "n_lots": pl.Int64,
    "cause_code": pl.String,
    "cause_title": pl.String,
    "threshold_applied": pl.Decimal(18, 2),
    "is_above_salient_threshold": pl.Boolean,
    "is_above_open_tender": pl.Boolean,
    "disclosure": pl.String,
    "enriched": pl.Boolean,
    "score_final": pl.Float64,
    "indicators": pl.String,
}


def _large_gold_dir(tmp_path: Path, n_rows: int) -> Path:
    """Gold-каталог зі скороченим mart_tender на n_rows рядків - для планувальникового тесту EXPLAIN.

    Емпірична перевірка планувальника підтвердила Index Only Scan лише на ~50 тис.
    синтетичних рядків: на десятках рядків planner завжди обирає Seq Scan+Sort, бо це
    дешевше за єдину сторінку таблиці. 100-рядкова комітована фікстура для цього
    непридатна за конструкцією - тут свідомо будується окремий, більший набір.
    """
    rng = random.Random(7)
    rows: list[dict[str, object]] = []
    for i in range(n_rows):
        day = date(2023, 6, 1 + (i % 28))
        scored = rng.random() < 0.8
        rows.append(
            {
                "tender_id": f"{i:032x}",
                "tender_code": f"UA-2023-06-{(i % 28) + 1:02d}-{i:06d}",
                "year": 2023,
                "published_date": datetime(day.year, day.month, day.day, 10, tzinfo=UTC),
                "regime_date": day,
                "procurement_method_type": "reporting",
                "segment": "A",
                "cpv2": "09",
                "cpv4": "0913",
                "cpv5": "09134",
                "category": "goods",
                "buyer_id": f"{i % 99_999_999:08d}",
                "buyer_name": f"Замовник №{i % 30}",
                "procuring_entity_id": f"{i % 99_999_999:08d}",
                "procuring_entity_kind": "general",
                "region": "м. Київ",
                "supplier_id_hash": f"hash{i:028x}",
                "supplier_name": None,
                # Службова колонка вітрини: предикат маскування ПІБ, порахований до хешування (логіка маскування ПІБ)
                "supplier_name_masked": False,
                "tender_value": Decimal(100_000 + i),
                "award_value": None,
                "contract_amount_net": None,
                "currency": "UAH",
                "value_vat_included": True,
                "n_lots": 1,
                "cause_code": None,
                "cause_title": None,
                "threshold_applied": None,
                "is_above_salient_threshold": None,
                "is_above_open_tender": None,
                "disclosure": "mandatory",
                "enriched": False,
                # Бал вітрини - вихід сигмоїди, тому синтетика теж лишається в межах ймовірності
                "score_final": (rng.randrange(0, 1_001) / 1000) if scored else None,
                "indicators": (
                    '{"base_value": -1.0, "contributions": {"log_amount": '
                    '{"value": 0.5, "contribution": 0.15, "observed": true}}, '
                    '"explanation_space": "log_odds", "model_id": "additive_context", '
                    '"output_link": "sigmoid", "raw_score": -0.85}'
                )
                if scored
                else "{}",
            }
        )

    directory = tmp_path / "gold_large"
    directory.mkdir()
    pl.DataFrame(rows, schema=_FACT_TENDER_SCHEMA, orient="row").write_parquet(directory / "mart_tender.parquet")
    shutil.copy(_FIXTURES / "dim_cpv.parquet", directory / "dim_cpv.parquet")
    shutil.copy(_FIXTURES / "dim_region.parquet", directory / "dim_region.parquet")
    return directory


def test_bulk_copy_gold_when_fixture_loaded_then_row_counts_match_fixture(migration_schema: Config) -> None:
    # Act
    report = bulk_copy_gold(_conninfo(), _FIXTURES, migration_schema, batch_size=_BATCH_SIZE)

    # Assert
    assert report.fact_tender_rows == pl.read_parquet(_FIXTURES / "mart_tender.parquet").height
    assert report.dim_cpv_rows == pl.read_parquet(_FIXTURES / "dim_cpv.parquet").height
    assert report.dim_region_rows == pl.read_parquet(_FIXTURES / "dim_region.parquet").height
    assert _row_count("fact_tender") == report.fact_tender_rows
    assert _row_count("dim_cpv") == report.dim_cpv_rows
    assert _row_count("dim_region") == report.dim_region_rows


def test_bulk_copy_gold_when_fixture_loaded_then_row_content_matches_fixture_exactly(migration_schema: Config) -> None:
    # Arrange: перший рядок фікстури зі скорингом і непорожніми indicators - те, що якраз впіймало б
    # дефект типу/масштабу грошей (конвеєр ознак, GOLD_CONTRACT) або зсув колонок COPY
    fixture_row = pl.read_parquet(_FIXTURES / "mart_tender.parquet").row(0, named=True)

    # Act
    bulk_copy_gold(_conninfo(), _FIXTURES, migration_schema, batch_size=_BATCH_SIZE)
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        row = conn.execute(
            "SELECT tender_value, score_final, indicators, segment FROM fact_tender WHERE tender_id = %s",
            (fixture_row["tender_id"],),
        ).fetchone()

    # Assert
    assert row is not None
    tender_value, score_final, indicators, segment = row
    assert tender_value == fixture_row["tender_value"]
    assert score_final == pytest.approx(fixture_row["score_final"])
    assert indicators == json.loads(fixture_row["indicators"])
    assert segment == fixture_row["segment"]


def test_bulk_copy_gold_when_run_twice_then_row_counts_do_not_duplicate(migration_schema: Config) -> None:
    # Act
    bulk_copy_gold(_conninfo(), _FIXTURES, migration_schema, batch_size=_BATCH_SIZE)
    report = bulk_copy_gold(_conninfo(), _FIXTURES, migration_schema, batch_size=_BATCH_SIZE)

    # Assert
    assert _row_count("fact_tender") == report.fact_tender_rows
    assert _row_count("dim_cpv") == report.dim_cpv_rows
    assert _row_count("dim_region") == report.dim_region_rows


def test_bulk_copy_gold_when_gold_contract_fails_then_stops_before_truncate(
    migration_schema: Config, tmp_path: Path
) -> None:
    # Arrange: перший вдалий прогін встановлює відомий стан бази
    good_report = bulk_copy_gold(_conninfo(), _FIXTURES, migration_schema, batch_size=_BATCH_SIZE)
    corrupted_dir = _corrupted_gold_dir(tmp_path)

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_id"):
        bulk_copy_gold(_conninfo(), corrupted_dir, migration_schema, batch_size=_BATCH_SIZE)

    # Дані не змінилися - TRUNCATE/COPY не встигли виконатись
    assert _row_count("fact_tender") == good_report.fact_tender_rows
    assert _row_count("dim_cpv") == good_report.dim_cpv_rows
    assert _row_count("dim_region") == good_report.dim_region_rows


def test_bulk_copy_gold_when_score_final_out_of_range_then_stops_before_truncate(
    migration_schema: Config, tmp_path: Path
) -> None:
    # Arrange
    good_report = bulk_copy_gold(_conninfo(), _FIXTURES, migration_schema, batch_size=_BATCH_SIZE)
    directory = tmp_path / "gold_bad_score"
    directory.mkdir()
    shutil.copy(_FIXTURES / "dim_cpv.parquet", directory / "dim_cpv.parquet")
    shutil.copy(_FIXTURES / "dim_region.parquet", directory / "dim_region.parquet")
    mart = pl.read_parquet(_FIXTURES / "mart_tender.parquet")
    mart = mart.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(pl.lit(1000.0)).otherwise(pl.col("score_final")).alias("score_final")
    )
    mart.write_parquet(directory / "mart_tender.parquet")

    # Act / Assert
    with pytest.raises(SchemaError, match="score_final"):
        bulk_copy_gold(_conninfo(), directory, migration_schema, batch_size=_BATCH_SIZE)
    assert _row_count("fact_tender") == good_report.fact_tender_rows


def test_bulk_copy_gold_when_schema_not_migrated_then_raises_pipeline_error_not_raw_psycopg_error(
    bare_schema: Config,
) -> None:
    # Arrange/Act/Assert: TRUNCATE на неіснуючій таблиці кидає сирий psycopg.errors.UndefinedTable -
    # bulk_copy_gold має перетворити його на типізований PipelineError, а не пропустити як є
    with pytest.raises(PipelineError):
        bulk_copy_gold(_conninfo(), _FIXTURES, bare_schema, batch_size=_BATCH_SIZE)


def test_bulk_copy_gold_when_loaded_then_migration_0002_indexes_exist(migration_schema: Config) -> None:
    # Act
    bulk_copy_gold(_conninfo(), _FIXTURES, migration_schema, batch_size=_BATCH_SIZE)

    # Assert
    assert "ix_fact_tender_score_keyset" in _indexes()


def test_bulk_copy_gold_when_loaded_at_scale_then_keyset_query_uses_index_only_scan(
    migration_schema: Config, tmp_path: Path
) -> None:
    # Arrange: див. докстрінг _large_gold_dir - потрібен масштаб, не 100-рядкова фікстура
    large_dir = _large_gold_dir(tmp_path, 60_000)

    # Act
    bulk_copy_gold(_conninfo(), large_dir, migration_schema, batch_size=5_000)
    plan = _explain_keyset()

    # Assert
    assert "Index Only Scan" in plan
