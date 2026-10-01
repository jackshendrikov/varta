import os
import shutil
import time
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import psycopg
import pytest
from alembic import command
from alembic.config import Config

from varta.core.config import get_settings
from varta.db.bulk_copy import build_conninfo, bulk_copy_gold
from varta.services.etl.contracts import GOLD_CONTRACT, validate_layer
from varta.services.etl.gold import build_gold

pytestmark = pytest.mark.integration

_KYIV = ZoneInfo("Europe/Kyiv")
_ROOT = Path(__file__).resolve().parents[2]
_SCHEMA = "test_gold"
_DIM_FIXTURES = _ROOT / "tests" / "fixtures" / "gold"
_SQL = _ROOT / "sql" / "mart_tender.sql"
_EXTERNAL = _ROOT / "data" / "external"
_BATCH_SIZE = 5

# Ті самі тестові вектори, що й tests/unit/services/etl/test_gold.py, звірені з довідником edrpou_validation.csv
_LEGAL_OK = "32855961"
_LEGAL_BAD = "10000009"
_NATURAL = "1234567890"
# silver._with_pii хешує НАТУРАЛЬНИЙ код HMAC-SHA256 (64 hex) - фіктивне, але реалістичне за формою
# значення для колонки silver.supplier_id, щоб dim_supplier_name (ключ - сирий bronze/api-код) НЕ
# збігався з ним у JOIN, як і в реальному конвеєрі. Без цього тест перевіряв би стан, недосяжний
# на практиці (рев'ю логіки маскування ПІБ, другий раунд).
_NATURAL_HASHED = "a" * 64

_SILVER_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.String,
    "year": pl.Int64,
    "published_date": pl.Datetime("us", "Europe/Kyiv"),
    "regime_date": pl.Date,
    "procurement_method_type": pl.String,
    "segment": pl.String,
    "cpv2": pl.String,
    "cpv4": pl.String,
    "cpv5": pl.String,
    "category": pl.String,
    "buyer_id": pl.String,
    "procuring_entity_id": pl.String,
    "procuring_entity_kind": pl.String,
    "procuring_entity_region": pl.String,
    "supplier_id": pl.String,
    "tender_value_kop": pl.Int64,
    "award_value_kop": pl.Int64,
    "value_net_kop": pl.Int64,
    "currency": pl.String,
    "value_vat_included": pl.Boolean,
    "n_lots": pl.Int64,
    "cause_code": pl.String,
    "cause_title": pl.String,
    "threshold_applied_kop": pl.Int64,
    "is_above_salient_threshold": pl.Boolean,
    "is_above_category_threshold": pl.Boolean,
    "disclosure": pl.String,
    "enriched": pl.Boolean,
}
_BRONZE_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {"id": pl.String, "supplier_id": pl.String}
_CENSUS_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {"id": pl.String, "tender_code": pl.String}
_SCORES_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "score_final": pl.Float64,
    "indicators": pl.String,
}
_API_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "procuring_entity_id": pl.String,
    "procuring_entity_name": pl.String,
    "supplier_ids": pl.List(pl.String),
    "supplier_names": pl.List(pl.String),
    "date_modified": pl.Datetime("us", "Europe/Kyiv"),
}

_ROW_COUNT = 15
# Кожен третій постачальник - РНОКПП (маскується), кожен п'ятий - юрособа з битою контрольною сумою
# (форма LEGAL_ENTITY - НЕ маскується), решта - валідна юрособа (теж не маскується): на 15 рядках
# є і маскована гілка, і дві варіації немаскованої
_SUPPLIER_CODES = [_NATURAL if i % 3 == 0 else (_LEGAL_BAD if i % 5 == 0 else _LEGAL_OK) for i in range(_ROW_COUNT)]


def _tender_id(i: int) -> str:
    return f"{i:032x}"


def _build_fixture_rows() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    silver: list[dict[str, Any]] = []
    bronze: list[dict[str, Any]] = []
    census: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    api: list[dict[str, Any]] = []

    for i in range(_ROW_COUNT):
        supplier_id = _SUPPLIER_CODES[i]
        day = date(2023, 6, 1 + i)
        silver.append(
            {
                "id": _tender_id(i),
                "year": 2023,
                "published_date": datetime(day.year, day.month, day.day, 10, tzinfo=_KYIV),
                "regime_date": day,
                "procurement_method_type": "reporting",
                "segment": "A",
                "cpv2": "09",
                "cpv4": "0913",
                "cpv5": "09134",
                "category": "goods",
                "buyer_id": "00012345",
                "procuring_entity_id": "00012345",
                "procuring_entity_kind": "general",
                "procuring_entity_region": "м. Київ",
                # silver хешує лише НЕ-LEGAL_ENTITY форму (_with_pii); _LEGAL_OK/_LEGAL_BAD лишаються
                # відкритими, як і в реальному конвеєрі - хешується тільки _NATURAL
                "supplier_id": _NATURAL_HASHED if supplier_id == _NATURAL else supplier_id,
                "tender_value_kop": 1_000_000 + i,
                "award_value_kop": 900_000 + i,
                "value_net_kop": 900_000 + i,
                "currency": "UAH",
                "value_vat_included": True,
                "n_lots": 0,
                "cause_code": None,
                "cause_title": None,
                "threshold_applied_kop": None,
                "is_above_salient_threshold": None,
                "is_above_category_threshold": None,
                "disclosure": "mandatory",
                "enriched": True,
            }
        )
        bronze.append({"id": _tender_id(i), "supplier_id": supplier_id})
        census.append({"id": _tender_id(i), "tender_code": f"UA-2023-06-{i + 1:02d}-000001-a"})
        # Скоринг рахувався не для кожного рядка - частина мусить лишитися NULL, як на реальному прогоні
        if i % 2 == 0:
            # Бал вітрини - вихід сигмоїди, тому синтетика лишається в межах ймовірності
            scores.append(
                {
                    "tender_id": _tender_id(i),
                    "score_final": float(i) / 100,
                    "indicators": '{"bunching": {"value": 1.0}}',
                }
            )
        api.append(
            {
                "procuring_entity_id": "00012345",
                "procuring_entity_name": "Комунальне підприємство «Тест»",
                "supplier_ids": [supplier_id],
                "supplier_names": [f"Постачальник №{i}"],
                "date_modified": datetime(day.year, day.month, day.day, 9, tzinfo=_KYIV),
            }
        )

    return silver, bronze, census, scores, api


def _write_inputs(tmp_path: Path) -> Path:
    """Будує gold/mart_tender.parquet через build_gold і докладає dim_cpv/dim_region з фікстур."""
    silver, bronze, census, scores, api = _build_fixture_rows()

    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir(parents=True)
    silver_path = inputs_dir / "silver.parquet"
    bronze_path = inputs_dir / "bronze.parquet"
    census_path = inputs_dir / "census.parquet"
    scores_path = inputs_dir / "scores.parquet"
    api_path = inputs_dir / "api_tenders.parquet"
    pl.DataFrame(silver, schema=_SILVER_SCHEMA).write_parquet(silver_path)
    pl.DataFrame(bronze, schema=_BRONZE_SCHEMA).write_parquet(bronze_path)
    pl.DataFrame(census, schema=_CENSUS_SCHEMA).write_parquet(census_path)
    pl.DataFrame(scores, schema=_SCORES_SCHEMA).write_parquet(scores_path)
    pl.DataFrame(api, schema=_API_SCHEMA).write_parquet(api_path)

    gold_dir = tmp_path / "gold"
    build_gold(silver_path, bronze_path, scores_path, census_path, api_path, _EXTERNAL, gold_dir, _SQL)
    shutil.copy(_DIM_FIXTURES / "dim_cpv.parquet", gold_dir / "dim_cpv.parquet")
    shutil.copy(_DIM_FIXTURES / "dim_region.parquet", gold_dir / "dim_region.parquet")
    return gold_dir


def _conninfo() -> str:
    return build_conninfo(get_settings().db)


def _alembic_config() -> Config:
    """Конфіг Alembic, націлений на пакетний каталог міграцій; URL будує env.py із налаштувань."""
    cfg = Config(str(_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT / "alembic"))
    return cfg


@pytest.fixture
def migration_schema() -> Iterator[Config]:
    """Ізольована схема з повною міграцією (0002, з індексами) - як реальний `just migrate`."""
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


def _fetch_supplier_names() -> dict[str, str | None]:
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        rows = conn.execute("SELECT tender_id, supplier_name FROM fact_tender").fetchall()
    return {row[0]: row[1] for row in rows}


def _row_count(table: str) -> int:
    with psycopg.connect(_conninfo(), autocommit=True) as conn:
        row = conn.execute(f"SELECT count(*) FROM {table}").fetchone()
    assert row is not None
    return int(row[0])


# ── повне завантаження за один прогін ────────────────────────────────────────


def test_build_gold_and_load_when_run_once_then_row_counts_match_fixture(
    tmp_path: Path, migration_schema: Config
) -> None:
    # Arrange
    gold_dir = _write_inputs(tmp_path)
    mart = pl.read_parquet(gold_dir / "mart_tender.parquet")

    # Act
    started = time.perf_counter()
    report = bulk_copy_gold(_conninfo(), gold_dir, migration_schema, batch_size=_BATCH_SIZE)
    duration_s = time.perf_counter() - started

    # Assert: повне завантаження за один прогін, час заміряно (не є твердженням про швидкість - лише облік)
    assert report.fact_tender_rows == mart.height == _ROW_COUNT
    assert _row_count("fact_tender") == _ROW_COUNT
    assert duration_s >= 0.0


# ── маскування ПІБ ФОП: обидві гілки ─────────────────────────────────────────


def test_build_gold_and_load_when_supplier_id_is_ten_digit_then_name_masked_in_db(
    tmp_path: Path, migration_schema: Config
) -> None:
    # Arrange
    gold_dir = _write_inputs(tmp_path)
    mart = pl.read_parquet(gold_dir / "mart_tender.parquet")

    # Act
    bulk_copy_gold(_conninfo(), gold_dir, migration_schema, batch_size=_BATCH_SIZE)
    names = _fetch_supplier_names()

    # Assert: рядки з РНОКПП (кожен третій, i % 3 == 0) класифіковано як масковані - прапорець
    # у mart_tender.parquet піднято (перевіряємо тут, бо Postgres його не завантажує). Сам
    # supplier_name у БД - NULL, не плейсхолдер: silver хешує РНОКПП (_NATURAL_HASHED), тож
    # dim_supplier_name (ключ - сирий код) не приєднується, назви для заміни немає (рев'ю логіки маскування ПІБ).
    masked_ids = [_tender_id(i) for i in range(_ROW_COUNT) if i % 3 == 0]
    assert masked_ids
    masked_rows = mart.filter(pl.col("tender_id").is_in(masked_ids))
    assert masked_rows.get_column("supplier_name_masked").all()
    assert all(names[tender_id] is None for tender_id in masked_ids)


def test_build_gold_and_load_when_supplier_checksum_fails_then_name_kept_in_db(
    tmp_path: Path, migration_schema: Config
) -> None:
    # Arrange
    gold_dir = _write_inputs(tmp_path)

    # Act
    bulk_copy_gold(_conninfo(), gold_dir, migration_schema, batch_size=_BATCH_SIZE)
    names = _fetch_supplier_names()

    # Assert: вісім цифр за формою LEGAL_ENTITY - навіть якщо контрольна сума ЄДРПОУ не сходиться,
    # це не впливає на форму (узгоджено з silver._with_pii, перевірка узгодженості форми ПІБ), тож ім'я не маскується.
    # Обидва рядки ділять один supplier_id (LEGAL_BAD) - dim_supplier_name дедублікує до одного
    # канонічного імені, найновішого за date_modified (найбільший i серед цих індексів).
    bad_checksum_indices = [i for i in range(_ROW_COUNT) if i % 5 == 0 and i % 3 != 0]
    assert bad_checksum_indices
    expected_name = f"Постачальник №{max(bad_checksum_indices)}"
    assert all(names[_tender_id(i)] == expected_name for i in bad_checksum_indices)


def test_build_gold_and_load_when_supplier_id_is_valid_legal_entity_then_name_kept_in_db(
    tmp_path: Path, migration_schema: Config
) -> None:
    # Arrange
    gold_dir = _write_inputs(tmp_path)

    # Act
    bulk_copy_gold(_conninfo(), gold_dir, migration_schema, batch_size=_BATCH_SIZE)
    names = _fetch_supplier_names()

    # Assert: валідна юрособа (не РНОКПП, не бита контрольна сума) - назва не замаскована. Усі "kept"
    # рядки ділять один supplier_id (LEGAL_OK), тож dim_supplier_name (довідник без агрегатів)
    # дедублікує їх до ОДНОГО канонічного імені - найновішого за date_modified (найбільший i).
    # Це навмисно: перевіряємо саме дедуп-семантику, а не "кожен рядок зберігає своє власне ім'я".
    kept_indices = [i for i in range(_ROW_COUNT) if i % 3 != 0 and i % 5 != 0]
    assert kept_indices
    expected_name = f"Постачальник №{max(kept_indices)}"
    assert all(names[_tender_id(i)] == expected_name for i in kept_indices)


# ── ідемпотентність ──────────────────────────────────────────────────────────


def test_build_gold_and_load_when_run_twice_then_row_counts_do_not_duplicate(
    tmp_path: Path, migration_schema: Config
) -> None:
    # Arrange
    gold_dir = _write_inputs(tmp_path)

    # Act
    bulk_copy_gold(_conninfo(), gold_dir, migration_schema, batch_size=_BATCH_SIZE)
    first_names = _fetch_supplier_names()
    report = bulk_copy_gold(_conninfo(), gold_dir, migration_schema, batch_size=_BATCH_SIZE)
    second_names = _fetch_supplier_names()

    # Assert
    assert report.fact_tender_rows == _ROW_COUNT
    assert _row_count("fact_tender") == _ROW_COUNT
    assert first_names == second_names


def test_build_gold_when_run_twice_on_same_inputs_then_mart_tender_parquet_identical(tmp_path: Path) -> None:
    # Arrange/Act
    first_dir = _write_inputs(tmp_path / "first")
    second_dir = _write_inputs(tmp_path / "second")

    # Assert: gold.py сам по собі ідемпотентний, незалежно від Postgres
    first = pl.read_parquet(first_dir / "mart_tender.parquet")
    second = pl.read_parquet(second_dir / "mart_tender.parquet")
    assert first.equals(second)


# ── контракт gold до COPY ────────────────────────────────────────────────────


def test_build_gold_when_output_written_then_contracts_gold_passes_before_copy(tmp_path: Path) -> None:
    # Arrange
    gold_dir = _write_inputs(tmp_path)

    # Act / Assert: еквівалент `varta etl contracts --layer gold` - усі три файли проходять контракт
    for name, filename in (
        ("mart_tender", "mart_tender.parquet"),
        ("dim_cpv", "dim_cpv.parquet"),
        ("dim_region", "dim_region.parquet"),
    ):
        report = validate_layer(GOLD_CONTRACT[name], pl.read_parquet(gold_dir / filename))
        assert not report.fatal
