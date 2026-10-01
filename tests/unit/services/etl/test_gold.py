import json
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from tests.constants import INVALID_CHECKSUM_CODE, VALID_COMPANY_CODE_2
from varta.core.exceptions import IngestError, SchemaError
from varta.services.etl.contracts import GOLD_CONTRACT, validate_layer
from varta.services.etl.gold import GoldReport, build_gold

_KYIV = ZoneInfo("Europe/Kyiv")
_ROOT = Path(__file__).resolve().parents[4]
_EXTERNAL = _ROOT / "data" / "external"
_SQL = _ROOT / "sql" / "mart_tender.sql"

# Тестові вектори звірені з tests/unit/domain/test_identifiers.py - реальні коди над справжнім довідником
_LEGAL_OK = "32855961"  # контрольна сума сходиться - юрособа, не маскується
_LEGAL_BAD = INVALID_CHECKSUM_CODE  # вісім цифр, контрольна сума НЕ сходиться - форма LEGAL_ENTITY, не маскується
_NATURAL = VALID_COMPANY_CODE_2  # десять цифр РНОКПП - маскується (сирий код - лише в bronze/api, не в silver)
# silver._with_pii хешує РНОКПП HMAC-SHA256 (64 hex) до того, як він потрапляє в mart_tender.sql -
# використовуємо в фікстурах silver.supplier_id замість сирого _NATURAL, інакше dim_supplier_name
# (ключ - сирий bronze/api-код) хибно збігався б у JOIN, чого в реальному конвеєрі не буває.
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


def _tender_id(i: int) -> str:
    return f"{i:032x}"


def _silver_row(i: int, **overrides: object) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": _tender_id(i),
        "year": 2023,
        "published_date": datetime(2023, 6, 1, 12, tzinfo=_KYIV),
        "regime_date": date(2023, 6, 1),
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
        "supplier_id": _LEGAL_OK,
        "tender_value_kop": 9_900_000,
        "award_value_kop": 9_800_000,
        "value_net_kop": 9_800_000,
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
    return base | overrides


def _api_row(i: int, **overrides: object) -> dict[str, Any]:
    base: dict[str, Any] = {
        "procuring_entity_id": "00012345",
        "procuring_entity_name": "Комунальне підприємство «Тест»",
        "supplier_ids": [_LEGAL_OK],
        "supplier_names": ["ТОВ «Постачальник»"],
        "date_modified": datetime(2023, 6, 1, 9, tzinfo=_KYIV),
    }
    return base | overrides


def _write(tmp_path: Path, name: str, rows: list[dict[str, Any]], schema: dict[str, Any]) -> Path:
    path = tmp_path / f"{name}.parquet"
    pl.DataFrame(rows, schema=schema).write_parquet(path)
    return path


def _build(
    tmp_path: Path,
    silver: list[dict[str, Any]],
    bronze: list[dict[str, Any]],
    census: list[dict[str, Any]],
    scores: list[dict[str, Any]],
    api: list[dict[str, Any]],
) -> tuple[GoldReport, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    silver_path = _write(tmp_path, "silver", silver, _SILVER_SCHEMA)
    bronze_path = _write(tmp_path, "bronze", bronze, _BRONZE_SCHEMA)
    census_path = _write(tmp_path, "census", census, _CENSUS_SCHEMA)
    scores_path = _write(tmp_path, "scores", scores, _SCORES_SCHEMA)
    api_path = _write(tmp_path, "api_tenders", api, _API_SCHEMA)
    out_dir = tmp_path / "gold"

    report = build_gold(silver_path, bronze_path, scores_path, census_path, api_path, _EXTERNAL, out_dir, _SQL)

    mart = pl.read_parquet(out_dir / "mart_tender.parquet")
    dim_buyer = pl.read_parquet(out_dir / "dim_buyer_name.parquet")
    dim_supplier = pl.read_parquet(out_dir / "dim_supplier_name.parquet")
    return report, mart, dim_buyer, dim_supplier


# ── happy path ──────────────────────────────────────────────────────────────


def test_build_gold_when_legal_entity_checksum_ok_then_supplier_name_not_masked(tmp_path: Path) -> None:
    # Arrange
    silver = [_silver_row(0, supplier_id=_LEGAL_OK)]
    bronze = [{"id": _tender_id(0), "supplier_id": _LEGAL_OK}]
    census = [{"id": _tender_id(0), "tender_code": "UA-2023-06-01-000001-a"}]
    scores = [{"tender_id": _tender_id(0), "score_final": 0.5, "indicators": '{"bunching": {"value": 1.0}}'}]
    api = [_api_row(0, supplier_ids=[_LEGAL_OK], supplier_names=["ТОВ «Постачальник»"])]

    # Act
    _, mart, _, _ = _build(tmp_path, silver, bronze, census, scores, api)

    # Assert
    row = mart.row(0, named=True)
    assert row["supplier_name"] == "ТОВ «Постачальник»"
    assert row["supplier_name_masked"] is False
    assert row["tender_code"] == "UA-2023-06-01-000001-a"
    assert row["score_final"] == pytest.approx(0.5)
    assert row["buyer_name"] == "Комунальне підприємство «Тест»"


def test_build_gold_when_supplier_id_is_ten_digit_rnokpp_then_masked_flag_true_and_name_null(tmp_path: Path) -> None:
    # Arrange: silver несе ХЕШОВАНИЙ supplier_id (як реальний _with_pii), bronze/api - сирий РНОКПП,
    # з якого рахується прапорець. dim_supplier_name ключується сирим кодом, тож JOIN у mart_tender.sql
    # з хешованим silver.supplier_id не збігається - "Іванов Іван Іванович" у вітрину не потрапляє
    # взагалі, не лише під плейсхолдером (рев'ю логіки маскування ПІБ, другий раунд).
    silver = [_silver_row(0, supplier_id=_NATURAL_HASHED)]
    bronze = [{"id": _tender_id(0), "supplier_id": _NATURAL}]
    census = [{"id": _tender_id(0), "tender_code": "UA-2023-06-01-000001-a"}]
    scores: list[dict[str, Any]] = []
    api = [_api_row(0, supplier_ids=[_NATURAL], supplier_names=["Іванов Іван Іванович"])]

    # Act
    _, mart, _, _ = _build(tmp_path, silver, bronze, census, scores, api)

    # Assert
    row = mart.row(0, named=True)
    assert row["supplier_name_masked"] is True
    assert row["supplier_name"] is None


def test_build_gold_when_eight_digit_code_fails_checksum_then_name_kept(tmp_path: Path) -> None:
    # Arrange: 8 цифр за формою - LEGAL_ENTITY, навіть якщо контрольна сума не сходиться. Узгоджено
    # з silver._with_pii (перевірка узгодженості форми ПІБ): форма визначається структурою рядка, не контрольною сумою,
    # тож той самий код, який silver не хешує, gold не має маскувати інакше.
    silver = [_silver_row(0, supplier_id=_LEGAL_BAD)]
    bronze = [{"id": _tender_id(0), "supplier_id": _LEGAL_BAD}]
    census = [{"id": _tender_id(0), "tender_code": "UA-2023-06-01-000001-a"}]
    scores: list[dict[str, Any]] = []
    api = [_api_row(0, supplier_ids=[_LEGAL_BAD], supplier_names=["Постачальник з битою сумою"])]

    # Act
    _, mart, _, _ = _build(tmp_path, silver, bronze, census, scores, api)

    # Assert
    row = mart.row(0, named=True)
    assert row["supplier_name_masked"] is False
    assert row["supplier_name"] == "Постачальник з битою сумою"


def test_build_gold_when_score_missing_then_score_final_null_and_indicators_empty_object(tmp_path: Path) -> None:
    # Arrange
    silver = [_silver_row(0)]
    bronze = [{"id": _tender_id(0), "supplier_id": _LEGAL_OK}]
    census = [{"id": _tender_id(0), "tender_code": "UA-2023-06-01-000001-a"}]
    scores: list[dict[str, Any]] = []
    api = [_api_row(0)]

    # Act
    report, mart, _, _ = _build(tmp_path, silver, bronze, census, scores, api)

    # Assert
    row = mart.row(0, named=True)
    assert row["score_final"] is None
    assert json.loads(row["indicators"]) == {}
    assert report.unscored_rows == 1
    assert report.unscored_share == pytest.approx(1.0)


def test_build_gold_when_buyer_name_versioned_then_latest_date_modified_wins(tmp_path: Path) -> None:
    # Arrange: два записи API з тим самим buyer_id, різні назви й дати - тай-брейк детермінований
    silver = [_silver_row(0)]
    bronze = [{"id": _tender_id(0), "supplier_id": _LEGAL_OK}]
    census = [{"id": _tender_id(0), "tender_code": "UA-2023-06-01-000001-a"}]
    scores: list[dict[str, Any]] = []
    api = [
        _api_row(0, procuring_entity_name="Стара назва", date_modified=datetime(2022, 1, 1, tzinfo=_KYIV)),
        _api_row(0, procuring_entity_name="Нова назва", date_modified=datetime(2023, 1, 1, tzinfo=_KYIV)),
    ]

    # Act
    _, mart, dim_buyer, _ = _build(tmp_path, silver, bronze, census, scores, api)

    # Assert
    assert dim_buyer.height == 1
    assert dim_buyer.row(0, named=True)["buyer_name"] == "Нова назва"
    assert mart.row(0, named=True)["buyer_name"] == "Нова назва"


def test_build_gold_when_supplier_id_short_then_zero_padded_before_join(tmp_path: Path) -> None:
    # Arrange: API supplier_id без провідного нуля (CLAUDE.md §3), silver вже доповнений
    silver = [_silver_row(0, supplier_id="1234567".zfill(8))]
    bronze = [{"id": _tender_id(0), "supplier_id": "1234567".zfill(8)}]
    census = [{"id": _tender_id(0), "tender_code": "UA-2023-06-01-000001-a"}]
    scores: list[dict[str, Any]] = []
    api = [_api_row(0, supplier_ids=["1234567"], supplier_names=["ФОП без нуля"])]

    # Act
    _, mart, _, dim_supplier = _build(tmp_path, silver, bronze, census, scores, api)

    # Assert
    assert dim_supplier.row(0, named=True)["supplier_id"] == "01234567"
    # Доповнення нулями саме собою нічого не доводить, доки не звірено, що JOIN у mart_tender.sql
    # справді відбувся за доповненим ключем - без цього тест лишався б зеленим навіть при зламаному
    # з'єднанні dim_supplier_name з mart_tender.
    assert mart.row(0, named=True)["supplier_name"] == "ФОП без нуля"


def test_build_gold_when_output_written_then_passes_gold_contract(tmp_path: Path) -> None:
    # Arrange
    silver = [_silver_row(0, supplier_id=_LEGAL_OK), _silver_row(1, supplier_id=_NATURAL_HASHED)]
    bronze = [{"id": _tender_id(0), "supplier_id": _LEGAL_OK}, {"id": _tender_id(1), "supplier_id": _NATURAL}]
    census = [
        {"id": _tender_id(0), "tender_code": "UA-2023-06-01-000001-a"},
        {"id": _tender_id(1), "tender_code": "UA-2023-06-01-000002-a"},
    ]
    scores = [{"tender_id": _tender_id(0), "score_final": 0.1, "indicators": "{}"}]
    api = [
        _api_row(0, supplier_ids=[_LEGAL_OK], supplier_names=["ТОВ «Постачальник»"]),
        _api_row(1, supplier_ids=[_NATURAL], supplier_names=["Іванов Іван Іванович"]),
    ]

    # Act
    _, mart, _, _ = _build(tmp_path, silver, bronze, census, scores, api)

    # Assert: контракт не кидає SchemaError
    report = validate_layer(GOLD_CONTRACT["mart_tender"], mart)
    assert not report.fatal


def test_build_gold_when_run_twice_then_output_is_identical(tmp_path: Path) -> None:
    # Arrange
    silver = [_silver_row(0, supplier_id=_NATURAL_HASHED)]
    bronze = [{"id": _tender_id(0), "supplier_id": _NATURAL}]
    census = [{"id": _tender_id(0), "tender_code": "UA-2023-06-01-000001-a"}]
    scores: list[dict[str, Any]] = []
    api = [_api_row(0, supplier_ids=[_NATURAL], supplier_names=["Іванов Іван Іванович"])]

    # Act
    _, first, _, _ = _build(tmp_path, silver, bronze, census, scores, api)
    _, second, _, _ = _build(tmp_path, silver, bronze, census, scores, api)

    # Assert: повторний прогін на тих самих вхідних parquet дає той самий результат (ідемпотентність)
    assert first.equals(second)


# ── негативні випадки ───────────────────────────────────────────────────────


def test_build_gold_when_silver_missing_then_ingest_error(tmp_path: Path) -> None:
    silver_path = tmp_path / "absent_silver.parquet"
    bronze_path = _write(tmp_path, "bronze", [], _BRONZE_SCHEMA)
    census_path = _write(tmp_path, "census", [], _CENSUS_SCHEMA)
    scores_path = _write(tmp_path, "scores", [], _SCORES_SCHEMA)
    api_path = _write(tmp_path, "api_tenders", [], _API_SCHEMA)

    with pytest.raises(IngestError):
        build_gold(silver_path, bronze_path, scores_path, census_path, api_path, _EXTERNAL, tmp_path / "gold", _SQL)


def test_build_gold_when_census_misses_a_row_then_tender_code_null_violates_contract(tmp_path: Path) -> None:
    # Arrange: перепис без запису для тендера - tender_code лишається NULL, контракт mart_tender цього не дозволяє
    silver = [_silver_row(0)]
    bronze = [{"id": _tender_id(0), "supplier_id": _LEGAL_OK}]
    census: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    api = [_api_row(0)]

    _, mart, _, _ = _build(tmp_path, silver, bronze, census, scores, api)

    with pytest.raises(SchemaError, match="tender_code"):
        validate_layer(GOLD_CONTRACT["mart_tender"], mart)
