import psycopg.conninfo as pg_conninfo
import pytest

from varta.core.config import DbSettings
from varta.core.exceptions import SchemaError
from varta.db._copy_schema import DIM_CPV, DIM_REGION, FACT_TENDER
from varta.db.base import Base
from varta.db.bulk_copy import _adapt_value, build_conninfo


def _db_settings(password: str) -> DbSettings:
    return DbSettings(user="u", password=password, db="d", host="h", port=5432)


def test_copy_schemas_match_orm_tables_and_keep_type_order() -> None:
    for table in (FACT_TENDER, DIM_CPV, DIM_REGION):
        orm_columns = set(Base.metadata.tables[table.name].columns.keys())
        assert set(table.columns) == orm_columns - {
            "search_tsv",
            "dataset_id",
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
        }
        assert len(table.columns) == len(set(table.columns))
        assert set(table.type_overrides) <= set(table.columns)
        assert len(table.pg_types) == len(table.columns)

    assert FACT_TENDER.pg_types[FACT_TENDER.columns.index("published_date")] == "timestamptz"
    assert FACT_TENDER.pg_types[FACT_TENDER.columns.index("indicators")] == "jsonb"
    assert DIM_CPV.pg_types == ("text",) * len(DIM_CPV.columns)


def test_build_conninfo_when_password_has_space_then_roundtrips_through_conninfo_to_dict() -> None:
    # Arrange: f-string склеювання ламало б розбір conninfo на пробілі - ThresholdResolver тут ні до чого,
    # це суто про psycopg.conninfo
    settings = _db_settings("pa ss word")

    # Act
    conninfo = build_conninfo(settings)
    parsed = pg_conninfo.conninfo_to_dict(conninfo)

    # Assert
    assert parsed["password"] == "pa ss word"


def test_build_conninfo_when_password_has_quote_then_roundtrips_through_conninfo_to_dict() -> None:
    # Arrange
    settings = _db_settings("pa'ss\"word")

    # Act
    conninfo = build_conninfo(settings)
    parsed = pg_conninfo.conninfo_to_dict(conninfo)

    # Assert
    assert parsed["password"] == "pa'ss\"word"


def test_adapt_value_when_indicators_invalid_json_then_schema_error() -> None:
    # Act / Assert
    with pytest.raises(SchemaError, match="indicators"):
        _adapt_value("indicators", "{not json")


def test_adapt_value_when_indicators_empty_string_then_schema_error() -> None:
    # Act / Assert
    with pytest.raises(SchemaError, match="indicators"):
        _adapt_value("indicators", "")


def test_adapt_value_when_indicators_json_null_then_schema_error() -> None:
    # Arrange: рядок "null" - валідний JSON, але не об'єкт - у NOT NULL jsonb колонку піде JSON null
    # Act / Assert
    with pytest.raises(SchemaError, match="indicators"):
        _adapt_value("indicators", "null")


def test_adapt_value_when_indicators_json_array_then_schema_error() -> None:
    # Act / Assert
    with pytest.raises(SchemaError, match="indicators"):
        _adapt_value("indicators", "[1, 2]")


def test_adapt_value_when_indicators_valid_object_then_returns_jsonb() -> None:
    # Act
    result = _adapt_value("indicators", '{"bunching": {"value": 0.5}}')

    # Assert
    assert result.obj == {"bunching": {"value": 0.5}}
