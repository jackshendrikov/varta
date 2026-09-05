import psycopg.conninfo as pg_conninfo
import pytest

from varta.core.config import DbSettings
from varta.core.exceptions import SchemaError
from varta.db.bulk_copy import _adapt_value, build_conninfo


def _db_settings(password: str) -> DbSettings:
    return DbSettings(user="u", password=password, db="d", host="h", port=5432)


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
    result = _adapt_value("indicators", '{"IND-1": {"value": 0.5}}')

    # Assert
    assert result.obj == {"IND-1": {"value": 0.5}}
