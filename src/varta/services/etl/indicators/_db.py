from pathlib import Path
from typing import Final

import duckdb

from varta.core.error_text import brief_exception_or_type as _brief
from varta.core.sql_utils import as_literal as _as_literal

__all__ = ["_brief"]

_DUCKDB_MEMORY_LIMIT: Final[str] = "1GB"
_SUPPLIER_HISTORY_MEMORY_LIMIT: Final[str] = "4GB"
_PAIR_HISTORY_MEMORY_LIMIT: Final[str] = "4GB"


def _sql_quote(value: str) -> str:
    """Екранує одинарну лапку для використання в рядкових SQL-літералах."""
    return value.replace("'", "''")


def _bounded_connection(tmp_dir: str, *, memory_limit: str = _DUCKDB_MEMORY_LIMIT) -> duckdb.DuckDBPyConnection:
    """Створює in-process підключення DuckDB з фіксованим лімітом пам'яті та каталогом скиду на диск."""
    connection = duckdb.connect()
    # Обмеження memory_limit та виділена temp_directory запобігають перевищенню ліміту RSS процесу.
    connection.execute(f"SET memory_limit='{memory_limit}'")
    connection.execute(f"SET temp_directory='{_as_literal(Path(tmp_dir))}'")
    return connection
