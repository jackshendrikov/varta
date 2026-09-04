import re

from sqlalchemy import Column, MetaData, Table
from sqlalchemy.dialects.postgresql.base import PGDialect
from sqlalchemy.types import TypeEngine

_NON_TOKEN_CHARS = re.compile(r"[^A-Za-z0-9]+")

# Фіксований діалект компіляції типів: er.py лише документує схему для Postgres, інших цілей немає
_DIALECT = PGDialect()  # type: ignore[no-untyped-call]


def render_mermaid(metadata: MetaData) -> str:
    """Детермінований Mermaid erDiagram зі схеми SQLAlchemy: таблиці за назвою, потім зв'язки за FK."""
    tables = sorted(metadata.tables.values(), key=lambda table: table.name)

    lines: list[str] = ["erDiagram"]
    for table in tables:
        lines.append(f"  {table.name} {{")
        lines.extend(f"    {_type_token(column.type)} {column.name}{_marker(column)}" for column in table.columns)
        lines.append("  }")
    lines.extend(_relationship_lines(tables))

    return "\n".join(lines) + "\n"


def _type_token(type_: TypeEngine[object]) -> str:
    """Назва типу без пробілів і дужок для Mermaid."""
    compiled = type_.compile(dialect=_DIALECT)
    return _NON_TOKEN_CHARS.sub("_", compiled).strip("_")


def _marker(column: "Column[object]") -> str:
    """Позначка PK/FK/PK,FK для рядка колонки; порожня, якщо колонка не є ключем."""
    parts = [*(["PK"] if column.primary_key else []), *(["FK"] if column.foreign_keys else [])]
    return f" {','.join(parts)}" if parts else ""


def _relationship_lines(tables: list[Table]) -> list[str]:
    """Рядки зв'язків для кожного зовнішнього ключа; за поточної схеми mart-таблиць FK немає."""
    rows: list[str] = []
    for table in tables:
        for fk in sorted(table.foreign_keys, key=lambda item: item.parent.name):
            parent = fk.column.table.name
            constraint_name = fk.constraint.name if fk.constraint is not None else None
            name = constraint_name or f"fk_{table.name}_{fk.parent.name}"
            rows.append(f"  {parent} ||--o{{ {table.name} : {name}")
    return sorted(rows)
