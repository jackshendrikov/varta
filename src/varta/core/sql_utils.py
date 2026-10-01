from pathlib import Path


def as_literal(path: Path) -> str:
    """Екранує шлях у POSIX-форматі для безпечного підставлення в рядковий літерал SQL/DuckDB."""
    return path.as_posix().replace("'", "''")
