"""Форматує щойно змінений python-файл."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Final

PYTHON_SUFFIXES: Final[frozenset[str]] = frozenset({".py", ".pyi"})

RUFF_FORMAT_CMD: Final[list[str]] = ["uv", "run", "ruff", "format"]
RUFF_CHECK_CMD: Final[list[str]] = ["uv", "run", "ruff", "check", "--fix", "--exit-zero"]

SUBPROCESS_TIMEOUT: Final[int] = 60


def _is_python_file(file_path: Path) -> bool:
    """Перевіряє, чи файл є Python-файлом та існує."""
    return file_path.suffix in PYTHON_SUFFIXES and file_path.exists()


def _is_within_project(file_path: Path) -> bool:
    """Перевіряє, чи файл знаходиться в дереві проєкту."""
    try:
        file_path.resolve().relative_to(Path.cwd().resolve())
        return True
    except ValueError:
        return False


def _format_file(file_path: Path) -> None:
    """Форматує файл за допомогою ruff."""
    commands = [
        RUFF_FORMAT_CMD + [str(file_path)],
        RUFF_CHECK_CMD + [str(file_path)],
    ]

    for command in commands:
        try:
            subprocess.run(
                command,
                capture_output=True,
                timeout=SUBPROCESS_TIMEOUT,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue


def _parse_file_path() -> Path | None:
    """Парсить шлях до файлу з JSON-входу."""
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return None

    raw_path = payload.get("tool_input", {}).get("file_path")
    if not raw_path:
        return None

    return Path(raw_path)


def main() -> int:
    """Головна функція для форматування Python-файлу."""
    file_path = _parse_file_path()

    if file_path is None:
        return 0

    if not _is_python_file(file_path):
        return 0

    if not _is_within_project(file_path):
        return 0

    _format_file(file_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
