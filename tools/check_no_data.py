"""Заборона комітити файли даних."""

import sys
from pathlib import Path
from typing import Final

BLOCKED_DIRS: Final[tuple[str, ...]] = (
    "data/raw",
    "data/bronze",
    "data/silver",
    "data/gold",
    "data/backups",
)

BLOCKED_SUFFIXES: Final[tuple[str, ...]] = (
    ".parquet",
    ".zst",
    ".pgdump",
)

ALLOWED_FILES: Final[frozenset[str]] = frozenset(
    {
        "data/raw/kaggle/PROVENANCE.md",
        "data/raw/kaggle/README.md",
        "data/raw/kaggle/DATA_DICTIONARY.md",
    }
)


def _is_blocked_file(file_path: str) -> bool:
    """Перевіряє, чи файл підпадає під заборону для коміту."""
    if file_path in ALLOWED_FILES:
        return False

    if file_path.startswith(BLOCKED_DIRS):
        return True

    return bool(file_path.endswith(BLOCKED_SUFFIXES))


def main(argv: list[str]) -> int:
    """Головна функція для перевірки файлів на заборону коміту."""
    blocked_files: list[str] = []

    for file_path in argv:
        normalized_path = Path(file_path).as_posix()

        if _is_blocked_file(normalized_path):
            blocked_files.append(normalized_path)

    if blocked_files:
        print("Ці файли не комітяться:")
        for file_path in blocked_files:
            print(f"\t{file_path}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
