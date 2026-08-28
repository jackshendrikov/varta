"""Контрольні суми сирих CSV -> data/raw/kaggle/PROVENANCE.md."""

import hashlib
import sys
from pathlib import Path
from typing import Final

CHUNK_SIZE: Final[int] = 1024 * 1024
MARKER_START: Final[str] = "| Файл | Розмір, байт | SHA-256 |"
MARKER_SEPARATOR: Final[str] = "|---|---:|---|"

CSV_EXTENSION: Final[str] = ".csv"
PROVENANCE_FILE: Final[str] = "PROVENANCE.md"
KAGGLE_DIR: Final[str] = "data/raw/kaggle"


def _compute_sha256(file_path: Path) -> str:
    """Обчислює SHA-256 хеш файлу."""
    hasher = hashlib.sha256()

    with file_path.open("rb") as file_handle:
        while chunk := file_handle.read(CHUNK_SIZE):
            hasher.update(chunk)

    return hasher.hexdigest()


def _find_csv_files(directory: Path) -> list[Path]:
    """Знаходить усі CSV-файли в каталозі."""
    return sorted(
        file_path
        for file_path in directory.iterdir()
        if file_path.is_file() and file_path.suffix.lower() == CSV_EXTENSION
    )


def _build_provenance_table(files: list[Path]) -> list[str]:
    """Будує таблицю з інформацією про файли."""
    rows: list[str] = [MARKER_START, MARKER_SEPARATOR]

    for file_path in files:
        file_size = file_path.stat().st_size
        file_hash = _compute_sha256(file_path)
        rows.append(f"| `{file_path.name}` | {file_size} | `{file_hash}` |")
        print(f"{file_path.name:<28} {file_size:>14,}  {file_hash}")

    return rows


def _update_provenance_file(doc_path: Path, table_rows: list[str], root_path: Path) -> None:
    """Оновлює файл PROVENANCE.md новою таблицею."""
    content = doc_path.read_text(encoding="utf-8")

    if MARKER_START not in content:
        print("У PROVENANCE.md не знайдено таблицю контрольних сум.", file=sys.stderr)
        return

    head, _, tail = content.partition(MARKER_START)
    rest = tail.split("\n\n", 1)[1] if "\n\n" in tail else ""

    updated_content = head + "\n".join(table_rows) + "\n\n" + rest
    doc_path.write_text(updated_content, encoding="utf-8")

    print(f"\nЗаписано в {doc_path.relative_to(root_path)} ({len(table_rows) - 2} файлів).")


def main() -> int:
    """Головна функція для оновлення контрольних сум CSV-файлів."""
    root = Path(__file__).resolve().parent.parent
    kaggle_dir = root / KAGGLE_DIR
    provenance_file = kaggle_dir / PROVENANCE_FILE

    if not provenance_file.exists():
        print(f"Немає {provenance_file.relative_to(root)}", file=sys.stderr)
        return 1

    csv_files = _find_csv_files(kaggle_dir)

    if not csv_files:
        print("У data/raw/kaggle/ немає жодного CSV. Спершу завантаж датасет.", file=sys.stderr)
        return 1

    table_rows = _build_provenance_table(csv_files)
    _update_provenance_file(provenance_file, table_rows, root)

    return 0


if __name__ == "__main__":
    sys.exit(main())
