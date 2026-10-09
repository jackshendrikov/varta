"""Зріз data/samples/ для розробки й тестів."""

import argparse
import csv
import sys
from pathlib import Path
from typing import Final

from tools.fixture_privacy import FixtureSanitizer

csv.field_size_limit(10_000_000)

DEFAULT_ROWS: Final[int] = 50_000
DEFAULT_FIXTURE_ROWS: Final[int] = 2_000
CSV_EXTENSION: Final[str] = ".csv"

KAGGLE_DIR: Final[str] = "data/raw/kaggle"
SAMPLES_DIR: Final[str] = "data/samples"
FIXTURES_DIR: Final[str] = "tests/fixtures"
FIXTURE_PREFIX: Final[str] = "sample_"

SAMPLED_PREFIXES: Final[tuple[str, ...]] = ("tenders_", "bids_")
FIXTURE_PREFIXES: Final[tuple[str, ...]] = ("tenders_",)


def slice_csv_file(source_path: Path, destination_path: Path, max_rows: int) -> int:
    """Створює зріз CSV-файлу з обмеженням на кількість рядків."""
    written_rows = 0

    with (
        source_path.open("r", encoding="utf-8", newline="") as source_file,
        destination_path.open("w", encoding="utf-8", newline="") as destination_file,
    ):
        reader = csv.reader(source_file)
        writer = csv.writer(destination_file)

        try:
            header_row = next(reader)
            writer.writerow(header_row)
        except StopIteration:
            return 0

        for data_row in reader:
            writer.writerow(data_row)
            written_rows += 1
            if written_rows >= max_rows:
                break

    return written_rows


def find_source_files(directory: Path) -> list[Path]:
    """Знаходить CSV-файли, які підлягають зрізу."""
    return sorted(
        file_path
        for file_path in directory.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() == CSV_EXTENSION
        and file_path.name.startswith(SAMPLED_PREFIXES)
    )


def process_file(
    source_path: Path,
    samples_dir: Path,
    fixtures_dir: Path,
    sample_rows: int,
    fixture_rows: int,
    sanitizer: FixtureSanitizer,
) -> None:
    """Обробляє один файл: зріз для розробки (сирий, не в git) і знеособлений зріз для tracked-тестів."""
    sample_rows_count = slice_csv_file(source_path, samples_dir / source_path.name, sample_rows)
    print(f"{source_path.name:<24} -> data/samples/{source_path.name}  {sample_rows_count:,} рядків")

    if not source_path.name.startswith(FIXTURE_PREFIXES):
        return

    fixture_path = fixtures_dir / f"{FIXTURE_PREFIX}{source_path.name}"
    fixture_rows_count = slice_csv_file(source_path, fixture_path, fixture_rows)
    sanitizer.sanitize_csv_file(fixture_path)
    print(f"{'':<24} -> tests/fixtures/{fixture_path.name}  {fixture_rows_count:,} рядків")


def main() -> int:
    """Головна функція для створення зрізів CSV-файлів."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--fixture-rows", type=int, default=DEFAULT_FIXTURE_ROWS)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    samples_dir = root / SAMPLES_DIR
    fixtures_dir = root / FIXTURES_DIR

    samples_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    source_files = find_source_files(root / KAGGLE_DIR)

    if not source_files:
        print(f"У {KAGGLE_DIR} немає файлів {SAMPLED_PREFIXES}.", file=sys.stderr)
        return 1

    sanitizer = FixtureSanitizer()
    for source_file in source_files:
        process_file(source_file, samples_dir, fixtures_dir, args.rows, args.fixture_rows, sanitizer)

    return 0


if __name__ == "__main__":
    sys.exit(main())
