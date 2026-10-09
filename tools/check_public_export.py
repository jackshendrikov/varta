"""Публічний export gate: tracked-артефакти не містять персональних даних; приватні шляхи ігноруються git."""

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Final

import polars as pl
from tools.fixture_privacy import (
    ABSOLUTE_PATH_PATTERN,
    EMAIL_PATTERN,
    ORG_ID_COLUMNS,
    FixtureSanitizer,
    count_by_rule,
    is_reserved_email,
)

REPORT_PATH: Final[str] = "reports/metrics/public_export_check.json"
FIXTURES_PREFIX: Final[str] = "tests/fixtures/"
MANUAL_REVIEW_PATH: Final[str] = "data/external/manual_review.csv"
TEXT_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".py", ".md", ".txt", ".toml", ".yml", ".yaml", ".json", ".csv", ".ts", ".tsx", ".js", ".mjs", ".css", ".html"}
)
SKIPPED_TEXT_NAMES: Final[frozenset[str]] = frozenset({"package-lock.json", "uv.lock"})
MAX_TEXT_BYTES: Final[int] = 5_000_000
RAW_IDENTIFIER_COLUMNS: Final[frozenset[str]] = frozenset({"supplier_id", "bidder_id"})

# Приватні шляхи не перелічуються в публічному коді: локальний (ignored) маніфест, по шляху на рядок
PRIVATE_MANIFEST: Final[str] = ".private_paths"
# Шляхи, які мають лишатися публічними попри маски в .gitignore
PUBLIC_PATHS: Final[tuple[str, ...]] = (
    "notebooks/.gitkeep",
    "data/external/.gitkeep",
    "data/external/manual_review.csv",
    "data/raw/kaggle/PROVENANCE.md",
    "tests/fixtures/.gitkeep",
    ".env.example",
)


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Виконує git-команду в корені репозиторію."""
    return subprocess.run(["git", *args], cwd=root, check=check, capture_output=True, text=True, encoding="utf-8")  # noqa: S603


def _private_manifest(root: Path) -> list[str]:
    """Читає локальний перелік приватних шляхів; без маніфесту лишається лише загальна перевірка ignored+tracked."""
    manifest = root / PRIVATE_MANIFEST
    if not manifest.is_file():
        return []
    lines = (line.strip() for line in manifest.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def tracked_files(root: Path) -> list[str]:
    """Повертає шляхи tracked-файлів відносно кореня."""
    return _git(root, "ls-files", "-z").stdout.split("\0")[:-1]


def _is_ignored(root: Path, path: str) -> bool:
    """Перевіряє, що git ігнорує шлях (exit 0 = ігнорується)."""
    return _git(root, "check-ignore", "-q", path, check=False).returncode == 0


def _scan_json(root: Path, path: str, violations: Counter[tuple[str, str]]) -> None:
    """Знеособлює копію JSON у пам'яті; кожна реальна заміна — порушення правила."""
    sanitizer = FixtureSanitizer()
    sanitizer.sanitize_document(json.loads((root / path).read_text(encoding="utf-8")))
    for rule, count in count_by_rule(sanitizer.stats).items():
        violations[(rule, path)] += count


def _scan_csv(root: Path, path: str, violations: Counter[tuple[str, str]]) -> None:
    """Перевіряє коди організацій і (для ручної розмітки) назви та вільний текст."""
    sanitizer = FixtureSanitizer()
    with (root / path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        has_org_columns = bool(set(ORG_ID_COLUMNS) & set(reader.fieldnames or ()))
        is_manual_review = path == MANUAL_REVIEW_PATH
        if not has_org_columns and not is_manual_review:
            return
        for row in reader:
            for column in ORG_ID_COLUMNS:
                if column in row:
                    sanitizer.sanitize_org_id(row[column])
            if is_manual_review:
                sanitizer.sanitize_manual_review_row(row)
    for rule, count in count_by_rule(sanitizer.stats).items():
        violations[(rule, path)] += count


def _scan_parquet(root: Path, path: str, violations: Counter[tuple[str, str]]) -> None:
    """Забороняє колонки сирих кодів контрагентів у tracked-вітринах."""
    raw_columns = RAW_IDENTIFIER_COLUMNS & set(pl.read_parquet_schema(root / path))
    if raw_columns:
        violations[("parquet_raw_identifier_column", path)] += len(raw_columns)


def _scan_text(root: Path, path: str, violations: Counter[tuple[str, str]]) -> None:
    """Шукає абсолютні користувацькі шляхи й сторонні email у tracked-тексті."""
    file_path = root / path
    if file_path.name in SKIPPED_TEXT_NAMES or file_path.suffix not in TEXT_SUFFIXES:
        return
    if file_path.stat().st_size > MAX_TEXT_BYTES:
        return
    try:
        text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return
    paths = len(ABSOLUTE_PATH_PATTERN.findall(text))
    if paths:
        violations[("absolute_path", path)] += paths
    emails = sum(1 for match in EMAIL_PATTERN.findall(text) if not is_reserved_email(match))
    if emails and not path.startswith(FIXTURES_PREFIX):
        violations[("email_in_text", path)] += emails


def _history(root: Path) -> dict[str, object]:
    """Оцінює, чи потрапляли чутливі артефакти в історію, що вже лежить на віддаленому репозиторії."""
    log = _git(root, "log", "--format=%H", "--", "tests/fixtures", MANUAL_REVIEW_PATH).stdout.split()
    remotes = _git(root, "remote").stdout.split()
    pushed = 0
    for commit in log:
        contained = _git(root, "branch", "-r", "--contains", commit, check=False).stdout.strip()
        pushed += bool(contained)
    return {
        "commits_touching_artifacts": len(log),
        "commits_reachable_from_remote_branches": pushed,
        "remotes": remotes,
        "remote_visibility": "not_checked",
        "history_rewritten": False,
    }


def run_gate(root: Path) -> dict[str, object]:
    """Сканує всі tracked-артефакти й формує звіт без самих персональних значень."""
    violations: Counter[tuple[str, str]] = Counter()
    files = tracked_files(root)
    scanned: Counter[str] = Counter()
    for path in files:
        suffix = Path(path).suffix
        if path.startswith(FIXTURES_PREFIX) and suffix == ".json":
            _scan_json(root, path, violations)
            scanned["json"] += 1
        elif suffix == ".csv":
            _scan_csv(root, path, violations)
            scanned["csv"] += 1
        elif suffix == ".parquet":
            _scan_parquet(root, path, violations)
            scanned["parquet"] += 1
        _scan_text(root, path, violations)
        scanned["text_candidates"] += suffix in TEXT_SUFFIXES

    private_paths = _private_manifest(root)
    not_ignored = [path for path in private_paths if not _is_ignored(root, path)]
    wrongly_ignored = [path for path in PUBLIC_PATHS if _is_ignored(root, path)]
    tracked_ignored = _git(root, "ls-files", "-ci", "--exclude-standard", "-z").stdout.split("\0")[:-1]
    for path in not_ignored:
        violations[("private_path_not_ignored", path)] += 1
    for path in wrongly_ignored:
        violations[("public_path_ignored", path)] += 1
    for path in tracked_ignored:
        violations[("ignored_path_tracked", path)] += 1

    rows = [{"rule": rule, "path": path, "count": count} for (rule, path), count in sorted(violations.items())]
    return {
        "status": "fail" if rows else "pass",
        "git_sha": _git(root, "rev-parse", "HEAD").stdout.strip(),
        "tracked_files": len(files),
        "scanned": dict(scanned),
        "violation_total": sum(violations.values()),
        "violations_by_rule": dict(sorted(Counter({r: c for (r, _), c in violations.items()}).items())),
        "violations": rows,
        "private_manifest_present": (root / PRIVATE_MANIFEST).is_file(),
        "private_paths_checked": len(private_paths),
        "public_paths_checked": len(PUBLIC_PATHS),
        "history": _history(root),
    }


def main(argv: list[str]) -> int:
    """Запускає gate, пише звіт у reports/metrics і повертає ненульовий код за наявності порушень."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=REPORT_PATH)
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    report = run_gate(root)
    target = root / args.report
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"public export gate: {report['status']} ({report['violation_total']} порушень)")
    violations = report["violations"]
    if isinstance(violations, list):
        for row in violations:
            print(f"\t{row['rule']}: {row['path']} x{row['count']}")
    return 1 if report["status"] == "fail" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
