"""Створює каркас пакета й порожні каталоги проєкту."""

import sys
from pathlib import Path
from typing import Final

PACKAGES: Final[list[str]] = [
    "src/varta",
    "src/varta/core",
    "src/varta/domain",
    "src/varta/domain/indicators",
    "src/varta/domain/scoring",
    "src/varta/models",
    "src/varta/db",
    "src/varta/repository",
    "src/varta/services",
    "src/varta/services/prozorro",
    "src/varta/services/etl",
    "src/varta/services/analysis",
    "src/varta/services/ml",
    "src/varta/api",
    "src/varta/api/routes",
    "src/varta/viz",
    "src/varta/cli",
]

TEST_PACKAGES: Final[list[str]] = [
    "tests",
    "tests/unit",
    "tests/unit/core",
    "tests/unit/domain",
    "tests/integration",
    "tests/contract",
    "tests/architecture",
    "tests/e2e",
]

KEEP_ONLY: Final[list[str]] = [
    "data/raw/kaggle",
    "data/raw/api",
    "data/bronze",
    "data/silver",
    "data/gold",
    "data/samples",
    "data/external",
    "reports/figures",
    "reports/tables",
    "reports/metrics",
    "tests/fixtures",
    "notebooks",
]

VERSION_LINE: Final[str] = '__version__ = "0.1.0"\n'


def _create_package_directories(root: Path) -> list[str]:
    """Створює каталоги пакетів та їхні __init__.py файли."""
    created: list[str] = []

    for rel in PACKAGES + TEST_PACKAGES:
        directory = root / rel
        directory.mkdir(parents=True, exist_ok=True)

        init_file = directory / "__init__.py"
        if not init_file.exists():
            content = VERSION_LINE if rel == "src/varta" else ""
            init_file.write_text(content, encoding="utf-8")
            created.append(str(init_file.relative_to(root)))

    return created


def _create_data_directories(root: Path) -> list[str]:
    """Створює каталоги даних із .gitkeep файлами."""
    created: list[str] = []

    for rel in KEEP_ONLY:
        directory = root / rel
        directory.mkdir(parents=True, exist_ok=True)

        gitkeep_file = directory / ".gitkeep"
        if not gitkeep_file.exists():
            gitkeep_file.write_text("", encoding="utf-8")
            created.append(str(gitkeep_file.relative_to(root)))

    return created


def _copy_env_file(root: Path) -> list[str]:
    """Копіює .env.example у .env, якщо .env ще не існує."""
    created: list[str] = []

    env_file = root / ".env"
    example_file = root / ".env.example"

    if example_file.exists() and not env_file.exists():
        env_file.write_text(example_file.read_text(encoding="utf-8"), encoding="utf-8")
        created.append(".env  (скопійовано з .env.example)")

    return created


def main() -> int:
    """Головна функція для створення каркасу проєкту."""
    root = Path(__file__).resolve().parent.parent

    created: list[str] = []
    created.extend(_create_package_directories(root))
    created.extend(_create_data_directories(root))
    created.extend(_copy_env_file(root))

    if created:
        print("Створено:")
        for item in created:
            print(f"\t{item}")
    else:
        print("Каркас уже на місці, змін немає.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
