"""Заборона імпортів інфраструктури в доменному шарі."""

import ast
import sys
from pathlib import Path
from typing import Final

FORBIDDEN_MODULES: Final[tuple[str, ...]] = (
    "varta.db",
    "varta.api",
    "varta.services",
    "varta.repository",
)

DOMAIN_PATH: Final[Path] = Path("src/varta/domain")


def _extract_import_names(node: ast.AST) -> list[str]:
    """Витягує назви імпортованих модулів з AST-вузла."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]

    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module]

    return []


def _check_file(file_path: Path) -> list[str]:
    """Перевіряє файл на наявність заборонених імпортів."""
    violations: list[str] = []

    try:
        source_code = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source_code, filename=str(file_path))
    except SyntaxError:
        return violations

    for node in ast.walk(tree):
        import_names = _extract_import_names(node)

        for module_name in import_names:
            if module_name.startswith(FORBIDDEN_MODULES):
                violation = f"{file_path}:{node.lineno} - заборонений імпорт {module_name}"
                violations.append(violation)

    return violations


def main() -> int:
    """Головна функція для перевірки доменного шару на заборонені імпорти."""
    violations: list[str] = []

    for file_path in DOMAIN_PATH.rglob("*.py"):
        file_violations = _check_file(file_path)
        violations.extend(file_violations)

    if violations:
        print("Доменний шар не може залежати від інфраструктури:")
        for violation in violations:
            print(violation)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
