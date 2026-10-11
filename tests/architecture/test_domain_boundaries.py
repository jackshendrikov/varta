import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

_DOMAIN = Path(__file__).resolve().parents[2] / "src" / "varta" / "domain"
_INFRASTRUCTURE = ("varta.api", "varta.db", "varta.repository", "varta.services")


def _imports(tree: ast.AST, package: str) -> set[str]:
    """Враховує абсолютні й відносні статичні імпорти інфраструктури."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, package)
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


@pytest.mark.parametrize("path", sorted(_DOMAIN.rglob("*.py")), ids=lambda path: path.relative_to(_DOMAIN).as_posix())
def test_domain_when_parsed_then_infrastructure_dependencies_absent(path: Path) -> None:
    # Arrange
    tree = ast.parse(path.read_text(encoding="utf-8"))
    package = ".".join(("varta", "domain", *path.relative_to(_DOMAIN).parent.parts))

    # Act
    forbidden = {
        name
        for name in _imports(tree, package)
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in _INFRASTRUCTURE)
    }

    # Assert
    assert not forbidden, f"{path.relative_to(_DOMAIN)}: {sorted(forbidden)}"


@pytest.mark.parametrize(
    "statement, dependency",
    (
        ("import varta.services.etl", "varta.services.etl"),
        ("from varta.db import base", "varta.db"),
        ("from varta import api", "varta.api"),
        ("from ...db import base", "varta.db"),
        ("from ... import services", "varta.services"),
    ),
)
def test_import_detection_when_infrastructure_imported_then_dependency_visible(statement: str, dependency: str) -> None:
    # Arrange
    tree = ast.parse(statement)

    # Act / Assert
    assert dependency in _imports(tree, "varta.domain.indicators")
