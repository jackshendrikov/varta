import ast
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src" / "varta"
_BENCHMARK = _SRC / "services" / "analysis" / "benchmarks.py"
_CLI = _SRC / "cli" / "analysis.py"


def test_benchmark_imports_when_source_parsed_then_pandas_stays_isolated() -> None:
    """Pandas і модуль експерименту не потрапляють до звичайного імпорту конвеєра."""
    for path in _SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name for alias in node.names}
                assert "pandas" not in names or path == _BENCHMARK
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "pandas" or path == _BENCHMARK
                if node.module == "varta.services.analysis.benchmarks":
                    assert path == _CLI
                    assert node not in tree.body
