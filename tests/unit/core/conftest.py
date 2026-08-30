from collections.abc import Iterator
from pathlib import Path

import pytest

from varta.core.config import get_settings

_ENV_EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip()
    return values


@pytest.fixture
def env_example_path() -> Path:
    return _ENV_EXAMPLE


@pytest.fixture
def env_cleared(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    declared = _parse_env_file(_ENV_EXAMPLE)
    for key in declared:
        monkeypatch.delenv(key, raising=False)
    return declared


@pytest.fixture
def env_from_example(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    declared = _parse_env_file(_ENV_EXAMPLE)
    for key, value in declared.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    yield declared
    get_settings.cache_clear()
