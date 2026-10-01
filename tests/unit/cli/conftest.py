from collections.abc import Iterator
from pathlib import Path

import pytest
import structlog

from varta.core.config import get_settings
from varta.core.pipeline import _git_state

_ENV_EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"


def _parse_env(path: Path) -> dict[str, str]:
    """Читає .env.example у словник {ключ: значення}, ігноруючи коментарі й порожні рядки."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip()
    return values


def _base_cli_env(tmp_path: Path) -> dict[str, str]:
    """Базові шляхи каркаса поверх .env.example, спільні для всіх CLI-тестів."""
    env = _parse_env(_ENV_EXAMPLE)
    env["DATA_DIR"] = str(tmp_path / "data")
    env["KAGGLE_DIR"] = str(tmp_path / "data" / "kaggle")
    env["RAW_API_DIR"] = str(tmp_path / "data" / "raw" / "api")
    env["BRONZE_DIR"] = str(tmp_path / "data" / "bronze")
    env["REPORTS_DIR"] = str(tmp_path / "reports")
    return env


@pytest.fixture
def cli_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Ізольований каркас CLI: тимчасові шляхи, приглушений structlog, чисті кеші налаштувань."""
    for key, value in _base_cli_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("varta.cli.main.configure_logging", lambda: None)
    structlog.configure(logger_factory=structlog.ReturnLoggerFactory(), cache_logger_on_first_use=False)
    get_settings.cache_clear()
    _git_state.cache_clear()
    yield tmp_path
    structlog.reset_defaults()
    get_settings.cache_clear()
    _git_state.cache_clear()
