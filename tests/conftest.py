import os

import pytest

from varta.core.config import AuthSettings


@pytest.fixture(autouse=True)
def isolated_api_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ізолює HTTP-тести від секретів і режиму локально запущеного сервісу."""
    for name in tuple(os.environ):
        if name.startswith(("API_", "AUTH_")):
            monkeypatch.delenv(name)
    monkeypatch.setattr("varta.api.app.AuthSettings", lambda: AuthSettings(_env_file=None))
