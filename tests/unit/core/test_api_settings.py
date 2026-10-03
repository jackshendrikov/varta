import pytest
from pydantic import ValidationError

from varta.api.settings import ApiSettings


@pytest.mark.parametrize(
    "origin", ["*", "https://*.example.com", "https://user:secret@example.com", "https://host/path"]
)
def test_cors_when_origin_not_exact_then_rejected(origin):
    with pytest.raises(ValidationError):
        ApiSettings(_env_file=None, cors_origins=[origin])


def test_pool_when_minimum_exceeds_maximum_then_rejected():
    with pytest.raises(ValidationError):
        ApiSettings(_env_file=None, pool_min_size=11, pool_max_size=10)


def test_cors_when_csv_environment_then_origins_normalized(monkeypatch):
    monkeypatch.setenv("API_CORS_ORIGINS", "http://localhost:5173, https://example.com, http://localhost:5173")

    settings = ApiSettings(_env_file=None)

    assert settings.cors_origins == ["http://localhost:5173", "https://example.com"]
