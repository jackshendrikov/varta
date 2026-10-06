from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_settings import BaseSettings

from varta.api.settings import ApiSettings
from varta.core.config import (
    AuthSettings,
    DbSettings,
    PathSettings,
    PipelineSettings,
    ProzorroSettings,
    Settings,
    get_settings,
)
from varta.core.exceptions import ConfigError

_COMPOSE_ONLY_KEYS = {"ADMINER_PORT", "MAILPIT_SMTP_PORT", "MAILPIT_HTTP_PORT"}


def _env_keys(model: type[BaseSettings]) -> set[str]:
    prefix = model.model_config.get("env_prefix", "")
    return {f"{prefix}{name}".upper() for name in model.model_fields}


def test_env_example_when_keys_mapped_to_fields_then_no_key_is_orphaned(env_cleared: dict[str, str]) -> None:
    declared = set(env_cleared)
    mapped = (
        _env_keys(DbSettings)
        | _env_keys(ProzorroSettings)
        | _env_keys(PathSettings)
        | _env_keys(PipelineSettings)
        | {"LOG_LEVEL", "LOG_FORMAT", "API_CORS_ORIGINS"}
        | {"API_ENVIRONMENT"}
        | ((_env_keys(ApiSettings) | _env_keys(AuthSettings)) & declared)
    )

    assert declared - mapped == _COMPOSE_ONLY_KEYS
    assert mapped - declared == set()


def test_settings_when_environment_overrides_file_then_sections_read_environment(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_HOST", "db.internal")
    monkeypatch.setenv("PROZORRO_RPS", "11")
    monkeypatch.setenv("REPORTS_DIR", "./out")
    monkeypatch.setenv("PIPELINE_TEST_YEAR", "2026")

    settings = Settings()

    assert settings.db.host == "db.internal"
    assert settings.prozorro.rps == 11
    assert settings.paths.reports_dir == Path("./out")
    assert settings.pipeline.pipeline_test_year == 2026


def test_settings_when_cors_origins_is_comma_separated_then_split_into_list(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_CORS_ORIGINS", "http://localhost:4200, https://varta.local ")

    settings = Settings()

    assert settings.api_cors_origins == ["http://localhost:4200", "https://varta.local"]


def test_settings_when_cors_origins_given_as_list_then_kept_unchanged(
    env_from_example: dict[str, str],  # noqa: ARG001
) -> None:
    settings = Settings(api_cors_origins=["http://localhost:4200", "https://varta.local"])

    assert settings.api_cors_origins == ["http://localhost:4200", "https://varta.local"]


def test_db_settings_when_repr_rendered_then_password_value_is_absent(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_PASSWORD", "s3cret-value")

    settings = Settings()

    assert "s3cret-value" not in repr(settings.db)
    assert "s3cret-value" not in repr(settings)
    assert settings.db.password.get_secret_value() == "s3cret-value"


def test_db_settings_dsn_when_simple_password_then_expected_url(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_USER", "varta")
    monkeypatch.setenv("POSTGRES_PASSWORD", "secret")
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "varta")

    dsn = DbSettings().dsn

    assert dsn == "postgresql+psycopg://varta:secret@localhost:5432/varta"


def test_db_settings_dsn_when_password_has_special_chars_then_percent_encoded(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss/w:rd")

    dsn = DbSettings().dsn

    assert "p@ss/w:rd" not in dsn
    assert "%40" in dsn
    assert "%2F" in dsn
    assert "%3A" in dsn


def test_pipeline_settings_when_train_window_is_ordered_then_no_error(
    env_from_example: dict[str, str],  # noqa: ARG001
) -> None:
    settings = PipelineSettings()

    assert settings.pipeline_train_start == date(2022, 10, 19)
    assert settings.pipeline_train_end == date(2024, 12, 31)
    assert settings.pipeline_test_year == 2025


def test_pipeline_settings_when_train_end_is_inside_test_year_then_validation_error(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIPELINE_TRAIN_END", "2024-12-31")
    monkeypatch.setenv("PIPELINE_TEST_YEAR", "2024")

    with pytest.raises(ValidationError):
        PipelineSettings()


def test_pipeline_settings_when_train_end_equals_test_year_start_then_validation_error(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIPELINE_TRAIN_END", "2025-01-01")
    monkeypatch.setenv("PIPELINE_TEST_YEAR", "2025")

    with pytest.raises(ValidationError):
        PipelineSettings()


def test_pipeline_settings_when_train_start_before_adr_010_floor_then_validation_error(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # поріг застосовності моделі: до 19.10.2022 - вікно disclosure=deferred, порога 100 тис. ще не існує
    monkeypatch.setenv("PIPELINE_TRAIN_START", "2022-01-01")

    with pytest.raises(ValidationError):
        PipelineSettings()


def test_pipeline_settings_when_train_start_is_after_train_end_then_validation_error(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIPELINE_TRAIN_START", "2024-12-31")
    monkeypatch.setenv("PIPELINE_TRAIN_END", "2022-10-19")

    with pytest.raises(ValidationError):
        PipelineSettings()


def test_pipeline_settings_when_train_start_equals_train_end_then_validation_error(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIPELINE_TRAIN_START", "2024-12-31")
    monkeypatch.setenv("PIPELINE_TRAIN_END", "2024-12-31")

    with pytest.raises(ValidationError):
        PipelineSettings()


def test_get_settings_when_train_window_overlaps_test_year_then_config_error(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIPELINE_TEST_YEAR", "2024")
    get_settings.cache_clear()

    with pytest.raises(ConfigError):
        get_settings()


def test_get_settings_when_model_validator_fails_then_error_message_is_not_empty(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIPELINE_TEST_YEAR", "2024")
    get_settings.cache_clear()

    with pytest.raises(ConfigError) as excinfo:
        get_settings()

    detail = str(excinfo.value).removeprefix("некоректна конфігурація:").strip()
    assert detail


def test_get_settings_when_section_name_is_set_in_environment_then_config_error(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DB", "postgres")
    get_settings.cache_clear()

    with pytest.raises(ConfigError):
        get_settings()


def test_get_settings_when_called_twice_then_returns_cached_instance(
    env_from_example: dict[str, str],  # noqa: ARG001
) -> None:
    first = get_settings()
    second = get_settings()

    assert first is second


def test_get_settings_when_log_level_unknown_then_config_error(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOG_LEVEL", "TRACE")
    get_settings.cache_clear()

    with pytest.raises(ConfigError):
        get_settings()


def test_get_settings_when_port_is_not_a_number_then_config_error(
    env_from_example: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_PORT", "not-a-port")
    get_settings.cache_clear()

    with pytest.raises(ConfigError):
        get_settings()


def test_get_settings_when_required_variable_missing_then_config_error(
    env_cleared: dict[str, str],  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3] / "src")
    get_settings.cache_clear()

    with pytest.raises(ConfigError):
        get_settings()

    get_settings.cache_clear()
