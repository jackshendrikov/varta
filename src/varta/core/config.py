from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Final, Literal, Self
from urllib.parse import quote, urlsplit

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from pydantic_settings.exceptions import SettingsError

from varta.core.exceptions import ConfigError

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LogFormat = Literal["json", "console"]

_ENV_FILE = ".env"


class _BaseEnvSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE, extra="ignore")


class DbSettings(_BaseEnvSettings):
    model_config = SettingsConfigDict(env_prefix="POSTGRES_")

    user: str
    password: SecretStr
    db: str
    host: str
    port: int

    @property
    def dsn(self) -> str:
        user = quote(self.user, safe="")
        password = quote(self.password.get_secret_value(), safe="")
        return f"postgresql+psycopg://{user}:{password}@{self.host}:{self.port}/{self.db}"


def normalize_email(value: str) -> str:
    """Обмежує email поштовою адресою без керівних символів та SMTP-заголовків."""
    address = value.strip().lower()
    local, separator, domain = address.partition("@")
    if (
        not separator
        or not local
        or not domain
        or "@" in domain
        or "." not in domain
        or len(address) > 254
        or len(local) > 64
        or any(character.isspace() or ord(character) < 33 for character in address)
        or any(character in address for character in '<>(),:;\\"[]')
        or not address.isascii()
    ):
        raise ValueError("Некоректна адреса електронної пошти")
    return address


class AuthSettings(_BaseEnvSettings):
    """Налаштовує закритий email-вхід незалежно від аналітичного конвеєра."""

    model_config = SettingsConfigDict(env_prefix="AUTH_")

    secret: SecretStr | None = Field(default=None, min_length=32, repr=False)
    origin: str = "http://localhost:5173"
    allowed_emails: Annotated[list[str], NoDecode] = Field(default_factory=list, repr=False)
    otp_ttl_s: int = Field(default=600, ge=60, le=1800)
    otp_attempts: int = Field(default=5, ge=1, le=10)
    resend_s: int = Field(default=60, ge=1, le=3600)
    start_email_limit: int = Field(default=5, ge=1, le=100)
    start_ip_limit: int = Field(default=30, ge=1, le=1000)
    verify_ip_limit: int = Field(default=60, ge=1, le=1000)
    rate_window_s: int = Field(default=3600, ge=60, le=86400)
    session_ttl_s: int = Field(default=604800, ge=300, le=2592000)
    csrf_ttl_s: int = Field(default=1800, ge=60, le=3600)
    smtp_host: str = "localhost"
    smtp_port: int = Field(default=2525, ge=1, le=65535)
    smtp_security: Literal["plain", "starttls", "tls"] = "plain"
    smtp_username: str | None = Field(default=None, repr=False)
    smtp_password: SecretStr | None = Field(default=None, repr=False)
    smtp_sender: str = "noreply@varta.test"
    smtp_timeout_s: float = Field(default=5, gt=0, le=30)

    @field_validator("allowed_emails", mode="before")
    @classmethod
    def _parse_allowlist(cls, value: str | list[str]) -> list[str]:
        addresses = value.split(",") if isinstance(value, str) else value
        return list(dict.fromkeys(normalize_email(address) for address in addresses if address.strip()))

    @field_validator("smtp_sender")
    @classmethod
    def _sender_address(cls, value: str) -> str:
        return normalize_email(value)

    @field_validator("origin")
    @classmethod
    def _exact_origin(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"https", "http"}
            or not parsed.hostname
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
            or "*" in value
        ):
            raise ValueError("Потрібен явний HTTP origin без шляху")
        return value

    @model_validator(mode="after")
    def _check_limits(self) -> Self:
        if self.resend_s > self.rate_window_s:
            raise ValueError("Інтервал повторного надсилання перевищує вікно ліміту")
        if bool(self.smtp_username) != bool(self.smtp_password):
            raise ValueError("SMTP потребує і користувача, і пароля")
        return self


class ProzorroSettings(_BaseEnvSettings):
    model_config = SettingsConfigDict(env_prefix="PROZORRO_")

    base_url: str
    audit_base_url: str
    user_agent: str
    rps: int = Field(gt=0)
    concurrency: int = Field(gt=0)
    timeout_s: int = Field(gt=0)
    connect_timeout_s: int = Field(gt=0)
    max_retries: int = Field(gt=0)
    census_since: date = date(2022, 1, 1)


class PathSettings(_BaseEnvSettings):
    model_config = SettingsConfigDict(env_prefix="")

    data_dir: Path
    kaggle_dir: Path
    raw_api_dir: Path
    bronze_dir: Path
    reports_dir: Path


# Поріг застосовності моделі: до цієї дати вікно disclosure=deferred (28.02-18.10.2022) і немає порога 100 тис.
# Модель, навчена на суміші режимів, вивчила б законодавчі артефакти замість поведінки
_TRAIN_WINDOW_FLOOR: Final = date(2022, 10, 19)


class PipelineSettings(_BaseEnvSettings):
    model_config = SettingsConfigDict(env_prefix="")

    verification_sample_size: int
    verification_margin_of_error: float = Field(gt=0, lt=1)
    pipeline_seed: int
    pii_hash_pepper: SecretStr
    copy_batch_size: int
    pipeline_train_start: date
    pipeline_train_end: date
    pipeline_test_year: int
    concentration_window_days: int = 365  # Ковзне вікно портфеля замовника для віконних ознак концентрації
    scaler_version: str = "v2"  # Версія робастного нормалізатора

    @model_validator(mode="after")
    def _check_windows(self) -> "PipelineSettings":
        if self.pipeline_train_start >= self.pipeline_train_end:
            raise ValueError("pipeline_train_start має передувати pipeline_train_end")
        if self.pipeline_train_end >= date(self.pipeline_test_year, 1, 1):
            raise ValueError("pipeline_train_end має передувати початку pipeline_test_year")
        if self.pipeline_train_start < _TRAIN_WINDOW_FLOOR:
            raise ValueError(
                f"pipeline_train_start має бути не раніше {_TRAIN_WINDOW_FLOOR.isoformat()} "
                "(поріг застосовності моделі: до цієї дати не існує порога 100 тис. і діє disclosure=deferred)"
            )
        return self


class Settings(_BaseEnvSettings):
    model_config = SettingsConfigDict(env_prefix="")

    db: DbSettings = Field(default_factory=DbSettings)
    prozorro: ProzorroSettings = Field(default_factory=ProzorroSettings)
    paths: PathSettings = Field(default_factory=PathSettings)
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)

    log_level: LogLevel
    log_format: LogFormat
    api_cors_origins: Annotated[list[str], NoDecode]

    @field_validator("api_cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        # У повідомлення йдуть лише імена полів і тексти валідаторів: вміст .env містить чутливі дані
        parts: list[str] = []
        for error in exc.errors():
            loc = ".".join(str(part) for part in error["loc"])
            parts.append(loc or error["msg"])
        raise ConfigError(f"некоректна конфігурація: {', '.join(parts)}") from exc
    except SettingsError as exc:
        raise ConfigError("некоректна конфігурація: не вдалося розібрати значення секції") from exc
