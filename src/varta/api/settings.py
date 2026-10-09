from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from varta.core.config import LogFormat, LogLevel


class ApiSettings(BaseSettings):
    """Налаштовує HTTP-сервіс незалежно від конфігурації збору й аналітики."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="API_", extra="ignore")

    environment: Literal["development", "production"] = "production"
    log_level: LogLevel = Field(default="INFO", validation_alias="LOG_LEVEL")
    log_format: LogFormat = Field(default="json", validation_alias="LOG_FORMAT")
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    pool_min_size: int = Field(default=1, ge=0)
    pool_max_size: int = Field(default=10, ge=1)
    pool_timeout_s: float = Field(default=3, gt=0, le=30)
    pool_max_waiting: int = Field(default=50, ge=1)
    connect_timeout_s: int = Field(default=3, ge=2, le=30)
    statement_timeout_ms: int = Field(default=10_000, ge=1)
    export_max_rows: int = Field(default=50_000, ge=1, le=200_000)
    export_max_concurrent: int = Field(default=2, ge=1, le=8)
    export_deadline_s: float = Field(default=120, gt=0, le=600)
    export_retry_after_s: int = Field(default=5, ge=1, le=60)
    readiness_timeout_s: float = Field(default=5, gt=0, le=30)
    migrations_dir: Path = Path("alembic")
    cursor_secret: SecretStr | None = Field(default=None, min_length=32, repr=False)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("cors_origins")
    @classmethod
    def _validate_origins(cls, origins: list[str]) -> list[str]:
        for origin in origins:
            parsed = urlsplit(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
                or "*" in origin
            ):
                raise ValueError("CORS потребує явного HTTP origin без шляху та облікових даних")
        return list(dict.fromkeys(origins))

    @model_validator(mode="after")
    def _check_pool_size(self) -> Self:
        if self.pool_min_size > self.pool_max_size:
            raise ValueError("Мінімальний розмір пулу перевищує максимальний")
        return self
