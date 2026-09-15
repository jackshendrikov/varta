from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Final, Literal
from urllib.parse import quote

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


# ADR-010: до цієї дати вікно disclosure=deferred (28.02-18.10.2022) і немає порога 100 тис. - модель,
# навчена на суміші режимів, вивчила б законодавчі артефакти замість поведінки. Це межа спліту
# out-of-time, а не порогове значення сум/ставок із ThresholdResolver, тому фіксується тут, а не
# в data/external/thresholds.csv.
_ADR_010_TRAIN_FLOOR: Final = date(2022, 10, 19)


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
    # Ковзне вікно портфеля замовника для віконних ознак концентрації
    concentration_window_days: int = 365
    # Версія робастного нормалізатора; йде в імʼя models/scaler_<version>.json і не перезаписується.
    # v1 - частковий прогін IND-5 на 200 тис. рядків (10.09), v2 - перший повнопопуляційний (12 877 960, 14.09).
    scaler_version: str = "v2"

    @model_validator(mode="after")
    def _check_windows(self) -> "PipelineSettings":
        if self.pipeline_train_start >= self.pipeline_train_end:
            raise ValueError("pipeline_train_start має передувати pipeline_train_end")
        # Тренувальне вікно не має накривати тестовий рік
        if self.pipeline_train_end >= date(self.pipeline_test_year, 1, 1):
            raise ValueError("pipeline_train_end має передувати початку pipeline_test_year")
        # ADR-010: GBMScorer сам захищає власну межу незалежно від конфігу (домен, не параметр
        # виклику - рев'ю SCR-1), але хибний pipeline_train_start усе одно псує train/test спліт
        # усіх трьох моделей мовчки. Перевірка тут ловить це до першого рядка пайплайна.
        if self.pipeline_train_start < _ADR_010_TRAIN_FLOOR:
            raise ValueError(
                f"pipeline_train_start має бути не раніше {_ADR_010_TRAIN_FLOOR.isoformat()} (ADR-010: "
                "до цієї дати не існує порога 100 тис. і діє disclosure=deferred)"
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
