from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from varta.services.etl._product_strata import Stratification

type Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Count = Annotated[int, Field(ge=0)]


class SourceArtifact(BaseModel):
    """Описує прийнятий вхід без зміни його вмісту."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Path
    sha256: Digest


class ProductSources(BaseModel):
    """Фіксує наукові входи та окремі довідники продуктового прогону."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifacts: dict[str, SourceArtifact]


class ProductOptions(BaseModel):
    """Обмежує ресурси офлайнової побудови."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    memory_limit_mb: int = Field(default=1024, ge=128)
    threads: int = Field(default=2, ge=1, le=32)
    batch_size: int = Field(default=10_000, ge=1, le=100_000)
    stratification: Stratification = Field(default_factory=Stratification)


class ProductFile(BaseModel):
    """Зберігає контрольну суму й кількість рядків однієї проєкції."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sha256: Digest
    rows: int = Field(ge=0)


class TrainingWindow(BaseModel):
    """Описує прийняте вікно навчання без повторного оцінювання моделі."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start: date
    end: date


class ProductModel(BaseModel):
    """Читає метадані замороженого артефакту без створення скорера."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    model_id: str = Field(min_length=1)
    feature_names: list[str] = Field(min_length=1)
    training_window: TrainingWindow
    input_sha256: dict[str, Digest]
    category_vocabulary_sha256: Digest


class ProductManifest(BaseModel):
    """Пов'язує публікацію з джерелами, моделлю та перевіреними проєкціями."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    dataset_id: Digest
    built_at: AwareDatetime
    model_id: str
    model_sha256: Digest
    source_sha256: dict[str, Digest]
    builder_sha256: Digest
    files: dict[str, ProductFile]
    coverage: dict[str, Count]
    assets: dict[str, Digest]
    feature_names: list[str]
    training_start: date
    training_end: date
    period_from: date
    period_to: date
    date_field: Literal["regime_date"] = "regime_date"
    timezone: Literal["Europe/Kyiv"] = "Europe/Kyiv"
    completed_only: Literal[True] = True
    concentration_attribution_policy: Literal["primary_supplier_proxy"] = "primary_supplier_proxy"
    observed_at: AwareDatetime | None = None
    observation_time_source: Literal["unavailable"] = "unavailable"
    reference_population: Literal["published_scored"] = "published_scored"
    stratification: Stratification | None = None


class ContributionPayload(BaseModel):
    """Валідує спостережені та імпутовані внески замороженої моделі."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    value: float | None
    contribution: float
    observed: bool


class ExplanationPayload(BaseModel):
    """Перевіряє структуру пояснення перед продуктовою публікацією."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model_id: str
    explanation_space: Literal["log_odds"]
    base_value: float
    raw_score: float
    output_link: Literal["sigmoid"]
    contributions: dict[str, ContributionPayload]
