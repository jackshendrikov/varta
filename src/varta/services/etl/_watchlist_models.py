from datetime import date
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from varta.services.etl._product_models import ProductFile

type Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

WATCHLIST_TABLE_NAME = "indicator_watchlist"
MANIFEST_NAME = "manifest.json"


class WatchlistRulesSpec(BaseModel):
    """Фіксує версію й параметри предметних правил, з якими зібрано вітрину."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    hhi_min: float = Field(ge=0, le=1)
    min_buyer_procedures: int = Field(ge=0)
    pair_min: int = Field(ge=1)


class WatchlistParameters(BaseModel):
    """Зберігає ресурсні параметри збірки; на склад рядків вони не впливають."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    memory_limit_mb: int = Field(ge=128)
    threads: int = Field(ge=1)
    batch_rows: int = Field(ge=1)
    temp_limit_mb: int | None = Field(default=None, ge=128)


class WatchlistManifest(BaseModel):
    """Пов'язує вітрину індикаторів з базовим набором, правилами, кодом збирача й покриттям."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    watchlist_id: Digest
    base_dataset_id: Digest
    rules: WatchlistRulesSpec
    builder_sha256: Digest
    thresholds_sha256: Digest
    deferred_censor_end: date
    mandatory_start: date
    base_files: dict[str, Digest]
    base_rows: dict[str, int]
    score_refresh_id: Digest | None = None
    score_refresh_files: dict[str, Digest] = Field(default_factory=dict)
    source_model_id: str | None = None
    source_model_sha256: Digest | None = None
    files: dict[str, ProductFile]
    counters: dict[str, int]
    coverage: dict[str, object]
    git_sha: str
    git_dirty: bool
    parameters: WatchlistParameters
    built_at: AwareDatetime
