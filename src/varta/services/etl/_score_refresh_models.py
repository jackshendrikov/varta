from datetime import date
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from varta.services.etl._product_models import Count, Digest, ProductFile
from varta.services.etl._product_strata import Stratification


class RefreshManifest(BaseModel):
    """Пов'язує дельту балів із наборами, до яких вона застосовується, новою моделлю та файлами."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    delta_id: Digest
    base_dataset_id: Digest
    # dataset_id, який дала б повна збірка product-views із тими самими входами; до нього прив'язано звіт приймання
    target_dataset_id: Digest
    base_model_id: str
    base_model_sha256: Digest
    base_scored: Count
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
    stratification: Stratification
    per_buyer: int = Field(ge=1)
