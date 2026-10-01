from datetime import date
from pathlib import Path
from typing import Final

import duckdb
import polars as pl

from varta.domain.constants import KOPIYKAS_PER_UAH
from varta.domain.enums import DisclosureRegime, PlaceholderAction
from varta.domain.features import (
    DEFAULT_FEATURE_SET_VERSION,
    FEATURES,
    RESERVED_CATEGORY_CODES,
    CategoryState,
    FeatureDtype,
    FeatureSetVersion,
    FeatureSource,
)

_UAH: Final[str] = "UAH"
_DEFERRED: Final[str] = DisclosureRegime.DEFERRED.value
_FLOOR_CATEGORY: Final[str] = "all"
_GENERAL_BUYER: Final[str] = "general"
_LOT_VALUE_SOURCE: Final[str] = "lot"
_ZERO_NATURAL_PERSON: Final[str] = "0" * 10
_EXCLUDE_ACTION: Final[str] = PlaceholderAction.EXCLUDE.value

_SPAN_MIN_YEAR: Final[int] = 2022
_SPAN_MAX_YEAR: Final[int] = 2025
# Ліва межа доступності даних Prozorro у каркасі для валідації цензурування вікна.
_CONCENTRATION_FLOOR: Final[date] = date(2022, 1, 1)

_SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "buyer_id",
    "supplier_id",
    "cpv5",
    "currency",
    "regime_date",
    "category",
    "tender_value_kop",
    "award_value_kop",
    "value_source",
    "n_lots",
    "contract_date_signed",
    "published_date",
    "supplier_region",
    "procuring_entity_region",
    "segment",
    "threshold_ambiguous",
)

# Додаткові поля silver для сумісності з розширеним набором ознак V2.
_V2_SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "cpv2",
    "cpv4",
    "procurement_method_type",
    "procuring_entity_kind",
    "threshold_applied_kop",
    "threshold_applicable",
    "disclosure",
    "enriched",
)

_SQL_DIR: Final[Path] = Path(__file__).resolve().parents[5] / "sql"
_SUPPLIER_HISTORY_SQL: Final[Path] = _SQL_DIR / "supplier_history.sql"
_PAIR_HISTORY_SQL: Final[Path] = _SQL_DIR / "pair_history.sql"

_DATING_SEGMENTS: Final[tuple[str, ...]] = ("A", "B", "C")
_VERSIONS: Final[tuple[FeatureSetVersion, ...]] = tuple(FeatureSetVersion)
_VERSION_INDICES: Final[dict[FeatureSetVersion, int]] = {v: idx for idx, v in enumerate(_VERSIONS)}

_KOPIYKY_PER_UAH: Final[int] = KOPIYKAS_PER_UAH
_UNKNOWN_CODE: Final[int] = RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN]
_NOT_ENRICHED_CODE: Final[int] = RESERVED_CATEGORY_CODES[CategoryState.NOT_ENRICHED]
_ABSENT_CODE: Final[int] = RESERVED_CATEGORY_CODES[CategoryState.ABSENT]

# Ознаки збагаченого зрізу, структурно відсутні у базових записах.
_STRUCTURAL_CATEGORICALS: Final[frozenset[str]] = frozenset({"entity_kind_code", "buyer_region_code"})


def _released(version: FeatureSetVersion) -> frozenset[FeatureSetVersion]:
    """Повертає множину версій набору ознак, випущених включно до зазначеної."""
    idx = _VERSION_INDICES[version]
    return frozenset(_VERSIONS[: idx + 1])


def _emitted(version: FeatureSetVersion) -> tuple[str, ...]:
    """Повертає перелік колонок реєстру ознак версії без попередньо обчислених зовнішніх агрегатів."""
    released = _released(version)
    return tuple(
        name
        for name, spec in FEATURES.items()
        if spec.source is not FeatureSource.PRECOMPUTED and spec.since in released
    )


def _scaled_features(version: FeatureSetVersion) -> tuple[str, ...]:
    """Повертає назви невідкладених числових ознак версії, які підлягають робастному масштабуванню."""
    released = _released(version)
    return tuple(
        name
        for name, spec in FEATURES.items()
        if spec.source is FeatureSource.COMPUTED
        and spec.dtype in (FeatureDtype.CONTINUOUS, FeatureDtype.COUNT)
        and not spec.deferred
        and spec.since in released
    )


def _silver_columns(version: FeatureSetVersion) -> tuple[str, ...]:
    """Повертає перелік обов'язкових колонок silver-таблиці для вказаної версії збірки."""
    if version is FeatureSetVersion.V1:
        return _SILVER_COLUMNS
    return (*_SILVER_COLUMNS, *_V2_SILVER_COLUMNS)


def versioned_artifact_path(path: Path, version: FeatureSetVersion) -> Path:
    """Формує шлях до артефакту з урахуванням версії набору (V1 залишається без змін)."""
    if version is FeatureSetVersion.V1:
        return path
    return path.with_name(f"{path.stem}_{version.value}{path.suffix}")


_EMITTED: Final[tuple[str, ...]] = _emitted(FeatureSetVersion.V1)
_SCALED_FEATURES: Final[tuple[str, ...]] = _scaled_features(FeatureSetVersion.V1)
_STAGE_ERRORS: Final[tuple[type[Exception], ...]] = (pl.exceptions.PolarsError, duckdb.Error)


def _parquet_schema(
    version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
) -> dict[str, pl.DataType | type[pl.DataType]]:
    """Генерує явну типізовану схему Polars для збереження результуючих індикаторів у Parquet."""
    schema: dict[str, pl.DataType | type[pl.DataType]] = {"tender_id": pl.String}
    for name in _emitted(version):
        spec = FEATURES[name]
        match spec.dtype:
            case FeatureDtype.BINARY:
                schema[name] = pl.Int8
            case FeatureDtype.CATEGORICAL:
                schema[name] = pl.Int32
            case FeatureDtype.COUNT:
                schema[name] = pl.Int64
            case _:
                schema[name] = pl.Float64
    return schema
