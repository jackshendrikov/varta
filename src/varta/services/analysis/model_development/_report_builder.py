import hashlib
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import FEATURES, FeatureSetVersion, LabelProvenance, feature_space
from varta.domain.segments import Segment
from varta.services.analysis.scoring import (
    _BOOTSTRAP_REPEATS,
    _SEARCH_N_ITER,
    _read_protocol_labels,
    load_scoring_weights,
    load_tuning_grid,
)

from ._constants import _SILVER_COLUMNS, MODEL_DEVELOPMENT_REGISTRY_PATH
from ._models import DevelopmentReport
from ._pipeline import run_model_development
from ._registry import load_candidate_registry

__all__ = ["build_model_development_report"]


def _file_sha256(path: Path) -> str:
    """Обчислює криптографічний хеш SHA-256 вмісту файлу."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_labeled_population(
    indicators_path: Path, silver_path: Path, *, feature_names: Sequence[str], tender_ids: Sequence[str]
) -> pl.DataFrame:
    """Зчитує та об'єднує розмічені рядки ознак і silver-таблиці для сегмента A."""
    keep_ids = set(tender_ids)
    keep = pl.Series("tender_id", sorted(keep_ids), dtype=pl.String)

    indicators = pl.scan_parquet(indicators_path)
    present = set(indicators.collect_schema().names())
    missing = [name for name in ("tender_id", *feature_names) if name not in present]
    if missing:
        raise SchemaError(f"model development: у {indicators_path.name} бракує колонок {', '.join(missing)}")

    silver = pl.scan_parquet(silver_path)
    silver_present = set(silver.collect_schema().names())
    missing_silver = [name for name in _SILVER_COLUMNS if name not in silver_present]
    if missing_silver:
        raise SchemaError(f"model development: у {silver_path.name} бракує колонок {', '.join(missing_silver)}")

    filtered_indicators = indicators.select("tender_id", *feature_names).filter(pl.col("tender_id").is_in(keep))
    filtered_silver = silver.select(_SILVER_COLUMNS).rename({"id": "tender_id"}).filter(pl.col("tender_id").is_in(keep))

    return (
        filtered_indicators.join(filtered_silver, on="tender_id", how="inner")
        .filter(pl.col("segment") == str(Segment.A), pl.col("regime_date").is_not_null())
        .drop("segment")
        .collect()
    )


def _validate_report_inputs(
    inputs: dict[str, Path], feature_set_version: FeatureSetVersion, tuning_n_iter: int
) -> None:
    """Перевіряє наявність файлів та валідність граничних параметрів прогону."""
    absent = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if absent:
        raise IngestError(f"Model development: не знайдено вхідних файлів: {', '.join(absent)}")
    if feature_set_version is FeatureSetVersion.V1:
        raise ScoringError(
            "model development: набір V1 не містить контексту процедури, тому опорний кандидат "
            "context_only на ньому не визначений; оберіть v2 або v3"
        )
    if not 1 <= tuning_n_iter <= _SEARCH_N_ITER:
        raise ScoringError(f"model development: бюджет підбору має бути в межах 1…{_SEARCH_N_ITER}")


def build_model_development_report(
    indicators_path: Path,
    silver_path: Path,
    labels_path: Path,
    weights_path: Path,
    tuning_grid_path: Path,
    registry_path: Path = MODEL_DEVELOPMENT_REGISTRY_PATH,
    *,
    random_state: int,
    label_column: str = "primary_label",
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    tuning_n_iter: int = _SEARCH_N_ITER,
    feature_set_version: FeatureSetVersion = FeatureSetVersion.V3,
) -> DevelopmentReport:
    """Завантажує вхідні артефакти з диска та виконує побудову підсумкового звіту."""
    inputs = {
        "indicators": indicators_path,
        "silver": silver_path,
        "labels": labels_path,
        "weights": weights_path,
        "tuning_grid": tuning_grid_path,
        "candidate_registry": registry_path,
    }
    _validate_report_inputs(inputs, feature_set_version, tuning_n_iter)

    registry = load_candidate_registry(registry_path)
    _, signed_weights = load_scoring_weights(weights_path)
    feature_names = feature_space(LabelProvenance.EXTERNAL, version=feature_set_version, registry=FEATURES)
    labels = _read_protocol_labels(labels_path, label_column)
    tender_ids = labels.get_column("tender_id").to_list()

    population = _read_labeled_population(
        indicators_path, silver_path, feature_names=feature_names, tender_ids=tender_ids
    )

    return run_model_development(
        population,
        labels,
        registry=registry,
        feature_names=feature_names,
        signed_weights=signed_weights,
        grid=load_tuning_grid(tuning_grid_path),
        random_state=random_state,
        label_column=label_column,
        bootstrap_repeats=bootstrap_repeats,
        tuning_n_iter=tuning_n_iter,
        feature_set_version=feature_set_version,
        input_sha256={name: _file_sha256(path) for name, path in inputs.items()},
    )
