import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import IngestError, SchemaError
from varta.domain.features import FEATURES, FeatureGroup, FeatureSetVersion, LabelProvenance, feature_space
from varta.domain.segments import Segment
from varta.services.analysis.audit_history_features import read_audit_history_conclusions
from varta.services.analysis.model_development import candidate_feature_names
from varta.services.analysis.scoring import _BOOTSTRAP_REPEATS, _read_protocol_labels

from ._audit_history import AucCeilingReport, _audit_history_phase, _blocks_for_learning_curve, _error_frame
from ._config import AucCeilingConfig, load_auc_ceiling_config
from ._constants import _SILVER_COLUMNS, _TARGET_COLUMNS, AUC_CEILING_REGISTRY_PATH, AUDIT_VIOLATION_TYPES_PATH
from ._errors import _categorical_slices, _target_sensitivity, _violation_type_slices
from ._sample_limited import _curve_point, evaluate_sample_limited

__all__ = ["build_auc_ceiling_report", "run_auc_ceiling"]

_POPULATION_BASE_COLUMNS: Final[frozenset[str]] = frozenset({"tender_id", "regime_date", "buyer_id", "method", "cpv2"})
_ERROR_DIMENSIONS: Final[tuple[str, ...]] = ("year", "method", "cpv2", "buyer_status")


def run_auc_ceiling(
    population: pl.DataFrame,
    labels: pl.DataFrame,
    predictions: pl.DataFrame,
    *,
    config: AucCeilingConfig,
    context_feature_names: Sequence[str],
    random_state: int,
    conclusions: pl.DataFrame | None = None,
    plan: Mapping[str, Any] | None = None,
    label_column: str = "primary_label",
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    feature_set_version: FeatureSetVersion = FeatureSetVersion.V3,
    input_sha256: Mapping[str, str] | None = None,
) -> AucCeilingReport:
    """Обчислює повний діагностичний звіт оцінки стелі AUC для замороженого кандидата."""
    registry = config.registry
    required = _POPULATION_BASE_COLUMNS | set(context_feature_names)
    missing = required - set(population.columns)
    if missing:
        raise SchemaError(f"auc ceiling: у сукупності бракує колонок {', '.join(sorted(missing))}")

    blocks = _blocks_for_learning_curve(population, labels, label_column=label_column)
    reference = next(spec for spec in registry.candidates if spec.name == registry.reference_candidate)
    names = candidate_feature_names(reference, tuple(context_feature_names))

    points = [
        _curve_point(
            reference,
            train,
            evaluation,
            block_id=fold.fold_id,
            fraction=fraction,
            seeds=config.seeds,
            names=names,
            registry=registry,
            random_state=random_state,
            feature_set_version=feature_set_version,
        )
        for fold, train, evaluation in blocks
        for fraction in config.fractions
    ]

    curve: dict[str, dict[float, float | None]] = {}
    for point in points:
        curve.setdefault(point.block_id, {})[point.fraction] = point.auc_median

    block_ids = tuple(fold.fold_id for fold, _, _ in blocks)
    errors = _error_frame(predictions, population, labels, candidate=registry.reference_candidate, blocks=block_ids)

    slices = [item for dimension in _ERROR_DIMENSIONS for item in _categorical_slices(errors, dimension)]
    if "violation_types" in errors.columns:
        slices.extend(_violation_type_slices(errors))

    return AucCeilingReport(
        registry_version=registry.version,
        registry_fingerprint=registry.fingerprint,
        reference_candidate=registry.reference_candidate,
        practical_delta_auc=registry.practical_delta_auc,
        feature_set_version=feature_set_version.value,
        context_feature_names=tuple(names),
        manifest=tuple(fold for fold, _, _ in blocks),
        learning_curve=tuple(points),
        sample_limited=evaluate_sample_limited(curve),
        error_slices=tuple(slices),
        block_ids=block_ids,
        n_error_rows=errors.height,
        target_sensitivity=_target_sensitivity(errors, _TARGET_COLUMNS),
        audit_history=_audit_history_phase(
            blocks,
            conclusions,
            plan,
            registry=registry,
            context_names=tuple(names),
            random_state=random_state,
            bootstrap_repeats=bootstrap_repeats,
            feature_set_version=feature_set_version,
        ),
        learning_curve_seeds=config.seeds,
        learning_curve_fractions=config.fractions,
        random_state=random_state,
        input_sha256=dict(input_sha256 or {}),
    )


def _file_sha256(path: Path) -> str:
    """Обчислює дайджест SHA-256 файлу для фіксації відбитка артефакту."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_population(
    indicators_path: Path, silver_path: Path, *, feature_names: Sequence[str], tender_ids: Sequence[str]
) -> pl.DataFrame:
    """Завантажує та формує мічену генеральну сукупність закупівель сегмента A."""
    keep = pl.Series("tender_id", sorted(set(tender_ids)), dtype=pl.String)

    indicators = pl.scan_parquet(indicators_path)
    present_indicators = set(indicators.collect_schema().names())
    missing_indicators = {"tender_id", *feature_names} - present_indicators
    if missing_indicators:
        names = ", ".join(sorted(missing_indicators))
        raise SchemaError(f"auc ceiling: у {indicators_path.name} бракує колонок {names}")

    silver = pl.scan_parquet(silver_path)
    missing_silver = set(_SILVER_COLUMNS) - set(silver.collect_schema().names())
    if missing_silver:
        names = ", ".join(sorted(missing_silver))
        raise SchemaError(f"auc ceiling: у {silver_path.name} бракує колонок {names}")

    return (
        indicators.select("tender_id", *feature_names)
        .filter(pl.col("tender_id").is_in(keep))
        .join(
            silver.select(_SILVER_COLUMNS)
            .rename({"id": "tender_id", "procurement_method_type": "method"})
            .filter(pl.col("tender_id").is_in(keep)),
            on="tender_id",
            how="inner",
        )
        .filter(pl.col("segment") == str(Segment.A), pl.col("regime_date").is_not_null())
        .drop("segment")
        .with_columns(
            pl.col("method").fill_null("unknown"), pl.col("cpv2").cast(pl.String).str.zfill(2).fill_null("unknown")
        )
        .collect()
    )


def _read_plan(path: Path | None) -> Mapping[str, Any] | None:
    """Зчитує JSON-план адресного дозбору моніторингу за умови наявності файлу."""
    if path is None or not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def build_auc_ceiling_report(
    indicators_path: Path,
    silver_path: Path,
    labels_path: Path,
    predictions_path: Path,
    registry_path: Path = AUC_CEILING_REGISTRY_PATH,
    *,
    random_state: int,
    audit_details_path: Path | None = None,
    plan_path: Path | None = None,
    mapping_path: Path = AUDIT_VIOLATION_TYPES_PATH,
    label_column: str = "primary_label",
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    feature_set_version: FeatureSetVersion = FeatureSetVersion.V3,
) -> AucCeilingReport:
    """Завантажує вхідні артефакти з диска та виконує повний пайплайн діагностики стелі AUC."""
    inputs = {
        "indicators": indicators_path,
        "silver": silver_path,
        "labels": labels_path,
        "predictions": predictions_path,
        "candidate_registry": registry_path,
    }
    absent = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if absent:
        raise IngestError(f"AUC ceiling: не знайдено вхідних файлів: {', '.join(absent)}")

    config = load_auc_ceiling_config(registry_path)
    context_names = tuple(
        name
        for name in feature_space(LabelProvenance.EXTERNAL, version=feature_set_version, registry=FEATURES)
        if FEATURES[name].group is FeatureGroup.CONTEXT
    )
    labels = _read_protocol_labels_with_targets(labels_path, label_column)
    population = _read_population(
        indicators_path, silver_path, feature_names=context_names, tender_ids=labels.get_column("tender_id").to_list()
    )

    conclusions: pl.DataFrame | None = None
    sha = {name: _file_sha256(path) for name, path in inputs.items()}
    if audit_details_path is not None and audit_details_path.exists():
        conclusions = read_audit_history_conclusions(audit_details_path, silver_path, mapping_path)
        sha["audit_details"] = _file_sha256(audit_details_path)

    return run_auc_ceiling(
        population,
        labels,
        pl.read_parquet(predictions_path),
        config=config,
        context_feature_names=context_names,
        random_state=random_state,
        conclusions=conclusions,
        plan=_read_plan(plan_path),
        label_column=label_column,
        bootstrap_repeats=bootstrap_repeats,
        feature_set_version=feature_set_version,
        input_sha256=sha,
    )


def _read_protocol_labels_with_targets(path: Path, label_column: str) -> pl.DataFrame:
    """Зчитує розмітку протоколу разом із наявними альтернативними цільовими мітками."""
    base = _read_protocol_labels(path, label_column)
    present = set(pl.scan_parquet(path).collect_schema().names())
    target_fields = (*_TARGET_COLUMNS, "violation_types")
    extra = [name for name in target_fields if name in present and name not in base.columns]
    if not extra:
        return base
    return base.join(pl.read_parquet(path).select("tender_id", *extra), on="tender_id", how="left")
