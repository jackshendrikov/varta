import hashlib
import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
    LabelProvenance,
    category_vocabulary_to_dict,
    feature_space,
    fit_category_vocabulary,
)
from varta.domain.scoring.artifact import replay_scores
from varta.services.analysis.audit_history_features import AUDIT_HISTORY_FEATURES, build_audit_history_features
from varta.services.analysis.frozen_scorer import FROZEN_SCORER_SPEC_PATH as PRODUCTION_SCORER_SPEC_PATH
from varta.services.analysis.frozen_scorer import build_frozen_scorer_report, fit_frozen_scorer, load_frozen_scorer_spec
from varta.services.analysis.model_development import MODEL_DEVELOPMENT_REGISTRY_PATH, load_candidate_registry
from varta.services.analysis.scoring import preprocessor_from_artifact

_V2_NAMES = feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V2, registry=FEATURES)
_CONTEXT_NAMES = tuple(name for name in _V2_NAMES if FEATURES[name].group is FeatureGroup.CONTEXT)
_REGISTRY = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)
_PRODUCTION_REGISTRY_PATH = Path(__file__).resolve().parents[3] / "config/auc_ceiling_v1.json"
# Контекстний baseline має власний конфіг, незалежний від поточного продуктового вибору.
FROZEN_SCORER_SPEC_PATH = Path(__file__).resolve().parents[2] / "fixtures/scoring/frozen_scorer_v1.json"
_FITTED_AT = datetime(2026, 9, 22, 8, 0, tzinfo=UTC)
_SEED = 42


def _schema() -> dict[str, pl.DataType | type[pl.DataType]]:
    dtypes: dict[str, pl.DataType | type[pl.DataType]] = {
        "tender_id": pl.String,
        "regime_date": pl.Date,
        "buyer_id": pl.String,
    }
    for name in _CONTEXT_NAMES:
        spec = FEATURES[name]
        if spec.dtype is FeatureDtype.CATEGORICAL:
            dtypes[name] = pl.Int32
        elif spec.dtype is FeatureDtype.BINARY:
            dtypes[name] = pl.Int8
        else:
            dtypes[name] = pl.Float64
    return dtypes


def _labels_schema() -> dict[str, pl.DataType | type[pl.DataType]]:
    return {"tender_id": pl.String, "primary_label": pl.Int8, "label_available_at": pl.Datetime("us", "UTC")}


def _feature_values(label: int, rng: np.random.Generator) -> dict[str, Any]:
    """Сигнал живе лише в log_amount; решта контекстних ознак - шум, не пов'язаний із міткою."""
    values: dict[str, Any] = {}
    for name in _CONTEXT_NAMES:
        spec = FEATURES[name]
        if spec.dtype is FeatureDtype.CATEGORICAL:
            values[name] = 3 + int(rng.integers(0, 4))
        elif spec.dtype is FeatureDtype.BINARY:
            values[name] = int(rng.integers(0, 2))
        else:
            values[name] = float(rng.normal(0.0, 1.0))
    values["log_amount"] = float(rng.normal(0.0, 1.0)) + 2.5 * label
    return values


def _population_and_labels(*, lag_days: int = 30, rows: int = 120) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Сукупність усередині вікна навчання фолду reused_2025 з обома класами й зрілими мітками."""
    rng = np.random.default_rng(_SEED)
    population_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    for index in range(rows):
        label = index % 2
        regime_date = date(2023, 1, 10) + timedelta(days=index)
        tender_id = f"t{index:04d}"
        population_rows.append(
            {
                "tender_id": tender_id,
                "regime_date": regime_date,
                "buyer_id": f"b{index % 6}",
                **_feature_values(label, rng),
            }
        )
        available = datetime(regime_date.year, regime_date.month, regime_date.day, tzinfo=UTC) + timedelta(
            days=lag_days
        )
        label_rows.append({"tender_id": tender_id, "primary_label": label, "label_available_at": available})
    return pl.DataFrame(population_rows, schema=_schema()), pl.DataFrame(label_rows, schema=_labels_schema())


def _spec() -> Any:
    return load_frozen_scorer_spec(FROZEN_SCORER_SPEC_PATH, _REGISTRY)


def _fit(population: pl.DataFrame, labels: pl.DataFrame, **overrides: Any) -> Any:
    fields: dict[str, Any] = {
        "spec": _spec(),
        "registry": _REGISTRY,
        "input_sha256": {"indicators": "b" * 64},
        "category_vocabulary_sha256": "d" * 64,
        "git_sha": "c" * 40,
        "fitted_at": _FITTED_AT,
    }
    fields.update(overrides)
    return fit_frozen_scorer(population, labels, **fields)


def _write_vocabulary(path: Path, values: tuple[str, ...] = ("0913", "4500")) -> Path:
    """Словник категорій у тому ж вигляді, що пише збірка ind_tender: {ознака: розкладка кодів}."""
    vocabulary = fit_category_vocabulary(values, feature_name="cpv4_code", version="v1")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"cpv4_code": category_vocabulary_to_dict(vocabulary)}, ensure_ascii=False, indent=2)
    path.write_text(payload, encoding="utf-8", newline="\n")
    return path


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _write_spec(path: Path, **overrides: Any) -> Path:
    payload: dict[str, Any] = json.loads(FROZEN_SCORER_SPEC_PATH.read_text(encoding="utf-8"))
    payload.update(overrides)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


# ── довідник замороженого скорера ───────────────────────────────────────────


def test_load_frozen_scorer_spec_when_config_read_then_names_candidate_frozen_in_selection() -> None:
    spec = _spec()

    selected = (spec.candidate, spec.c, spec.feature_set_version, spec.training_fold_id)

    assert selected == ("additive_context", 0.01, FeatureSetVersion.V2, "reused_2025")


def test_production_scorer_when_audit_history_available_then_fit_and_replay_use_seven_features() -> None:
    registry = load_candidate_registry(_PRODUCTION_REGISTRY_PATH)
    spec = load_frozen_scorer_spec(PRODUCTION_SCORER_SPEC_PATH, registry)
    population, labels = _population_and_labels()
    conclusions = pl.DataFrame(
        [{"tender_id": "prior", "buyer_id": "b0", "published_date": date(2023, 2, 1), "outcome": 1}],
        schema={"tender_id": pl.String, "buyer_id": pl.String, "published_date": pl.Date, "outcome": pl.Int8},
    )
    history = build_audit_history_features(population.select("tender_id", "buyer_id", "regime_date"), conclusions)
    augmented = population.join(history, on="tender_id", how="left")

    report = _fit(augmented, labels, spec=spec, registry=registry)

    assert spec.candidate == "additive_context_audit_history"
    assert spec.feature_set_version is FeatureSetVersion.V3
    assert report.artifact.feature_scope == "context_audit_history"
    assert set(AUDIT_HISTORY_FEATURES) <= set(report.artifact.feature_names)
    assert report.n_train_rows == 120
    assert report.replay_score_max_abs_diff < 1e-12
    assert history.filter(pl.col("tender_id") == "t0000")["audit_known_outcomes_365d"][0] == 0
    assert history.filter(pl.col("tender_id") == "t0024")["audit_known_outcomes_365d"][0] == 1


def test_load_frozen_scorer_spec_when_file_absent_then_scoring_error(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"

    with pytest.raises(ScoringError, match="не знайдено"):
        load_frozen_scorer_spec(path, _REGISTRY)


def test_load_frozen_scorer_spec_when_strength_outside_registry_grid_then_scoring_error(tmp_path: Path) -> None:
    path = _write_spec(tmp_path / "spec.json", logistic_c=0.005)

    with pytest.raises(ScoringError, match="сітці підбору"):
        load_frozen_scorer_spec(path, _REGISTRY)


def test_load_frozen_scorer_spec_when_candidate_is_not_logistic_then_scoring_error(tmp_path: Path) -> None:
    path = _write_spec(tmp_path / "spec.json", candidate="package_ab")

    with pytest.raises(ScoringError, match="сімейств"):
        load_frozen_scorer_spec(path, _REGISTRY)


def test_load_frozen_scorer_spec_when_candidate_outside_registry_then_scoring_error(tmp_path: Path) -> None:
    path = _write_spec(tmp_path / "spec.json", candidate="ghost")

    with pytest.raises(ScoringError, match="ghost"):
        load_frozen_scorer_spec(path, _REGISTRY)


def test_load_frozen_scorer_spec_when_training_fold_unknown_then_scoring_error(tmp_path: Path) -> None:
    path = _write_spec(tmp_path / "spec.json", training_fold_id="dev_2026h1")

    with pytest.raises(ScoringError, match="dev_2026h1"):
        load_frozen_scorer_spec(path, _REGISTRY)


def test_load_frozen_scorer_spec_when_key_missing_then_schema_error(tmp_path: Path) -> None:
    payload: dict[str, Any] = json.loads(FROZEN_SCORER_SPEC_PATH.read_text(encoding="utf-8"))
    del payload["logistic_c"]
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(SchemaError, match="logistic_c"):
        load_frozen_scorer_spec(path, _REGISTRY)


# ── фінальний фіт ───────────────────────────────────────────────────────────


def test_fit_frozen_scorer_when_fitted_then_training_window_is_train_part_of_reused_fold() -> None:
    population, labels = _population_and_labels()

    report = _fit(population, labels)

    assert (report.artifact.train_start, report.artifact.train_end) == (date(2022, 10, 19), date(2024, 12, 31))


def test_fit_frozen_scorer_when_fitted_then_feature_names_are_context_block_of_v2() -> None:
    population, labels = _population_and_labels()

    report = _fit(population, labels)

    assert report.artifact.feature_names == _CONTEXT_NAMES
    assert report.artifact.feature_scope == "context"
    assert report.artifact.feature_set_version == "v2"


def test_fit_frozen_scorer_when_fitted_then_coefficients_cover_every_model_column() -> None:
    population, labels = _population_and_labels()

    report = _fit(population, labels)

    artifact = report.artifact
    assert tuple(sorted(artifact.coefficients)) == tuple(sorted(artifact.output_feature_names))
    assert artifact.c == 0.01


def test_fit_frozen_scorer_when_fitted_then_replayed_log_odds_match_fitted_model_bitwise() -> None:
    population, labels = _population_and_labels()

    report = _fit(population, labels)

    assert report.replay_raw_max_abs_diff == 0.0
    assert report.replay_score_max_abs_diff < 1e-12


def test_fit_frozen_scorer_when_fitted_then_training_counts_reported() -> None:
    population, labels = _population_and_labels()

    report = _fit(population, labels)

    assert report.n_train_rows == 120
    assert report.n_train_positive == 60
    assert report.converged is True


def test_fit_frozen_scorer_when_label_published_after_window_then_row_left_out_of_training() -> None:
    # Arrange: висновок, оприлюднений у 2025 році, на кінець вікна навчання ще не існував
    population, labels = _population_and_labels()
    late = labels.with_columns(
        pl.when(pl.col("tender_id") == "t0000")
        .then(pl.lit(datetime(2025, 6, 1, tzinfo=UTC)))
        .otherwise(pl.col("label_available_at"))
        .alias("label_available_at")
    )

    report = _fit(population, late)

    assert report.n_train_rows == 119


def test_fit_frozen_scorer_when_row_outside_training_window_then_not_used() -> None:
    # Arrange: процедура 2025 року лежить у вікні оцінювання фолду, а не навчання
    population, labels = _population_and_labels()
    shifted = population.with_columns(
        pl.when(pl.col("tender_id") == "t0000")
        .then(pl.lit(date(2025, 3, 1)))
        .otherwise(pl.col("regime_date"))
        .alias("regime_date")
    )

    report = _fit(shifted, labels)

    assert report.n_train_rows == 119


def test_fit_frozen_scorer_when_training_window_has_one_class_then_scoring_error() -> None:
    population, labels = _population_and_labels()
    single = labels.with_columns(pl.lit(1, dtype=pl.Int8).alias("primary_label"))

    with pytest.raises(ScoringError, match="обох класів"):
        _fit(population, single)


def test_fit_frozen_scorer_when_feature_column_absent_then_schema_error() -> None:
    population, labels = _population_and_labels()

    with pytest.raises(SchemaError, match="log_amount"):
        _fit(population.drop("log_amount"), labels)


def test_fit_frozen_scorer_when_regularisation_differs_then_coefficients_differ() -> None:
    # Arrange: сила регуляризації справді доходить до моделі, а не лишається полем довідника
    population, labels = _population_and_labels()

    frozen = _fit(population, labels)
    loose = _fit(population, labels, spec=replace(_spec(), c=10.0))

    assert abs(loose.artifact.coefficients["log_amount"]) > abs(frozen.artifact.coefficients["log_amount"])


def test_fit_frozen_scorer_when_fitted_twice_then_artifacts_identical() -> None:
    population, labels = _population_and_labels()

    first, second = _fit(population, labels), _fit(population, labels)

    assert first.artifact == second.artifact


def test_fit_frozen_scorer_when_rows_read_in_reverse_order_then_artifact_identical() -> None:
    population, labels = _population_and_labels()

    straight = _fit(population, labels)
    reversed_order = _fit(population.reverse(), labels)

    assert reversed_order.artifact == straight.artifact


def test_fit_frozen_scorer_when_artifact_applied_to_frame_then_scores_are_probabilities() -> None:
    population, labels = _population_and_labels()
    report = _fit(population, labels)

    matrix = preprocessor_from_artifact(report.artifact).transform(population)
    scores = replay_scores(report.artifact, matrix)

    assert scores.shape == (population.height,)
    assert bool(np.all((scores >= 0.0) & (scores <= 1.0)))


def test_fit_frozen_scorer_when_manifest_rendered_then_holds_provenance_without_quality_metrics() -> None:
    population, labels = _population_and_labels()

    manifest = _fit(population, labels).as_manifest()

    assert manifest["model_id"] == "additive_context"
    assert manifest["training_window"] == {"start": "2022-10-19", "end": "2024-12-31"}
    assert manifest["input_sha256"] == {"indicators": "b" * 64}
    assert manifest["git_sha"] == "c" * 40
    assert manifest["fitted_at"] == "2026-09-22T08:00:00+00:00"
    assert manifest["registry_fingerprint"] == _REGISTRY.fingerprint
    assert manifest["feature_fingerprint"]
    assert json.dumps(manifest, ensure_ascii=False)
    assert not [key for key in manifest if "auc" in key or "precision" in key]


# ── вхід із диска ───────────────────────────────────────────────────────────


def _write_inputs(tmp_path: Path) -> dict[str, Path]:
    population, labels = _population_and_labels()
    paths = {
        "indicators": tmp_path / "gold" / "indicators_v2.parquet",
        "silver": tmp_path / "silver" / "tenders.parquet",
        "labels": tmp_path / "silver" / "audit_labels_v1.parquet",
        "vocabulary": tmp_path / "models" / "category_vocabulary_v1_v2.json",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    population.select("tender_id", *_CONTEXT_NAMES).write_parquet(paths["indicators"])
    population.select(
        pl.col("tender_id").alias("id"), pl.lit("A").alias("segment"), pl.col("regime_date"), pl.col("buyer_id")
    ).write_parquet(paths["silver"])
    labels.write_parquet(paths["labels"])
    _write_vocabulary(paths["vocabulary"])
    return paths


def _build(paths: dict[str, Path], **overrides: Any) -> Any:
    fields: dict[str, Any] = {"git_sha": "c" * 40, "fitted_at": _FITTED_AT}
    fields.update(overrides)
    return build_frozen_scorer_report(
        paths["indicators"],
        paths["silver"],
        paths["labels"],
        MODEL_DEVELOPMENT_REGISTRY_PATH,
        FROZEN_SCORER_SPEC_PATH,
        paths["vocabulary"],
        **fields,
    )


def test_build_frozen_scorer_report_when_inputs_on_disk_then_artifact_carries_input_digests(tmp_path: Path) -> None:
    paths = _write_inputs(tmp_path)

    report = _build(paths)

    assert set(report.artifact.input_sha256) == {
        "indicators",
        "silver",
        "labels",
        "candidate_registry",
        "scorer_spec",
        "category_vocabulary",
    }
    assert report.artifact.feature_names == _CONTEXT_NAMES
    assert report.n_train_rows == 120


def test_build_frozen_scorer_report_when_frozen_then_artifact_names_vocabulary_behind_indicator_codes(
    tmp_path: Path,
) -> None:
    # Arrange: коди номінальних ознак ind_tender призначає саме цей файл, тому артефакт має нести
    # відбиток його вмісту, а не рядок версії - інакше перерахунок словника лишається непоміченим
    paths = _write_inputs(tmp_path)

    report = _build(paths)

    assert report.artifact.category_vocabulary_sha256 == _sha256(paths["vocabulary"])
    assert report.as_manifest()["category_vocabulary_sha256"] == _sha256(paths["vocabulary"])


def test_build_frozen_scorer_report_when_vocabulary_content_differs_then_digest_differs(tmp_path: Path) -> None:
    # Arrange: та сама версія в імені файлу, інший склад значень - відбиток має розійтися
    paths = _write_inputs(tmp_path)
    frozen = _build(paths)
    _write_vocabulary(paths["vocabulary"], ("0913", "1000", "4500"))

    rebuilt = _build(paths)

    assert rebuilt.artifact.category_vocabulary_sha256 != frozen.artifact.category_vocabulary_sha256


def test_build_frozen_scorer_report_when_vocabulary_missing_then_ingest_error(tmp_path: Path) -> None:
    paths = _write_inputs(tmp_path)
    paths["vocabulary"].unlink()

    with pytest.raises(IngestError, match="category_vocabulary"):
        _build(paths)


def test_build_frozen_scorer_report_when_input_missing_then_ingest_error(tmp_path: Path) -> None:
    paths = _write_inputs(tmp_path)
    paths["silver"].unlink()

    with pytest.raises(IngestError, match="silver"):
        _build(paths)


def test_build_frozen_scorer_report_when_fit_moment_is_naive_then_scoring_error(tmp_path: Path) -> None:
    paths = _write_inputs(tmp_path)

    with pytest.raises(ScoringError, match="часов"):
        _build(paths, fitted_at=datetime(2026, 9, 22, 8, 0))  # noqa: DTZ001 - саме наївний момент і перевіряється
