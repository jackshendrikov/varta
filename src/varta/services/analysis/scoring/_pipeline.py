import json
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import IngestError, ScoringError
from varta.domain.features import FEATURES, LabelProvenance, feature_space, robust_scaler_from_dict
from varta.domain.scoring.artifact import ScorerArtifact, artifact_explainer, replay_scores
from varta.domain.scoring.explanation import explanation_to_dict, verify_explanation
from varta.domain.scoring.gbm import balanced_scale_pos_weight
from varta.domain.scoring.isolation import IsolationForestScorer
from varta.domain.scoring.weighted_index import WeightedIndexScorer
from varta.services.analysis.audit_history_features import (
    AUDIT_HISTORY_FEATURES,
    build_audit_history_features,
    read_audit_history_conclusions,
)
from varta.services.analysis.audit_labels import binary_labels_from_audit

from ._folds_and_data import (
    _CUTOFF_EPSILON,
    _PRECISION_KS,
    _REUSED_TEST_STATUS,
    _SCORE_BATCH_ROWS,
    _TUNING_GRID_PATH,
    _file_sha256,
    _fit_cutoff,
    _impute_and_scale,
    _planned_folds,
    _raw_matrix,
    _scoring_populations,
    binary_labels_from_monitoring,
    load_scorer_artifact,
    load_scoring_weights,
    load_tuning_grid,
    preprocessor_from_artifact,
)
from ._metrics_and_gbm import (
    _auc_roc,
    _average_precision,
    _bootstrap_auc_ci,
    _monotone_constraints,
    _null_share,
    _precision_at_k,
    _score_stats,
    _search_gbm_params,
)


@dataclass(slots=True, frozen=True)
class ModelMetrics:
    """Зберігає розраховані метрики якості та розподілу балів моделі."""

    fit_duration_s: float
    n_train_rows: int
    n_test_rows: int
    score_min: float
    score_q25: float
    score_median: float
    score_q75: float
    score_max: float
    extra: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Конвертує метрики моделі у плаский словник для серіалізації в JSON."""
        return {
            "fit_duration_s": self.fit_duration_s,
            "n_train_rows": self.n_train_rows,
            "n_test_rows": self.n_test_rows,
            "score_min": self.score_min,
            "score_q25": self.score_q25,
            "score_median": self.score_median,
            "score_q75": self.score_q75,
            "score_max": self.score_max,
            **self.extra,
        }


@dataclass(slots=True, frozen=True)
class ScoringReport:
    """Зберігає підсумковий звіт скорингу сукупності та діагностичні показники."""

    weights_version: str
    feature_names: tuple[str, ...]
    train_start: date
    train_end: date
    test_year: int
    join_mismatches: int
    noncompetitive_test_population: int
    feature_null_share: Mapping[str, float]
    feature_null_share_train: Mapping[str, float]
    models: Mapping[str, ModelMetrics]
    input_sha256: Mapping[str, str] = field(default_factory=dict)
    scores_sha256: str | None = None

    @property
    def config_version(self) -> str:
        """Повертає ідентифікатор версії конфігурації ваг скорингу."""
        return self.weights_version

    def as_metrics(self) -> dict[str, Any]:
        """Серіалізує звіт скорингу у словник метрик підсумкового артефакту."""
        return {
            "config_version": self.config_version,
            "weights_version": self.weights_version,
            "feature_names": list(self.feature_names),
            "train_window": {"train_start": self.train_start.isoformat(), "train_end": self.train_end.isoformat()},
            "test_year": self.test_year,
            "join_mismatches": self.join_mismatches,
            "noncompetitive_test_population": self.noncompetitive_test_population,
            "feature_null_share": dict(self.feature_null_share),
            "feature_null_share_train": dict(self.feature_null_share_train),
            "models": {name: metrics.as_dict() for name, metrics in self.models.items()},
            "input_sha256": dict(self.input_sha256),
            "scores_sha256": self.scores_sha256,
        }


def _build_scores_frame(
    test_population: pl.DataFrame,
    artifact: ScorerArtifact,
    scorer_matrix: npt.NDArray[np.float64],
    scorer_scores: npt.NDArray[np.float64],
    weighted_scores: npt.NDArray[np.float64],
    forest_scores: npt.NDArray[np.float64],
    gbm_scores: npt.NDArray[np.float64],
) -> pl.DataFrame:
    """Формує підсумковий датафрейм скорингу з верифікованими поясненнями внеску ознак."""
    explainer = artifact_explainer(artifact)
    feature_names = artifact.feature_names
    output_feature_names = artifact.output_feature_names

    indicators = [
        _render_explanation(explainer, dict(zip(output_feature_names, row, strict=True)), feature_names, score)
        for row, score in zip(scorer_matrix.tolist(), scorer_scores.tolist(), strict=True)
    ]

    return pl.DataFrame(
        [
            test_population.get_column("tender_id"),
            pl.Series("score_final", scorer_scores, dtype=pl.Float64),
            pl.Series("score_weighted_index", weighted_scores, dtype=pl.Float64),
            pl.Series("score_isolation", forest_scores, dtype=pl.Float64),
            pl.Series("score_gbm", gbm_scores, dtype=pl.Float64),
            pl.Series("indicators", indicators, dtype=pl.String),
        ]
    )


def _render_explanation(
    explainer: Any, feature_values: dict[str, float], feature_names: tuple[str, ...], score: float
) -> str:
    """Генерує та валідує серіалізоване пояснення log-odds для одного спостереження."""
    explanation = explainer.explain(feature_values)
    verify_explanation(explanation, feature_names=feature_names, score=score)
    return json.dumps(explanation_to_dict(explanation), sort_keys=True, ensure_ascii=False)


def _prepare_frozen_population(
    population: pl.DataFrame, artifact: ScorerArtifact, audit_conclusions: pl.DataFrame | None
) -> pl.DataFrame:
    """Збагачує підвибірку процедур динамічними ознаками історії перевірок ДАСУ."""
    required = set(artifact.feature_names) & set(AUDIT_HISTORY_FEATURES)
    if not required:
        return population
    if audit_conclusions is None:
        raise ScoringError("scoring: артефакт вимагає audit-history, але висновки ДАСУ не передано")
    features = build_audit_history_features(
        population.select("tender_id", "buyer_id", "regime_date"), audit_conclusions
    )
    return population.join(features, on="tender_id", how="left")


def _score_frozen_in_batches(
    test_population: pl.DataFrame,
    artifact: ScorerArtifact,
    *,
    audit_conclusions: pl.DataFrame | None = None,
    batch_rows: int = _SCORE_BATCH_ROWS,
) -> tuple[npt.NDArray[np.float64], float]:
    """Обчислює бали замороженого скорера ітеративно пакетами заданого розміру."""
    preprocessor = preprocessor_from_artifact(artifact)
    scores = np.empty(test_population.height, dtype=np.float64)
    scoring_duration_s = 0.0

    for offset in range(0, test_population.height, batch_rows):
        length = min(batch_rows, test_population.height - offset)
        started = time.perf_counter()
        population_chunk = _prepare_frozen_population(
            test_population.slice(offset, length), artifact, audit_conclusions
        )
        matrix = preprocessor.transform(population_chunk)
        scores[offset : offset + length] = replay_scores(artifact, matrix)
        scoring_duration_s += time.perf_counter() - started

    return scores, scoring_duration_s


def _write_scores_frame_batched(
    output_path: Path,
    test_population: pl.DataFrame,
    artifact: ScorerArtifact,
    weighted_scores: npt.NDArray[np.float64],
    forest_scores: npt.NDArray[np.float64],
    gbm_scores: npt.NDArray[np.float64],
    *,
    audit_conclusions: pl.DataFrame | None = None,
    batch_rows: int = _SCORE_BATCH_ROWS,
) -> tuple[npt.NDArray[np.float64], float]:
    """Записує вітрину скорингу частинами у тимчасовий каталог з атомарною заміною цільового файлу."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preprocessor = preprocessor_from_artifact(artifact)
    scorer_scores = np.empty(test_population.height, dtype=np.float64)
    scoring_duration_s = 0.0

    with tempfile.TemporaryDirectory(prefix=".scores-", dir=output_path.parent) as temporary_dir:
        temporary_path = Path(temporary_dir)
        chunk_paths: list[Path] = []

        for chunk_number, offset in enumerate(range(0, test_population.height, batch_rows)):
            length = min(batch_rows, test_population.height - offset)
            output_chunk = test_population.slice(offset, length)
            population_chunk = _prepare_frozen_population(output_chunk, artifact, audit_conclusions)

            started = time.perf_counter()
            scorer_matrix = preprocessor.transform(population_chunk)
            scores_chunk = replay_scores(artifact, scorer_matrix)
            scoring_duration_s += time.perf_counter() - started
            scorer_scores[offset : offset + length] = scores_chunk

            chunk_path = temporary_path / f"chunk_{chunk_number:08d}.parquet"
            _build_scores_frame(
                output_chunk,
                artifact,
                scorer_matrix,
                scores_chunk,
                weighted_scores[offset : offset + length],
                forest_scores[offset : offset + length],
                gbm_scores[offset : offset + length],
            ).write_parquet(chunk_path, compression="zstd")
            chunk_paths.append(chunk_path)

        staged_path = temporary_path / "scores.parquet"
        pl.concat([pl.scan_parquet(path) for path in chunk_paths]).sink_parquet(
            staged_path, compression="zstd", maintain_order=True
        )
        staged_path.replace(output_path)

    return scorer_scores, scoring_duration_s


def _check_category_vocabulary(artifact: ScorerArtifact, path: Path) -> None:
    """Звіряє контрольний хеш словника категорій файлу з відбитком в артефакті."""
    actual = _file_sha256(path)
    if actual != artifact.category_vocabulary_sha256:
        raise ScoringError(
            f"scoring: словник категорій {path.name} має відбиток {actual[:16]}, а скорер заморожено на "
            f"{artifact.category_vocabulary_sha256[:16]} - коди номінальних ознак могли зсунутися; "
            "перезаморозь скорер на цьому словнику або скоруй ind_tender, побудований тим самим"
        )


def _check_scored_window(artifact: ScorerArtifact, test_year: int, *, confirm_reused_test: bool) -> None:
    """Перевіряє коректність часового вікна скорингу та захищає фінальний бенчмарк від витоків."""
    test_start = date(test_year, 1, 1)
    if artifact.train_end >= test_start:
        raise ScoringError(
            f"scoring: вікно навчання скорера закінчується {artifact.train_end.isoformat()} і не передує "
            f"{test_start.isoformat()} - бал {test_year} року був би in-sample"
        )
    fold = next(
        (
            item
            for item in _planned_folds()
            if item.cohort_status == _REUSED_TEST_STATUS
            and item.eval_start <= date(test_year, 12, 31)
            and test_start <= item.eval_end
        ),
        None,
    )
    if fold is not None and not confirm_reused_test:
        raise ScoringError(
            f"scoring: {test_year} рік лежить у вікні оцінювання фолду {fold.fold_id} - одноразовий "
            "фінальний benchmark лишається за фінальним бенчмарком дисертації (правило шкали "
            "log_odds скорингу); передавай --confirm-reused-test лише в тій задачі"
        )


def _compute_gbm_eval_metrics(
    gbm: Any,
    test_gbm: npt.NDArray[np.float64],
    test_gbm_labels: npt.NDArray[np.int8],
    test_labeled: pl.DataFrame,
    random_state: int,
) -> tuple[float | None, dict[str, float | int] | None, float | None, dict[str, float], float | None]:
    """Розраховує валідаційні метрики оцінки моделі градієнтного бустингу на міченій вибірці."""
    if test_gbm.shape[0] == 0:
        return None, None, None, {}, None

    gbm_scores_on_labeled = gbm.score(test_gbm)
    auc_roc = _auc_roc(test_gbm_labels, gbm_scores_on_labeled)
    auc_roc_ci = _bootstrap_auc_ci(test_gbm_labels, gbm_scores_on_labeled, random_state=random_state)
    average_precision = _average_precision(test_gbm_labels, gbm_scores_on_labeled)
    precision_at_k = _precision_at_k(
        test_gbm_labels, gbm_scores_on_labeled, test_labeled.get_column("tender_id").to_list(), _PRECISION_KS
    )
    positive_rate_test = float(test_gbm_labels.mean())
    return auc_roc, auc_roc_ci, average_precision, precision_at_k, positive_rate_test


def compute_scoring(
    indicators_path: Path,
    silver_path: Path,
    monitoring_index_path: Path,
    weights_path: Path,
    scaler_path: Path,
    scorer_artifact_path: Path,
    category_vocabulary_path: Path,
    *,
    train_start: date,
    train_end: date,
    test_year: int,
    random_state: int,
    confirm_reused_test: bool = False,
    scores_output_path: Path | None = None,
    tuning_grid_path: Path | None = None,
    audit_details_path: Path | None = None,
    audit_violation_mapping_path: Path | None = None,
) -> ScoringReport:
    """Виконує скоринг неконкурентної популяції еталонною моделлю та моделями порівняння."""
    inputs = {
        "indicators": indicators_path,
        "silver": silver_path,
        "monitoring_index": monitoring_index_path,
        "weights": weights_path,
        "scaler": scaler_path,
        "scorer_artifact": scorer_artifact_path,
        "category_vocabulary": category_vocabulary_path,
    }
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"Scoring: не знайдено вхідних файлів: {', '.join(missing)}")

    weights_version, signed_weights = load_scoring_weights(weights_path)
    scaler = robust_scaler_from_dict(json.loads(scaler_path.read_text(encoding="utf-8")))
    artifact = load_scorer_artifact(scorer_artifact_path)
    audit_feature_names = set(artifact.feature_names) & set(AUDIT_HISTORY_FEATURES)
    audit_conclusions: pl.DataFrame | None = None

    if audit_feature_names:
        if audit_details_path is None or audit_violation_mapping_path is None:
            raise IngestError("Scoring: audit-history скорер вимагає details і mapping висновків ДАСУ")
        audit_inputs = {
            "audit_history_details": audit_details_path,
            "audit_violation_mapping": audit_violation_mapping_path,
        }
        missing_audit = [f"{name}={path}" for name, path in audit_inputs.items() if not path.exists()]
        if missing_audit:
            raise IngestError(f"Scoring: не знайдено audit-history входів: {', '.join(missing_audit)}")
        inputs.update(audit_inputs)
        audit_conclusions = read_audit_history_conclusions(
            audit_details_path, silver_path, audit_violation_mapping_path
        )

    _check_scored_window(artifact, test_year, confirm_reused_test=confirm_reused_test)
    _check_category_vocabulary(artifact, category_vocabulary_path)

    feature_names = feature_space(LabelProvenance.EXTERNAL, registry=FEATURES)
    feature_names_set = set(feature_names)
    audit_history_set = set(AUDIT_HISTORY_FEATURES)
    population_features = (
        *feature_names,
        *(name for name in artifact.feature_names if name not in feature_names_set and name not in audit_history_set),
    )

    train_population, test_population, join_mismatches = _scoring_populations(
        indicators_path,
        silver_path,
        population_features,
        train_start=train_start,
        train_end=train_end,
        test_year=test_year,
        extra_columns=("buyer_id",) if audit_feature_names else (),
    )

    if test_population.height == 0:
        raise ScoringError(f"scoring: неконкурентна тестова популяція {test_year} року порожня")

    label_scan = pl.scan_parquet(monitoring_index_path)
    label_columns = set(label_scan.collect_schema().names())
    selected_label_columns = (
        ("tender_id", "primary_label", "label_available_at")
        if "primary_label" in label_columns
        else ("tender_id", "status")
    )
    monitoring = label_scan.select(selected_label_columns).collect()
    labels = binary_labels_from_monitoring(monitoring)
    train_labels = (
        binary_labels_from_audit(monitoring, available_by=_fit_cutoff(train_end) - _CUTOFF_EPSILON)
        if "primary_label" in label_columns
        else labels
    )

    label_expr = pl.col("tender_id").replace_strict(labels, default=None, return_dtype=pl.Int8).alias("label")
    train_labeled = train_population.with_columns(
        pl.col("tender_id").replace_strict(train_labels, default=None, return_dtype=pl.Int8).alias("label")
    ).filter(pl.col("label").is_not_null())

    if "label_available_at" in monitoring.columns:
        train_labeled = train_labeled.join(monitoring.select("tender_id", "label_available_at"), on="tender_id")

    test_labeled = (
        test_population.with_row_index("_score_row").with_columns(label_expr).filter(pl.col("label").is_not_null())
    )

    if train_labeled.height == 0:
        raise ScoringError("scoring: у навчальному вікні немає жодного рядка з визначеною зовнішньою міткою")

    train_scaled = _impute_and_scale(train_population, feature_names, scaler)
    test_scaled = _impute_and_scale(test_population, feature_names, scaler)
    feature_null_share = _null_share(test_population, feature_names)
    feature_null_share_train = _null_share(train_population, feature_names)
    del train_population

    train_gbm = _raw_matrix(train_labeled, feature_names)
    train_gbm_labels = train_labeled.get_column("label").to_numpy().astype(np.int8)
    train_gbm_dates = train_labeled.get_column("regime_date").to_list()

    test_gbm = _raw_matrix(test_labeled, feature_names)
    test_gbm_labels = test_labeled.get_column("label").to_numpy().astype(np.int8)

    models: dict[str, ModelMetrics] = {}

    started = time.perf_counter()
    weighted_scores = WeightedIndexScorer(feature_names, signed_weights).fit(test_scaled).score(test_scaled)
    models["weighted_index"] = ModelMetrics(
        fit_duration_s=time.perf_counter() - started,
        n_train_rows=0,
        n_test_rows=test_scaled.shape[0],
        **_score_stats(weighted_scores),
        extra={},
    )

    started = time.perf_counter()
    forest_scores = IsolationForestScorer(feature_names, random_state=random_state).fit(train_scaled).score(test_scaled)
    models["isolation_forest"] = ModelMetrics(
        fit_duration_s=time.perf_counter() - started,
        n_train_rows=train_scaled.shape[0],
        n_test_rows=test_scaled.shape[0],
        **_score_stats(forest_scores),
        extra={},
    )
    del train_scaled, test_scaled

    monotone_constraints = _monotone_constraints(feature_names, signed_weights)
    scale_pos_weight = balanced_scale_pos_weight(train_gbm_labels)
    search = _search_gbm_params(
        train_gbm,
        train_gbm_labels,
        train_gbm_dates,
        available_at=(
            train_labeled.get_column("label_available_at").to_list()
            if "label_available_at" in train_labeled.columns
            else None
        ),
        feature_names=feature_names,
        random_state=random_state,
        monotone_constraints=monotone_constraints,
        grid=load_tuning_grid(tuning_grid_path if tuning_grid_path is not None else _TUNING_GRID_PATH),
    )

    test_raw = _raw_matrix(test_population, feature_names)
    started = time.perf_counter()

    # Динамічний імпорт фасаду аналізу для підтримки підміни класу моделі в тестах
    from varta.services.analysis import scoring as _scoring_facade  # noqa: PLC0415

    gbm = _scoring_facade.GBMScorer(
        feature_names,
        random_state=random_state,
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=monotone_constraints,
        **search["selected"],
    ).fit(train_gbm, train_gbm_labels, dates=train_gbm_dates)
    gbm_fit_duration = time.perf_counter() - started
    gbm_scores_on_population = gbm.score(test_raw)

    auc_roc, auc_roc_ci, average_precision, precision_at_k, positive_rate_test = _compute_gbm_eval_metrics(
        gbm, test_gbm, test_gbm_labels, test_labeled, random_state
    )

    models["gbm"] = ModelMetrics(
        fit_duration_s=gbm_fit_duration,
        n_train_rows=train_gbm.shape[0],
        n_test_rows=test_raw.shape[0],
        **_score_stats(gbm_scores_on_population),
        extra={
            "feature_scope": "V1_external_baseline",
            "feature_names": list(feature_names),
            "label_available_before": _fit_cutoff(train_end).isoformat(),
            "label_policy": "primary_label" if "primary_label" in label_columns else "status_compat",
            "n_labeled_train": int(train_gbm.shape[0]),
            "n_labeled_test": int(test_gbm.shape[0]),
            "positive_rate_test": positive_rate_test,
            "auc_roc": auc_roc,
            "auc_roc_ci": auc_roc_ci,
            "average_precision": average_precision,
            "precision_at_k": precision_at_k,
            "scale_pos_weight": scale_pos_weight,
            "monotone_constraints": list(monotone_constraints),
            "hyperparameter_search": search,
        },
    )

    del test_raw
    scores_sha256: str | None = None
    if scores_output_path is not None:
        scorer_scores, scorer_duration_s = _write_scores_frame_batched(
            scores_output_path,
            test_population,
            artifact,
            weighted_scores,
            forest_scores,
            gbm_scores_on_population,
            audit_conclusions=audit_conclusions,
        )
        scores_sha256 = _file_sha256(scores_output_path)
    else:
        scorer_scores, scorer_duration_s = _score_frozen_in_batches(
            test_population, artifact, audit_conclusions=audit_conclusions
        )

    scorer_labeled_scores = scorer_scores[test_labeled.get_column("_score_row").to_numpy()]
    scorer_labeled_ids = test_labeled.get_column("tender_id").to_list()
    scorer_precision_at_k = _precision_at_k(test_gbm_labels, scorer_labeled_scores, scorer_labeled_ids, _PRECISION_KS)
    scorer_positive_rate = float(test_gbm_labels.mean()) if test_gbm_labels.size else None

    additive_metrics = ModelMetrics(
        fit_duration_s=scorer_duration_s,
        n_train_rows=0,
        n_test_rows=test_population.height,
        **_score_stats(scorer_scores),
        extra={
            "artifact_version": artifact.version,
            "feature_fingerprint": artifact.feature_fingerprint,
            "fitted_at": artifact.fitted_at.isoformat(),
            "training_window": {"start": artifact.train_start.isoformat(), "end": artifact.train_end.isoformat()},
            "n_labeled_test": int(test_gbm_labels.size),
            "positive_rate_test": scorer_positive_rate,
            "auc_roc": _auc_roc(test_gbm_labels, scorer_labeled_scores),
            "auc_roc_ci": _bootstrap_auc_ci(test_gbm_labels, scorer_labeled_scores, random_state=random_state),
            "average_precision": _average_precision(test_gbm_labels, scorer_labeled_scores),
            "precision_at_k": scorer_precision_at_k,
            "lift_at_k": (
                {k: value / scorer_positive_rate for k, value in scorer_precision_at_k.items()}
                if scorer_positive_rate
                else {}
            ),
        },
    )
    models = {artifact.model_id: additive_metrics, **models}

    return ScoringReport(
        weights_version=weights_version,
        feature_names=feature_names,
        train_start=train_start,
        train_end=train_end,
        test_year=test_year,
        join_mismatches=join_mismatches,
        noncompetitive_test_population=test_population.height,
        feature_null_share=feature_null_share,
        feature_null_share_train=feature_null_share_train,
        models=models,
        input_sha256={name: _file_sha256(path) for name, path in inputs.items()},
        scores_sha256=scores_sha256,
    )
