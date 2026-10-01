from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import SchemaError, ScoringError
from varta.domain.features import FeatureSetVersion
from varta.services.analysis.audit_labels import binary_labels_from_audit
from varta.services.analysis.scoring import (
    _BOOTSTRAP_REPEATS,
    _CUTOFF_EPSILON,
    _DEVELOPMENT_END,
    _EVALUATION_LABEL_BASIS,
    _GROUP_BLOCK_ID,
    _LABEL_AVAILABILITY_COLUMN,
    _SEARCH_N_ITER,
    _TRAIN_WINDOW_FLOOR,
    BlockKind,
    CohortStatus,
    TuningGrid,
    _bootstrap_auc_ci_by_buyer,
    _buyer_disjoint_split,
    _fit_cutoff,
    _labeled_intersection,
    _unified_metrics,
    development_folds,
    training_labels_for_fold,
)

from ._constants import _LABEL_COLUMN, _POPULATION_COLUMNS
from ._fitting import _fit_candidate, _Fitted
from ._importance import _group_permutation_importance
from ._models import CandidateResult, DevelopmentBlock, DevelopmentReport, SkippedCandidate
from ._registry import CandidateRegistry, CandidateSpec, candidate_feature_names
from ._scope import _scope_selection
from ._stats import _go_no_go, _paired_delta, _released, _spread

__all__ = ["run_model_development"]


def _labeled_frame(
    frame: pl.DataFrame, labels: Mapping[str, int], availability: Mapping[str, datetime]
) -> pl.DataFrame:
    """Збагачує вибірку мітками аудиту та датами доступності й відсікає нерозмічені рядки."""
    return (
        frame.with_columns(
            pl.col("tender_id").replace_strict(dict(labels), default=None, return_dtype=pl.Int8).alias(_LABEL_COLUMN),
            pl.col("tender_id")
            .replace_strict(dict(availability), default=None, return_dtype=pl.Datetime("us", "UTC"))
            .alias(_LABEL_AVAILABILITY_COLUMN),
        )
        .filter(pl.col(_LABEL_COLUMN).is_not_null())
        .sort(["regime_date", "tender_id"])
    )


def _date_bounds(frame: pl.DataFrame) -> tuple[date, date]:
    """Повертає мінімальну та максимальну дати за стовпчиком regime_date."""
    values: list[date] = frame.get_column("regime_date").to_list()
    return min(values), max(values)


def _require_two_classes(frame: pl.DataFrame, *, block_id: str, part: str) -> npt.NDArray[np.int8]:
    """Перевіряє наявність обох бінарних класів у вибірці та повертає масив міток."""
    values = frame.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8)
    if len(np.unique(values)) < 2:
        raise ScoringError(
            f"model development: блок {block_id} - {part} з {frame.height} мічених рядків не містить обох класів"
        )
    return values


def _fit_candidate_block(
    specs: Sequence[CandidateSpec],
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    *,
    block_id: str,
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    grid: TuningGrid,
    random_state: int,
    tuning_n_iter: int,
    registry: CandidateRegistry,
    feature_set_version: FeatureSetVersion,
) -> dict[str, _Fitted]:
    """Навчає всіх кандидатів на тренувальних даних поточного блоку."""
    fitted: dict[str, _Fitted] = {}
    for spec in specs:
        names = candidate_feature_names(spec, feature_names)
        fitted[spec.name] = _fit_candidate(
            spec,
            train,
            evaluation,
            names=names,
            block_id=block_id,
            signed_weights=signed_weights,
            grid=grid,
            random_state=random_state,
            tuning_n_iter=tuning_n_iter,
            logistic_c_grid=registry.logistic_c_grid,
            feature_set_version=feature_set_version,
        )
    return fitted


def _collect_candidate_results(
    specs: Sequence[CandidateSpec],
    fitted: Mapping[str, _Fitted],
    y_eval: npt.NDArray[np.int8],
    keep: npt.NDArray[np.intp],
    kept_ids: list[str],
    kept_buyers: list[str],
    block_id: str,
    random_state: int,
    bootstrap_repeats: int,
) -> tuple[dict[str, CandidateResult], dict[str, dict[str, Any]], list[pl.DataFrame]]:
    """Розраховує метрики та формує предикти кандидатів на спільному перетині оцінювання."""
    candidates: dict[str, CandidateResult] = {}
    trials: dict[str, dict[str, Any]] = {}
    prediction_frames: list[pl.DataFrame] = []

    for spec in specs:
        item = fitted[spec.name]
        kept_scores = item.scores[keep]
        candidates[spec.name] = CandidateResult(
            name=spec.name,
            family=spec.family,
            variant=spec.variant,
            feature_names=item.feature_names,
            categorical_features=item.categorical_features,
            metrics=_unified_metrics(
                y_eval, kept_scores, kept_ids, random_state=random_state, bootstrap_repeats=bootstrap_repeats
            ),
            buyer_cluster_auc_ci=_bootstrap_auc_ci_by_buyer(
                y_eval, kept_scores, kept_buyers, random_state=random_state, repeats=bootstrap_repeats
            ),
            tuning=item.tuning,
        )
        if item.tuning is not None:
            trials[spec.name] = dict(item.tuning)

        prediction_frames.append(
            pl.DataFrame(
                {
                    "tender_id": kept_ids,
                    "block": [block_id] * len(kept_ids),
                    "candidate": [spec.name] * len(kept_ids),
                    "score": kept_scores.astype(np.float64),
                    "label": y_eval.astype(np.int8),
                }
            )
        )

    return candidates, trials, prediction_frames


def _build_evaluation_pairs(
    specs: Sequence[CandidateSpec], registry: CandidateRegistry, candidates: Mapping[str, CandidateResult]
) -> list[tuple[str, str]]:
    """Формує унікальний список пар кандидатів для статистичного порівняння."""
    reference = registry.reference_candidate
    pairs = [(spec.name, reference) for spec in specs if spec.name != reference]
    pairs.extend(
        pair for pair in registry.extra_pairs if pair[0] in candidates and pair[1] in candidates and pair not in pairs
    )
    return pairs


def _evaluate_development_block(
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    specs: Sequence[CandidateSpec],
    *,
    block_id: str,
    block_kind: BlockKind,
    cohort_status: CohortStatus,
    train_label_cutoff: datetime | None,
    registry: CandidateRegistry,
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    grid: TuningGrid,
    random_state: int,
    tuning_n_iter: int,
    bootstrap_repeats: int,
    feature_set_version: FeatureSetVersion,
) -> tuple[DevelopmentBlock, dict[str, dict[str, Any]], pl.DataFrame]:
    """Проводить тренування, розрахунок метрик і перестановочної важливості в межах блоку."""
    _require_two_classes(train, block_id=block_id, part="навчальна частина")
    fitted = _fit_candidate_block(
        specs,
        train,
        evaluation,
        block_id=block_id,
        feature_names=feature_names,
        signed_weights=signed_weights,
        grid=grid,
        random_state=random_state,
        tuning_n_iter=tuning_n_iter,
        registry=registry,
        feature_set_version=feature_set_version,
    )

    evaluation_ids: list[str] = evaluation.get_column("tender_id").to_list()
    evaluation_buyers: list[str] = evaluation.get_column("buyer_id").to_list()
    evaluation_labels: list[int] = evaluation.get_column(_LABEL_COLUMN).to_list()
    scores = {name: item.scores for name, item in fitted.items()}
    keep = _labeled_intersection(evaluation_labels, scores)

    y_eval = np.array([int(evaluation_labels[i]) for i in keep], dtype=np.int8)
    if len(np.unique(y_eval)) < 2:
        raise ScoringError(
            f"model development: блок {block_id} - мічений перетин вікна оцінювання "
            f"({len(keep)} рядків) не містить обох класів, AUC на ньому невизначений"
        )

    kept_ids = [evaluation_ids[i] for i in keep]
    kept_buyers = [evaluation_buyers[i] for i in keep]

    candidates, trials, prediction_frames = _collect_candidate_results(
        specs, fitted, y_eval, keep, kept_ids, kept_buyers, block_id, random_state, bootstrap_repeats
    )

    pairs = _build_evaluation_pairs(specs, registry, candidates)
    deltas = tuple(
        _paired_delta(
            y_eval,
            fitted[candidate].scores[keep],
            fitted[base].scores[keep],
            kept_ids,
            kept_buyers,
            candidate=candidate,
            reference=base,
            random_state=random_state,
            bootstrap_repeats=bootstrap_repeats,
        )
        for candidate, base in pairs
    )

    importance = (
        _group_permutation_importance(
            fitted[registry.importance_candidate],
            candidate=registry.importance_candidate,
            y_true=y_eval,
            keep=keep,
            random_state=random_state,
        )
        if registry.importance_candidate in fitted
        else ()
    )

    block = DevelopmentBlock(
        block_id=block_id,
        block_kind=block_kind,
        cohort_status=cohort_status,
        train_label_cutoff=train_label_cutoff,
        train_max_date=_date_bounds(train)[1],
        evaluation_min_date=_date_bounds(evaluation)[0],
        n_train_labeled=train.height,
        n_train_positive=int(np.count_nonzero(train.get_column(_LABEL_COLUMN).to_numpy() == 1)),
        n_train_buyers=train.get_column("buyer_id").n_unique(),
        n_evaluation_labeled=evaluation.height,
        n_evaluation_buyers=evaluation.get_column("buyer_id").n_unique(),
        n_labeled_intersection=len(keep),
        candidates=candidates,
        paired_deltas=deltas,
        group_importance=importance,
    )

    predictions = pl.concat(prediction_frames) if prediction_frames else _empty_predictions()
    return block, trials, predictions


def _empty_predictions() -> pl.DataFrame:
    """Створює порожній датафрейм прогнозів із фіксованою схемою типів."""
    return pl.DataFrame(
        schema={
            "tender_id": pl.String,
            "block": pl.String,
            "candidate": pl.String,
            "score": pl.Float64,
            "label": pl.Int8,
        }
    )


def _split_candidates_by_support(
    registry: CandidateRegistry, feature_set_version: FeatureSetVersion
) -> tuple[list[CandidateSpec], tuple[SkippedCandidate, ...]]:
    """Розділяє кандидатів з реєстру на підтримуваних у поточній версії та пропущених."""
    released = _released(feature_set_version)
    specs: list[CandidateSpec] = []
    skipped: list[SkippedCandidate] = []

    for spec in registry.candidates:
        if spec.implemented and spec.requires_version in released:
            specs.append(spec)
        else:
            reason = (
                f"ознаки не реалізовані. {spec.note}"
                if not spec.implemented
                else (
                    f"ознаки потребують набору {spec.requires_version.value}, прогін іде на {feature_set_version.value}"
                )
            )
            skipped.append(SkippedCandidate(name=spec.name, family=spec.family, reason=reason))

    return specs, tuple(skipped)


def run_model_development(
    population: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    registry: CandidateRegistry,
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    grid: TuningGrid,
    random_state: int,
    label_column: str = "primary_label",
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    tuning_n_iter: int = _SEARCH_N_ITER,
    feature_set_version: FeatureSetVersion = FeatureSetVersion.V3,
    input_sha256: Mapping[str, str] | None = None,
) -> DevelopmentReport:
    """Виконує повний протокол оцінювання та порівняння моделей-кандидатів."""
    present = set(population.columns)
    missing = [name for name in (*_POPULATION_COLUMNS, *feature_names) if name not in present]
    if missing:
        raise SchemaError(f"model development: у сукупності бракує колонок {', '.join(missing)}")

    manifest = development_folds(population, labels, label_column=label_column)
    ordered = population.sort(["regime_date", "tender_id"])
    final_labels = binary_labels_from_audit(labels, label_column=label_column)
    availability = {
        str(row["tender_id"]): row[_LABEL_AVAILABILITY_COLUMN]
        for row in labels.select("tender_id", _LABEL_AVAILABILITY_COLUMN).iter_rows(named=True)
    }

    specs, skipped = _split_candidates_by_support(registry, feature_set_version)
    if registry.reference_candidate not in {spec.name for spec in specs}:
        raise ScoringError(
            f"model development: опорний кандидат '{registry.reference_candidate}' не бере участі в порівнянні"
        )

    shared: dict[str, Any] = {
        "registry": registry,
        "feature_names": feature_names,
        "signed_weights": signed_weights,
        "grid": grid,
        "random_state": random_state,
        "tuning_n_iter": tuning_n_iter,
        "bootstrap_repeats": bootstrap_repeats,
        "feature_set_version": feature_set_version,
    }

    blocks: list[DevelopmentBlock] = []
    trials_by_block: dict[str, dict[str, Any]] = {}
    predictions: list[pl.DataFrame] = []

    for fold in manifest:
        train = _labeled_frame(
            ordered.filter(pl.col("regime_date").is_between(fold.train_start, fold.train_end)),
            training_labels_for_fold(labels, fold, label_column=label_column),
            availability,
        )
        evaluation = _labeled_frame(
            ordered.filter(pl.col("regime_date").is_between(fold.eval_start, fold.eval_end)), final_labels, availability
        )
        block, trials, frame = _evaluate_development_block(
            train,
            evaluation,
            specs,
            block_id=fold.fold_id,
            block_kind="chronological_fold",
            cohort_status=fold.cohort_status,
            train_label_cutoff=_fit_cutoff(fold.train_end) - _CUTOFF_EPSILON,
            **shared,
        )
        blocks.append(block)
        trials_by_block[fold.fold_id] = trials
        predictions.append(frame)

    group_cutoff = _fit_cutoff(_DEVELOPMENT_END) - _CUTOFF_EPSILON
    development = _labeled_frame(
        ordered.filter(pl.col("regime_date").is_between(_TRAIN_WINDOW_FLOOR, _DEVELOPMENT_END)),
        binary_labels_from_audit(labels, label_column=label_column, available_by=group_cutoff),
        availability,
    )
    _, eval_index = _buyer_disjoint_split(development.get_column("buyer_id").to_list(), random_state=random_state)
    in_evaluation = np.zeros(development.height, dtype=bool)
    in_evaluation[eval_index] = True

    block, trials, frame = _evaluate_development_block(
        development.filter(pl.Series(~in_evaluation)),
        development.filter(pl.Series(in_evaluation)),
        specs,
        block_id=_GROUP_BLOCK_ID,
        block_kind="buyer_disjoint",
        cohort_status="development",
        train_label_cutoff=group_cutoff,
        **shared,
    )
    blocks.append(block)
    trials_by_block[_GROUP_BLOCK_ID] = trials
    predictions.append(frame)

    chronological = [item for item in blocks if item.block_kind == "chronological_fold"]
    deltas = {
        item.block_id: {
            delta.candidate: delta.delta_auc
            for delta in item.paired_deltas
            if delta.reference == registry.reference_candidate
        }
        for item in chronological
    }
    pair_deltas = {
        item.block_id: {(delta.candidate, delta.reference): delta.delta_auc for delta in item.paired_deltas}
        for item in chronological
    }
    stability = {
        spec.name: {
            "auc_roc_by_block": {item.block_id: item.candidates[spec.name].metrics.auc_roc for item in chronological},
            "auc_roc_buyer_disjoint": next(
                (item.candidates[spec.name].metrics.auc_roc for item in blocks if item.block_kind == "buyer_disjoint"),
                None,
            ),
            "auc_roc_spread": _spread([item.candidates[spec.name].metrics.auc_roc for item in chronological]),
        }
        for spec in specs
    }

    return DevelopmentReport(
        feature_set_version=feature_set_version.value,
        feature_names=tuple(feature_names),
        registry_version=registry.version,
        registry_fingerprint=registry.fingerprint,
        reference_candidate=registry.reference_candidate,
        practical_delta_auc=registry.practical_delta_auc,
        evaluation_label_basis=_EVALUATION_LABEL_BASIS,
        excluded_cohorts=registry.excluded_cohorts,
        manifest=manifest,
        blocks=tuple(blocks),
        skipped=skipped,
        go_no_go=_go_no_go(
            deltas, reference=registry.reference_candidate, practical_delta_auc=registry.practical_delta_auc
        ),
        scope_selection=_scope_selection(
            pair_deltas, ladder=registry.scope_ladder, practical_delta_auc=registry.practical_delta_auc
        ),
        stability=stability,
        predictions=pl.concat(predictions) if predictions else _empty_predictions(),
        trials=trials_by_block,
        tuning_grid_version=grid.version,
        tuning_n_iter=tuning_n_iter,
        random_state=random_state,
        input_sha256=dict(input_sha256 or {}),
    )
