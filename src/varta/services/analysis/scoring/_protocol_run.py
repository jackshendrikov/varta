import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from sklearn.metrics import roc_auc_score

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import (
    DEFAULT_FEATURE_SET_VERSION,
    FEATURES,
    FeatureGroup,
    FeatureSetVersion,
    LabelProvenance,
    feature_space,
)
from varta.domain.scoring.artifact import ScorerArtifact, serialize_artifact
from varta.domain.scoring.gbm import ClassWeight, balanced_scale_pos_weight
from varta.domain.scoring.isolation import IsolationForestScorer
from varta.domain.scoring.logistic import LearnedAdditiveIndexScorer
from varta.domain.scoring.weighted_index import WeightedIndexScorer
from varta.services.analysis.audit_history_features import AUDIT_HISTORY_FEATURES, read_audit_history_conclusions
from varta.services.analysis.audit_labels import binary_labels_from_audit

from ._folds_and_data import (
    _BOOTSTRAP_PERCENTILES,
    _BOOTSTRAP_REPEATS,
    _CUTOFF_EPSILON,
    _DEVELOPMENT_END,
    _LABEL_AVAILABILITY_COLUMN,
    _PRECISION_KS,
    _PROTOCOL_SPEC_PATH,
    _REUSED_TEST_STATUS,
    _SEARCH_N_ITER,
    _TRAIN_WINDOW_FLOOR,
    CohortStatus,
    FoldSpec,
    TuningGrid,
    _baseline_feature_names,
    _file_sha256,
    _fit_block_scaler,
    _fit_cutoff,
    _impute_and_scale,
    _noncompetitive_population,
    _planned_folds,
    _raw_matrix,
    build_split_manifest,
    fit_logistic_preprocessor,
    load_scoring_weights,
    load_tuning_grid,
)
from ._metrics_and_gbm import (
    _auc_roc,
    _average_precision,
    _bootstrap_auc_ci,
    _bootstrap_precision_ci,
    _monotone_constraints,
    _precision_at_k,
    _search_gbm_params,
)
from ._pipeline import _score_frozen_in_batches
from ._protocol_types import (
    _ADDITIVE_MODEL,
    _AMOUNT_RANK_BASELINE,
    _AMOUNT_RANK_FEATURE,
    _EVALUATION_LABEL_BASIS,
    _GROUP_BLOCK_ID,
    _GROUP_EVAL_SHARE,
    _PROTOCOL_MODELS,
    _PROTOCOL_PAIRS,
    _PROTOCOL_POPULATION_COLUMNS,
    _RANDOM_BASELINE,
    PRACTICAL_DEV_DELTA_AUC,
    BlockKind,
    EvaluationBlock,
    ModelEvaluation,
    PairedDelta,
    ProtocolReport,
    UnifiedMetrics,
)


def _additive_feature_names(feature_names: Sequence[str]) -> tuple[str, ...]:
    """Фільтрує ознаки, що належать до контекстної групи продуктового скорера."""
    return tuple(name for name in feature_names if FEATURES[name].group is FeatureGroup.CONTEXT)


def _protocol_models(feature_names: Sequence[str], *, cohort_status: CohortStatus) -> tuple[str, ...]:
    """Визначає перелік моделей-кандидатів для оцінки з урахуванням простору ознак та статусу когорти."""
    feature_set = set(feature_names)
    skipped: set[str] = set()

    # Продуктовий скорер виключається за відсутності контекстних ознак або на закритому тестовому періоді
    if not _additive_feature_names(feature_names) or cohort_status == _REUSED_TEST_STATUS:
        skipped.add(_ADDITIVE_MODEL)
    if _AMOUNT_RANK_FEATURE not in feature_set:
        skipped.add(_AMOUNT_RANK_BASELINE)

    return tuple(name for name in _PROTOCOL_MODELS if name not in skipped)


def _protocol_pairs(models: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Повертає перелік пар моделей для розрахунку відносних різниць ефективності."""
    present = set(models)
    return tuple((a, b) for a, b in _PROTOCOL_PAIRS if a in present and b in present)


def _random_baseline_scores(n_rows: int, *, random_state: int, block_id: str) -> npt.NDArray[np.float64]:
    """Генерує вектор псевдовипадкових балів рівномірного розподілу для випадкового бейзлайну."""
    digest = hashlib.sha256(f"{random_state}|{block_id}".encode()).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.asarray(np.random.default_rng(seed).random(n_rows), dtype=np.float64)


def _amount_threshold_rank_scores(evaluation: pl.DataFrame) -> npt.NDArray[np.float64]:
    """Формує скоринг опорної лінії на основі нормалізованого відношення вартості до порогу."""
    values = evaluation.get_column(_AMOUNT_RANK_FEATURE).cast(pl.Float64).to_numpy().astype(np.float64)
    # Невизначені або нескінченні значення співвідношення прирівнюються до нульового рангу
    return np.where(np.isfinite(values), values, 0.0)


def _additive_block_scores(
    train_labeled: pl.DataFrame,
    y_train: npt.NDArray[np.int8],
    evaluation: pl.DataFrame,
    *,
    feature_names: Sequence[str],
    block_id: str,
    c: float,
    balanced: bool,
) -> npt.NDArray[np.float64]:
    """Навчає та оцінює адитивну модель скорингу на вибірці заданого блоку."""
    names = _additive_feature_names(feature_names)
    preprocessor = fit_logistic_preprocessor(train_labeled, names, block_id=f"additive_{block_id}")
    scorer = LearnedAdditiveIndexScorer(preprocessor.output_feature_names, c=c, balanced=balanced).fit(
        preprocessor.transform(train_labeled), y_train
    )
    return scorer.score(preprocessor.transform(evaluation))


def _fold_training_cutoff(fold: FoldSpec) -> datetime:
    """Визначає часову межу доступності міток для навчальної вибірки фолду."""
    return _fit_cutoff(fold.train_end) - _CUTOFF_EPSILON


def training_labels_for_fold(
    labels: pl.DataFrame, fold: FoldSpec, *, label_column: str = "primary_label"
) -> dict[str, int]:
    """Повертає словник міток, опублікованих до моменту завершення навчального вікна фолду."""
    return binary_labels_from_audit(labels, label_column=label_column, available_by=_fold_training_cutoff(fold))


def _unified_metrics(
    y_true: npt.NDArray[np.int8],
    scores: npt.NDArray[np.float64],
    tender_ids: Sequence[str],
    *,
    random_state: int,
    bootstrap_repeats: int,
    ks: Sequence[int] = _PRECISION_KS,
) -> UnifiedMetrics:
    """Розраховує комплексний набір метрик якості ранжування та класифікації моделі."""
    n_labeled = len(y_true)
    n_positive = int(np.count_nonzero(y_true == 1))
    positive_rate = n_positive / n_labeled if n_labeled else 0.0
    precision_at_k = _precision_at_k(y_true, scores, tender_ids, ks)
    return UnifiedMetrics(
        n_labeled=n_labeled,
        n_positive=n_positive,
        positive_rate=positive_rate,
        auc_roc=_auc_roc(y_true, scores),
        auc_roc_ci=_bootstrap_auc_ci(y_true, scores, random_state=random_state, repeats=bootstrap_repeats),
        average_precision=_average_precision(y_true, scores),
        precision_at_k=precision_at_k,
        precision_at_k_ci=_bootstrap_precision_ci(
            y_true, scores, tender_ids, ks, random_state=random_state, repeats=bootstrap_repeats
        ),
        lift_at_k={k: value / positive_rate for k, value in precision_at_k.items()} if positive_rate > 0 else {},
    )


def _labeled_intersection(
    labels: Sequence[int | None], scores: Mapping[str, npt.NDArray[np.float64]]
) -> npt.NDArray[np.intp]:
    """Визначає індекси спостережень, для яких присутні мітка та валідні бали всіх оцінюваних моделей."""
    n_rows = len(labels)
    wrong = [name for name, values in scores.items() if len(values) != n_rows]
    if wrong:
        raise ScoringError(f"scoring protocol: бали моделей {', '.join(sorted(wrong))} не на {n_rows} рядків")
    finite = np.ones(n_rows, dtype=bool)
    for values in scores.values():
        finite &= np.isfinite(values)
    return np.array([i for i, label in enumerate(labels) if label is not None and finite[i]], dtype=np.intp)


def _bootstrap_auc_ci_by_buyer(
    y_true: npt.NDArray[np.int8],
    scores: npt.NDArray[np.float64],
    buyer_ids: Sequence[str],
    *,
    random_state: int,
    repeats: int = _BOOTSTRAP_REPEATS,
) -> dict[str, float | int] | None:
    """Обчислює кластерний бутстреп-інтервал ROC-AUC із ресемплінгом на рівні замовників."""
    if len(buyer_ids) != len(y_true):
        raise ScoringError(f"scoring protocol: {len(buyer_ids)} замовників на {len(y_true)} мічених рядків")
    if len(np.unique(y_true)) < 2:
        return None
    clusters: dict[str, list[int]] = {}
    for position, buyer in enumerate(buyer_ids):
        clusters.setdefault(buyer, []).append(position)

    blocks = [np.array(clusters[buyer], dtype=np.intp) for buyer in sorted(clusters)]
    rng = np.random.default_rng(random_state)
    values: list[float] = []

    for _ in range(repeats):
        chosen = rng.integers(0, len(blocks), len(blocks))
        index = np.concatenate([blocks[int(i)] for i in chosen])
        resampled = y_true[index]
        if len(np.unique(resampled)) < 2:
            continue
        values.append(float(roc_auc_score(resampled, scores[index])))

    if not values:
        return None
    low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
    return {"low": float(low), "high": float(high), "n_bootstrap": len(values), "n_clusters": len(blocks)}


def _buyer_disjoint_split(
    buyer_ids: Sequence[str], *, random_state: int, eval_share: float = _GROUP_EVAL_SHARE
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Розбиває сукупність на неперетинні за ідентифікаторами замовників вибірки."""
    unique = sorted(set(buyer_ids))
    if len(unique) < 2:
        raise ScoringError(
            f"scoring protocol: розбиття за замовниками потребує щонайменше двох buyer_id, отримано {len(unique)}"
        )
    positions: dict[str, list[int]] = {buyer: [] for buyer in unique}
    for position, buyer in enumerate(buyer_ids):
        positions[buyer].append(position)

    rng = np.random.default_rng(random_state)
    target = max(1, int(round(eval_share * len(buyer_ids))))
    selected: set[str] = set()
    taken = 0

    for index in rng.permutation(len(unique)):
        if taken >= target:
            break
        buyer = unique[int(index)]
        selected.add(buyer)
        taken += len(positions[buyer])

    train_index = np.array([i for i, buyer in enumerate(buyer_ids) if buyer not in selected], dtype=np.intp)
    eval_index = np.array([i for i, buyer in enumerate(buyer_ids) if buyer in selected], dtype=np.intp)

    if train_index.size == 0 or eval_index.size == 0:
        raise ScoringError(
            f"scoring protocol: розбиття за замовниками лишило порожню частину "
            f"({train_index.size} навчальних і {eval_index.size} оцінюваних рядків)"
        )
    return train_index, eval_index


def paired_delta(
    y_true: npt.NDArray[np.int8],
    scores_a: npt.NDArray[np.float64],
    scores_b: npt.NDArray[np.float64],
    tender_ids: Sequence[str],
    *,
    model_a: str,
    model_b: str,
    ks: Sequence[int] = _PRECISION_KS,
) -> PairedDelta:
    """Обчислює парну різницю метрик AUC та Precision@k між двома моделями на спільній вибірці."""
    auc_a, auc_b = _auc_roc(y_true, scores_a), _auc_roc(y_true, scores_b)
    delta = None if auc_a is None or auc_b is None else auc_a - auc_b
    precision_a = _precision_at_k(y_true, scores_a, tender_ids, ks)
    precision_b = _precision_at_k(y_true, scores_b, tender_ids, ks)
    return PairedDelta(
        model_a=model_a,
        model_b=model_b,
        n_labeled=len(y_true),
        auc_a=auc_a,
        auc_b=auc_b,
        delta_auc=delta,
        exceeds_practical_threshold=delta is not None and abs(delta) >= PRACTICAL_DEV_DELTA_AUC,
        delta_precision_at_k={k: precision_a[k] - precision_b[k] for k in precision_a},
    )


def _compute_core_model_scores(
    train: pl.DataFrame,
    train_labeled: pl.DataFrame,
    y_train: npt.NDArray[np.int8],
    evaluation_labeled: pl.DataFrame,
    evaluation_rows: int,
    *,
    feature_names: Sequence[str],
    baseline_names: tuple[str, ...],
    signed_weights: Mapping[str, float],
    random_state: int,
    block_id: str,
    feature_set_version: FeatureSetVersion,
    gbm_params: Mapping[str, Any],
) -> dict[str, npt.NDArray[np.float64]]:
    """Навчає та скорує базові моделі протоколу на стандартизованому наборі ознак."""
    scaler = _fit_block_scaler(train, baseline_names, block_id=block_id)
    train_scaled = _impute_and_scale(train, baseline_names, scaler)
    evaluation_scaled = _impute_and_scale(evaluation_labeled, baseline_names, scaler)
    evaluation_positions = evaluation_labeled.get_column("_protocol_eval_row").to_numpy().astype(np.intp)

    # Динамічний імпорт фасаду для коректної обробки тестових заглушок
    from varta.services.analysis import scoring as _scoring_facade  # noqa: PLC0415

    return {
        "weighted_index": WeightedIndexScorer(baseline_names, signed_weights)
        .fit(train_scaled)
        .score(evaluation_scaled),
        "isolation_forest": IsolationForestScorer(baseline_names, random_state=random_state)
        .fit(train_scaled)
        .score(evaluation_scaled),
        "gbm": _scoring_facade.GBMScorer(
            feature_names,
            random_state=random_state,
            scale_pos_weight=balanced_scale_pos_weight(y_train),
            monotone_constraints=_monotone_constraints(feature_names, signed_weights),
            feature_set_version=feature_set_version,
            **gbm_params,
        )
        .fit(
            _raw_matrix(train_labeled, feature_names), y_train, dates=train_labeled.get_column("regime_date").to_list()
        )
        .score(_raw_matrix(evaluation_labeled, feature_names)),
        _RANDOM_BASELINE: _random_baseline_scores(evaluation_rows, random_state=random_state, block_id=block_id)[
            evaluation_positions
        ],
    }


def _evaluate_block(
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    *,
    block_id: str,
    block_kind: BlockKind,
    cohort_status: CohortStatus,
    train_label_cutoff: datetime | None,
    train_labels: Mapping[str, int],
    evaluation_labels: Mapping[str, int],
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    random_state: int,
    gbm_params: Mapping[str, Any],
    bootstrap_repeats: int,
    additive_c: float,
    additive_balanced: bool,
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    confirm_reused_test: bool = False,
    scorer_artifact: ScorerArtifact | None = None,
    audit_conclusions: pl.DataFrame | None = None,
) -> EvaluationBlock:
    """Виконує повний цикл оцінки моделей-кандидатів на вибірках блоку протоколу."""
    if not train_labels:
        raise ScoringError(
            f"scoring protocol: блок {block_id} - на момент навчання не доступна жодна мітка, "
            f"навчати три кандидати нема на чому"
        )
    label_expr = pl.col("tender_id").replace_strict(dict(train_labels), default=None, return_dtype=pl.Int8)
    train_labeled = train.with_columns(label_expr.alias("label")).filter(pl.col("label").is_not_null())
    y_train = train_labeled.get_column("label").to_numpy().astype(np.int8)

    if len(np.unique(y_train)) < 2:
        raise ScoringError(
            f"scoring protocol: блок {block_id} - навчальна вибірка з {train.height} рядків дає "
            f"{train_labeled.height} зрілих мічених рядків без обох класів"
        )

    evaluation_rows = evaluation.height
    evaluation_buyers = evaluation.get_column("buyer_id").n_unique()
    evaluation_label_expr = pl.col("tender_id").replace_strict(
        dict(evaluation_labels), default=None, return_dtype=pl.Int8
    )
    evaluation_labeled = (
        evaluation.with_row_index("_protocol_eval_row")
        .with_columns(evaluation_label_expr.alias("label"))
        .filter(pl.col("label").is_not_null())
    )

    baseline_names = _baseline_feature_names(feature_names)
    scores = _compute_core_model_scores(
        train,
        train_labeled,
        y_train,
        evaluation_labeled,
        evaluation_rows,
        feature_names=feature_names,
        baseline_names=baseline_names,
        signed_weights=signed_weights,
        random_state=random_state,
        block_id=block_id,
        feature_set_version=feature_set_version,
        gbm_params=gbm_params,
    )

    block_models = _protocol_models(feature_names, cohort_status=cohort_status)
    refit_scores_for_diagnostic: npt.NDArray[np.float64] | None = None

    if _ADDITIVE_MODEL in block_models:
        scores[_ADDITIVE_MODEL] = _additive_block_scores(
            train_labeled,
            y_train,
            evaluation_labeled,
            feature_names=feature_names,
            block_id=block_id,
            c=additive_c,
            balanced=additive_balanced,
        )
    elif cohort_status == _REUSED_TEST_STATUS and confirm_reused_test and scorer_artifact is not None:
        scores[_ADDITIVE_MODEL], _ = _score_frozen_in_batches(
            evaluation_labeled, scorer_artifact, audit_conclusions=audit_conclusions
        )
        block_models = (*block_models, _ADDITIVE_MODEL)
        if set(scorer_artifact.feature_names).issubset(feature_names):
            refit_scores_for_diagnostic = _additive_block_scores(
                train_labeled,
                y_train,
                evaluation_labeled,
                feature_names=feature_names,
                block_id=block_id,
                c=additive_c,
                balanced=additive_balanced,
            )

    if _AMOUNT_RANK_BASELINE in block_models:
        scores[_AMOUNT_RANK_BASELINE] = _amount_threshold_rank_scores(evaluation_labeled)

    evaluation_ids = evaluation_labeled.get_column("tender_id").to_list()
    labeled_buyers = evaluation_labeled.get_column("buyer_id").to_list()
    keep = _labeled_intersection([evaluation_labels.get(tender_id) for tender_id in evaluation_ids], scores)
    y_eval = np.array([evaluation_labels[evaluation_ids[i]] for i in keep], dtype=np.int8)

    if len(np.unique(y_eval)) < 2:
        raise ScoringError(
            f"scoring protocol: блок {block_id} - мічений перетин вікна оцінювання ({len(keep)} рядків) "
            f"не містить обох класів, AUC на ньому невизначений"
        )

    kept_ids = [evaluation_ids[i] for i in keep]
    kept_buyers = [labeled_buyers[i] for i in keep]

    models = {
        name: ModelEvaluation(
            model=name,
            metrics=_unified_metrics(
                y_eval, scores[name][keep], kept_ids, random_state=random_state, bootstrap_repeats=bootstrap_repeats
            ),
            buyer_cluster_auc_ci=_bootstrap_auc_ci_by_buyer(
                y_eval, scores[name][keep], kept_buyers, random_state=random_state, repeats=bootstrap_repeats
            ),
        )
        for name in block_models
    }

    frozen_scorer_diagnostic: Mapping[str, Any] | None = None
    if refit_scores_for_diagnostic is not None:
        frozen = scores[_ADDITIVE_MODEL]
        frozen_scorer_diagnostic = {
            "frozen_vs_refit_max_abs_diff": float(np.max(np.abs(frozen - refit_scores_for_diagnostic))),
            "refit_auc": _auc_roc(y_eval, refit_scores_for_diagnostic[keep]),
        }

    names = {name: name for name in block_models}
    if cohort_status == _REUSED_TEST_STATUS and confirm_reused_test and scorer_artifact is not None:
        names[_ADDITIVE_MODEL] = scorer_artifact.model_id

    models = {names[name]: replace(eval_item, model=names[name]) for name, eval_item in models.items()}
    return EvaluationBlock(
        block_id=block_id,
        block_kind=block_kind,
        cohort_status=cohort_status,
        train_label_cutoff=train_label_cutoff,
        n_train_rows=train.height,
        n_train_labeled=train_labeled.height,
        n_train_buyers=train.get_column("buyer_id").n_unique(),
        n_evaluation_rows=evaluation_rows,
        n_evaluation_buyers=evaluation_buyers,
        n_labeled_intersection=len(keep),
        models=models,
        paired_deltas=tuple(
            paired_delta(y_eval, scores[a][keep], scores[b][keep], kept_ids, model_a=names[a], model_b=names[b])
            for a, b in _protocol_pairs(block_models)
        ),
        frozen_scorer_diagnostic=frozen_scorer_diagnostic,
    )


def _check_frozen_scorer_for_reused_test(
    artifact: ScorerArtifact,
    fold: FoldSpec,
    population: pl.DataFrame,
    *,
    category_vocabulary_sha256: str | None,
    audit_conclusions: pl.DataFrame | None = None,
) -> None:
    """Валідує сумісність збереженого артефакту скорера з тестовою вибіркою повторного тесту."""
    if artifact.train_end != fold.train_end:
        raise ScoringError(
            f"scoring protocol: артефакт заморожено на вікні до {artifact.train_end.isoformat()}, а фолд "
            f"{fold.fold_id} навчається до {fold.train_end.isoformat()} - конфірмаційний бал належав би іншій моделі"
        )

    runtime_features = set(AUDIT_HISTORY_FEATURES) if audit_conclusions is not None else set()
    pop_cols = set(population.columns)
    missing = [name for name in artifact.feature_names if name not in pop_cols and name not in runtime_features]
    if missing:
        raise ScoringError(f"scoring protocol: у сукупності бракує ознак замороженого скорера: {', '.join(missing)}")

    if category_vocabulary_sha256 is not None and category_vocabulary_sha256 != artifact.category_vocabulary_sha256:
        raise ScoringError(
            f"scoring protocol: словник категорій має відбиток {category_vocabulary_sha256[:16]}, а скорер "
            f"заморожено на {artifact.category_vocabulary_sha256[:16]} - коди номінальних ознак могли зсунутися"
        )


def run_evaluation_protocol(
    population: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    random_state: int,
    additive_c: float,
    additive_balanced: bool,
    label_column: str = "primary_label",
    gbm_params: Mapping[str, Any] | None = None,
    tuning_by_block: Mapping[str, Mapping[str, Any]] | None = None,
    input_sha256: Mapping[str, str] | None = None,
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    confirm_reused_test: bool = False,
    scorer_artifact: ScorerArtifact | None = None,
    category_vocabulary_sha256: str | None = None,
    audit_conclusions: pl.DataFrame | None = None,
    population_ordered: bool = False,
) -> ProtocolReport:
    """Виконує стандартизований протокол оцінки та порівняння моделей на фолдах маніфесту."""
    if confirm_reused_test and scorer_artifact is None:
        raise ScoringError("scoring protocol: confirm_reused_test потребує замороженого артефакту продуктового скорера")

    pop_cols = set(population.columns)
    missing = [name for name in (*_PROTOCOL_POPULATION_COLUMNS, *feature_names) if name not in pop_cols]
    if missing:
        raise SchemaError(f"scoring protocol: у сукупності бракує колонок {', '.join(missing)}")

    manifest = build_split_manifest(population, labels, label_column=label_column)
    if confirm_reused_test and scorer_artifact is not None:
        reused_fold = next((fold for fold in manifest if fold.cohort_status == _REUSED_TEST_STATUS), None)
        if reused_fold is None:
            raise ScoringError(
                "scoring protocol: confirm_reused_test передано, але в маніфесті немає фолду reused_test"
            )
        _check_frozen_scorer_for_reused_test(
            scorer_artifact,
            reused_fold,
            population,
            category_vocabulary_sha256=category_vocabulary_sha256,
            audit_conclusions=audit_conclusions,
        )

    ordered = population if population_ordered else population.sort(["regime_date", "tender_id"])
    final_labels = binary_labels_from_audit(labels, label_column=label_column)

    if tuning_by_block is not None and any(fold.fold_id not in tuning_by_block for fold in manifest):
        raise ScoringError("scoring protocol: бракує запису підбору для хронологічного фолду")
    if tuning_by_block is not None and _GROUP_BLOCK_ID not in tuning_by_block:
        raise ScoringError("scoring protocol: бракує запису підбору для розбиття за замовниками")

    shared: dict[str, Any] = {
        "evaluation_labels": final_labels,
        "feature_names": feature_names,
        "signed_weights": signed_weights,
        "random_state": random_state,
        "bootstrap_repeats": bootstrap_repeats,
        "additive_c": additive_c,
        "additive_balanced": additive_balanced,
        "feature_set_version": feature_set_version,
        "confirm_reused_test": confirm_reused_test,
        "scorer_artifact": scorer_artifact,
        "audit_conclusions": audit_conclusions,
    }

    blocks = [
        _evaluate_block(
            ordered.filter(pl.col("regime_date").is_between(fold.train_start, fold.train_end)),
            ordered.filter(pl.col("regime_date").is_between(fold.eval_start, fold.eval_end)),
            block_id=fold.fold_id,
            block_kind="chronological_fold",
            cohort_status=fold.cohort_status,
            train_label_cutoff=_fold_training_cutoff(fold),
            train_labels=training_labels_for_fold(labels, fold, label_column=label_column),
            gbm_params=dict(tuning_by_block[fold.fold_id]["selected"] if tuning_by_block else gbm_params or {}),
            **shared,
        )
        for fold in manifest
    ]

    development = ordered.filter(pl.col("regime_date").is_between(_TRAIN_WINDOW_FLOOR, _DEVELOPMENT_END))
    _, eval_index = _buyer_disjoint_split(development.get_column("buyer_id").to_list(), random_state=random_state)
    in_evaluation = np.zeros(development.height, dtype=bool)
    in_evaluation[eval_index] = True
    group_cutoff = _fit_cutoff(_DEVELOPMENT_END) - _CUTOFF_EPSILON

    blocks.append(
        _evaluate_block(
            development.filter(pl.Series(~in_evaluation)),
            development.filter(pl.Series(in_evaluation)),
            block_id=_GROUP_BLOCK_ID,
            block_kind="buyer_disjoint",
            cohort_status="development",
            train_label_cutoff=group_cutoff,
            train_labels=binary_labels_from_audit(labels, label_column=label_column, available_by=group_cutoff),
            gbm_params=dict(tuning_by_block[_GROUP_BLOCK_ID]["selected"] if tuning_by_block else gbm_params or {}),
            **shared,
        )
    )

    return ProtocolReport(
        feature_names=tuple(feature_names),
        manifest=manifest,
        blocks=tuple(blocks),
        practical_delta_auc=PRACTICAL_DEV_DELTA_AUC,
        evaluation_label_basis=_EVALUATION_LABEL_BASIS,
        additive_logistic_c=additive_c,
        additive_class_weight=ClassWeight.BALANCED.value if additive_balanced else ClassWeight.NONE.value,
        tuning_by_block=dict(tuning_by_block or {}),
        input_sha256=dict(input_sha256 or {}),
        feature_set_version=feature_set_version.value,
    )


def _read_protocol_labels(path: Path, label_column: str) -> pl.DataFrame:
    """Зчитує перевірені мітки аудиту процедур із parquet-файлу моніторингу."""
    scan = pl.scan_parquet(path)
    present = set(scan.collect_schema().names())
    missing = [name for name in ("tender_id", label_column, _LABEL_AVAILABILITY_COLUMN) if name not in present]
    if missing:
        raise SchemaError(f"scoring protocol: у мітках бракує колонок {', '.join(missing)}")
    return scan.select("tender_id", label_column, _LABEL_AVAILABILITY_COLUMN).collect()


def _select_protocol_gbm_params(
    population: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    grid: TuningGrid,
    random_state: int,
    train_end: date = _DEVELOPMENT_END,
    label_column: str = "primary_label",
    n_iter: int = _SEARCH_N_ITER,
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
) -> dict[str, Any]:
    """Виконує підбір гіперпараметрів моделі GBM на інтервалі розробки протоколу."""
    development = population.filter(pl.col("regime_date").is_between(_TRAIN_WINDOW_FLOOR, train_end)).sort(
        ["regime_date", "tender_id"]
    )
    mature = binary_labels_from_audit(
        labels, label_column=label_column, available_by=_fit_cutoff(train_end) - _CUTOFF_EPSILON
    )
    labeled = (
        development.with_columns(
            pl.col("tender_id").replace_strict(mature, default=None, return_dtype=pl.Int8).alias("label")
        )
        .filter(pl.col("label").is_not_null())
        .join(labels.select("tender_id", _LABEL_AVAILABILITY_COLUMN), on="tender_id", how="left")
    )
    if labeled.height == 0:
        raise ScoringError(
            f"scoring protocol: у development-вікні ({development.height} процедур) немає жодної мітки, "
            f"зрілої на {train_end.isoformat()} - підбирати гіперпараметри нема на чому"
        )
    return _search_gbm_params(
        _raw_matrix(labeled, feature_names),
        labeled.get_column("label").to_numpy().astype(np.int8),
        labeled.get_column("regime_date").to_list(),
        available_at=labeled.get_column(_LABEL_AVAILABILITY_COLUMN).to_list(),
        feature_names=feature_names,
        random_state=random_state,
        monotone_constraints=_monotone_constraints(feature_names, signed_weights),
        grid=grid,
        n_iter=n_iter,
        feature_set_version=feature_set_version,
    )


def _validate_protocol_spec(path: Path) -> None:
    """Перевіряє відповідність версійованого файлу специфікації параметрам реалізації протоколу."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "version": "v1",
        "label_target": "dasu_conclusion_v1.primary_label",
        "evaluation_label_basis": _EVALUATION_LABEL_BASIS,
        "development_window": [_TRAIN_WINDOW_FLOOR.isoformat(), _DEVELOPMENT_END.isoformat()],
        "folds": [fold.as_dict() for fold in _planned_folds()],
        "group_sensitivity": "buyer_disjoint_development",
        "tuning_max_configurations": _SEARCH_N_ITER,
        "tuning_seed": "pipeline_seed",
        "selection_metric": "mean_inner_forward_roc_auc",
        "practical_delta_auc": PRACTICAL_DEV_DELTA_AUC,
        "ranking_tie_break": ["score_desc", "tender_id_asc"],
        "tuning_scope": "separate_train_of_each_evaluation_block",
        "inner_train_label_cutoff": "end_of_own_kyiv_day",
        "reused_test_decision_policy": "report_only",
    }
    mismatched = [name for name, value in expected.items() if spec.get(name) != value]
    if mismatched:
        raise ScoringError(f"scoring protocol: {path.name} не збігається з кодом: {', '.join(mismatched)}")


def build_evaluation_protocol_report(
    indicators_path: Path,
    silver_path: Path,
    monitoring_index_path: Path,
    weights_path: Path,
    tuning_grid_path: Path,
    *,
    random_state: int,
    additive_c: float,
    additive_balanced: bool,
    label_column: str = "primary_label",
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    tuning_n_iter: int = _SEARCH_N_ITER,
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    confirm_reused_test: bool = False,
    scorer_artifact: ScorerArtifact | None = None,
    category_vocabulary_sha256: str | None = None,
    audit_details_path: Path | None = None,
    audit_violation_mapping_path: Path | None = None,
) -> ProtocolReport:
    """Завантажує вхідні артефакти та генерує підсумковий звіт виконання протоколу оцінки."""
    inputs = {
        "indicators": indicators_path,
        "silver": silver_path,
        "monitoring_index": monitoring_index_path,
        "weights": weights_path,
        "tuning_grid": tuning_grid_path,
        "protocol_spec": _PROTOCOL_SPEC_PATH,
    }
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"Scoring protocol: не знайдено вхідних файлів: {', '.join(missing)}")

    audit_conclusions: pl.DataFrame | None = None
    if confirm_reused_test and scorer_artifact is not None:
        audit_feature_names = set(scorer_artifact.feature_names) & set(AUDIT_HISTORY_FEATURES)
        if audit_feature_names:
            if audit_details_path is None or audit_violation_mapping_path is None:
                raise IngestError("Scoring protocol: audit-history скорер вимагає details і mapping висновків ДАСУ")
            audit_inputs = {
                "audit_history_details": audit_details_path,
                "audit_violation_mapping": audit_violation_mapping_path,
            }
            missing_audit = [f"{name}={path}" for name, path in audit_inputs.items() if not path.exists()]
            if missing_audit:
                raise IngestError(f"Scoring protocol: не знайдено audit-history входів: {', '.join(missing_audit)}")
            inputs.update(audit_inputs)
            audit_conclusions = read_audit_history_conclusions(
                audit_details_path, silver_path, audit_violation_mapping_path
            )

    _validate_protocol_spec(_PROTOCOL_SPEC_PATH)
    if label_column != "primary_label":
        raise ScoringError("scoring protocol v1: заморожена ціль — primary_label; іншу ціль версіонуйте окремо")
    if not 1 <= tuning_n_iter <= _SEARCH_N_ITER:
        raise ScoringError(f"scoring protocol v1: бюджет підбору має бути в межах 1…{_SEARCH_N_ITER}")

    _, signed_weights = load_scoring_weights(weights_path)
    feature_names = feature_space(LabelProvenance.EXTERNAL, version=feature_set_version, registry=FEATURES)
    population, _ = _noncompetitive_population(indicators_path, silver_path, feature_names, extra_columns=("buyer_id",))
    labels = _read_protocol_labels(monitoring_index_path, label_column)
    build_split_manifest(population, labels, label_column=label_column)
    grid = load_tuning_grid(tuning_grid_path)
    ordered = population

    # Динамічний імпорт фасаду для коректної обробки тестових заглушок
    from varta.services.analysis import scoring as _scoring_facade  # noqa: PLC0415

    search_args: dict[str, Any] = {
        "feature_names": feature_names,
        "signed_weights": signed_weights,
        "grid": grid,
        "random_state": random_state,
        "label_column": label_column,
        "n_iter": tuning_n_iter,
        "feature_set_version": feature_set_version,
    }
    tuning_by_block = {
        fold.fold_id: _scoring_facade._select_protocol_gbm_params(
            ordered.filter(pl.col("regime_date").is_between(fold.train_start, fold.train_end)),
            labels,
            train_end=fold.train_end,
            **search_args,
        )
        for fold in _planned_folds()
    }

    development = ordered.filter(pl.col("regime_date").is_between(_TRAIN_WINDOW_FLOOR, _DEVELOPMENT_END))
    train_index, _ = _buyer_disjoint_split(development.get_column("buyer_id").to_list(), random_state=random_state)
    in_group_train = np.zeros(development.height, dtype=bool)
    in_group_train[train_index] = True
    tuning_by_block[_GROUP_BLOCK_ID] = _scoring_facade._select_protocol_gbm_params(
        development.filter(pl.Series(in_group_train)), labels, train_end=_DEVELOPMENT_END, **search_args
    )
    del development, in_group_train, train_index

    input_hashes = {name: _file_sha256(path) for name, path in inputs.items()}
    if scorer_artifact is not None:
        encoded = json.dumps(serialize_artifact(scorer_artifact), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        input_hashes["scorer_artifact"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    return _scoring_facade.run_evaluation_protocol(
        ordered,
        labels,
        feature_names=feature_names,
        signed_weights=signed_weights,
        random_state=random_state,
        additive_c=additive_c,
        additive_balanced=additive_balanced,
        label_column=label_column,
        tuning_by_block=tuning_by_block,
        input_sha256=input_hashes,
        bootstrap_repeats=bootstrap_repeats,
        feature_set_version=feature_set_version,
        confirm_reused_test=confirm_reused_test,
        scorer_artifact=scorer_artifact,
        category_vocabulary_sha256=category_vocabulary_sha256,
        audit_conclusions=audit_conclusions,
        population_ordered=True,
    )
