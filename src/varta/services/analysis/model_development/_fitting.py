from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, FeatureDtype, FeatureSetVersion
from varta.domain.scoring.gbm import ClassWeight, GBMScorer
from varta.domain.scoring.isolation import IsolationForestScorer
from varta.domain.scoring.logistic import LearnedAdditiveIndexScorer
from varta.domain.scoring.weighted_index import WeightedIndexScorer
from varta.services.analysis.scoring import (
    _LABEL_AVAILABILITY_COLUMN,
    _SEARCH_N_SPLITS,
    TuningGrid,
    _auc_roc,
    _fit_block_scaler,
    _fit_cutoff,
    _fold_local_categories,
    _forward_block_splits,
    _impute_and_scale,
    _monotone_constraints,
    _raw_matrix,
    _search_gbm_params,
    missingness_matrix,
)

from ._constants import _LABEL_COLUMN
from ._registry import CandidateFamily, CandidateSpec, MonotoneMode

__all__ = ["_Fitted", "_fit_candidate", "_search_logistic_c"]


def _fit_logistic_preprocessor(*args: Any, **kwargs: Any) -> Any:
    """Викликає препроцесор через фасад аналізу для підтримки тестових моків."""
    from varta.services.analysis import model_development as _facade  # noqa: PLC0415

    return _facade.fit_logistic_preprocessor(*args, **kwargs)


def _gbm_matrices(
    train: pl.DataFrame, evaluation: pl.DataFrame, names: Sequence[str], categorical: Sequence[str]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Повертає сирі матриці блоку зі зведенням невідомих категорій до UNKNOWN."""
    train_matrix = _raw_matrix(train, names)
    evaluation_matrix = _fold_local_categories(
        train_matrix, _raw_matrix(evaluation, names), feature_names=names, categorical_features=categorical
    )
    return train_matrix, evaluation_matrix


def _candidate_categorical(spec: CandidateSpec, names: Sequence[str]) -> tuple[str, ...]:
    """Фільтрує номінальні колонки кандидата для LightGBM."""
    if not spec.categorical:
        return ()
    return tuple(name for name in names if FEATURES[name].dtype is FeatureDtype.CATEGORICAL)


def _candidate_constraints(
    spec: CandidateSpec, names: Sequence[str], signed_weights: Mapping[str, float]
) -> tuple[int, ...] | None:
    """Формує вектор монотонних обмежень відповідно до конфігурації кандидата."""
    if spec.monotone is MonotoneMode.NONE:
        return None
    if spec.monotone is MonotoneMode.REFERENCE:
        return _monotone_constraints(names, signed_weights)
    selected = frozenset(spec.monotone_features)
    return tuple(int(np.sign(signed_weights.get(name, 0.0))) if name in selected else 0 for name in names)


@dataclass(slots=True, frozen=True)
class _Fitted:
    """Зберігає навченого кандидата й бали вікна оцінювання."""

    feature_names: tuple[str, ...]
    categorical_features: tuple[str, ...]
    scores: npt.NDArray[np.float64]
    tuning: dict[str, Any] | None
    evaluation_matrix: npt.NDArray[np.float64] | None
    score_fn: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]] | None


def _evaluate_logistic_fold(
    train_index: npt.NDArray[np.intp],
    valid_index: npt.NDArray[np.intp],
    ordered: pl.DataFrame,
    y_sorted: npt.NDArray[np.int8],
    dates_sorted: list[Any],
    feature_names: Sequence[str],
    c_val: float,
    balanced: bool,
) -> tuple[float | None, int, bool]:
    """Навчає та оцінює логістичну регресію на окремому валідаційному фолді."""
    y_train, y_valid = y_sorted[train_index], y_sorted[valid_index]
    if len(np.unique(y_train)) < 2 or len(np.unique(y_valid)) < 2:
        return None, 0, False

    inner_train = ordered[train_index]
    inner_valid = ordered[valid_index]
    valid_date_iso = dates_sorted[int(valid_index[0])].isoformat()

    preprocessor = _fit_logistic_preprocessor(inner_train, feature_names, block_id=f"logistic_inner_{valid_date_iso}")
    x_train = preprocessor.transform(inner_train)
    x_valid = preprocessor.transform(inner_valid)

    scorer = LearnedAdditiveIndexScorer(preprocessor.output_feature_names, c=c_val, balanced=balanced)
    scores = scorer.fit(x_train, y_train).score(x_valid)
    auc = _auc_roc(y_valid, scores)
    return auc, scorer.n_iter_, scorer.converged_


def _filter_train_indices_by_cutoff(
    original_train_index: npt.NDArray[np.intp], dates_sorted: list[Any], availability_sorted: list[Any]
) -> npt.NDArray[np.intp]:
    """Відсікає індекси навчальної вибірки пізніше дати доступності мітки."""
    cutoff = _fit_cutoff(dates_sorted[int(original_train_index[-1])])
    filtered = [idx for idx in original_train_index if availability_sorted[int(idx)] < cutoff]
    return np.array(filtered, dtype=np.intp)


def _search_logistic_c(
    train: pl.DataFrame,
    *,
    feature_names: Sequence[str],
    c_grid: Sequence[float],
    balanced: bool,
    n_splits: int = _SEARCH_N_SPLITS,
) -> dict[str, Any]:
    """Підбирає силу регуляризації C на inner forward-фолдах."""
    if not c_grid:
        raise ScoringError("model development: довідник не називає жодного значення C для адитивного індексу")

    ordered = train.sort(["regime_date", "tender_id"])
    y_sorted = ordered.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8)
    dates_sorted = ordered.get_column("regime_date").to_list()
    availability_sorted = ordered.get_column(_LABEL_AVAILABILITY_COLUMN).to_list()
    splits = _forward_block_splits(dates_sorted, n_splits=n_splits)

    trials: list[dict[str, Any]] = []
    best_c: float = float(c_grid[0])
    best_score: float | None = None

    for value in c_grid:
        c_val = float(value)
        fold_scores: list[float] = []
        fold_iterations: list[int] = []
        fold_converged: list[bool] = []

        for original_train_index, valid_index in splits:
            train_index = _filter_train_indices_by_cutoff(original_train_index, dates_sorted, availability_sorted)
            if train_index.size == 0:
                continue

            auc, n_iter, converged = _evaluate_logistic_fold(
                train_index=train_index,
                valid_index=valid_index,
                ordered=ordered,
                y_sorted=y_sorted,
                dates_sorted=dates_sorted,
                feature_names=feature_names,
                c_val=c_val,
                balanced=balanced,
            )
            if auc is not None:
                fold_scores.append(auc)
                fold_iterations.append(n_iter)
                fold_converged.append(converged)

        mean_auc = float(np.mean(fold_scores)) if fold_scores else None
        trials.append(
            {
                "params": {"C": c_val},
                "mean_inner_forward_roc_auc": mean_auc,
                "fold_roc_auc": list(fold_scores),
                "n_folds_scored": len(fold_scores),
                "best_iterations": fold_iterations,
                "fold_converged": fold_converged,
            }
        )
        if mean_auc is not None and (best_score is None or mean_auc > best_score):
            best_c, best_score = c_val, mean_auc

    return {
        "skipped": best_score is None,
        "reason": None if best_score is not None else "жоден inner-фолд не дав визначеного AUC",
        "grid_version": "logistic_c",
        "config_fingerprint": None,
        "n_iter": len(c_grid),
        "n_configurations": len(c_grid),
        "n_splits": n_splits,
        "n_folds": len(splits),
        "n_folds_scored": max((trial["n_folds_scored"] for trial in trials), default=0),
        "scoring": "roc_auc",
        "categorical_features": [],
        "preprocessing": {
            "fit_scope": "inner_train",
            "numeric": "robust_scaler_train_only",
            "categorical": "one_hot_train_vocabulary_unseen_to_unknown",
            "missingness_flags": True,
        },
        "class_weight": ClassWeight.BALANCED.value if balanced else ClassWeight.NONE.value,
        "selected": {"C": best_c},
        "best_in_time_cv_auc_roc": best_score,
        "trials": trials,
    }


def _fit_candidate(
    spec: CandidateSpec,
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    *,
    names: tuple[str, ...],
    block_id: str,
    signed_weights: Mapping[str, float],
    grid: TuningGrid,
    random_state: int,
    tuning_n_iter: int,
    logistic_c_grid: Sequence[float],
    feature_set_version: FeatureSetVersion,
) -> _Fitted:
    """Навчає кандидата на тренувальному блоці та оцінює його бали на вікні валідації."""
    y_train = train.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8)
    train_dates = train.get_column("regime_date").to_list()

    if spec.family is CandidateFamily.RANDOM:
        rng = np.random.default_rng(random_state)
        return _Fitted((), (), rng.random(evaluation.height), None, None, None)

    if spec.family in (CandidateFamily.GBM, CandidateFamily.GBM_MISSINGNESS):
        categorical = _candidate_categorical(spec, names)
        if spec.family is CandidateFamily.GBM:
            train_matrix, evaluation_matrix = _gbm_matrices(train, evaluation, names, categorical)
        else:
            categorical = ()
            train_matrix = missingness_matrix(train, names)
            evaluation_matrix = missingness_matrix(evaluation, names)

        constraints = _candidate_constraints(spec, names, signed_weights)
        record = _search_gbm_params(
            train_matrix,
            y_train,
            train_dates,
            available_at=train.get_column(_LABEL_AVAILABILITY_COLUMN).to_list(),
            feature_names=names,
            random_state=random_state,
            monotone_constraints=constraints if constraints is not None else tuple(0 for _ in names),
            grid=grid,
            n_iter=tuning_n_iter,
            feature_set_version=feature_set_version,
            categorical_features=categorical,
            class_weight=spec.class_weight,
            collect_trials=True,
        )
        scorer = GBMScorer(
            names,
            random_state=random_state,
            monotone_constraints=constraints,
            categorical_features=categorical,
            class_weight=spec.class_weight,
            feature_set_version=feature_set_version,
            **record["selected"],
        ).fit(train_matrix, y_train, dates=train_dates)
        return _Fitted(names, categorical, scorer.score(evaluation_matrix), record, evaluation_matrix, scorer.score)

    if spec.family in (CandidateFamily.WEIGHTED_INDEX, CandidateFamily.ISOLATION_FOREST):
        scaler = _fit_block_scaler(train, names, block_id=f"{block_id}_{spec.name}")
        train_scaled = _impute_and_scale(train, names, scaler)
        evaluation_scaled = _impute_and_scale(evaluation, names, scaler)

        if spec.family is CandidateFamily.WEIGHTED_INDEX:
            weights = {name: float(signed_weights.get(name, 0.0)) for name in names}
            index = WeightedIndexScorer(names, weights).fit(train_scaled)
            return _Fitted(names, (), index.score(evaluation_scaled), None, evaluation_scaled, index.score)

        forest = IsolationForestScorer(names, random_state=random_state).fit(train_scaled)
        return _Fitted(names, (), forest.score(evaluation_scaled), None, evaluation_scaled, forest.score)

    preprocessor = _fit_logistic_preprocessor(train, names, block_id=f"{block_id}_{spec.name}")
    train_matrix = preprocessor.transform(train)
    evaluation_matrix = preprocessor.transform(evaluation)
    record = _search_logistic_c(
        train, feature_names=names, c_grid=logistic_c_grid, balanced=spec.class_weight is ClassWeight.BALANCED
    )
    logistic = LearnedAdditiveIndexScorer(
        preprocessor.output_feature_names,
        c=float(record["selected"]["C"]),
        balanced=spec.class_weight is ClassWeight.BALANCED,
    ).fit(train_matrix, y_train)

    record["final_n_iter"] = logistic.n_iter_
    record["final_converged"] = logistic.converged_
    record["n_nonconverged_inner_fits"] = sum(
        not converged for trial in record["trials"] for converged in trial["fold_converged"]
    )
    return _Fitted(
        preprocessor.output_feature_names,
        (),
        logistic.score(evaluation_matrix),
        record,
        evaluation_matrix,
        logistic.score,
    )
