import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterSampler

from varta.core.exceptions import ScoringError
from varta.domain.features import DEFAULT_FEATURE_SET_VERSION, FEATURES, FeatureSetVersion
from varta.domain.scoring.categorical import fold_seen_category_codes, map_unseen_categories_to_unknown
from varta.domain.scoring.gbm import GBM_DEFAULT_PARAMS, ClassWeight, balanced_scale_pos_weight

from ._folds_and_data import (
    _BOOTSTRAP_PERCENTILES,
    _BOOTSTRAP_REPEATS,
    _EARLY_STOPPING_ROUNDS,
    _N_ESTIMATORS_PARAM,
    _QUANTILES,
    _SEARCH_MAX_ESTIMATORS,
    _SEARCH_N_ITER,
    _SEARCH_N_SPLITS,
    _SEARCH_SCORING,
    TuningGrid,
    _fit_cutoff,
    tuning_fingerprint,
)


def _null_share(frame: pl.DataFrame, feature_names: Sequence[str]) -> dict[str, float]:
    """Обчислює частку пропущених значень для кожної ознаки в межах датафрейму."""
    counts = frame.select(feature_names).null_count().row(0, named=True)
    height = frame.height
    return {name: (float(counts[name]) / height if height else 0.0) for name in feature_names}


def _score_stats(scores: npt.NDArray[np.float64]) -> dict[str, float]:
    """Обчислює квантильні описові статистики розподілу значень балів скорингу."""
    values = np.quantile(np.asarray(scores, dtype=np.float64), _QUANTILES)
    return {
        "score_min": float(values[0]),
        "score_q25": float(values[1]),
        "score_median": float(values[2]),
        "score_q75": float(values[3]),
        "score_max": float(values[4]),
    }


def _rank_order(scores: npt.NDArray[np.float64], tender_ids: Sequence[str]) -> npt.NDArray[np.intp]:
    """Визначає детермінований порядок ранжування за спаданням бала та зростанням tender_id."""
    if len(tender_ids) != len(scores):
        raise ScoringError(f"scoring: {len(tender_ids)} ідентифікаторів на {len(scores)} балів - ранг не визначений")
    return np.array(sorted(range(len(scores)), key=lambda i: (-scores[i], tender_ids[i])), dtype=np.intp)


def _precision_at_k(
    y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64], tender_ids: Sequence[str], ks: Sequence[int]
) -> dict[str, float]:
    """Розраховує точність Precision@k для заданих значень глибини відбору k."""
    sorted_labels = y_true[_rank_order(scores, tender_ids)]
    n = len(y_true)
    return {str(k): float(sorted_labels[:k].sum()) / k for k in ks if k <= n}


def _auc_roc(y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64]) -> float | None:
    """Обчислює метрику ROC-AUC або повертає None у разі відсутності одного з класів."""
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, scores))
    except ValueError:
        return None


def _average_precision(y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64]) -> float | None:
    """Обчислює метрику середньої точності (PR-AUC) або повертає None для однокласової вибірки."""
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(average_precision_score(y_true, scores))
    except ValueError:
        return None


def _bootstrap_auc_ci(
    y_true: npt.NDArray[np.int8],
    scores: npt.NDArray[np.float64],
    *,
    random_state: int,
    repeats: int = _BOOTSTRAP_REPEATS,
) -> dict[str, float | int] | None:
    """Оцінює перцентильний довірчий інтервал ROC-AUC за допомогою бутстреп-ресемплінгу."""
    if len(np.unique(y_true)) < 2:
        return None
    values: list[float] = []
    for index in _bootstrap_indices(len(y_true), random_state=random_state, repeats=repeats):
        resampled = y_true[index]
        if len(np.unique(resampled)) < 2:
            continue
        values.append(float(roc_auc_score(resampled, scores[index])))
    if not values:
        return None
    low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
    return {"low": float(low), "high": float(high), "n_bootstrap": len(values)}


def _bootstrap_indices(n_rows: int, *, random_state: int, repeats: int) -> Iterator[npt.NDArray[np.int64]]:
    """Генерує псевдовипадкові індекси для бутстреп-вибірок фіксованого розміру."""
    rng = np.random.default_rng(random_state)
    for _ in range(repeats):
        yield rng.integers(0, n_rows, n_rows)


def _bootstrap_precision_ci(
    y_true: npt.NDArray[np.int8],
    scores: npt.NDArray[np.float64],
    tender_ids: Sequence[str],
    ks: Sequence[int],
    *,
    random_state: int,
    repeats: int = _BOOTSTRAP_REPEATS,
) -> dict[str, dict[str, float | int]]:
    """Оцінює перцентильні довірчі інтервали Precision@k для набору порогових значень k."""
    if len(y_true) == 0:
        return {}
    samples: dict[str, list[float]] = {}
    for index in _bootstrap_indices(len(y_true), random_state=random_state, repeats=repeats):
        replicate = _precision_at_k(y_true[index], scores[index], [tender_ids[i] for i in index], ks)
        for k, value in replicate.items():
            samples.setdefault(k, []).append(value)
    intervals: dict[str, dict[str, float | int]] = {}
    for k, values in samples.items():
        low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
        intervals[k] = {"low": float(low), "high": float(high), "n_bootstrap": len(values)}
    return intervals


def _monotone_constraints(feature_names: Sequence[str], signed_weights: Mapping[str, float]) -> tuple[int, ...]:
    """Формує вектор монотонних обмежень моделі відповідно до знаків ваг конфігурації."""
    missing = [
        name
        for name in feature_names
        if name not in signed_weights and (name not in FEATURES or FEATURES[name].since is FeatureSetVersion.V1)
    ]
    if missing:
        raise ScoringError(f"scoring: у довіднику ваг немає напряму для ознак: {', '.join(missing)}")
    return tuple(int(np.sign(signed_weights.get(name, 0.0))) for name in feature_names)


def _forward_block_splits(
    dates: Sequence[date], *, n_splits: int
) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    """Розбиває впорядкований за часом ряд на послідовні внутрішні forward-фолди крос-валідації."""
    blocks = np.array_split(np.arange(len(dates), dtype=np.intp), n_splits)
    splits: list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]] = []
    for block in blocks[1:]:
        if block.size == 0:
            continue
        boundary = dates[int(block[0])]
        # Навчальне вікно обмежується виключно датами, строго меншими за межу валідаційного блоку
        train_index = np.array([i for i in range(int(block[0])) if dates[i] < boundary], dtype=np.intp)
        if train_index.size > 0:
            splits.append((train_index, block))
    return splits


def _fold_local_categories(
    X_train: npt.NDArray[np.float64],
    X_other: npt.NDArray[np.float64],
    *,
    feature_names: Sequence[str],
    categorical_features: Sequence[str],
) -> npt.NDArray[np.float64]:
    """Замінює невідомі для тренувальної частини фолду категорійні коди на зарезервований UNKNOWN."""
    if not categorical_features:
        return X_other
    seen = fold_seen_category_codes(X_train, feature_names=feature_names, categorical_features=categorical_features)
    return map_unseen_categories_to_unknown(X_other, feature_names=feature_names, seen_codes=seen)


def _skipped_search(
    reason: str,
    *,
    grid_version: str,
    n_iter: int | None,
    n_splits: int | None,
    scoring: str | None,
    duration_s: float,
    config_fingerprint: str | None = None,
    n_configurations: int = 0,
    categorical_features: Sequence[str] = (),
    class_weight: ClassWeight = ClassWeight.BALANCED,
    collect_trials: bool = False,
) -> dict[str, Any]:
    """Формує службовий результат пошуку параметрів у разі неможливості проведення тюнінгу."""
    return {
        "categorical_features": list(categorical_features),
        "class_weight": class_weight.value,
        **({"trials": []} if collect_trials else {}),
        "skipped": True,
        "reason": reason,
        "grid_version": grid_version,
        "config_fingerprint": config_fingerprint,
        "n_iter": n_iter,
        "n_configurations": n_configurations,
        "n_splits": n_splits,
        "n_folds": 0,
        "n_folds_scored": 0,
        "scoring": scoring,
        "early_stopping_rounds": None,
        "n_estimators_cap": None,
        "selected": dict(GBM_DEFAULT_PARAMS),
        "best_in_time_cv_auc_roc": None,
        "duration_s": duration_s,
    }


def _sample_configurations(grid: TuningGrid, *, n_iter: int, random_state: int) -> tuple[dict[str, Any], ...]:
    """Формує вибірку комбінацій гіперпараметрів із простору сітки пошуку."""
    sampler = ParameterSampler(dict(grid.params), n_iter=n_iter, random_state=random_state)
    return tuple(dict(candidate) for candidate in sampler)


def _evaluate_candidate_split(
    candidate: Mapping[str, Any],
    split: tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]],
    *,
    X_sorted: npt.NDArray[np.float64],
    y_sorted: npt.NDArray[np.int8],
    dates_sorted: Sequence[date],
    availability_sorted: Sequence[datetime] | None,
    feature_names: Sequence[str],
    categorical: tuple[str, ...],
    monotone_constraints: Sequence[int],
    class_weight: ClassWeight,
    random_state: int,
    max_estimators: int,
    early_stopping_rounds: int,
    feature_set_version: FeatureSetVersion,
) -> tuple[float, int] | None:
    """Оцінює окремого кандидата на одному внутрішньому часовому фолді."""
    original_train_index, valid_index = split
    train_index = original_train_index

    if availability_sorted is not None:
        cutoff = _fit_cutoff(dates_sorted[int(train_index[-1])])
        train_index = np.array([i for i in train_index if availability_sorted[int(i)] < cutoff], dtype=np.intp)

    if train_index.size == 0:
        return None

    y_train, y_valid = y_sorted[train_index], y_sorted[valid_index]
    if len(np.unique(y_valid)) < 2 or len(np.unique(y_train)) < 2:
        return None

    X_train = X_sorted[train_index]
    X_valid = _fold_local_categories(
        X_train, X_sorted[valid_index], feature_names=feature_names, categorical_features=categorical
    )

    # Динамічний імпорт фасаду для коректної роботи тестових підмін моделі
    from varta.services.analysis import scoring as _scoring_facade  # noqa: PLC0415

    scale_pos_weight = balanced_scale_pos_weight(y_train) if class_weight is ClassWeight.BALANCED else None
    scorer = _scoring_facade.GBMScorer(
        feature_names,
        random_state=random_state,
        n_estimators=max_estimators,
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=monotone_constraints,
        categorical_features=categorical,
        feature_set_version=feature_set_version,
        **candidate,
    )
    scorer.fit(
        X_train,
        y_train,
        dates=[dates_sorted[i] for i in train_index],
        eval_X=X_valid,
        eval_y=y_valid,
        eval_dates=[dates_sorted[i] for i in valid_index],
        early_stopping_rounds=early_stopping_rounds,
    )

    score = float(roc_auc_score(y_valid, scorer.score(X_valid)))
    iterations = scorer.best_iteration_ or max_estimators
    return score, iterations


def _search_gbm_params(
    X: npt.NDArray[np.float64],
    y: npt.NDArray[np.int8],
    dates: Sequence[date],
    *,
    available_at: Sequence[datetime] | None = None,
    feature_names: Sequence[str],
    random_state: int,
    monotone_constraints: Sequence[int],
    grid: TuningGrid,
    n_splits: int = _SEARCH_N_SPLITS,
    n_iter: int = _SEARCH_N_ITER,
    max_estimators: int = _SEARCH_MAX_ESTIMATORS,
    early_stopping_rounds: int = _EARLY_STOPPING_ROUNDS,
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    categorical_features: Sequence[str] = (),
    class_weight: ClassWeight = ClassWeight.BALANCED,
    collect_trials: bool = False,
) -> dict[str, Any]:
    """Виконує оптимізацію гіперпараметрів GBM на внутрішніх блокованих forward-фолдах."""
    if _N_ESTIMATORS_PARAM in grid.params:
        raise ScoringError(
            f"scoring: сітка {grid.version} містить {_N_ESTIMATORS_PARAM} - кількість дерев визначає "
            f"early stopping на inner-фолді, двох джерел одного числа бути не може"
        )

    smallest_class = int(np.bincount(y.astype(np.int64), minlength=2).min())
    if smallest_class < n_splits:
        return _skipped_search(
            f"менший клас навчальної вибірки має {smallest_class} рядків, "
            f"CV на {n_splits} часових блоках потребує щонайменше {n_splits}",
            grid_version=grid.version,
            n_iter=None,
            n_splits=None,
            scoring=None,
            duration_s=0.0,
            categorical_features=categorical_features,
            class_weight=class_weight,
            collect_trials=collect_trials,
        )

    started = time.perf_counter()
    if available_at is not None and len(available_at) != len(y):
        raise ScoringError(f"scoring: дат доступності міток {len(available_at)} на {len(y)} навчальних рядків")

    order = sorted(range(len(y)), key=lambda i: dates[i])
    X_sorted, y_sorted = X[order], y[order]
    dates_sorted = [dates[i] for i in order]
    availability_sorted = None if available_at is None else [available_at[i] for i in order]

    splits = _forward_block_splits(dates_sorted, n_splits=n_splits)
    candidates = _sample_configurations(grid, n_iter=n_iter, random_state=random_state)
    fingerprint = tuning_fingerprint(grid.source, seed=random_state, configurations=candidates)

    if not splits:
        return _skipped_search(
            f"жоден із {n_splits} часових блоків не має навчальної частини, строго ранішої за валідаційну",
            grid_version=grid.version,
            n_iter=n_iter,
            n_splits=n_splits,
            scoring=_SEARCH_SCORING,
            duration_s=time.perf_counter() - started,
            config_fingerprint=fingerprint,
            n_configurations=len(candidates),
            categorical_features=categorical_features,
            class_weight=class_weight,
            collect_trials=collect_trials,
        )

    best_params: dict[str, Any] = {}
    best_score: float | None = None
    best_iterations: list[int] = []
    n_folds_scored = 0
    trials: list[dict[str, Any]] = []
    categorical = tuple(categorical_features)

    for candidate in candidates:
        fold_scores: list[float] = []
        fold_iterations: list[int] = []
        for split in splits:
            eval_result = _evaluate_candidate_split(
                candidate,
                split,
                X_sorted=X_sorted,
                y_sorted=y_sorted,
                dates_sorted=dates_sorted,
                availability_sorted=availability_sorted,
                feature_names=feature_names,
                categorical=categorical,
                monotone_constraints=monotone_constraints,
                class_weight=class_weight,
                random_state=random_state,
                max_estimators=max_estimators,
                early_stopping_rounds=early_stopping_rounds,
                feature_set_version=feature_set_version,
            )
            if eval_result is not None:
                score, iterations = eval_result
                fold_scores.append(score)
                fold_iterations.append(iterations)

        if collect_trials:
            trials.append(
                {
                    "params": dict(candidate),
                    "mean_inner_forward_roc_auc": float(np.mean(fold_scores)) if fold_scores else None,
                    "fold_roc_auc": list(fold_scores),
                    "n_folds_scored": len(fold_scores),
                    "best_iterations": list(fold_iterations),
                }
            )

        if not fold_scores:
            continue

        mean_auc = float(np.mean(fold_scores))
        if best_score is None or mean_auc > best_score:
            best_score, best_params, best_iterations = mean_auc, dict(candidate), fold_iterations
            n_folds_scored = len(fold_scores)

    if best_score is None:
        return _skipped_search(
            f"жоден із {len(splits)} forward-фолдів не дав визначеного AUC: частина кожного однокласова",
            grid_version=grid.version,
            n_iter=n_iter,
            n_splits=n_splits,
            scoring=_SEARCH_SCORING,
            duration_s=time.perf_counter() - started,
            config_fingerprint=fingerprint,
            n_configurations=len(candidates),
            categorical_features=categorical,
            class_weight=class_weight,
            collect_trials=collect_trials,
        )

    selected = dict(best_params)
    selected[_N_ESTIMATORS_PARAM] = max(1, int(np.median(best_iterations)))
    return {
        "skipped": False,
        "reason": None,
        "grid_version": grid.version,
        "config_fingerprint": fingerprint,
        "n_iter": n_iter,
        "n_configurations": len(candidates),
        "n_splits": n_splits,
        "n_folds": len(splits),
        "n_folds_scored": n_folds_scored,
        "scoring": _SEARCH_SCORING,
        "early_stopping_rounds": early_stopping_rounds,
        "n_estimators_cap": max_estimators,
        "selected": selected,
        "categorical_features": list(categorical),
        "class_weight": class_weight.value,
        "best_in_time_cv_auc_roc": best_score,
        "duration_s": time.perf_counter() - started,
        **({"trials": trials} if collect_trials else {}),
    }
