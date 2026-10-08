from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import ScoringError
from varta.domain.scoring.gbm import ClassWeight
from varta.domain.scoring.logistic import LearnedAdditiveIndexScorer
from varta.domain.scoring.support import ModelSupport
from varta.services.analysis.model_development import _search_logistic_c
from varta.services.analysis.model_development._fitting import _filter_train_indices_by_cutoff
from varta.services.analysis.scoring import (
    _LABEL_AVAILABILITY_COLUMN,
    _SCORE_BATCH_ROWS,
    _auc_roc,
    _forward_block_splits,
    fit_logistic_preprocessor,
)

from ._preprocessor import bounds_values, fit_support_preprocessor, in_support_mask, support_bounds

__all__ = ["FittedModel", "bootstrap_coefficients", "fit_reference_model", "fit_support_model"]

_LABEL: Final[str] = "label"
_SORT: Final[list[str]] = ["regime_date", "tender_id"]


@dataclass(slots=True, frozen=True)
class FittedModel:
    """Навчена адитивна модель із власним перетворенням рядків і навчальною матрицею для бутстреп-перенавчань."""

    name: str
    feature_names: tuple[str, ...]
    columns: tuple[str, ...]
    c: float
    balanced: bool
    tuning: Mapping[str, Any]
    transform: Callable[[pl.DataFrame], npt.NDArray[np.float64]]
    scorer: LearnedAdditiveIndexScorer
    train_matrix: npt.NDArray[np.float64]
    y_train: npt.NDArray[np.int8]

    def score(self, frame: pl.DataFrame) -> npt.NDArray[np.float64]:
        """Повертає бал моделі для рядків кадру."""
        return self.scorer.score(self.transform(frame))

    def raw_scores_in_batches(
        self, frame: pl.DataFrame, weights: npt.NDArray[np.float64], intercepts: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Рахує log-odds основної моделі й кожного набору бутстреп-коефіцієнтів, перетворюючи кадр частинами."""
        main = np.empty(frame.height, dtype=np.float64)
        refits = np.empty((frame.height, intercepts.size), dtype=np.float64)
        for start in range(0, frame.height, _SCORE_BATCH_ROWS):
            matrix = self.transform(frame.slice(start, _SCORE_BATCH_ROWS))
            stop = start + matrix.shape[0]
            main[start:stop] = self.scorer.raw_score(matrix)
            refits[start:stop] = matrix @ weights + intercepts
        return main, refits


def _labels(frame: pl.DataFrame) -> npt.NDArray[np.int8]:
    """Повертає мітки навчального кадру."""
    return frame.get_column(_LABEL).to_numpy().astype(np.int8)


def _inner_fold(
    train: pl.DataFrame, valid: pl.DataFrame, *, lower_quantile: Fraction, upper_quantile: Fraction
) -> tuple[ModelSupport, pl.DataFrame, pl.DataFrame] | None:
    """Межі inner-фолду лише з його навчальної частини й рядки обох частин у цих межах; без обох класів - None."""
    values = bounds_values(train)
    if not values:
        return None
    support = support_bounds(values, lower=lower_quantile, upper=upper_quantile)
    inside_train = train.filter(in_support_mask(train, support))
    inside_valid = valid.filter(in_support_mask(valid, support))
    if any(len(np.unique(_labels(part))) < 2 for part in (inside_train, inside_valid)):
        return None
    return support, inside_train, inside_valid


def _search_support_c(
    labeled: pl.DataFrame,
    *,
    feature_names: Sequence[str],
    lower_quantile: Fraction,
    upper_quantile: Fraction,
    c_grid: Sequence[float],
    balanced: bool,
    n_splits: int,
) -> dict[str, Any]:
    """Підбирає C на inner forward-фолдах усіх мічених рядків навчальної частини, повторюючи протокол блоку.

    Межі підтримки кожного inner-фолду рахуються з його inner-train, як зовнішні - з навчальної частини блоку:
    пізніші суми inner-валідації не впливають ні на winsorize, ні на область оцінювання при виборі C.
    """
    if not c_grid:
        raise ScoringError("support: сітка C порожня")
    ordered = labeled.sort(_SORT)
    dates = ordered.get_column("regime_date").to_list()
    availability = ordered.get_column(_LABEL_AVAILABILITY_COLUMN).to_list()
    splits = _forward_block_splits(dates, n_splits=n_splits)

    scores: dict[float, list[float]] = {float(value): [] for value in c_grid}
    converged: dict[float, list[bool]] = {float(value): [] for value in c_grid}
    fold_support: list[dict[str, int]] = []
    for original_train, valid in splits:
        inner = _filter_train_indices_by_cutoff(original_train, dates, availability)
        fold = (
            _inner_fold(ordered[inner], ordered[valid], lower_quantile=lower_quantile, upper_quantile=upper_quantile)
            if inner.size
            else None
        )
        if fold is None:
            continue
        support, inner_train, inner_valid = fold
        fold_support.append({"min_value_kop": support.min_value_kop, "max_value_kop": support.max_value_kop})
        # Препроцесор inner-фолду бачить лише inner-train, тож масштаб, рівні й межі не протікають у валідацію
        preprocessor = fit_support_preprocessor(
            inner_train, feature_names, support=support, block_id=f"inner_{dates[int(valid[0])].isoformat()}"
        )
        x_train = preprocessor.transform(inner_train)
        x_valid = preprocessor.transform(inner_valid)
        y_train, y_valid = _labels(inner_train), _labels(inner_valid)
        for value, fold_scores in scores.items():
            scorer = LearnedAdditiveIndexScorer(preprocessor.output_feature_names, c=value, balanced=balanced)
            auc = _auc_roc(y_valid, scorer.fit(x_train, y_train).score(x_valid))
            if auc is not None:
                fold_scores.append(auc)
                converged[value].append(scorer.converged_)

    means = {value: float(np.mean(values)) if values else None for value, values in scores.items()}
    trials: list[dict[str, Any]] = [
        {
            "params": {"C": value},
            "mean_inner_forward_roc_auc": means[value],
            "fold_roc_auc": list(values),
            "n_folds_scored": len(values),
            "fold_converged": converged[value],
        }
        for value, values in scores.items()
    ]
    # Як і в референса, за рівності середніх лишається перше значення сітки
    scored = [(mean, value) for value, mean in means.items() if mean is not None]
    best_mean, best_c = max(scored, key=lambda item: item[0]) if scored else (None, float(c_grid[0]))
    return {
        "skipped": best_mean is None,
        "reason": None if best_mean is not None else "жоден inner-фолд не дав визначеного AUC",
        "n_configurations": len(trials),
        "n_splits": n_splits,
        "n_folds": len(splits),
        "preprocessing": {
            "fit_scope": "inner_train",
            "support": "inner_train_quantiles",
            "numeric": "robust_scaler_train_only",
            "categorical": "one_hot_fitted_levels_unseen_and_reserved_without_column",
            "missingness_flags": False,
            "amount": "log_amount_winsorized_to_support",
        },
        "fold_support": fold_support,
        "class_weight": ClassWeight.BALANCED.value if balanced else ClassWeight.NONE.value,
        "selected": {"C": best_c},
        "best_in_time_cv_auc_roc": best_mean,
        "trials": trials,
    }


def _summary(record: Mapping[str, Any], scorer: LearnedAdditiveIndexScorer) -> dict[str, Any]:
    """Додає до запису підбору стан фінального фіту."""
    return {**record, "final_n_iter": scorer.n_iter_, "final_converged": scorer.converged_}


def fit_support_model(
    name: str,
    labeled: pl.DataFrame,
    feature_names: Sequence[str],
    *,
    support: ModelSupport,
    lower_quantile: Fraction,
    upper_quantile: Fraction,
    c_grid: Sequence[float],
    balanced: bool,
    n_splits: int,
    block_id: str,
) -> FittedModel:
    """Навчає кандидата області підтримки: C з inner CV усіх мічених рядків, модель - на рядках у межах support."""
    record = _search_support_c(
        labeled,
        feature_names=feature_names,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        c_grid=c_grid,
        balanced=balanced,
        n_splits=n_splits,
    )
    ordered = labeled.filter(in_support_mask(labeled, support)).sort(_SORT)
    preprocessor = fit_support_preprocessor(ordered, feature_names, support=support, block_id=f"{block_id}_{name}")
    matrix = preprocessor.transform(ordered)
    y_train = _labels(ordered)
    c = float(record["selected"]["C"])
    scorer = LearnedAdditiveIndexScorer(preprocessor.output_feature_names, c=c, balanced=balanced).fit(matrix, y_train)
    return FittedModel(
        name=name,
        feature_names=preprocessor.feature_names,
        columns=preprocessor.output_feature_names,
        c=c,
        balanced=balanced,
        tuning=_summary(record, scorer),
        transform=preprocessor.transform,
        scorer=scorer,
        train_matrix=matrix,
        y_train=y_train,
    )


def fit_reference_model(
    name: str,
    train: pl.DataFrame,
    feature_names: Sequence[str],
    *,
    c_grid: Sequence[float],
    balanced: bool,
    block_id: str,
) -> FittedModel:
    """Перенавчає рецепт замороженого скорера без змін: його препроцесор, сітка C і inner CV."""
    ordered = train.sort(_SORT)
    preprocessor = fit_logistic_preprocessor(ordered, feature_names, block_id=f"{block_id}_{name}")
    matrix = preprocessor.transform(ordered)
    y_train = _labels(ordered)
    record = _search_logistic_c(ordered, feature_names=feature_names, c_grid=c_grid, balanced=balanced)
    c = float(record["selected"]["C"])
    scorer = LearnedAdditiveIndexScorer(preprocessor.output_feature_names, c=c, balanced=balanced).fit(matrix, y_train)
    return FittedModel(
        name=name,
        feature_names=tuple(feature_names),
        columns=preprocessor.output_feature_names,
        c=c,
        balanced=balanced,
        tuning=_summary(record, scorer),
        transform=preprocessor.transform,
        scorer=scorer,
        train_matrix=matrix,
        y_train=y_train,
    )


def bootstrap_coefficients(
    model: FittedModel, indices: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.float64], float] | None:
    """Перенавчає коефіцієнти на бутстреп-вибірці рядків за зафіксованих препроцесора й C; однокласова дає None."""
    y_resampled = model.y_train[indices]
    if len(np.unique(y_resampled)) < 2:
        return None
    scorer = LearnedAdditiveIndexScorer(model.columns, c=model.c, balanced=model.balanced).fit(
        model.train_matrix[indices], y_resampled
    )
    coefficients = scorer.coefficients_
    return np.array([coefficients[column] for column in model.columns], dtype=np.float64), scorer.intercept_
