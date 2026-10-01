from collections.abc import Mapping, Sequence
from datetime import date
from enum import StrEnum
from typing import Final, Self

import numpy as np
import numpy.typing as npt
from lightgbm import LGBMClassifier, early_stopping

from varta.core.exceptions import ScoringError
from varta.domain.features import (
    DEFAULT_FEATURE_SET_VERSION,
    FEATURES,
    FeatureSetVersion,
    LabelProvenance,
    feature_space,
)
from varta.domain.scoring.categorical import categorical_column_indices

_MATRIX_NDIM: Final = 2
_N_ESTIMATORS: Final = 200
_LEARNING_RATE: Final = 0.05
_NUM_LEAVES: Final = 31
_MIN_CHILD_SAMPLES: Final = 20
# Базові нульові значення регуляризації LightGBM за замовчуванням
_REG_ALPHA: Final = 0.0
_REG_LAMBDA: Final = 0.0
# Фіксоване одне ядро для детермінізму результатів навчання між прогонами
_N_JOBS: Final = 1
_VERBOSE: Final = -1
_POSITIVE_CLASS_COLUMN: Final = 1
# Нижня дата вікна навчання для виключення артефактів нестабільності законодавства
_TRAIN_WINDOW_FLOOR: Final = date(2022, 10, 19)
# Ранжувальна метрика для зупинки за якістю впорядкування, а не калібруванням
_EVAL_METRIC: Final = "auc"

# Явні дефолтні значення для звітування сервісним шаром без підбору гіперпараметрів
GBM_DEFAULT_PARAMS: Final[Mapping[str, float | int]] = {
    "n_estimators": _N_ESTIMATORS,
    "learning_rate": _LEARNING_RATE,
    "num_leaves": _NUM_LEAVES,
    "min_child_samples": _MIN_CHILD_SAMPLES,
    "reg_alpha": _REG_ALPHA,
    "reg_lambda": _REG_LAMBDA,
}


class ClassWeight(StrEnum):
    """Визначає режим балансування ваги класів для цільової мітки."""

    NONE = "none"
    BALANCED = "balanced"


def balanced_scale_pos_weight(y: npt.NDArray[np.int8]) -> float:
    """Обчислює коефіцієнт ваги позитивного класу для компенсації дисбалансу міток."""
    n_positive = int(np.count_nonzero(y == 1))
    n_negative = int(len(y) - n_positive)
    # Запобігає діленню на нуль на однокласовій вибірці
    if n_positive == 0 or n_negative == 0:
        return 1.0
    return n_negative / n_positive


class GBMScorer:
    """Оцінює процедури закупівлі за допомогою градієнтного бустингу на зовнішніх мітках."""

    def __init__(
        self,
        feature_names: Sequence[str],
        random_state: int,
        *,
        n_estimators: int = _N_ESTIMATORS,
        learning_rate: float = _LEARNING_RATE,
        num_leaves: int = _NUM_LEAVES,
        min_child_samples: int = _MIN_CHILD_SAMPLES,
        reg_alpha: float = _REG_ALPHA,
        reg_lambda: float = _REG_LAMBDA,
        scale_pos_weight: float | None = None,
        monotone_constraints: Sequence[int] | None = None,
        categorical_features: Sequence[str] = (),
        class_weight: ClassWeight = ClassWeight.NONE,
        feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    ) -> None:
        """Ініціалізує класифікатор LightGBM із заданими гіперпараметрами та обмеженнями ознак."""
        names = tuple(feature_names)
        allowed = feature_space(LabelProvenance.EXTERNAL, version=feature_set_version, registry=FEATURES)
        # Валідація простору ознак у конструкторі запобігає витоку даних до запуску навчання
        forbidden = [name for name in names if name not in set(allowed)]
        if forbidden:
            raise ScoringError(f"scoring: поза простором ознак зовнішньої мітки: {', '.join(forbidden)}")
        # Позиційний вектор монотонних обмежень вимагає точного збігу за довжиною з ознаками
        if monotone_constraints is not None and len(monotone_constraints) != len(names):
            raise ScoringError(
                f"scoring: monotone_constraints на {len(monotone_constraints)} позицій при {len(names)} ознаках"
            )
        categorical = tuple(categorical_features)
        indices = categorical_column_indices(names, categorical)
        self._check_constraint_directions(indices, names, monotone_constraints)
        # Заборона конфлікту автоматичного та явного передання ваги класу
        if class_weight is ClassWeight.BALANCED and scale_pos_weight is not None:
            raise ScoringError("scoring: class_weight=balanced рахує scale_pos_weight сам, окремо його не задають")
        self._feature_names = names
        self._categorical_features = categorical
        self._categorical_indices = list(indices)
        self._class_weight = class_weight
        self._scale_pos_weight = scale_pos_weight
        self._best_iteration: int | None = None
        self._model = LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            scale_pos_weight=scale_pos_weight,
            monotone_constraints=None if monotone_constraints is None else list(monotone_constraints),
            n_jobs=_N_JOBS,
            random_state=random_state,
            deterministic=True,
            force_row_wise=True,
            verbose=_VERBOSE,
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Повертає очікуваний порядок і склад колонок матриці ознак."""
        return self._feature_names

    @property
    def categorical_features(self) -> tuple[str, ...]:
        """Повертає перелік колонок, позначених як категоріальні для бустингу."""
        return self._categorical_features

    @property
    def scale_pos_weight_(self) -> float | None:
        """Повертає фактично застосовану вагу позитивного класу або None."""
        return self._scale_pos_weight

    @property
    def best_iteration_(self) -> int | None:
        """Повертає кількість побудованих дерев за результатами early stopping або None."""
        return self._best_iteration

    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.int8] | None = None,
        *,
        dates: Sequence[date],
        eval_X: npt.NDArray[np.float64] | None = None,
        eval_y: npt.NDArray[np.int8] | None = None,
        eval_dates: Sequence[date] | None = None,
        early_stopping_rounds: int | None = None,
    ) -> Self:
        """Навчає бустинг на розмічених процедурах із валідацією меж застосовності за датами."""
        self._check_shape(X)
        if y is None:
            raise ScoringError("scoring: GBM навчається на зовнішній мітці, вибірка без міток неприйнятна")
        self._check_dates(dates, X.shape[0], part="навчальної")
        # Вага обчислюється виключно з міток навчальної вибірки
        if self._class_weight is ClassWeight.BALANCED:
            self._scale_pos_weight = balanced_scale_pos_weight(y)
            self._model.set_params(scale_pos_weight=self._scale_pos_weight)
        validation = (eval_X, eval_y, eval_dates, early_stopping_rounds)
        # Запобігає неповному заданню параметрів ранньої зупинки
        if any(part is not None for part in validation) and any(part is None for part in validation):
            raise ScoringError(
                "scoring: early stopping вимагає разом eval_X, eval_y, eval_dates і early_stopping_rounds"
            )
        if eval_X is None or eval_y is None or eval_dates is None or early_stopping_rounds is None:
            self._model.fit(X, y, categorical_feature=self._categorical_indices)
            return self
        if early_stopping_rounds <= 0:
            raise ScoringError(f"scoring: early_stopping_rounds має бути додатним, отримано {early_stopping_rounds}")
        self._check_shape(eval_X)
        self._check_dates(eval_dates, eval_X.shape[0], part="валідаційної")
        self._model.fit(
            X,
            y,
            eval_X=eval_X,
            eval_y=eval_y,
            eval_metric=_EVAL_METRIC,
            categorical_feature=self._categorical_indices,
            callbacks=[early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False)],
        )
        # Збереження найкращої ітерації для скорингу на оптимальному ансамблі дерев
        self._best_iteration = self._model.best_iteration_
        return self

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Обчислює ймовірність належності до класу порушення для переданої матриці ознак."""
        self._check_shape(X)
        proba: npt.NDArray[np.float64] = np.asarray(self._model.predict_proba(X), dtype=np.float64)
        return proba[:, _POSITIVE_CLASS_COLUMN]

    def _check_constraint_directions(
        self, indices: Sequence[int], names: tuple[str, ...], monotone_constraints: Sequence[int] | None
    ) -> None:
        """Перевіряє неприпустимість монотонних обмежень для категоріальних ознак."""
        if monotone_constraints is None:
            return
        constrained = [names[index] for index in indices if monotone_constraints[index] != 0]
        if constrained:
            raise ScoringError(f"scoring: категорійні ознаки не приймають напряму: {', '.join(constrained)}")

    def _check_dates(self, dates: Sequence[date], rows: int, *, part: str) -> None:
        """Перевіряє відповідність кількості дат кількості рядків та поріг вікна застосовності."""
        if len(dates) != rows:
            raise ScoringError(f"scoring: дат {len(dates)} на {rows} рядків {part} вибірки")
        early = sorted({d for d in dates if d < _TRAIN_WINDOW_FLOOR})
        if early:
            raise ScoringError(
                f"scoring: рядки {part} вибірки з датою до {_TRAIN_WINDOW_FLOOR.isoformat()}: "
                f"{', '.join(d.isoformat() for d in early)}"
            )

    def _check_shape(self, X: npt.NDArray[np.float64]) -> None:
        """Перевіряє розмірність матриці та відповідність кількості колонок зареєстрованим ознакам."""
        if X.ndim != _MATRIX_NDIM or X.shape[1] != len(self._feature_names):
            raise ScoringError(
                f"scoring: GBM очікує матрицю з {len(self._feature_names)} колонок, отримано форму {X.shape}"
            )
