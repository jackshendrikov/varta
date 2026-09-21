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
# Дефолт LightGBM: без регуляризації. Ненульові значення приходять із підбору в сервісному шарі.
_REG_ALPHA: Final = 0.0
_REG_LAMBDA: Final = 0.0
# Одне ядро плюс deterministic: інакше той самий random_state дає різні дерева між прогонами.
_N_JOBS: Final = 1
_VERBOSE: Final = -1
_POSITIVE_CLASS_COLUMN: Final = 1
# ADR-010: до цієї дати вікно disclosure=deferred і немає порога 100 тис. - рядок раніший за неї
# навчив би модель законодавчого артефакту, а не поведінки. Константа домену, не параметр виклику:
# якщо межу можна передати ззовні, її можна й забути передати (SCR-1, рев'ю) - викликач, що обходить
# сервісний шар (нова CLI-команда, ноутбук, інтеграційний тест), тоді пройшов би без жодної перевірки.
_ADR_010_TRAIN_FLOOR: Final = date(2022, 10, 19)
# Ранжувальна метрика: поріг відбору топ-k не фіксований, тож logloss зупиняв би за калібруванням,
# а не за якістю впорядкування. first_metric_only відсікає дефолтний binary_logloss LightGBM.
_EVAL_METRIC: Final = "auc"

# Ті самі дефолти як дані: коли підбір гіперпараметрів пропущено, сервісний шар звітує саме ці
# значення як фактично використані у фінальному фіті (SCR-1c), а порожній словник у звіті не давав
# би відрізнити їх від дефолтів LightGBM. Звіряються з сигнатурою конструктора окремим тестом.
GBM_DEFAULT_PARAMS: Final[Mapping[str, float | int]] = {
    "n_estimators": _N_ESTIMATORS,
    "learning_rate": _LEARNING_RATE,
    "num_leaves": _NUM_LEAVES,
    "min_child_samples": _MIN_CHILD_SAMPLES,
    "reg_alpha": _REG_ALPHA,
    "reg_lambda": _REG_LAMBDA,
}


class ClassWeight(StrEnum):
    """Режим ваги класу: без ваги або відношення класів навчальної вибірки як scale_pos_weight."""

    NONE = "none"
    BALANCED = "balanced"


def balanced_scale_pos_weight(y: npt.NDArray[np.int8]) -> float:
    """Відношення негативних до позитивних міток; на однокласовій вибірці - нейтральна 1.0.

    Дисбаланс зовнішньої мітки інакше зміщує бустинг у бік більшості. Однокласову вибірку зупиняє
    fit моделі, тут вона лише не ділиться на нуль.
    """
    n_positive = int(np.count_nonzero(y == 1))
    n_negative = int(len(y) - n_positive)
    if n_positive == 0 or n_negative == 0:
        return 1.0
    return n_negative / n_positive


class GBMScorer:
    """Градієнтний бустинг на зовнішній мітці ДАСУ: бал процедури - ймовірність класу порушення.

    Гіперпараметри параметризовані (SCR-1c) з дефолтами, рівними константам модуля, тому підбір
    на крос-валідації живе в сервісному шарі, а не тут. scale_pos_weight (дисбаланс класів) і
    monotone_constraints (напрям ознаки з довідника ваг) - вбудований пріор, а не предмет підбору.

    categorical_features називає колонки, які LightGBM має ділити як множини кодів, а не за порогом:
    коди словника номінальні, числова відстань між ними змісту не має. class_weight=balanced - той
    самий scale_pos_weight, лише порахований із міток навчальної частини замість передання ззовні.
    """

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
        names = tuple(feature_names)
        allowed = feature_space(LabelProvenance.EXTERNAL, version=feature_set_version, registry=FEATURES)
        # Перевірка витоку - у конструкторі, а не у fit: недопустима ознака має зупинити модель до навчання.
        forbidden = [name for name in names if name not in set(allowed)]
        if forbidden:
            raise ScoringError(f"scoring: поза простором ознак зовнішньої мітки: {', '.join(forbidden)}")
        # Вектор обмежень позиційний: розбіжність довжин мовчазно зсунула б напрям усіх наступних ознак.
        if monotone_constraints is not None and len(monotone_constraints) != len(names):
            raise ScoringError(
                f"scoring: monotone_constraints на {len(monotone_constraints)} позицій при {len(names)} ознаках"
            )
        categorical = tuple(categorical_features)
        indices = categorical_column_indices(names, categorical)
        self._check_constraint_directions(indices, names, monotone_constraints)
        # Два джерела однієї величини дали б розбіжність між звітованою вагою і застосованою.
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
        """Порядок ознак, у якому очікуються колонки матриці."""
        return self._feature_names

    @property
    def categorical_features(self) -> tuple[str, ...]:
        """Колонки, подані в LightGBM як категорійні; перелік іде у звіт прогону."""
        return self._categorical_features

    @property
    def scale_pos_weight_(self) -> float | None:
        """Вага позитивного класу, фактично застосована у фіті; None - вибірка зважена не була."""
        return self._scale_pos_weight

    @property
    def best_iteration_(self) -> int | None:
        """Фактична кількість дерев після зупинки; None - коли early stopping не вмикали."""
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
        """Навчання на промоніторених процедурах; dates потрібні, щоб звірити вибірку з вікном ADR-010.

        Валідаційний набір (inner forward-фолд, SCR-1e) вирішує лише момент зупинки: у градієнт він не
        входить, а scale_pos_weight і monotone_constraints лишаються пріорами конструктора.
        """
        self._check_shape(X)
        if y is None:
            raise ScoringError("scoring: GBM навчається на зовнішній мітці, вибірка без міток неприйнятна")
        self._check_dates(dates, X.shape[0], part="навчальної")
        # Вага рахується з міток навчальної частини: валідаційна має іншу частку класів і сюди не входить.
        if self._class_weight is ClassWeight.BALANCED:
            self._scale_pos_weight = balanced_scale_pos_weight(y)
            self._model.set_params(scale_pos_weight=self._scale_pos_weight)
        validation = (eval_X, eval_y, eval_dates, early_stopping_rounds)
        # Часткова конфігурація зупинки мовчки навчила б модель на всіх n_estimators деревах.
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
        # LightGBM обрізає бустер до best_iteration, тож score() рахується саме на цих деревах.
        self._best_iteration = self._model.best_iteration_
        return self

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Ймовірність класу 1 (порушення): конвенція вищий бал - вищий ризик дотримана без інверсії."""
        self._check_shape(X)
        proba: npt.NDArray[np.float64] = np.asarray(self._model.predict_proba(X), dtype=np.float64)
        return proba[:, _POSITIVE_CLASS_COLUMN]

    def _check_constraint_directions(
        self, indices: Sequence[int], names: tuple[str, ...], monotone_constraints: Sequence[int] | None
    ) -> None:
        """Напрям для коду словника змісту не має: LightGBM на такій парі падає вже під час навчання."""
        if monotone_constraints is None:
            return
        constrained = [names[index] for index in indices if monotone_constraints[index] != 0]
        if constrained:
            raise ScoringError(f"scoring: категорійні ознаки не приймають напряму: {', '.join(constrained)}")

    def _check_dates(self, dates: Sequence[date], rows: int, *, part: str) -> None:
        """До 19.10.2022 правила оприлюднення змінювалися двічі: такий рядок дає модель артефакту закону."""
        if len(dates) != rows:
            raise ScoringError(f"scoring: дат {len(dates)} на {rows} рядків {part} вибірки")
        early = sorted({d for d in dates if d < _ADR_010_TRAIN_FLOOR})
        if early:
            raise ScoringError(
                f"scoring: рядки {part} вибірки з датою до {_ADR_010_TRAIN_FLOOR.isoformat()}: "
                f"{', '.join(d.isoformat() for d in early)}"
            )

    def _check_shape(self, X: npt.NDArray[np.float64]) -> None:
        """Кількість колонок має збігатися з переліком ознак, інакше перевірка витоку нічого не означає."""
        if X.ndim != _MATRIX_NDIM or X.shape[1] != len(self._feature_names):
            raise ScoringError(
                f"scoring: GBM очікує матрицю з {len(self._feature_names)} колонок, отримано форму {X.shape}"
            )
