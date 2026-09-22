from collections.abc import Mapping, Sequence
from typing import Final, Self

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression

from varta.core.exceptions import ScoringError

_MATRIX_NDIM: Final = 2
# Дефолтних 100 ітерацій lbfgs не вистачає навіть на скейлених ознаках: на реальній матриці з
# прапорцями пропуску класи місцями розділяються повністю, і коефіцієнти зростають повільно
# (ConvergenceWarning на 1000 ітерацій, прогін порівняння кандидатів). Недонавчений індекс занизив би comparator,
# тому ліміт узятий із запасом; ціна - частки секунди на фіт.
_MAX_ITER: Final = 5000
_SOLVER: Final = "lbfgs"
# scikit-learn 1.9 задає штраф через l1_ratio; 0.0 - чистий L2, а застаріле penalty="l2" вже попереджає.
_L1_RATIO: Final = 0.0
_BALANCED: Final = "balanced"
_POSITIVE_CLASS_COLUMN: Final = 1


class LearnedAdditiveIndexScorer:
    """Логістична регресія з L2 як адитивний індекс, коефіцієнти якого підібрані, а не призначені експертом.

    Comparator до експертного зваженого індексу: та сама адитивна форма, але ваги оцінюються з міток.
    Знакових обмежень немає, тому коефіцієнт може вийти протилежним до очікуваного напряму - причинного
    змісту він не має. Вхід очікується вже скейленим і без пропусків: нормалізація й імпутація живуть у
    сервісному шарі разом зі скейлером навчального вікна, а не всередині моделі.
    """

    def __init__(self, feature_names: Sequence[str], *, c: float, balanced: bool = False) -> None:
        if c <= 0.0:
            raise ScoringError(f"scoring: сила регуляризації C має бути додатною, отримано {c}")
        self._feature_names = tuple(feature_names)
        self._c = c
        self._model = LogisticRegression(
            l1_ratio=_L1_RATIO, C=c, solver=_SOLVER, max_iter=_MAX_ITER, class_weight=_BALANCED if balanced else None
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Порядок ознак, у якому очікуються колонки матриці."""
        return self._feature_names

    @property
    def c_(self) -> float:
        """Фактична сила регуляризації, з якою навчено модель; іде у звіт прогону."""
        return self._c

    @property
    def n_iter_(self) -> int:
        """Фактична кількість ітерацій оптимізатора; доступна після fit."""
        return int(self._model.n_iter_[0])

    @property
    def converged_(self) -> bool:
        """Чи завершив оптимізатор роботу раніше за жорсткий ліміт ітерацій."""
        return self.n_iter_ < _MAX_ITER

    @property
    def coefficients_(self) -> Mapping[str, float]:
        """Коефіцієнти за іменами ознак; причинного змісту не мають і читаються лише як ваги індексу."""
        return dict(zip(self._feature_names, self._model.coef_[0].tolist(), strict=True))

    @property
    def intercept_(self) -> float:
        """Вільний член; у розкладці бала це base_value - внесок, не приписаний жодній ознаці."""
        return float(self._model.intercept_[0])

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.int8] | None = None) -> Self:
        """Навчання на зовнішній мітці; матриця має бути вже нормалізованою й без пропусків."""
        self._check_matrix(X)
        if y is None:
            raise ScoringError("scoring: адитивний індекс навчається на мітках, вибірка без міток неприйнятна")
        self._model.fit(X, y)
        return self

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Ймовірність класу 1: конвенція вищий бал - вищий ризик дотримана без інверсії."""
        self._check_matrix(X)
        proba: npt.NDArray[np.float64] = np.asarray(self._model.predict_proba(X), dtype=np.float64)
        return proba[:, _POSITIVE_CLASS_COLUMN]

    def raw_score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Бал до посилання (log-odds): саме в цій шкалі розкладка адитивна, а не в шкалі ймовірності.

        Делегування в decision_function, а не власна сума intercept + coef·x: сума тих самих доданків
        у власному порядку дає інший результат у float64, і розкладка розійшлася б із score() в
        останніх знаках - саме там, де інваріант base + Σcontributions == raw_score і перевіряється.
        """
        self._check_matrix(X)
        return np.asarray(self._model.decision_function(X), dtype=np.float64)

    def _check_matrix(self, X: npt.NDArray[np.float64]) -> None:
        """Форма й заповненість: NaN у лінійній моделі дав би NaN на всіх коефіцієнтах одразу."""
        if X.ndim != _MATRIX_NDIM or X.shape[1] != len(self._feature_names):
            raise ScoringError(
                f"scoring: адитивний індекс очікує матрицю з {len(self._feature_names)} колонок, "
                f"отримано форму {X.shape}"
            )
        if not bool(np.isfinite(X).all()):
            raise ScoringError("scoring: адитивний індекс не приймає пропуск - імпутація належить сервісному шару")
