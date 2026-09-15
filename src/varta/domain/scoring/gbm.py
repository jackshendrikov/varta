from collections.abc import Mapping, Sequence
from datetime import date
from typing import Final, Self

import numpy as np
import numpy.typing as npt
from lightgbm import LGBMClassifier

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, LabelProvenance, feature_space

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


class GBMScorer:
    """Градієнтний бустинг на зовнішній мітці ДАСУ: бал процедури - ймовірність класу порушення.

    Гіперпараметри параметризовані (SCR-1c) з дефолтами, рівними константам модуля, тому підбір
    на крос-валідації живе в сервісному шарі, а не тут. scale_pos_weight (дисбаланс класів) і
    monotone_constraints (напрям ознаки з довідника ваг) - вбудований пріор, а не предмет підбору.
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
    ) -> None:
        names = tuple(feature_names)
        allowed = feature_space(LabelProvenance.EXTERNAL, registry=FEATURES)
        # Перевірка витоку - у конструкторі, а не у fit: недопустима ознака має зупинити модель до навчання.
        forbidden = [name for name in names if name not in set(allowed)]
        if forbidden:
            raise ScoringError(f"scoring: поза простором ознак зовнішньої мітки: {', '.join(forbidden)}")
        # Вектор обмежень позиційний: розбіжність довжин мовчазно зсунула б напрям усіх наступних ознак.
        if monotone_constraints is not None and len(monotone_constraints) != len(names):
            raise ScoringError(
                f"scoring: monotone_constraints на {len(monotone_constraints)} позицій при {len(names)} ознаках"
            )
        self._feature_names = names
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

    def fit(self, X: npt.NDArray[np.float64], y: npt.NDArray[np.int8] | None = None, *, dates: Sequence[date]) -> Self:
        """Навчання на промоніторених процедурах; dates потрібні, щоб звірити вибірку з вікном ADR-010."""
        self._check_shape(X)
        if y is None:
            raise ScoringError("scoring: GBM навчається на зовнішній мітці, вибірка без міток неприйнятна")
        if len(dates) != X.shape[0]:
            raise ScoringError(f"scoring: дат {len(dates)} на {X.shape[0]} рядків навчальної вибірки")
        # До 19.10.2022 правила оприлюднення змінювалися двічі, тож такий рядок навчив би модель артефакту закону.
        early = sorted({d for d in dates if d < _ADR_010_TRAIN_FLOOR})
        if early:
            raise ScoringError(
                f"scoring: рядки з датою до {_ADR_010_TRAIN_FLOOR.isoformat()}: "
                f"{', '.join(d.isoformat() for d in early)}"
            )
        self._model.fit(X, y)
        return self

    def score(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Ймовірність класу 1 (порушення): конвенція вищий бал - вищий ризик дотримана без інверсії."""
        self._check_shape(X)
        proba: npt.NDArray[np.float64] = np.asarray(self._model.predict_proba(X), dtype=np.float64)
        return proba[:, _POSITIVE_CLASS_COLUMN]

    def _check_shape(self, X: npt.NDArray[np.float64]) -> None:
        """Кількість колонок має збігатися з переліком ознак, інакше перевірка витоку нічого не означає."""
        if X.ndim != _MATRIX_NDIM or X.shape[1] != len(self._feature_names):
            raise ScoringError(
                f"scoring: GBM очікує матрицю з {len(self._feature_names)} колонок, отримано форму {X.shape}"
            )
