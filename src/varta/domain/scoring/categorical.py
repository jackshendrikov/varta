from collections.abc import Mapping, Sequence, Set
from typing import Final

import numpy as np
import numpy.typing as npt

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, RESERVED_CATEGORY_CODES, CategoryState, FeatureDtype

_MATRIX_NDIM: Final = 2
_UNKNOWN_CODE: Final = RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN]
# Стани відсутності значення - самостійні категорії: у train фолду їх може не бути, змісту вони не втрачають.
_RESERVED_CODES: Final[frozenset[int]] = frozenset(RESERVED_CATEGORY_CODES.values())


def categorical_column_indices(feature_names: Sequence[str], categorical_features: Sequence[str]) -> tuple[int, ...]:
    """Позиції категорійних колонок у порядку feature_names; імена звіряються з матрицею і з реєстром ознак."""
    positions = {name: index for index, name in enumerate(feature_names)}
    missing = [name for name in categorical_features if name not in positions]
    if missing:
        raise ScoringError(f"scoring: категорійних ознак немає серед колонок матриці: {', '.join(missing)}")
    # Неперервну величину, оголошену категорійною, LightGBM розбив би на категорії-значення, тобто на шум.
    not_categorical = [
        name
        for name in categorical_features
        if name not in FEATURES or FEATURES[name].dtype is not FeatureDtype.CATEGORICAL
    ]
    if not_categorical:
        raise ScoringError(f"scoring: ознаки не категорійні за реєстром: {', '.join(not_categorical)}")
    return tuple(sorted(positions[name] for name in categorical_features))


def fold_seen_category_codes(
    X_train: npt.NDArray[np.float64], *, feature_names: Sequence[str], categorical_features: Sequence[str]
) -> dict[str, frozenset[int]]:
    """Множина кодів, наявних у train-матриці фолду, окремо по кожній категорійній колонці; NaN кодом не є."""
    names = tuple(feature_names)
    _check_shape(X_train, names)
    indices = categorical_column_indices(names, categorical_features)
    return {names[index]: frozenset(_column_codes(X_train[:, index], names[index]).tolist()) for index in indices}


def map_unseen_categories_to_unknown(
    X: npt.NDArray[np.float64], *, feature_names: Sequence[str], seen_codes: Mapping[str, Set[int]]
) -> npt.NDArray[np.float64]:
    """Копія матриці, у якій коди, не бачені в train фолду, зведені до UNKNOWN; NaN і зарезервовані стани лишаються.

    Глобальний словник підібраний на всьому development-вікні, тому сам по собі train-only для раннього
    фолду не є: код, уперше вжитий пізніше за його навчальне вікно, приніс би в оцінювання майбутнє.
    """
    names = tuple(feature_names)
    _check_shape(X, names)
    indices = categorical_column_indices(names, tuple(seen_codes))
    mapped = np.array(X, dtype=np.float64, copy=True)
    for index in indices:
        name = names[index]
        present = np.flatnonzero(~np.isnan(mapped[:, index]))
        codes = _column_codes(mapped[:, index], name)
        allowed = np.array(sorted(seen_codes[name] | _RESERVED_CODES), dtype=np.int64)
        mapped[present[~np.isin(codes, allowed)], index] = float(_UNKNOWN_CODE)
    return mapped


def _column_codes(column: npt.NDArray[np.float64], name: str) -> npt.NDArray[np.int64]:
    """Цілі коди колонки без пропусків; дробове, від'ємне чи нескінченне значення кодом категорії не буває."""
    values = column[~np.isnan(column)]
    invalid = ~np.isfinite(values) | (values < 0.0) | (values != np.floor(values))
    if bool(invalid.any()):
        raise ScoringError(
            f"scoring: категорійна колонка '{name}' містить значення, що не є кодом: {float(values[invalid][0])}"
        )
    return values.astype(np.int64)


def _check_shape(X: npt.NDArray[np.float64], names: tuple[str, ...]) -> None:
    """Зсув колонок зібрав би словник із чужої ознаки й не зламав би жодного прогону."""
    if X.ndim != _MATRIX_NDIM or X.shape[1] != len(names):
        raise ScoringError(f"scoring: очікувалася матриця з {len(names)} колонок, отримано форму {X.shape}")
