from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import ScoringError
from varta.domain.enums import DisclosureRegime
from varta.domain.features import (
    FEATURES,
    FIRST_FITTED_CATEGORY_CODE,
    RESERVED_CATEGORY_CODES,
    CategoryState,
    FeatureDtype,
    RobustScalerParams,
)
from varta.domain.scoring.artifact import category_column_name
from varta.domain.scoring.support import (
    SUPPORT_MODEL_FEATURES,
    ModelSupport,
    support_design_columns,
    support_exclusion,
    winsorized_log_amount,
)
from varta.services.analysis.scoring import _fit_block_scaler, _impute_and_scale

__all__ = [
    "AMOUNT_FEATURE",
    "CURRENCY_COLUMN",
    "DISCLOSURE_COLUMN",
    "UNBOUNDED_SUPPORT",
    "VALUE_COLUMN",
    "SupportPreprocessor",
    "bounds_values",
    "fit_support_preprocessor",
    "in_support_expr",
    "in_support_mask",
    "support_bounds",
]

VALUE_COLUMN: Final[str] = "tender_value_kop"
CURRENCY_COLUMN: Final[str] = "currency"
DISCLOSURE_COLUMN: Final[str] = "disclosure"
AMOUNT_FEATURE: Final[str] = "log_amount"
_UAH: Final[str] = "UAH"
_INT64_MAX: Final[int] = 2**63 - 1
# Відрізок на всю невід'ємну вісь: доменний предикат без меж відбирає рядки, з яких рахуються самі межі
UNBOUNDED_SUPPORT: Final[ModelSupport] = ModelSupport(min_value_kop=0, max_value_kop=_INT64_MAX)
_UNKNOWN_CODE: Final[int] = RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN]
_RESERVED_CODES: Final[frozenset[int]] = frozenset(RESERVED_CATEGORY_CODES.values())
_SUPPORT_CATEGORICAL: Final[tuple[str, ...]] = tuple(
    name for name in SUPPORT_MODEL_FEATURES if FEATURES[name].dtype is FeatureDtype.CATEGORICAL
)
_SUPPORT_NUMERIC: Final[tuple[str, ...]] = tuple(
    name for name in SUPPORT_MODEL_FEATURES if name not in frozenset(_SUPPORT_CATEGORICAL)
)
_SUPPORT_ORDER: Final[Mapping[str, int]] = {name: index for index, name in enumerate(SUPPORT_MODEL_FEATURES)}


def _lower_index(n_values: int, quantile: Fraction) -> int:
    """Повертає індекс порядкової статистики floor(q*(n-1)) точною цілою арифметикою."""
    return (quantile.numerator * (n_values - 1)) // quantile.denominator


def support_bounds(values_kop: Sequence[int], *, lower: Fraction, upper: Fraction) -> ModelSupport:
    """Обчислює межі підтримки як квантилі без інтерполяції: межа завжди є наявною сумою навчальних даних."""
    if not values_kop:
        raise ScoringError("support: навчальна частина не має жодної суми, з якої можна взяти межі підтримки")
    ordered = sorted(int(value) for value in values_kop)
    return ModelSupport(
        min_value_kop=ordered[_lower_index(len(ordered), lower)],
        max_value_kop=ordered[_lower_index(len(ordered), upper)],
    )


def in_support_mask(frame: pl.DataFrame, support: ModelSupport) -> pl.Series:
    """Позначає рядки в області підтримки доменним предикатом; від'ємна сума лишається помилкою схеми."""
    flags = [
        support_exclusion(value, currency, disclosure, support) is None
        for value, currency, disclosure in zip(
            frame.get_column(VALUE_COLUMN).to_list(),
            frame.get_column(CURRENCY_COLUMN).to_list(),
            frame.get_column(DISCLOSURE_COLUMN).to_list(),
            strict=True,
        )
    ]
    return pl.Series("in_support", flags, dtype=pl.Boolean)


def bounds_values(frame: pl.DataFrame) -> list[int]:
    """Відбирає суми, з яких рахуються межі: обов'язкове розкриття й гривнева невід'ємна сума."""
    eligible = frame.filter(in_support_mask(frame, UNBOUNDED_SUPPORT))
    return [int(value) for value in eligible.get_column(VALUE_COLUMN).to_list()]


def in_support_expr(support: ModelSupport) -> pl.Expr:
    """Векторний еквівалент доменного предиката підтримки для лінивих сканів великої сукупності."""
    value = pl.col(VALUE_COLUMN)
    return (
        (
            (pl.col(DISCLOSURE_COLUMN) == DisclosureRegime.MANDATORY.value)
            & (pl.col(CURRENCY_COLUMN) == _UAH)
            & value.is_not_null()
            & (value >= support.min_value_kop)
            & (value <= support.max_value_kop)
        )
        .fill_null(value=False)
        .alias("in_support")
    )


def _ordered(names: Sequence[str]) -> tuple[str, ...]:
    """Впорядковує ознаки за доменною специфікацією й відхиляє все, чого в ній немає."""
    outside = [name for name in names if name not in _SUPPORT_ORDER]
    if outside:
        raise ScoringError(f"support: ознаки поза специфікацією області підтримки: {', '.join(outside)}")
    return tuple(sorted(dict.fromkeys(names), key=_SUPPORT_ORDER.__getitem__))


def _with_winsorized_amount(frame: pl.DataFrame, support: ModelSupport) -> pl.DataFrame:
    """Замінює log_amount значенням від суми, обрізаної до меж підтримки."""
    amounts = [
        winsorized_log_amount(value, currency, support)
        for value, currency in zip(
            frame.get_column(VALUE_COLUMN).to_list(), frame.get_column(CURRENCY_COLUMN).to_list(), strict=True
        )
    ]
    return frame.with_columns(pl.Series(AMOUNT_FEATURE, amounts, dtype=pl.Float64))


@dataclass(slots=True, frozen=True)
class SupportPreprocessor:
    """Препроцесор області підтримки: масштаб і рівні категорій лише з навчальної частини, без прапорців пропуску."""

    feature_names: tuple[str, ...]
    numeric_feature_names: tuple[str, ...]
    categorical_feature_names: tuple[str, ...]
    category_levels: Mapping[str, tuple[int, ...]]
    scaler: RobustScalerParams
    support: ModelSupport

    @property
    def output_feature_names(self) -> tuple[str, ...]:
        """Колонки матриці в розкладці доменної специфікації, обмежені ознаками кандидата."""
        levels = {name: self.category_levels.get(name, ()) for name in _SUPPORT_CATEGORICAL}
        numeric = frozenset(self.numeric_feature_names)
        shared = frozenset(_SUPPORT_NUMERIC)
        return tuple(column for column in support_design_columns(levels) if column in numeric or column not in shared)

    def encode_categories(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Зводить коди, не бачені на навчанні, і пропуски до UNKNOWN; службові коди лишаються собою."""
        reserved = sorted(_RESERVED_CODES)
        return frame.select(
            pl.when(pl.col(name).cast(pl.Int64).is_in([*self.category_levels[name], *reserved]))
            .then(pl.col(name).cast(pl.Int64))
            .otherwise(pl.lit(_UNKNOWN_CODE, dtype=pl.Int64))
            .alias(name)
            for name in self.categorical_feature_names
        )

    def transform(self, frame: pl.DataFrame) -> npt.NDArray[np.float64]:
        """Перетворює рядки на матрицю моделі; невідомі й службові рівні дають нулі в усьому блоці категорії."""
        parts: list[npt.NDArray[np.float64]] = []
        if self.numeric_feature_names:
            prepared = (
                _with_winsorized_amount(frame, self.support) if AMOUNT_FEATURE in self.numeric_feature_names else frame
            )
            parts.append(_impute_and_scale(prepared, self.numeric_feature_names, self.scaler))
        if self.categorical_feature_names:
            codes = self.encode_categories(frame)
            one_hot = codes.select(
                (pl.col(name) == code).cast(pl.Float64).alias(category_column_name(name, code))
                for name in self.categorical_feature_names
                for code in self.category_levels[name]
            )
            if one_hot.width:
                parts.append(one_hot.to_numpy())
        if not parts:
            return np.zeros((frame.height, 0), dtype=np.float64)
        return np.hstack(parts)


def _fitted_levels(train: pl.DataFrame, name: str) -> tuple[int, ...]:
    """Рівні категорії, бачені в навчальній частині, без службових кодів."""
    seen = train.get_column(name).drop_nulls().cast(pl.Int64).unique().to_list()
    return tuple(sorted(int(code) for code in seen if int(code) >= FIRST_FITTED_CATEGORY_CODE))


def fit_support_preprocessor(
    train: pl.DataFrame, feature_names: Sequence[str], *, support: ModelSupport, block_id: str
) -> SupportPreprocessor:
    """Навчає препроцесор: robust-масштаб (медіана/IQR) і словник категорій лише на навчальній частині."""
    names = _ordered(feature_names)
    categorical = tuple(name for name in names if FEATURES[name].dtype is FeatureDtype.CATEGORICAL)
    numeric = tuple(name for name in names if name not in frozenset(categorical))
    prepared = _with_winsorized_amount(train, support) if AMOUNT_FEATURE in numeric else train
    scaler = _fit_block_scaler(prepared, numeric, block_id=f"support_{block_id}")
    levels = {name: _fitted_levels(train, name) for name in categorical}
    return SupportPreprocessor(
        feature_names=names,
        numeric_feature_names=numeric,
        categorical_feature_names=categorical,
        category_levels=levels,
        scaler=scaler,
        support=support,
    )
