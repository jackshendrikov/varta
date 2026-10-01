from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.services.analysis.scoring import _auc_roc, _average_precision

from ._constants import _LABEL_COLUMN, _MIN_SLICE_CLASS_ROWS, _MIN_SLICE_ROWS, _SLICE_INSUFFICIENT, _SLICE_PUBLISHED

__all__ = ["ErrorSlice", "TargetSlice", "_categorical_slices", "_target_sensitivity", "_violation_type_slices"]


@dataclass(slots=True, frozen=True)
class ErrorSlice:
    """Зберігає результати валідації та метрики якості окремого зрізу прогнозів."""

    dimension: str
    value: str
    n: int
    n_positive: int
    n_negative: int
    auc_roc: float | None
    average_precision: float | None
    status: str

    def as_dict(self) -> dict[str, Any]:
        """Конвертує метрики зрізу помилок у словник для JSON-звіту."""
        return {
            "dimension": self.dimension,
            "value": self.value,
            "n": self.n,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "positive_rate": self.n_positive / self.n if self.n else 0.0,
            "auc_roc": self.auc_roc,
            "average_precision": self.average_precision,
            "status": self.status,
        }


def _slice_metrics(
    dimension: str, value: str, labels: npt.NDArray[np.int8], scores: npt.NDArray[np.float64]
) -> ErrorSlice:
    """Обчислює метрики зрізу з перевіркою мінімального порогу спостережень."""
    n_positive = int(np.count_nonzero(labels == 1))
    n_negative = int(np.count_nonzero(labels == 0))
    supported = (
        len(labels) >= _MIN_SLICE_ROWS and n_positive >= _MIN_SLICE_CLASS_ROWS and n_negative >= _MIN_SLICE_CLASS_ROWS
    )
    return ErrorSlice(
        dimension=dimension,
        value=value,
        n=len(labels),
        n_positive=n_positive,
        n_negative=n_negative,
        auc_roc=_auc_roc(labels, scores) if supported else None,
        average_precision=_average_precision(labels, scores) if supported else None,
        status=_SLICE_PUBLISHED if supported else _SLICE_INSUFFICIENT,
    )


def _categorical_slices(frame: pl.DataFrame, dimension: str) -> list[ErrorSlice]:
    """Формує зрізи помилок за унікальними категоріальними значеннями колонки."""
    values = sorted({str(value) for value in frame.get_column(dimension).to_list()})
    slices: list[ErrorSlice] = []
    for value in values:
        subset = frame.filter(pl.col(dimension).cast(pl.String) == value)
        slices.append(
            _slice_metrics(
                dimension,
                value,
                subset.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8),
                subset.get_column("score").to_numpy().astype(np.float64),
            )
        )
    return slices


def _violation_type_slices(frame: pl.DataFrame) -> list[ErrorSlice]:
    """Формує зрізи метрик для кожного зареєстрованого типу порушення."""
    negatives = frame.filter(pl.col(_LABEL_COLUMN) == 0)
    positives = frame.filter(pl.col(_LABEL_COLUMN) == 1)
    codes = sorted({str(code) for row in positives.get_column("violation_types").to_list() for code in (row or [])})
    slices: list[ErrorSlice] = []
    for code in codes:
        subset = pl.concat([positives.filter(pl.col("violation_types").list.contains(code)), negatives])
        slices.append(
            _slice_metrics(
                "violation_type",
                code,
                subset.get_column(_LABEL_COLUMN).to_numpy().astype(np.int8),
                subset.get_column("score").to_numpy().astype(np.float64),
            )
        )
    return slices


@dataclass(slots=True, frozen=True)
class TargetSlice:
    """Зберігає метрики стійкості оцінок відносно альтернативного цільового таргету."""

    target: str
    n: int
    n_positive: int
    auc_roc: float | None
    average_precision: float | None
    status: str

    def as_dict(self) -> dict[str, Any]:
        """Конвертує показники чутливості до таргету у словник для JSON-звіту."""
        return {
            "target": self.target,
            "n": self.n,
            "n_positive": self.n_positive,
            "positive_rate": self.n_positive / self.n if self.n else 0.0,
            "auc_roc": self.auc_roc,
            "average_precision": self.average_precision,
            "status": self.status,
        }


def _target_sensitivity(frame: pl.DataFrame, targets: Sequence[str]) -> tuple[TargetSlice, ...]:
    """Оцінює розподіл якості прогнозів на множині альтернативних цільових міток."""
    available_columns = set(frame.columns)
    results: list[TargetSlice] = []

    for target in targets:
        if target not in available_columns:
            results.append(TargetSlice(target, 0, 0, None, None, _SLICE_INSUFFICIENT))
            continue

        subset = frame.filter(pl.col(target).is_not_null())
        labels = subset.get_column(target).to_numpy().astype(np.int8)
        scores = subset.get_column("score").to_numpy().astype(np.float64)
        n_positive = int(np.count_nonzero(labels == 1))
        n_negative = int(np.count_nonzero(labels == 0))
        supported = (
            subset.height >= _MIN_SLICE_ROWS
            and n_positive >= _MIN_SLICE_CLASS_ROWS
            and n_negative >= _MIN_SLICE_CLASS_ROWS
        )
        results.append(
            TargetSlice(
                target=target,
                n=subset.height,
                n_positive=n_positive,
                auc_roc=_auc_roc(labels, scores) if supported else None,
                average_precision=_average_precision(labels, scores) if supported else None,
                status=_SLICE_PUBLISHED if supported else _SLICE_INSUFFICIENT,
            )
        )
    return tuple(results)
