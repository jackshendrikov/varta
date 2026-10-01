from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from varta.services.analysis.injection._constants import (
    _CARRIER_NOTE,
    _CPV_NOTE,
    _DETECTION_NOTE,
    _DISCLOSURE_NOTE,
    _ITEMS_SOURCE,
    _MANDATORY,
    _MEDIAN_NOTE,
    MAD_SCALE,
    MAX_GAP_DAYS,
    MIN_GROUP_ITEMS,
    OVERSHOOT_PCT,
    PRICE_MARKUPS_PCT,
    Z_MAD_LIMIT,
)
from varta.services.analysis.injection._math import _log_shift, detectable_dispersion, robust_center


@dataclass(slots=True, frozen=True)
class PriceGroup:
    """Зберігає параметри вибірки одиничних цін групи CPV5."""

    cpv5: str
    log_prices: tuple[float, ...]
    median_kop: int
    dispersion: float


@dataclass(slots=True, frozen=True)
class PricePool:
    """Зберігає сукупність придатних цінових груп та агреговані лічильники обробки."""

    groups: tuple[PriceGroup, ...]
    items_total: int
    items_with_unit_price: int
    groups_total: int
    groups_zero_dispersion: int

    @property
    def median_dispersion(self) -> float:
        """Повертає медіанне значення абсолютного відхилення (MAD) серед усіх придатних груп."""
        return robust_center([group.dispersion for group in self.groups])

    def as_dict(self) -> dict[str, Any]:
        """Конвертує стан пулу цін у словник метрик."""
        max_markup = max(PRICE_MARKUPS_PCT)
        threshold_dispersion = detectable_dispersion(max_markup)
        detectable_count = sum(1 for group in self.groups if group.dispersion < threshold_dispersion)

        return {
            "source": _ITEMS_SOURCE,
            "items_total": self.items_total,
            "items_with_unit_price": self.items_with_unit_price,
            "groups_total": self.groups_total,
            "groups_eligible": len(self.groups),
            "groups_zero_dispersion": self.groups_zero_dispersion,
            "min_group_items": MIN_GROUP_ITEMS,
            "median_group_dispersion": self.median_dispersion,
            "max_markup_pct": max_markup,
            "max_markup_log_shift": _log_shift(max_markup),
            "detectable_dispersion_at_max_markup": threshold_dispersion,
            "groups_detectable_at_max_markup": detectable_count,
            "median_note": _MEDIAN_NOTE,
        }


@dataclass(slots=True, frozen=True)
class ThresholdRecall:
    """Зберігає статистику повноти виявлення індикаторів для конкретного порога."""

    threshold_kop: int
    n_cases: int
    detected: int

    @property
    def recall(self) -> float:
        """Повертає частку виявлених випадків або 0.0 за відсутності спостережень."""
        return self.detected / self.n_cases if self.n_cases else 0.0

    def as_dict(self) -> dict[str, Any]:
        """Конвертує метрики виявлення для порога у словник."""
        return {
            "threshold_kop": self.threshold_kop,
            "n_cases": self.n_cases,
            "detected": self.detected,
            "recall": self.recall,
        }


@dataclass(slots=True, frozen=True)
class RecallPoint:
    """Зберігає результати вимірювання повноти на рівні інтенсивності за різними seed."""

    intensity: float
    n_cases: int
    detected_by_seed: tuple[int, ...]
    by_threshold: tuple[ThresholdRecall, ...] = ()

    @property
    def recall_by_seed(self) -> tuple[float, ...]:
        """Обчислює частку виявлення для кожного згенерованого зерна (seed)."""
        if not self.n_cases:
            return ()
        return tuple(detected / self.n_cases for detected in self.detected_by_seed)

    @property
    def recall_mean(self) -> float:
        """Обчислює середнє арифметичне значення повноти виявлення за всіма прогонами."""
        values = self.recall_by_seed
        return sum(values) / len(values) if values else 0.0

    @property
    def recall_std(self) -> float:
        """Обчислює стандартне відхилення повноти виявлення за всіма прогонами."""
        values = self.recall_by_seed
        if not values:
            return 0.0
        return float(np.std(np.asarray(values, dtype=np.float64)))

    def as_dict(self) -> dict[str, Any]:
        """Конвертує точку вимірювання повноти у словник метрик."""
        recalls = self.recall_by_seed
        return {
            "intensity": self.intensity,
            "n_cases": self.n_cases,
            "detected_by_seed": list(self.detected_by_seed),
            "recall_by_seed": list(recalls),
            "recall_mean": self.recall_mean,
            "recall_std": self.recall_std,
            "recall_min": min(recalls, default=0.0),
            "recall_max": max(recalls, default=0.0),
            "by_threshold": [item.as_dict() for item in self.by_threshold],
        }


@dataclass(slots=True, frozen=True)
class PatternCurve:
    """Зберігає результати емпіричної кривої виявлення для одного патерну."""

    pattern: str
    intensity_unit: str
    detector: str
    note: str
    points: tuple[RecallPoint, ...]

    def as_dict(self) -> dict[str, Any]:
        """Конвертує структуру кривої виявлення у словник метрик."""
        return {
            "pattern": self.pattern,
            "intensity_unit": self.intensity_unit,
            "detector": self.detector,
            "note": self.note,
            "points": [point.as_dict() for point in self.points],
        }


@dataclass(slots=True, frozen=True)
class InjectionArtifact:
    """Зберігає комплексні результати тестування індикаторів на синтетичних даних."""

    carrier_source: str
    carrier_rows: int
    window: tuple[date, date]
    cases_per_level: int
    seeds: tuple[int, ...]
    pool: PricePool
    curves: tuple[PatternCurve, ...]

    @property
    def total_cases(self) -> int:
        """Обчислює загальну кількість синтетичних випадків, згенерованих під час експерименту."""
        levels = sum(len(curve.points) for curve in self.curves)
        return levels * self.cases_per_level * len(self.seeds)

    def as_metrics(self) -> dict[str, Any]:
        """Формує підсумковий словник метрик етапу симуляції."""
        return {
            "carrier": {
                "source": self.carrier_source,
                "rows": self.carrier_rows,
                "window": [self.window[0].isoformat(), self.window[1].isoformat()],
                "note": _CARRIER_NOTE,
            },
            "design": {
                "cases_per_level": self.cases_per_level,
                "seeds": list(self.seeds),
                "total_cases": self.total_cases,
                "max_gap_days": MAX_GAP_DAYS,
                "overshoot_pct": [OVERSHOOT_PCT[0], OVERSHOOT_PCT[1] - 1],
                "z_mad_limit": Z_MAD_LIMIT,
                "mad_scale": MAD_SCALE,
                "disclosure": _MANDATORY,
                "disclosure_note": _DISCLOSURE_NOTE,
                "cpv_note": _CPV_NOTE,
                "detection_note": _DETECTION_NOTE,
            },
            "price_pool": self.pool.as_dict(),
            "patterns": [curve.as_dict() for curve in self.curves],
        }
