from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.constants import KOPIYKAS_PER_UAH
from varta.domain.enums import DisclosureRegime

_FLOOR_CATEGORY: Final = "all"
RESOLVABLE_CATEGORIES: Final = frozenset({"goods", "services", "works", "current_repair"})
_GENERAL_BUYER: Final = "general"
_DEFERRED: Final = DisclosureRegime.DEFERRED.value

# Вікно 01.01-27.02.2022 містить невизначений тип замовника (utility vs general)
TIER0_AMBIGUOUS_WINDOW: Final[tuple[date, date]] = (date(2022, 1, 1), date(2022, 2, 27))


@dataclass(slots=True, frozen=True)
class ThresholdRow:
    """Зберігає параметри нормативного порогу з довідника."""

    valid_from: date
    valid_to: date | None
    category: str
    buyer_kind: str
    threshold_uah: int
    obligation: str
    disclosure: str
    legal_source: str
    # Стаття лише описує джерело норми, тому не входить у порівняння й хеш рядка
    legal_article: str = field(default="", compare=False)


@dataclass(slots=True, frozen=True)
class Threshold:
    """Зберігає параметри застосовної вартісної смуги закупівлі."""

    amount_kop: int
    obligation: str
    valid_from: date
    valid_to: date | None
    legal_source: str
    disclosure: str


def decree1178_start(thresholds_path: Path) -> date:
    """Повертає дату набуття чинності постанови № 1178 із довідника порогів."""
    try:
        starts = (
            pl.read_csv(thresholds_path, schema_overrides={"valid_from": pl.Date})
            .filter(pl.col("legal_source").str.contains("1178"))
            .get_column("valid_from")
        )
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"thresholds.csv: не вдалося прочитати колонки valid_from/legal_source ({exc})") from exc

    earliest = starts.min()
    if not isinstance(earliest, date):
        raise SchemaError("thresholds.csv: немає жодного рядка постанови № 1178")
    return earliest


def _covers(row: ThresholdRow, on_date: date) -> bool:
    """Перевіряє чинність правила на вказану дату з урахуванням меж періоду."""
    return row.valid_from <= on_date and (row.valid_to is None or on_date <= row.valid_to)


class ThresholdResolver:
    """Визначає застосовні вартісні пороги та режими розкриття закупівель за довідником."""

    def __init__(self, rows: Sequence[ThresholdRow]) -> None:
        """Ініціалізує резолвер кортежем правил довідника порогів."""
        self._rows = tuple(rows)

    def salient_thresholds(self, on_date: date) -> tuple[int, ...]:
        """Повертає відсортований перелік чинних ненульових порогів у копійках для загальних замовників."""
        amounts = {
            row.threshold_uah * KOPIYKAS_PER_UAH
            for row in self._rows
            if row.buyer_kind == _GENERAL_BUYER and row.threshold_uah > 0 and _covers(row, on_date)
        }
        return tuple(sorted(amounts))

    def floor_disclosure(self, on_date: date) -> str | None:
        """Повертає режим розкриття базової смуги (all/general) на дату або None поза покриттям."""
        for row in self._rows:
            if row.category == _FLOOR_CATEGORY and row.buyer_kind == _GENERAL_BUYER and _covers(row, on_date):
                return row.disclosure
        return None

    def regime_boundaries(self) -> tuple[date, ...]:
        """Повертає хронологічний перелік дат зміни нормативних режимів, виключаючи початкову межу."""
        starts = sorted({row.valid_from for row in self._rows})
        return tuple(starts[1:])

    def band_disclosure(self, on_date: date, category: str, amount_kop: int) -> str | None:
        """Повертає режим розкриття відповідної вартісної смуги або None поза покриттям довідника."""
        self._validate(category, amount_kop)
        # Відкладений режим підлоги є пріоритетним над категорійними смугами
        if self.floor_disclosure(on_date) == _DEFERRED:
            return _DEFERRED
        winner = self._band_row(on_date, category, amount_kop)
        return None if winner is None else winner.disclosure

    def resolve(self, on_date: date, category: str, amount_kop: int) -> Threshold | None:
        """Визначає параметри застосовного порогу або повертає None у періоди неоднозначності правил."""
        self._validate(category, amount_kop)
        if TIER0_AMBIGUOUS_WINDOW[0] <= on_date <= TIER0_AMBIGUOUS_WINDOW[1]:
            return None

        winner = self._band_row(on_date, category, amount_kop)
        if winner is None:
            return None
        return Threshold(
            amount_kop=winner.threshold_uah * KOPIYKAS_PER_UAH,
            obligation=winner.obligation,
            valid_from=winner.valid_from,
            valid_to=winner.valid_to,
            legal_source=winner.legal_source,
            disclosure=winner.disclosure,
        )

    def _validate(self, category: str, amount_kop: int) -> None:
        """Перевіряє приналежність категорії до дозволеного переліку та невід'ємність суми."""
        if category not in RESOLVABLE_CATEGORIES:
            raise SchemaError(
                f"thresholds: невідома категорія '{category}' - очікується {sorted(RESOLVABLE_CATEGORIES)}"
            )
        if amount_kop < 0:
            raise SchemaError(f"thresholds: сума в копійках має бути невід'ємною, отримано {amount_kop}")

    def _band_row(self, on_date: date, category: str, amount_kop: int) -> ThresholdRow | None:
        """Знаходить рядок смуги з найвищим чинним порогом для переданої суми."""
        if not self._is_covered(on_date):
            return None

        # Категорійний рядок має пріоритет над підлогою 'all'
        acceptable = [
            row
            for row in self._rows
            if row.buyer_kind == _GENERAL_BUYER
            and row.category in (category, _FLOOR_CATEGORY)
            and _covers(row, on_date)
            and row.threshold_uah * KOPIYKAS_PER_UAH <= amount_kop
        ]
        if not acceptable:
            raise SchemaError(
                f"thresholds: на {on_date} немає застосовної смуги для суми {amount_kop} копійок - "
                "у довіднику немає підлоги all/general із нульовим порогом"
            )
        return max(acceptable, key=lambda row: (row.threshold_uah, row.category != _FLOOR_CATEGORY))

    def _is_covered(self, on_date: date) -> bool:
        """Перевіряє наявність суцільного покриття нормативними правилами all/general на дату."""
        return any(
            row.category == _FLOOR_CATEGORY and row.buyer_kind == _GENERAL_BUYER and _covers(row, on_date)
            for row in self._rows
        )
