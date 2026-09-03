from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Final

from varta.core.exceptions import SchemaError

_FLOOR_CATEGORY: Final = "all"
_RESOLVABLE_CATEGORIES: Final = frozenset({"goods", "services", "works", "current_repair"})
_GENERAL_BUYER: Final = "general"
_KOPIYKY_PER_UAH: Final = 100

# Вікно 01.01-27.02.2022: у довіднику є рядки buyer_kind=utility з іншим ладдером порогів,
# а тип замовника в датасеті не визначений. resolve() у цьому вікні свідомо
# повертає None, щоб не застосувати загальні пороги там, де могли діяти utility.
TIER0_AMBIGUOUS_WINDOW: Final[tuple[date, date]] = (date(2022, 1, 1), date(2022, 2, 27))


@dataclass(slots=True, frozen=True)
class ThresholdRow:
    """Рядок довідника thresholds.csv у форматі, придатному для резолвера."""

    valid_from: date
    valid_to: date | None
    category: str
    buyer_kind: str
    threshold_uah: int
    obligation: str
    disclosure: str
    legal_source: str


@dataclass(slots=True, frozen=True)
class Threshold:
    """Смуга, у яку потрапила сума: поріг у копійках, обов'язок і режим розкриття."""

    amount_kop: int
    obligation: str
    valid_from: date
    valid_to: date | None
    legal_source: str
    disclosure: str


def _covers(row: ThresholdRow, on_date: date) -> bool:
    """Перевіряє, чи дата входить у період дії рядка (межі включно)."""
    return row.valid_from <= on_date and (row.valid_to is None or on_date <= row.valid_to)


class ThresholdResolver:
    """Визначає вартісний поріг за датою, категорією і сумою над довідником thresholds.csv."""

    def __init__(self, rows: Sequence[ThresholdRow]) -> None:
        self._rows = tuple(rows)

    def salient_thresholds(self, on_date: date) -> tuple[int, ...]:
        """Усі чинні на дату пороги (general, > 0) у копійках, за зростанням."""
        amounts = {
            row.threshold_uah * _KOPIYKY_PER_UAH
            for row in self._rows
            if row.buyer_kind == _GENERAL_BUYER and row.threshold_uah > 0 and _covers(row, on_date)
        }
        return tuple(sorted(amounts))

    def floor_disclosure(self, on_date: date) -> str | None:
        """Режим розкриття смуги-підлоги (all/general) на дату; None поза покриттям довідника."""
        for row in self._rows:
            if row.category == _FLOOR_CATEGORY and row.buyer_kind == _GENERAL_BUYER and _covers(row, on_date):
                return row.disclosure
        return None

    def resolve(self, on_date: date, category: str, amount_kop: int) -> Threshold | None:
        """Повертає смугу для суми або None, якщо поріг незастосовний до цієї дати."""
        if category not in _RESOLVABLE_CATEGORIES:
            raise SchemaError(
                f"thresholds: невідома категорія '{category}' - очікується {sorted(_RESOLVABLE_CATEGORIES)}"
            )
        if amount_kop < 0:
            raise SchemaError(f"thresholds: сума в копійках має бути невід'ємною, отримано {amount_kop}")

        if not self._is_covered(on_date):
            return None
        if TIER0_AMBIGUOUS_WINDOW[0] <= on_date <= TIER0_AMBIGUOUS_WINDOW[1]:
            return None

        # Конкретна категорія перекриває "all"; якщо категорійних рядків немає
        # (напр. current_repair до 19.10.2022), лишається підлога "all".
        acceptable = [
            row
            for row in self._rows
            if row.buyer_kind == _GENERAL_BUYER
            and row.category in (category, _FLOOR_CATEGORY)
            and _covers(row, on_date)
            and row.threshold_uah * _KOPIYKY_PER_UAH <= amount_kop
        ]
        if not acceptable:
            # Підлога all/general має бути чинною завжди в межах покриття;
            # її відсутність тут - дефект довідника, а не відсутність смуги.
            raise SchemaError(
                f"thresholds: на {on_date} немає застосовної смуги для суми {amount_kop} копійок - "
                "у довіднику немає підлоги all/general із нульовим порогом"
            )

        winner = max(acceptable, key=lambda row: (row.threshold_uah, row.category != _FLOOR_CATEGORY))
        return Threshold(
            amount_kop=winner.threshold_uah * _KOPIYKY_PER_UAH,
            obligation=winner.obligation,
            valid_from=winner.valid_from,
            valid_to=winner.valid_to,
            legal_source=winner.legal_source,
            disclosure=winner.disclosure,
        )

    def _is_covered(self, on_date: date) -> bool:
        """Покриття задають рядки all/general; валідатор довідника гарантує їх суцільність."""
        return any(
            row.category == _FLOOR_CATEGORY and row.buyer_kind == _GENERAL_BUYER and _covers(row, on_date)
            for row in self._rows
        )
