from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from varta.core.exceptions import SchemaError

_REFERENCE: Final = "data/external/procurement_segments.csv"


class Segment(StrEnum):
    """Класифікує процедури за рівнем конкурентності та застосовності для аналізу."""

    A = "A"
    B = "B"
    C = "C"
    X = "X"


@dataclass(slots=True, frozen=True)
class SegmentMap:
    """Зіставляє тип процедури закупівлі з відповідним сегментом аналізу."""

    mapping: Mapping[str, Segment]

    def of(self, method_type: str) -> Segment:
        """Повертає сегмент за типом процедури або підіймає SchemaError для невідомого типу."""
        try:
            return self.mapping[method_type]
        except KeyError:
            raise SchemaError(_unknown_message([method_type])) from None

    def classify_all(self, method_types: Iterable[str]) -> tuple[Segment, ...]:
        """Класифікує послідовність типів процедур або підіймає SchemaError з усіма невідомими типами."""
        values = tuple(method_types)
        # Використовує різницю множин для швидкої однопрохідної перевірки невідомих типів
        unknown_set = set(values) - self.mapping.keys()
        if unknown_set:
            raise SchemaError(_unknown_message(sorted(unknown_set)))
        return tuple(self.mapping[value] for value in values)


def _unknown_message(values: Sequence[str]) -> str:
    """Формує повідомлення про помилку з повним переліком відсутніх у довіднику типів."""
    return f"segments: типи процедур поза довідником {_REFERENCE} - {', '.join(values)}; перелік закритий"
