from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from varta.core.exceptions import SchemaError

_REFERENCE: Final = "data/external/procurement_segments.csv"


class Segment(StrEnum):
    """Сегмент процедури за формальним типом: A неконкурентні, B спрощені, C конкурентні, X поза аналізом."""

    A = "A"
    B = "B"
    C = "C"
    X = "X"


@dataclass(slots=True, frozen=True)
class SegmentMap:
    """Закрита відповідність procurementMethodType сегменту; таблиця приходить із довідника, не з коду."""

    mapping: Mapping[str, Segment]

    def of(self, method_type: str) -> Segment:
        """Сегмент одного типу процедури; тип поза довідником - помилка схеми, а не «інше»."""
        segment = self.mapping.get(method_type)
        if segment is None:
            raise SchemaError(_unknown_message([method_type]))
        return segment

    def classify_all(self, method_types: Iterable[str]) -> tuple[Segment, ...]:
        """Сегменти всієї послідовності; незнані типи збираються в один виняток, а не в перший-ліпший."""
        values = list(method_types)
        unknown = sorted({value for value in values if value not in self.mapping})
        if unknown:
            raise SchemaError(_unknown_message(unknown))
        return tuple(self.mapping[value] for value in values)


def _unknown_message(values: Sequence[str]) -> str:
    """Повідомлення про типи поза довідником із повним переліком значень."""
    listed = ", ".join(values)
    return f"segments: типи процедур поза довідником {_REFERENCE} - {listed}; перелік закритий"
