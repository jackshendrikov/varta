from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ._config import SelectionRule

__all__ = ["CandidateEvidence", "SelectionStatus", "SupportSelection", "select_support_candidate"]

SelectionStatus = Literal["selected", "no_candidate", "tie_unresolved"]


@dataclass(slots=True, frozen=True)
class CandidateEvidence:
    """Докази кандидата для правила вибору: кількість ознак, AUC і нижня межа ДІ ΔAUC на кожному фолді."""

    name: str
    n_features: int
    auc_by_fold: Mapping[str, float | None]
    delta_lower_by_fold: Mapping[str, float | None]

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує докази для JSON-звіту."""
        return {
            "name": self.name,
            "n_features": self.n_features,
            "auc_by_fold": dict(self.auc_by_fold),
            "delta_lower_by_fold": dict(self.delta_lower_by_fold),
        }


@dataclass(slots=True, frozen=True)
class SupportSelection:
    """Результат правила вибору з явним статусом замість мовчазного першого кандидата."""

    status: SelectionStatus
    selected: str | None
    eligible: tuple[str, ...]
    tied: tuple[str, ...]
    rule: str

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує вибір для JSON-звіту."""
        return {
            "status": self.status,
            "selected": self.selected,
            "eligible": list(self.eligible),
            "tied": list(self.tied),
            "rule": self.rule,
        }


def _eligible(item: CandidateEvidence, rule: SelectionRule) -> bool:
    """Перевіряє запас неменшовартісності на кожному фолді: середнє жодного фолду не рятує."""
    lows = [item.delta_lower_by_fold.get(fold) for fold in rule.folds]
    return bool(rule.folds) and all(low is not None and low >= rule.margin for low in lows)


def _mean_auc(item: CandidateEvidence, folds: Sequence[str]) -> float | None:
    """Середній AUC на фолдах вибору або None, якщо хоч один невизначений."""
    values = [item.auc_by_fold.get(fold) for fold in folds]
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if folds and len(known) == len(values) else None


def select_support_candidate(evidence: Sequence[CandidateEvidence], rule: SelectionRule) -> SupportSelection:
    """Обирає найменшого достатнього кандидата за наперед зафіксованим правилом."""
    eligible = [item for item in evidence if item.name != rule.comparator and _eligible(item, rule)]
    if not eligible:
        return SupportSelection(status="no_candidate", selected=None, eligible=(), tied=(), rule=rule.describe())

    def order(item: CandidateEvidence) -> tuple[int, float, str]:
        mean = _mean_auc(item, rule.folds)
        return item.n_features, -(mean if mean is not None else float("-inf")), item.name

    ranked = sorted(eligible, key=order)
    names = tuple(item.name for item in ranked)
    best = order(ranked[0])[:2]
    tied = tuple(sorted(item.name for item in ranked if order(item)[:2] == best))
    if len(tied) > 1:
        return SupportSelection(status="tie_unresolved", selected=None, eligible=names, tied=tied, rule=rule.describe())
    return SupportSelection(status="selected", selected=ranked[0].name, eligible=names, tied=(), rule=rule.describe())
