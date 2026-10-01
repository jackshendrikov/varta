from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._constants import _PRACTICAL_DELTA_NOTE
from ._stats import _clears

__all__ = ["ScopeSelection", "ScopeStep", "_scope_selection"]


@dataclass(slots=True, frozen=True)
class ScopeStep:
    """Зберігає результати порівняння претендента з поточним еталоном на фолдах."""

    candidate: str
    incumbent: str
    delta_auc_by_block: Mapping[str, float | None]
    accepted: bool

    def as_dict(self) -> dict[str, Any]:
        """Конвертує крок драбини у словник для JSON-звіту."""
        return {
            "candidate": self.candidate,
            "incumbent": self.incumbent,
            "delta_auc_by_block": dict(self.delta_auc_by_block),
            "accepted": self.accepted,
        }


@dataclass(slots=True, frozen=True)
class ScopeSelection:
    """Зберігає підсумковий вибір простору ознак та історію переходів."""

    selected: str
    ladder: tuple[str, ...]
    practical_delta_auc: float
    blocks: tuple[str, ...]
    steps: tuple[ScopeStep, ...]
    rule: str

    def as_dict(self) -> dict[str, Any]:
        """Конвертує результати вибору scope у словник для JSON-звіту."""
        return {
            "selected": self.selected,
            "ladder": list(self.ladder),
            "practical_delta_auc": self.practical_delta_auc,
            "blocks": list(self.blocks),
            "steps": [step.as_dict() for step in self.steps],
            "rule": self.rule,
            "note": _PRACTICAL_DELTA_NOTE,
        }


def _evaluate_scope_step(
    challenger: str,
    incumbent: str,
    blocks: tuple[str, ...],
    deltas: Mapping[str, Mapping[tuple[str, str], float | None]],
    practical_delta_auc: float,
) -> ScopeStep:
    """Оцінює приріст якості претендента відносно чинного еталона на всіх блоках."""
    by_block = {block: deltas[block].get((challenger, incumbent)) for block in blocks}
    accepted = bool(blocks) and all(_clears(by_block[block], practical_delta_auc) for block in blocks)
    return ScopeStep(candidate=challenger, incumbent=incumbent, delta_auc_by_block=by_block, accepted=accepted)


def _scope_selection(
    deltas: Mapping[str, Mapping[tuple[str, str], float | None]], *, ladder: Sequence[str], practical_delta_auc: float
) -> ScopeSelection | None:
    """Обирає підмножину простору ознак послідовним порівнянням щаблів за порогом ΔAUC."""
    rungs = tuple(ladder)
    if not rungs:
        return None

    blocks = tuple(deltas)
    current = rungs[0]
    steps: list[ScopeStep] = []

    for challenger in rungs[1:]:
        step = _evaluate_scope_step(
            challenger=challenger,
            incumbent=current,
            blocks=blocks,
            deltas=deltas,
            practical_delta_auc=practical_delta_auc,
        )
        steps.append(step)
        if step.accepted:
            current = challenger

    blocks_str = ", ".join(blocks) if blocks else "—"
    rungs_str = " -> ".join(rungs)
    rule_desc = (
        f"ΔAUC ≥ {practical_delta_auc:.3f} над поточним обраним щаблем на кожному з фолдів "
        f"{blocks_str}; щаблі {rungs_str}"
    )

    return ScopeSelection(
        selected=current,
        ladder=rungs,
        practical_delta_auc=practical_delta_auc,
        blocks=blocks,
        steps=tuple(steps),
        rule=rule_desc,
    )
