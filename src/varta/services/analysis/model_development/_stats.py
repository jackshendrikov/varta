from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from varta.core.exceptions import ScoringError
from varta.domain.features import FeatureSetVersion
from varta.services.analysis.scoring import (
    _BOOTSTRAP_PERCENTILES,
    _BOOTSTRAP_REPEATS,
    _PRECISION_KS,
    PRACTICAL_DEV_DELTA_AUC,
    _auc_roc,
    _average_precision,
    _precision_at_k,
)

from ._constants import _PRACTICAL_DELTA_NOTE
from ._registry import Decision

__all__ = ["DeltaWithCI", "GoNoGo", "_go_no_go", "_paired_delta", "_released", "_spread"]

_ORDERED_VERSIONS: tuple[FeatureSetVersion, ...] = (FeatureSetVersion.V1, FeatureSetVersion.V2, FeatureSetVersion.V3)


def _released(version: FeatureSetVersion) -> frozenset[FeatureSetVersion]:
    """Повертає множину версій набору ознак, випущених не пізніше вказаної."""
    try:
        index = _ORDERED_VERSIONS.index(version)
    except ValueError:
        return frozenset()
    return frozenset(_ORDERED_VERSIONS[: index + 1])


def _spread(values: Sequence[float | None]) -> float | None:
    """Обчислює розмах між максимальним і мінімальним значеннями послідовності."""
    known = [value for value in values if value is not None]
    if len(known) != len(values) or not known:
        return None
    return max(known) - min(known)


def _build_resample_blocks(n_samples: int, buyer_ids: Sequence[str] | None) -> list[npt.NDArray[np.intp]]:
    """Формує індекси блоків для стандартного або кластеризованого бутстрепу."""
    if buyer_ids is None:
        return [np.array([position], dtype=np.intp) for position in range(n_samples)]

    if len(buyer_ids) != n_samples:
        raise ScoringError(f"model development: {len(buyer_ids)} замовників на {n_samples} мічених рядків")

    clusters: dict[str, list[int]] = {}
    for position, buyer in enumerate(buyer_ids):
        clusters.setdefault(buyer, []).append(position)

    # Впорядкування за назвою замовника гарантує детермінізм вибірки при фіксованому seed
    return [np.array(clusters[buyer], dtype=np.intp) for buyer in sorted(clusters)]


def _sample_paired_deltas(
    y_true: npt.NDArray[np.int8],
    scores_a: npt.NDArray[np.float64],
    scores_b: npt.NDArray[np.float64],
    blocks: list[npt.NDArray[np.intp]],
    rng: np.random.Generator,
    repeats: int,
) -> list[float]:
    """Генерує розподіл парних різниць AUC на бутстреп-вибірках."""
    values: list[float] = []
    n_blocks = len(blocks)

    for _ in range(repeats):
        chosen = rng.integers(0, n_blocks, n_blocks)
        index = np.concatenate([blocks[int(i)] for i in chosen])
        resampled = y_true[index]
        if len(np.unique(resampled)) < 2:
            continue

        auc_a = _auc_roc(resampled, scores_a[index])
        auc_b = _auc_roc(resampled, scores_b[index])
        if auc_a is None or auc_b is None:
            continue
        values.append(auc_a - auc_b)

    return values


def _delta_auc_ci(
    y_true: npt.NDArray[np.int8],
    scores_a: npt.NDArray[np.float64],
    scores_b: npt.NDArray[np.float64],
    *,
    random_state: int,
    repeats: int = _BOOTSTRAP_REPEATS,
    buyer_ids: Sequence[str] | None = None,
) -> dict[str, float | int] | None:
    """Обчислює перцентильний довірчий інтервал різниці AUC між двома моделями."""
    if len(np.unique(y_true)) < 2:
        return None

    blocks = _build_resample_blocks(len(y_true), buyer_ids)
    rng = np.random.default_rng(random_state)
    values = _sample_paired_deltas(y_true, scores_a, scores_b, blocks, rng, repeats)

    if not values:
        return None

    low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
    interval: dict[str, float | int] = {"low": float(low), "high": float(high), "n_bootstrap": len(values)}
    if buyer_ids is not None:
        interval["n_clusters"] = len(blocks)
    return interval


@dataclass(slots=True, frozen=True)
class DeltaWithCI:
    """Зберігає показники порівняння кандидата з опорною моделлю та довірчі інтервали."""

    candidate: str
    reference: str
    n_labeled: int
    auc_candidate: float | None
    auc_reference: float | None
    delta_auc: float | None
    delta_auc_ci: Mapping[str, float | int] | None
    delta_auc_ci_by_buyer: Mapping[str, float | int] | None
    delta_average_precision: float | None
    delta_lift_at_k: Mapping[str, float]
    exceeds_practical_threshold: bool

    def as_dict(self) -> dict[str, Any]:
        """Конвертує метрики парного порівняння у словник для JSON-звіту."""
        auc_ci = None if self.delta_auc_ci is None else dict(self.delta_auc_ci)
        cluster_ci = None if self.delta_auc_ci_by_buyer is None else dict(self.delta_auc_ci_by_buyer)
        return {
            "candidate": self.candidate,
            "reference": self.reference,
            "n_labeled": self.n_labeled,
            "auc_candidate": self.auc_candidate,
            "auc_reference": self.auc_reference,
            "delta_auc": self.delta_auc,
            "delta_auc_ci": auc_ci,
            "delta_auc_ci_by_buyer": cluster_ci,
            "delta_average_precision": self.delta_average_precision,
            "delta_lift_at_k": dict(self.delta_lift_at_k),
            "practical_threshold": PRACTICAL_DEV_DELTA_AUC,
            "exceeds_practical_threshold": self.exceeds_practical_threshold,
        }


def _lift_at_k(
    y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64], tender_ids: Sequence[str]
) -> dict[str, float]:
    """Обчислює значення ліфту у відсічках top-k відносно базової частки позитивного класу."""
    positive_rate = float(np.count_nonzero(y_true == 1)) / len(y_true) if len(y_true) else 0.0
    if positive_rate <= 0.0:
        return {}
    precision = _precision_at_k(y_true, scores, tender_ids, _PRECISION_KS)
    return {k: value / positive_rate for k, value in precision.items()}


def _paired_delta(
    y_true: npt.NDArray[np.int8],
    scores_candidate: npt.NDArray[np.float64],
    scores_reference: npt.NDArray[np.float64],
    tender_ids: Sequence[str],
    buyer_ids: Sequence[str],
    *,
    candidate: str,
    reference: str,
    random_state: int,
    bootstrap_repeats: int,
) -> DeltaWithCI:
    """Обчислює комплексні парні різниці метрик класифікації та їхні довірчі межі."""
    auc_candidate = _auc_roc(y_true, scores_candidate)
    auc_reference = _auc_roc(y_true, scores_reference)
    delta = None if auc_candidate is None or auc_reference is None else auc_candidate - auc_reference
    ap_candidate = _average_precision(y_true, scores_candidate)
    ap_reference = _average_precision(y_true, scores_reference)
    delta_ap = None if ap_candidate is None or ap_reference is None else ap_candidate - ap_reference

    lift_candidate = _lift_at_k(y_true, scores_candidate, tender_ids)
    lift_reference = _lift_at_k(y_true, scores_reference, tender_ids)
    delta_lift = {k: lift_candidate[k] - lift_reference[k] for k in lift_candidate if k in lift_reference}

    ci_rows = _delta_auc_ci(
        y_true, scores_candidate, scores_reference, random_state=random_state, repeats=bootstrap_repeats
    )
    ci_buyers = _delta_auc_ci(
        y_true,
        scores_candidate,
        scores_reference,
        random_state=random_state,
        repeats=bootstrap_repeats,
        buyer_ids=buyer_ids,
    )

    return DeltaWithCI(
        candidate=candidate,
        reference=reference,
        n_labeled=len(y_true),
        auc_candidate=auc_candidate,
        auc_reference=auc_reference,
        delta_auc=delta,
        delta_auc_ci=ci_rows,
        delta_auc_ci_by_buyer=ci_buyers,
        delta_average_precision=delta_ap,
        delta_lift_at_k=delta_lift,
        exceeds_practical_threshold=delta is not None and delta >= PRACTICAL_DEV_DELTA_AUC,
    )


@dataclass(slots=True, frozen=True)
class GoNoGo:
    """Зберігає консолідоване рішення щодо прийняття кандидата за всіма блоками."""

    decision: Decision
    reference: str
    practical_delta_auc: float
    blocks: tuple[str, ...]
    qualifying: tuple[str, ...]
    rule: str
    note: str

    def as_dict(self) -> dict[str, Any]:
        """Конвертує об'єкт рішення у формат словника для JSON-звіту."""
        return {
            "decision": self.decision,
            "reference": self.reference,
            "practical_delta_auc": self.practical_delta_auc,
            "blocks": list(self.blocks),
            "qualifying": list(self.qualifying),
            "rule": self.rule,
            "note": self.note,
        }


def _clears(delta: float | None, practical_delta_auc: float) -> bool:
    """Перевіряє перевищення різницею метрик заданого практичного порогу користі."""
    return delta is not None and delta >= practical_delta_auc


def _go_no_go(
    deltas: Mapping[str, Mapping[str, float | None]], *, reference: str, practical_delta_auc: float
) -> GoNoGo:
    """Приймає підсумкове рішення go/no-go на основі стабільності перевищення порогу на фолдах."""
    blocks = tuple(deltas)
    candidates = sorted({name for record in deltas.values() for name in record} - {reference})
    qualifying = tuple(
        name
        for name in candidates
        if blocks and all(_clears(deltas[block].get(name), practical_delta_auc) for block in blocks)
    )

    blocks_str = ", ".join(blocks) if blocks else "-"
    rule_desc = f"ΔAUC ≥ {practical_delta_auc:.3f} над `{reference}` на кожному з фолдів {blocks_str}"

    return GoNoGo(
        decision="go" if qualifying else "no_go",
        reference=reference,
        practical_delta_auc=practical_delta_auc,
        blocks=blocks,
        qualifying=qualifying,
        rule=rule_desc,
        note=_PRACTICAL_DELTA_NOTE,
    )
