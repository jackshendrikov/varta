import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

from varta.core.exceptions import SchemaError, ScoringError
from varta.services.analysis.model_development import CandidateFamily, CandidateRegistry, load_candidate_registry

from ._constants import _DEFAULT_FRACTIONS, _DEFAULT_SEEDS, _FULL_FRACTION, _LABEL_COLUMN, AUC_CEILING_REGISTRY_PATH

__all__ = ["AucCeilingConfig", "buyer_cluster_subsample", "load_auc_ceiling_config"]

_REQUIRED_FRAME_COLUMNS: Final[frozenset[str]] = frozenset({"buyer_id", _LABEL_COLUMN})


@dataclass(slots=True, frozen=True)
class AucCeilingConfig:
    """Зберігає конфігурацію реєстру кандидатів, часток підвибірок та генераторів випадковості."""

    registry: CandidateRegistry
    fractions: tuple[float, ...]
    seeds: tuple[int, ...]


def load_auc_ceiling_config(path: Path = AUC_CEILING_REGISTRY_PATH) -> AucCeilingConfig:
    """Завантажує та валідує конфігурацію оцінки стелі AUC з JSON-файлу реєстру."""
    registry = load_candidate_registry(path)
    foreign = [spec.name for spec in registry.candidates if spec.family is not CandidateFamily.LOGISTIC]
    if foreign:
        names = ", ".join(foreign)
        raise ScoringError(
            f"auc ceiling: {path.name} містить нелогістичних кандидатів ({names}); "
            "експеримент стелі порівнює лише адитивні індекси"
        )

    payload = json.loads(path.read_text(encoding="utf-8"))
    fractions = tuple(float(value) for value in payload.get("learning_curve_fractions", _DEFAULT_FRACTIONS))
    seeds = tuple(int(value) for value in payload.get("learning_curve_seeds", _DEFAULT_SEEDS))

    if not fractions or _FULL_FRACTION not in fractions:
        raise ScoringError(f"auc ceiling: {path.name} - серед часток кривої навчання немає повної вибірки")
    if any(not 0.0 < value <= _FULL_FRACTION for value in fractions):
        raise ScoringError(f"auc ceiling: {path.name} - частка кривої навчання поза межами (0; 1]")
    if not seeds:
        raise ScoringError(f"auc ceiling: {path.name} - перелік seed кривої навчання порожній")

    return AucCeilingConfig(registry=registry, fractions=tuple(sorted(fractions)), seeds=seeds)


def buyer_cluster_subsample(frame: pl.DataFrame, *, fraction: float, seed: int) -> pl.DataFrame:
    """Формує кластерну підвибірку замовників із наближеним збереженням балансу класів."""
    if not 0.0 < fraction <= _FULL_FRACTION:
        raise ScoringError(f"auc ceiling: частка підвибірки має лежати в (0; 1], отримано {fraction}")

    missing = _REQUIRED_FRAME_COLUMNS - set(frame.columns)
    if missing:
        raise SchemaError(f"auc ceiling: у навчальному кадрі бракує колонок {', '.join(sorted(missing))}")

    if fraction == _FULL_FRACTION:
        return frame

    by_buyer = frame.group_by("buyer_id").agg(
        (pl.col(_LABEL_COLUMN) == 1).sum().alias("positive"), (pl.col(_LABEL_COLUMN) == 0).sum().alias("negative")
    )

    rng = np.random.default_rng(seed)
    selected: list[str] = []

    positive_dominant: list[str] = []
    negative_dominant: list[str] = []

    for row in by_buyer.iter_rows(named=True):
        buyer_id = str(row["buyer_id"])
        if int(row["positive"]) > int(row["negative"]):
            positive_dominant.append(buyer_id)
        else:
            negative_dominant.append(buyer_id)

    for stratum in (sorted(positive_dominant), sorted(negative_dominant)):
        if not stratum:
            continue
        take = max(1, int(round(fraction * len(stratum))))
        order = rng.permutation(len(stratum))
        selected.extend(stratum[int(idx)] for idx in order[:take])

    return frame.filter(pl.col("buyer_id").is_in(selected))
