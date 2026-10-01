from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from varta.domain.features import FEATURES, FeatureGroup
from varta.services.analysis.scoring import _auc_roc

from ._constants import _PACKAGE_GROUPS, _PERMUTATION_REPEATS
from ._fitting import _Fitted

__all__ = ["GroupImportance", "_group_permutation_importance"]


@dataclass(slots=True, frozen=True)
class GroupImportance:
    """Зберігає показники зміни AUC після перестановки групи ознак."""

    candidate: str
    group: str
    n_features: int
    auc_base: float | None
    auc_permuted_mean: float | None
    delta_auc_mean: float | None
    repeats: int

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує показники важливості групи у словник."""
        return {
            "candidate": self.candidate,
            "group": self.group,
            "n_features": self.n_features,
            "auc_base": self.auc_base,
            "auc_permuted_mean": self.auc_permuted_mean,
            "delta_auc_mean": self.delta_auc_mean,
            "repeats": self.repeats,
        }


def _importance_groups(names: Sequence[str]) -> dict[str, tuple[int, ...]]:
    """Формує індекси колонок для перестановок за тематичними групами та пакетами."""
    # Ознаки поза реєстром не входять у перестановку
    members_by_index = {index: FEATURES[name].group for index, name in enumerate(names) if name in FEATURES}
    groups: dict[str, tuple[int, ...]] = {}

    for group in FeatureGroup:
        indices = tuple(index for index, val in members_by_index.items() if val is group)
        if indices:
            groups[group.value] = indices

    for package, members in _PACKAGE_GROUPS.items():
        indices = tuple(index for index, val in members_by_index.items() if val in members)
        if indices:
            groups[package] = indices

    return groups


def _compute_permuted_group_auc(
    matrix_base: npt.NDArray[np.float64],
    columns: list[int],
    score_fn: Any,
    y_true: npt.NDArray[np.int8],
    keep: npt.NDArray[np.intp],
    rng: np.random.Generator,
    repeats: int,
) -> float | None:
    """Обчислює середній AUC після заданої кількості перестановок групи ознак."""
    permuted: list[float] = []
    n_rows = matrix_base.shape[0]

    for _ in range(repeats):
        matrix = np.array(matrix_base, dtype=np.float64, copy=True)
        order = rng.permutation(n_rows)
        matrix[:, columns] = matrix[order][:, columns]
        auc = _auc_roc(y_true, score_fn(matrix)[keep])
        if auc is not None:
            permuted.append(auc)

    return float(np.mean(permuted)) if permuted else None


def _group_permutation_importance(
    fitted: _Fitted,
    *,
    candidate: str,
    y_true: npt.NDArray[np.int8],
    keep: npt.NDArray[np.intp],
    random_state: int,
    repeats: int = _PERMUTATION_REPEATS,
) -> tuple[GroupImportance, ...]:
    """Обчислює емпіричну втрату AUC після пермутації груп ознак у вікні оцінювання."""
    if fitted.evaluation_matrix is None or fitted.score_fn is None or not fitted.feature_names:
        return ()

    base = _auc_roc(y_true, fitted.scores[keep])
    results: list[GroupImportance] = []

    for group, indices in _importance_groups(fitted.feature_names).items():
        rng = np.random.default_rng(random_state)
        columns = list(indices)
        mean = _compute_permuted_group_auc(
            matrix_base=fitted.evaluation_matrix,
            columns=columns,
            score_fn=fitted.score_fn,
            y_true=y_true,
            keep=keep,
            rng=rng,
            repeats=repeats,
        )
        delta = None if base is None or mean is None else base - mean

        results.append(
            GroupImportance(
                candidate=candidate,
                group=group,
                n_features=len(columns),
                auc_base=base,
                auc_permuted_mean=mean,
                delta_auc_mean=delta,
                repeats=repeats,
            )
        )

    return tuple(results)
