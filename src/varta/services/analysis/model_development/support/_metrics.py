from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import numpy.typing as npt

from varta.services.analysis.scoring import _auc_roc, _bootstrap_auc_ci
from varta.services.analysis.verification import wilson_interval

__all__ = [
    "AucWithCi",
    "CompetitionSensitivity",
    "StratumAuc",
    "SupportCoverage",
    "TopKStability",
    "auc_with_ci",
    "jaccard",
    "mean_pairwise_jaccard",
    "top_k_ids",
]


def top_k_ids(scores: npt.NDArray[np.float64], tender_ids: Sequence[str], k: int) -> frozenset[str]:
    """Повертає K найвищих за балом процедур; рівність балів розв'язує менший tender_id."""
    ids = np.asarray(tender_ids, dtype=np.str_)
    # lexsort сортує за останнім ключем першим: спадання бала, далі зростання ідентифікатора
    order = np.lexsort((ids, -np.asarray(scores, dtype=np.float64)))
    return frozenset(str(value) for value in ids[order[:k]])


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    """Коефіцієнт Жаккара двох множин; дві порожні множини збігаються повністю."""
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def mean_pairwise_jaccard(sets: Sequence[frozenset[str]]) -> float | None:
    """Середній попарний Jaccard або None, якщо пар немає."""
    pairs = [jaccard(left, right) for left, right in combinations(sets, 2)]
    return float(np.mean(pairs)) if pairs else None


@dataclass(slots=True, frozen=True)
class AucWithCi:
    """AUC на підмножині з розміром, кількістю позитивів, часткою з інтервалом Вілсона й бутстреп-ДІ AUC."""

    n: int
    n_positive: int
    auc: float | None
    auc_ci: Mapping[str, float | int] | None

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує показник для JSON-звіту."""
        low, high = wilson_interval(self.n_positive, self.n)
        return {
            "n": self.n,
            "n_positive": self.n_positive,
            "positive_share": self.n_positive / self.n if self.n else None,
            "positive_share_wilson_95": {"low": low, "high": high} if self.n else None,
            "auc": self.auc,
            "auc_ci": None if self.auc_ci is None else dict(self.auc_ci),
        }


def auc_with_ci(
    y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64], *, random_state: int, repeats: int
) -> AucWithCi:
    """Обчислює AUC з рядковим бутстреп-ДІ; однокласова підмножина дає None."""
    return AucWithCi(
        n=len(y_true),
        n_positive=int(np.count_nonzero(y_true == 1)),
        auc=_auc_roc(y_true, scores) if len(y_true) else None,
        auc_ci=_bootstrap_auc_ci(y_true, scores, random_state=random_state, repeats=repeats) if len(y_true) else None,
    )


@dataclass(slots=True, frozen=True)
class StratumAuc:
    """AUC у страті очікуваної вартості від нижньої межі включно."""

    min_value_kop: int
    value: AucWithCi

    @property
    def n(self) -> int:
        """Кількість мічених рядків страти."""
        return self.value.n

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує страту для JSON-звіту."""
        return {"min_value_kop": self.min_value_kop, **self.value.as_dict()}


@dataclass(slots=True, frozen=True)
class CompetitionSensitivity:
    """Описова AUC балу проти мітки конкуренції; на цій мітці модель не навчалася й не обиралася."""

    target: str
    value: AucWithCi

    @property
    def n(self) -> int:
        """Кількість рядків із визначеною міткою конкуренції."""
        return self.value.n

    @property
    def auc(self) -> float | None:
        """AUC проти мітки конкуренції."""
        return self.value.auc

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує чутливість для JSON-звіту."""
        return {"target": self.target, "descriptive_only": True, **self.value.as_dict()}


@dataclass(slots=True, frozen=True)
class TopKStability:
    """Бутстреп-стійкість топ-K на сукупності вікна оцінювання в області підтримки."""

    k: int
    n_population: int
    n_refits: int
    mean_jaccard: float | None
    min_jaccard: float | None
    jaccard_vs_reference: float | None

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує стійкість для JSON-звіту."""
        return {
            "k": self.k,
            "n_population": self.n_population,
            "n_refits": self.n_refits,
            "mean_pairwise_jaccard": self.mean_jaccard,
            "min_pairwise_jaccard": self.min_jaccard,
            "jaccard_vs_reference": self.jaccard_vs_reference,
        }


@dataclass(slots=True, frozen=True)
class SupportCoverage:
    """Суцільне покриття вікна областю підтримки за кількістю й за гривневою сумою."""

    n_total: int
    n_in_support: int
    value_total_uah_kop: int
    value_in_support_kop: int
    n_by_disclosure: Mapping[str, int]

    @property
    def count_share(self) -> float | None:
        """Частка процедур вікна в області підтримки."""
        return self.n_in_support / self.n_total if self.n_total else None

    @property
    def value_share(self) -> float | None:
        """Частка гривневої очікуваної вартості вікна в області підтримки."""
        return self.value_in_support_kop / self.value_total_uah_kop if self.value_total_uah_kop else None

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує покриття для JSON-звіту."""
        return {
            "kind": "census",
            "n_total": self.n_total,
            "n_in_support": self.n_in_support,
            "count_share": self.count_share,
            "value_total_uah_kop": self.value_total_uah_kop,
            "value_in_support_kop": self.value_in_support_kop,
            "value_share": self.value_share,
            "n_by_disclosure": dict(self.n_by_disclosure),
        }
