from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Final

from varta.core.exceptions import ScoringError

type MetricValue = float | int | None


class CriterionStatus(StrEnum):
    """Результат перевірки одного критерію приймання."""

    PASS = "pass"
    FAIL = "fail"
    NOT_COMPUTED = "not_computed"
    REPORTED = "reported"


class OverallStatus(StrEnum):
    """Підсумок приймання: неповна перевірка не зараховується як успіх."""

    PASS = "pass"
    FAIL = "fail"
    INCOMPLETE = "incomplete"


class Comparator(StrEnum):
    """Напрям порівняння значення з порогом."""

    AT_MOST = "<="
    AT_LEAST = ">="


class ListKind(StrEnum):
    """Вид списку топу: продуктовий (вирішує підсумок) і звітовані списки за сирим балом."""

    RAW = "raw"
    DEDUPLICATED = "deduplicated"
    PRODUCT = "product"


class ListOrder(StrEnum):
    """Порядок списку: як у типовій стрічці продукту або за сирим балом."""

    PERCENTILE = "stratum_percentile_desc,score_final_desc,tender_id_desc"
    SCORE = "score_final_desc,tender_id_desc"


# Підсумок приймання вирішує той топ, який типово бачить користувач продукту
PRIMARY_LIST: Final = ListKind.PRODUCT
LIST_ORDER: Final[Mapping[ListKind, ListOrder]] = {
    ListKind.RAW: ListOrder.SCORE,
    ListKind.DEDUPLICATED: ListOrder.SCORE,
    ListKind.PRODUCT: ListOrder.PERCENTILE,
}
# Розкриті обмеження звітуються з власним порогом і статусом, але підсумку приймання не вирішують
DISCLOSED_CRITERIA: Final = frozenset(
    {"missing_history_share_diff", "month_tvd", "month_max_ratio", "december_ratio", "bootstrap_jaccard"}
)


class PercentileBasis(StrEnum):
    """Звідки взято процентиль у страті для продуктового порядку."""

    COLUMN = "product_column"
    DERIVED = "percent_rank_within_stratum"


class DeduplicationBasis(StrEnum):
    """Звідки взято ранг процедури в межах замовника для дедуплікованого списку."""

    PRODUCT_BUYER_RANK = "product_buyer_rank"
    RANK_WITHIN_SCOPE = "rank_within_scope"


class ScopeKind(StrEnum):
    """Сукупність, у якій будується топ: уся скорована або одна страта."""

    OVERALL = "overall"
    STRATUM = "stratum"


class AmountShareMethod(StrEnum):
    """Спосіб оцінки залежності бала від суми; у звіті позначається явно."""

    CONTRIBUTION_VARIANCE = "contribution_variance_share"
    R2_ON_LOG_AMOUNT = "r2_score_on_log_amount"


@dataclass(slots=True, frozen=True)
class AcceptanceColumns:
    """Відображає ролі на імена колонок входу; None означає, що ролі у вхідних даних немає."""

    tender_id: str = "tender_id"
    score: str = "score_final"
    regime_date: str = "regime_date"
    tender_value: str = "tender_value"
    buyer_id: str = "buyer_id"
    stratum: str | None = "stratum"
    currency: str | None = "currency"
    disclosure: str | None = "disclosure"
    enriched: str | None = "enriched"
    unavailable_reason: str | None = "score_unavailable_reason"
    # Без колонки процентиль рахується як percent_rank бала в страті, тим самим визначенням, що й у вітрині
    stratum_percentile: str | None = None
    buyer_rank: str | None = None
    no_prior_audit: str | None = None
    history_censored: str | None = None
    amount_contribution: str | None = None
    log_odds: str | None = None


@dataclass(slots=True, frozen=True)
class AcceptanceConfig:
    """Пороги критеріїв приймання топу, розміри топу та параметри негативного контролю."""

    ks: tuple[int, ...] = (100, 1000)
    buyer_display_cap: int = 3
    max_per_buyer: Mapping[int, int] = field(default_factory=lambda: {100: 3, 1000: 10})
    outside_support_max: float = 0.0
    spearman_abs_max: float = 0.2
    amount_share_max: float = 0.15
    month_tvd_max: float = 0.10
    month_ratio_max: float = 2.0
    december_ratio_min: float = 0.5
    missing_history_diff_max: float = 0.10
    enriched_ratio_max: float = 1.5
    # Стійкість перевіряється лише там, де поріг задано; для решти K Жаккар звітується
    jaccard_min: Mapping[int, float] = field(default_factory=lambda: {1000: 0.5})
    min_distinct_scores: int | None = None
    support_min_kop: int | None = None
    support_max_kop: int | None = None
    null_replicates: int = 200
    seed: int = 0

    def __post_init__(self) -> None:
        """Відхиляє розміри топу, обмеження й межі підтримки, що не мають змісту."""
        if not self.ks or any(k < 1 for k in self.ks) or len(set(self.ks)) != len(self.ks):
            raise ScoringError(f"acceptance: розміри топу мають бути різними додатними числами, отримано {self.ks}")
        if self.buyer_display_cap < 1 or any(cap < 1 for cap in self.max_per_buyer.values()):
            raise ScoringError("acceptance: обмеження кількості процедур одного замовника має бути додатним")
        if any(not 0.0 <= value <= 1.0 for value in self.jaccard_min.values()):
            raise ScoringError("acceptance: поріг подібності Жаккара має лежати в [0, 1]")
        if self.null_replicates < 1:
            raise ScoringError("acceptance: негативний контроль потребує хоча б однієї випадкової вибірки")
        low, high = self.support_min_kop, self.support_max_kop
        if (low is not None and low < 0) or (low is not None and high is not None and low > high):
            raise ScoringError(f"acceptance: межі підтримки [{low}, {high}] копійок не утворюють відрізок")


@dataclass(slots=True, frozen=True)
class Criterion:
    """Значення критерію, поріг, напрям порівняння і статус; reason пояснює not_computed."""

    name: str
    value: MetricValue
    threshold: MetricValue
    comparator: Comparator | None
    status: CriterionStatus
    reason: str | None = None
    details: Mapping[str, object] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class TopReport:
    """Критерії одного списку топ-K у межах сукупності; на підсумок впливає лише продуктовий список."""

    k: int
    list_kind: ListKind
    size: int
    covers_population: bool
    deduplication: DeduplicationBasis | None
    criteria: tuple[Criterion, ...]

    @property
    def order(self) -> ListOrder:
        """Порядок, за яким побудовано список."""
        return LIST_ORDER[self.list_kind]

    @property
    def gating(self) -> bool:
        """Чи впливають критерії списку на підсумок приймання."""
        return self.list_kind is PRIMARY_LIST

    def criterion(self, name: str) -> Criterion:
        """Повертає критерій за назвою."""
        return _find(self.criteria, name)


@dataclass(slots=True, frozen=True)
class ScopeReport:
    """Критерії залежності бала від суми в сукупності та звіти для кожного топу."""

    kind: ScopeKind
    stratum: str | None
    n_population: int
    criteria: tuple[Criterion, ...]
    tops: tuple[TopReport, ...]

    @property
    def label(self) -> str:
        """Повертає стабільний ідентифікатор сукупності для підсумку звіту."""
        return self.kind.value if self.kind is ScopeKind.OVERALL else f"stratum={self.stratum}"

    def criterion(self, name: str) -> Criterion:
        """Повертає критерій рівня сукупності за назвою."""
        return _find(self.criteria, name)

    def top(self, k: int, list_kind: ListKind) -> TopReport:
        """Повертає звіт топу заданого розміру й виду."""
        for top in self.tops:
            if top.k == k and top.list_kind is list_kind:
                return top
        raise KeyError(f"{self.label}: немає топу {k} ({list_kind})")


@dataclass(slots=True, frozen=True)
class AcceptanceReport:
    """Приймання продуктового топу за всіма сукупностями; перша сукупність - загальний список."""

    input_rows: int
    scored_rows: int
    scopes: tuple[ScopeReport, ...]
    percentile_basis: PercentileBasis

    @property
    def overall(self) -> ScopeReport:
        """Повертає звіт загального списку."""
        return self.scopes[0]

    @property
    def counts(self) -> dict[CriterionStatus, int]:
        """Рахує критерії, що вирішують підсумок, за статусами, включно з нульовими."""
        return _count(self.gating_criteria())

    @property
    def disclosed_counts(self) -> dict[CriterionStatus, int]:
        """Рахує розкриті обмеження сукупності й продуктового списку за статусами."""
        return _count(self.disclosed_criteria())

    @property
    def supplementary_counts(self) -> dict[CriterionStatus, int]:
        """Рахує критерії звітованих списків за сирим балом."""
        return _count(self.supplementary_criteria())

    @property
    def status(self) -> OverallStatus:
        """Провал блокувального критерію переважає; будь-який необчислений критерій без провалів дає неповний."""
        # Розкрите обмеження, що провалилось, підсумок не блокує, але необчислене не може зараховуватись як успіх
        counts = self.counts
        if counts[CriterionStatus.FAIL]:
            return OverallStatus.FAIL
        if counts[CriterionStatus.NOT_COMPUTED] or self.disclosed_counts[CriterionStatus.NOT_COMPUTED]:
            return OverallStatus.INCOMPLETE
        return OverallStatus.PASS

    def labelled_criteria(self) -> tuple[tuple[str, Criterion], ...]:
        """Перелічує всі критерії з шляхом сукупність/топ/список/назва."""
        return self._labelled(lambda _: True, population=True)

    def gating_criteria(self) -> tuple[tuple[str, Criterion], ...]:
        """Блокувальні критерії сукупності й продуктового списку, що вирішують підсумок."""
        return tuple(item for item in self._primary_criteria() if item[1].name not in DISCLOSED_CRITERIA)

    def disclosed_criteria(self) -> tuple[tuple[str, Criterion], ...]:
        """Розкриті обмеження сукупності й продуктового списку, що на підсумок не впливають."""
        return tuple(item for item in self._primary_criteria() if item[1].name in DISCLOSED_CRITERIA)

    def supplementary_criteria(self) -> tuple[tuple[str, Criterion], ...]:
        """Критерії звітованих списків, що на підсумок не впливають."""
        return self._labelled(lambda top: not top.gating, population=False)

    def _primary_criteria(self) -> tuple[tuple[str, Criterion], ...]:
        """Усі критерії сукупності й продуктового списку з їхніми шляхами."""
        return self._labelled(lambda top: top.gating, population=True)

    def _labelled(self, include: Callable[[TopReport], bool], *, population: bool) -> tuple[tuple[str, Criterion], ...]:
        """Збирає критерії відібраних топів і, за потреби, сукупності з їхніми шляхами."""
        labelled: list[tuple[str, Criterion]] = []
        for scope in self.scopes:
            if population:
                labelled.extend((f"{scope.label}/population/{item.name}", item) for item in scope.criteria)
            for top in scope.tops:
                if include(top):
                    prefix = f"{scope.label}/top{top.k}/{top.list_kind.value}"
                    labelled.extend((f"{prefix}/{item.name}", item) for item in top.criteria)
        return tuple(labelled)


@dataclass(slots=True, frozen=True)
class RunMetadata:
    """Відомості про прогін для файлу метрик: стан git, параметри, хеші входів і тривалість."""

    git_sha: str
    git_dirty: bool
    params: Mapping[str, object]
    inputs: Mapping[str, str]
    duration_s: float
    generated_at: datetime

    def __post_init__(self) -> None:
        """Вимагає дату з часовим поясом, щоб позначка часу у звіті була однозначною."""
        if self.generated_at.tzinfo is None:
            raise ScoringError("acceptance: generated_at має містити часовий пояс")


def _count(labelled: tuple[tuple[str, Criterion], ...]) -> dict[CriterionStatus, int]:
    """Кількість критеріїв за статусами, включно з нульовими."""
    counter = Counter(criterion.status for _, criterion in labelled)
    return {status: counter.get(status, 0) for status in CriterionStatus}


def _find(criteria: tuple[Criterion, ...], name: str) -> Criterion:
    """Шукає критерій за назвою."""
    for criterion in criteria:
        if criterion.name == name:
            return criterion
    raise KeyError(name)
