import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl

from varta.services.analysis.scoring._top_k_acceptance_types import (
    AcceptanceConfig,
    AmountShareMethod,
    Comparator,
    Criterion,
    CriterionStatus,
    MetricValue,
)

TID: Final = "__acceptance_tender_id"
SCORE: Final = "__acceptance_score"
STRATUM: Final = "__acceptance_stratum"
PERCENTILE: Final = "__acceptance_stratum_percentile"
MONTH: Final = "__acceptance_month"
KOP: Final = "__acceptance_value_kop"
LOG_AMOUNT: Final = "__acceptance_log_amount"
BUYER: Final = "__acceptance_buyer"
BUYER_RANK: Final = "__acceptance_product_buyer_rank"
ENRICHED: Final = "__acceptance_enriched"
OUTSIDE: Final = "__acceptance_outside_support"
MISSING_HISTORY: Final = "__acceptance_missing_history"
AMOUNT_CONTRIBUTION: Final = "__acceptance_amount_contribution"
LOG_ODDS: Final = "__acceptance_log_odds"

EMPTY_TOP: Final = "топ порожній: у сукупності немає скорованих процедур"
TOP_IS_POPULATION: Final = "топ охоплює всю сукупність, порівняння з нею беззмістовне"

# Порівняння з порогом допускає похибку float64, щоб значення рівно на межі не провалювалось
_TOLERANCE: Final = 1e-12
_MONTHS: Final = 12
_DECEMBER_INDEX: Final = 11
_MIN_CORRELATION_ROWS: Final = 3
_CI_BOUNDS: Final = (0.025, 0.975)
_CONTROL_UPPER: Final = 0.95
_CONTROL_LOWER: Final = 0.05

type FloatArray = np.ndarray[tuple[int], np.dtype[np.float64]]


@dataclass(slots=True, frozen=True)
class _BinaryShares:
    """Частки бінарної ознаки в топі й сукупності та розміри для гіпергеометричного контролю."""

    p_top: float
    p_pop: float
    positives: int
    population: int
    size: int


def judge_with_control(
    name: str,
    value: MetricValue,
    fixed: float,
    comparator: Comparator,
    control: float | None,
    *,
    details: Mapping[str, object] | None = None,
) -> Criterion:
    """Порівнює з порогом, не суворішим за шум випадкового топу: max(фіксований, p95) або min(фіксований, p05)."""
    effective = fixed
    if control is not None:
        effective = max(fixed, control) if comparator is Comparator.AT_MOST else min(fixed, control)
    basis = "random_control" if effective != fixed else "fixed"
    recorded = {**(details or {}), "fixed_threshold": fixed, "control_threshold": control, "threshold_basis": basis}
    return judge(name, value, effective, comparator, details=recorded)


def judge(
    name: str,
    value: MetricValue,
    threshold: float | int,
    comparator: Comparator,
    *,
    details: Mapping[str, object] | None = None,
) -> Criterion:
    """Порівнює значення з порогом; відсутнє чи нескінченне значення не стає ні успіхом, ні провалом."""
    if value is None or not math.isfinite(value):
        return not_computed(name, "значення не визначене", threshold, comparator, details=details)
    passed = value <= threshold + _TOLERANCE if comparator is Comparator.AT_MOST else value >= threshold - _TOLERANCE
    status = CriterionStatus.PASS if passed else CriterionStatus.FAIL
    return Criterion(name, value, threshold, comparator, status, details=dict(details or {}))


def not_computed(
    name: str,
    reason: str,
    threshold: MetricValue = None,
    comparator: Comparator | None = None,
    *,
    details: Mapping[str, object] | None = None,
) -> Criterion:
    """Фіксує критерій, який на цих даних обчислити не можна, з причиною."""
    return Criterion(name, None, threshold, comparator, CriterionStatus.NOT_COMPUTED, reason, dict(details or {}))


def reported(name: str, value: MetricValue, *, details: Mapping[str, object] | None = None) -> Criterion:
    """Фіксує показник без порога: він звітується, але не впливає на підсумок."""
    return Criterion(name, value, None, None, CriterionStatus.REPORTED, details=dict(details or {}))


def spearman_criterion(population: pl.DataFrame, limit: float) -> Criterion:
    """Ранговий зв'язок бала з log_amount у сукупності; знак зберігається в деталях."""
    name = "spearman_abs_score_log_amount"
    rows = population.filter(pl.col(LOG_AMOUNT).is_not_null()).select(SCORE, LOG_AMOUNT)
    if rows.height < _MIN_CORRELATION_ROWS:
        return not_computed(name, "менше трьох процедур із сумою в гривнях", limit, Comparator.AT_MOST)
    if rows.get_column(SCORE).n_unique() < 2 or rows.get_column(LOG_AMOUNT).n_unique() < 2:
        return not_computed(
            name, "бал або сума сталі в сукупності", limit, Comparator.AT_MOST, details={"n": rows.height}
        )
    # Ранги з усередненням зв'язків: однакові бали не отримують довільного порядку
    rho = _item(rows.select(pl.corr(pl.col(SCORE).rank("average"), pl.col(LOG_AMOUNT).rank("average"))))
    value = None if rho is None else abs(rho)
    return judge(name, value, limit, Comparator.AT_MOST, details={"rho": rho, "n": rows.height})


def amount_share_criterion(population: pl.DataFrame, limit: float, *, has_contributions: bool) -> Criterion:
    """Частка дисперсії log-odds від ознак суми; без розкладу бала - R² бала на log_amount."""
    name = "amount_log_odds_share"
    fallback = "у входах немає розкладу бала на внески"
    if has_contributions:
        rows = population.filter(pl.col(AMOUNT_CONTRIBUTION).is_not_null() & pl.col(LOG_ODDS).is_not_null())
        if rows.height >= 2:
            amount = rows.get_column(AMOUNT_CONTRIBUTION)
            # Решта log-odds - сума внесків усіх інших ознак; вільний член сталий і дисперсії не має
            other = rows.get_column(LOG_ODDS) - amount
            var_amount, var_other = _variance(amount), _variance(other)
            if var_amount + var_other > 0:
                details = {
                    "method": AmountShareMethod.CONTRIBUTION_VARIANCE.value,
                    "definition": "Var(внеску сум) / (Var(внеску сум) + Var(решти log-odds))",
                    "n": rows.height,
                }
                return judge(name, var_amount / (var_amount + var_other), limit, Comparator.AT_MOST, details=details)
            fallback = "log-odds сталі в сукупності"
        else:
            fallback = "менше двох процедур із розкладом бала"
    return _r2_criterion(name, population, limit, fallback)


def outside_support_criterion(
    top: pl.DataFrame, limit: float, basis: Sequence[str], *, blocked: str | None
) -> Criterion:
    """Частка процедур топу поза областю підтримки моделі."""
    name = "outside_support_share"
    if blocked is not None:
        return not_computed(name, blocked, limit, Comparator.AT_MOST)
    if not basis:
        return not_computed(name, "у входах немає ознак області підтримки", limit, Comparator.AT_MOST)
    outside = int(top.get_column(OUTSIDE).sum())
    details = {"basis": list(basis), "outside_rows": outside}
    return judge(name, outside / top.height, limit, Comparator.AT_MOST, details=details)


def month_criteria(
    top: pl.DataFrame, population: pl.DataFrame, config: AcceptanceConfig, *, blocked: str | None, seed: Sequence[int]
) -> tuple[Criterion, Criterion, Criterion]:
    """Зсув календарного складу топу проти сукупності з випадковим топом того ж розміру як контролем."""
    names = ("month_tvd", "month_max_ratio", "december_ratio")
    limits = (
        (config.month_tvd_max, Comparator.AT_MOST),
        (config.month_ratio_max, Comparator.AT_MOST),
        (config.december_ratio_min, Comparator.AT_LEAST),
    )
    pop_counts, top_counts = _month_counts(population), _month_counts(top)
    n_pop, n_top = int(pop_counts.sum()), int(top_counts.sum())
    reason = blocked or (None if n_pop and n_top else "немає дат процедур")
    if reason is not None:
        return _not_computed_all(names, limits, reason)
    p_pop, p_top = pop_counts / n_pop, top_counts / n_top
    present = p_pop > 0
    ratios = p_top[present] / p_pop[present]
    peak_month = int(np.flatnonzero(present)[int(np.argmax(ratios))]) + 1
    control = _month_control(pop_counts, n_top, config.null_replicates, seed)
    shares = {
        "top_share_by_month": [float(value) for value in p_top],
        "population_share_by_month": [float(value) for value in p_pop],
        "random_control": control,
    }
    tvd_value = float(0.5 * np.abs(p_top - p_pop).sum())
    tvd = judge_with_control(names[0], tvd_value, *limits[0], _bound(control, "tvd_p95"), details=shares)
    peak_details = {"month": peak_month, "random_control": control}
    peak = judge_with_control(
        names[1], float(ratios.max()), *limits[1], _bound(control, "max_ratio_p95"), details=peak_details
    )
    if p_pop[_DECEMBER_INDEX] == 0:
        december = not_computed(names[2], "у сукупності немає грудневих процедур", *limits[2])
    else:
        december_ratio = float(p_top[_DECEMBER_INDEX] / p_pop[_DECEMBER_INDEX])
        december_bound = _bound(control, "december_ratio_p05")
        december = judge_with_control(
            names[2], december_ratio, *limits[2], december_bound, details={"random_control": control}
        )
    return tvd, peak, december


def missing_history_criterion(
    top: pl.DataFrame,
    population: pl.DataFrame,
    limit: float,
    *,
    available: bool,
    blocked: str | None,
    replicates: int,
    seed: Sequence[int],
) -> Criterion:
    """Різниця частки «немає попередніх перевірок і історія цензурована» між топом і сукупністю."""
    name = "missing_history_share_diff"
    if blocked is not None:
        return not_computed(name, blocked, limit, Comparator.AT_MOST)
    shares = _binary_shares(top, population, MISSING_HISTORY) if available else None
    if shares is None:
        return not_computed(name, "у входах немає ознак історії аудитів замовника", limit, Comparator.AT_MOST)
    draws = _binary_control(shares, replicates, seed)
    control = _control_summary(np.abs(draws - shares.p_pop), replicates, seed)
    details = {
        "top_share": shares.p_top,
        "population_share": shares.p_pop,
        "signed_difference": shares.p_top - shares.p_pop,
        "random_control": control,
    }
    value = abs(shares.p_top - shares.p_pop)
    return judge_with_control(name, value, limit, Comparator.AT_MOST, _bound(control, "p95"), details=details)


def enriched_criterion(
    top: pl.DataFrame,
    population: pl.DataFrame,
    limit: float,
    *,
    available: bool,
    blocked: str | None,
    replicates: int,
    seed: Sequence[int],
) -> Criterion:
    """Відношення частки збагачених процедур у топі до їхньої частки в сукупності."""
    name = "enriched_ratio"
    if blocked is not None:
        return not_computed(name, blocked, limit, Comparator.AT_MOST)
    shares = _binary_shares(top, population, ENRICHED) if available else None
    if shares is None:
        return not_computed(name, "у входах немає ознаки збагачення", limit, Comparator.AT_MOST)
    if shares.p_pop == 0:
        return not_computed(name, "у сукупності немає збагачених процедур", limit, Comparator.AT_MOST)
    control = _control_summary(_binary_control(shares, replicates, seed) / shares.p_pop, replicates, seed)
    details = {"top_share": shares.p_top, "population_share": shares.p_pop, "random_control": control}
    value = shares.p_top / shares.p_pop
    return judge_with_control(name, value, limit, Comparator.AT_MOST, _bound(control, "p95"), details=details)


def buyer_criteria(
    top: pl.DataFrame, cap: int | None, *, blocked: str | None
) -> tuple[Criterion, Criterion, Criterion]:
    """Максимум процедур одного замовника, кількість різних замовників і HHI їхніх часток у топі."""
    names = ("max_per_buyer", "unique_buyers", "buyer_hhi")
    known = top.get_column(BUYER).drop_nulls() if blocked is None else pl.Series(BUYER, [], dtype=pl.String)
    if known.is_empty():
        reason = blocked or "у топі немає процедур із відомим замовником"
        max_limit = (cap, Comparator.AT_MOST) if cap is not None else (None, None)
        return (
            not_computed(names[0], reason, *max_limit),
            not_computed(names[1], reason),
            not_computed(names[2], reason),
        )
    counts = known.value_counts().get_column("count")
    details = {"unknown_buyer_rows": top.height - known.len(), "known_buyer_rows": known.len()}
    largest = int(counts.max())  # type: ignore[arg-type]  # value_counts над непорожньою серією дає ціле
    shares = counts.cast(pl.Float64) / known.len()
    hhi = float((shares * shares).sum())
    max_criterion = (
        judge(names[0], largest, cap, Comparator.AT_MOST, details=details)
        if cap is not None
        else reported(names[0], largest, details=details)
    )
    return (
        max_criterion,
        reported(names[1], known.n_unique(), details=details),
        reported(names[2], hhi, details=details),
    )


def distinct_scores_criterion(
    top: pl.DataFrame, population: pl.DataFrame, minimum: int | None, *, blocked: str | None
) -> Criterion:
    """Кількість різних значень бала в топі та зв'язки на межі топу як ознака плато."""
    name = "distinct_scores"
    comparator = Comparator.AT_LEAST if minimum is not None else None
    if blocked is not None:
        return not_computed(name, blocked, minimum, comparator)
    scores = top.get_column(SCORE)
    # Межа - останній рядок списку: у продуктовому порядку це не обов'язково найменший бал топу
    boundary = scores[-1]
    # Процедури з балом межі, що лишились поза топом: склад топу на плато визначає тайбрейк, а не бал
    ties_outside = population.filter(pl.col(SCORE) == boundary).height - top.filter(pl.col(SCORE) == boundary).height
    details = {
        "score_max": float(scores.max()),  # type: ignore[arg-type]  # max непорожньої серії Float64 - число
        "score_min": float(scores.min()),  # type: ignore[arg-type]  # min непорожньої серії Float64 - число
        "boundary_score": float(boundary),
        "boundary_ties_outside_top": ties_outside,
    }
    distinct = scores.n_unique()
    if minimum is None:
        return reported(name, distinct, details=details)
    return judge(name, distinct, minimum, Comparator.AT_LEAST, details=details)


def jaccard_criterion(
    main: frozenset[str], replicas: Sequence[frozenset[str]], minimum: float | None, *, blocked: str | None
) -> Criterion:
    """Середня подібність Жаккара топу з топами реплік скорингу і перцентильний 95 % ДІ; без порога - звіт."""
    name = "bootstrap_jaccard"
    comparator = Comparator.AT_LEAST if minimum is not None else None
    if blocked is not None:
        return not_computed(name, blocked, minimum, comparator)
    if not replicas:
        return not_computed(name, "реплік скорингу немає", minimum, comparator)
    values = [len(main & replica) / len(main | replica) for replica in replicas]
    # Перцентильний інтервал з однієї репліки не визначений
    low, high = (float(bound) for bound in np.quantile(values, _CI_BOUNDS)) if len(values) > 1 else (None, None)
    details = {"replicates": len(values), "ci_low": low, "ci_high": high, "ci_level": 0.95}
    mean = math.fsum(values) / len(values)
    if minimum is None:
        return reported(name, mean, details=details)
    return judge(name, mean, minimum, Comparator.AT_LEAST, details=details)


def _r2_criterion(name: str, population: pl.DataFrame, limit: float, fallback: str) -> Criterion:
    """R² лінійної регресії бала на log_amount як заміна частки дисперсії за відсутності внесків."""
    details: dict[str, object] = {"method": AmountShareMethod.R2_ON_LOG_AMOUNT.value, "fallback_reason": fallback}
    rows = population.filter(pl.col(LOG_AMOUNT).is_not_null()).select(SCORE, LOG_AMOUNT)
    details["n"] = rows.height
    if rows.height < _MIN_CORRELATION_ROWS:
        return not_computed(name, "менше трьох процедур із сумою в гривнях", limit, Comparator.AT_MOST, details=details)
    if rows.get_column(SCORE).n_unique() < 2 or rows.get_column(LOG_AMOUNT).n_unique() < 2:
        return not_computed(name, "бал або сума сталі в сукупності", limit, Comparator.AT_MOST, details=details)
    r = _item(rows.select(pl.corr(SCORE, LOG_AMOUNT)))
    return judge(name, None if r is None else r * r, limit, Comparator.AT_MOST, details=details)


def _binary_shares(top: pl.DataFrame, population: pl.DataFrame, column: str) -> _BinaryShares | None:
    """Частки ознаки в топі й сукупності серед рядків, де ознака відома."""
    top_values = top.get_column(column).drop_nulls().cast(pl.Int64)
    pop_values = population.get_column(column).drop_nulls().cast(pl.Int64)
    if top_values.is_empty() or pop_values.is_empty():
        return None
    positives = int(pop_values.sum())
    return _BinaryShares(
        p_top=int(top_values.sum()) / top_values.len(),
        p_pop=positives / pop_values.len(),
        positives=positives,
        population=pop_values.len(),
        size=top_values.len(),
    )


def _binary_control(shares: _BinaryShares, replicates: int, seed: Sequence[int]) -> FloatArray:
    """Частки ознаки у випадкових топах того ж розміру: вибірка без повернення з тієї ж сукупності."""
    rng = np.random.default_rng(list(seed))
    negatives = shares.population - shares.positives
    draws = rng.hypergeometric(shares.positives, negatives, shares.size, size=replicates)
    return draws.astype(np.float64) / shares.size


def _control_summary(values: FloatArray, replicates: int, seed: Sequence[int]) -> dict[str, object]:
    """Середнє й p95 показника для випадкових топів."""
    return {
        "replicates": replicates,
        "seed": list(seed),
        "mean": float(values.mean()),
        "p95": float(np.quantile(values, _CONTROL_UPPER)),
    }


def _bound(control: Mapping[str, object], key: str) -> float | None:
    """Межа контрольного розподілу або None, якщо її не визначено."""
    value = control.get(key)
    return float(value) if isinstance(value, int | float) else None


def _month_counts(frame: pl.DataFrame) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    """Кількість процедур за календарними місяцями 1-12."""
    months = frame.get_column(MONTH).drop_nulls().cast(pl.Int64).to_numpy()
    return np.bincount(months - 1, minlength=_MONTHS).astype(np.int64)


def _month_control(
    pop_counts: np.ndarray[tuple[int], np.dtype[np.int64]], size: int, replicates: int, seed: Sequence[int]
) -> dict[str, object]:
    """Розподіл показників місячного зсуву для випадкових топів того ж розміру з тієї ж сукупності."""
    rng = np.random.default_rng(list(seed))
    draws = rng.multivariate_hypergeometric(pop_counts, size, size=replicates).astype(np.float64) / size
    p_pop = pop_counts / pop_counts.sum()
    present = p_pop > 0
    tvd = 0.5 * np.abs(draws - p_pop).sum(axis=1)
    max_ratio = (draws[:, present] / p_pop[present]).max(axis=1)
    december = (
        float(np.quantile(draws[:, _DECEMBER_INDEX] / p_pop[_DECEMBER_INDEX], _CONTROL_LOWER))
        if p_pop[_DECEMBER_INDEX] > 0
        else None
    )
    return {
        "replicates": replicates,
        "seed": list(seed),
        "tvd_mean": float(tvd.mean()),
        "tvd_p95": float(np.quantile(tvd, _CONTROL_UPPER)),
        "max_ratio_p95": float(np.quantile(max_ratio, _CONTROL_UPPER)),
        "december_ratio_p05": december,
    }


def _not_computed_all(
    names: tuple[str, str, str], limits: tuple[tuple[float, Comparator], ...], reason: str
) -> tuple[Criterion, Criterion, Criterion]:
    """Позначає всі місячні критерії як необчислені з однією причиною."""
    first, second, third = (not_computed(name, reason, *limit) for name, limit in zip(names, limits, strict=True))
    return first, second, third


def _variance(series: pl.Series) -> float:
    """Генеральна дисперсія серії; частка дисперсії не залежить від поправки на ступені свободи."""
    value = series.var(ddof=0)
    return float(value) if isinstance(value, int | float) else 0.0


def _item(frame: pl.DataFrame) -> float | None:
    """Скалярний результат кореляції; NaN означає невизначену кореляцію."""
    value = frame.item()
    return float(value) if isinstance(value, int | float) and math.isfinite(value) else None
