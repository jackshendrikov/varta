from dataclasses import dataclass
from datetime import date, timedelta
from enum import IntEnum, StrEnum
from typing import Final

from varta.core.exceptions import SchemaError

# Вікна HHI і кількості процедур мають однакову тривалість, але різні бази спостережень.
_BUYER_WINDOW: Final = timedelta(days=365)
_RULE_NAMES: Final = ("I1", "I2", "I3", "I4")


class RuleState(StrEnum):
    """Визначає стан предметного правила; невідоме значення не прирівнюється до неспрацювання."""

    FIRED = "fired"
    NOT_FIRED = "not_fired"
    UNKNOWN = "unknown"


class IndicatorLevel(IntEnum):
    """Визначає рівень черги перевірки; менше значення означає вищий пріоритет."""

    I1 = 1
    I2 = 2
    I3 = 3

    @property
    def label(self) -> str:
        """Повертає рядкову мітку рівня для відображення."""
        return f"I-{self.value}"


@dataclass(slots=True, frozen=True)
class WatchlistRules:
    """Містить параметри предметних правил і версію їхнього набору."""

    hhi_min: float = 0.25
    min_buyer_procedures: int = 5
    pair_min: int = 3
    version: str = "rules_v1"


DEFAULT_RULES: Final = WatchlistRules()


@dataclass(slots=True, frozen=True)
class WatchlistAssessment:
    """Містить стани правил I1-I4, рівень черги та перелік спрацьованих правил процедури."""

    i1: RuleState
    i2: RuleState
    i3: RuleState
    i4: RuleState
    level: IndicatorLevel | None
    fired_count: int
    fired_rules: tuple[str, ...]


def series_crossing_state(series_sum_crosses_threshold: int | None) -> RuleState:
    """Повертає стан правила I1: сума серії процедур перетинає поріг."""
    return _flag_state("series_sum_crosses_threshold", series_sum_crosses_threshold)


def salient_band_state(in_salient_band_1pct: int | None) -> RuleState:
    """Повертає стан правила I2: очікувана вартість у смузі 1 % під порогом."""
    return _flag_state("in_salient_band_1pct", in_salient_band_1pct)


def buyer_concentration_state(
    buyer_hhi_window: float | None,
    buyer_history_support_365d: int | None,
    regime_date: date,
    deferred_censor_end: date,
    rules: WatchlistRules = DEFAULT_RULES,
) -> RuleState:
    """Повертає стан правила I3: концентрація витрат замовника за річне вікно."""
    if buyer_hhi_window is not None and not 0.0 <= buyer_hhi_window <= 1.0:
        raise SchemaError(f"watchlist: buyer_hhi_window має лежати в [0, 1], отримано {buyer_hhi_window}")
    _check_count("buyer_history_support_365d", buyer_history_support_365d)
    if buyer_hhi_window is None:
        return RuleState.UNKNOWN
    # Вікно, що торкається смуги відкладеного розкриття, бачить неповний портфель замовника.
    if regime_date - _BUYER_WINDOW <= deferred_censor_end:
        return RuleState.UNKNOWN
    if buyer_history_support_365d is None:
        return RuleState.UNKNOWN
    if buyer_history_support_365d < rules.min_buyer_procedures:
        return RuleState.NOT_FIRED
    return RuleState.FIRED if buyer_hhi_window >= rules.hhi_min else RuleState.NOT_FIRED


def pair_repeat_state(pair_prior_count_365d: int | None, rules: WatchlistRules = DEFAULT_RULES) -> RuleState:
    """Повертає стан правила I4: повторна взаємодія пари замовник-постачальник."""
    _check_count("pair_prior_count_365d", pair_prior_count_365d)
    if pair_prior_count_365d is None:
        return RuleState.UNKNOWN
    # Цензуроване вікно дає нижню оцінку лічильника, тож досягнутий мінімум лишається спрацюванням.
    return RuleState.FIRED if pair_prior_count_365d >= rules.pair_min else RuleState.NOT_FIRED


def indicator_level(i1: RuleState, i2: RuleState, i3: RuleState, i4: RuleState) -> IndicatorLevel | None:
    """Визначає рівень черги за спрацьованими правилами; невідомі стани рівень не підвищують."""
    subject = RuleState.FIRED in (i1, i2)
    context = RuleState.FIRED in (i3, i4)
    if subject and context:
        return IndicatorLevel.I1
    if subject:
        return IndicatorLevel.I2
    if context:
        return IndicatorLevel.I3
    return None


def fired_count(i1: RuleState, i2: RuleState, i3: RuleState, i4: RuleState) -> int:
    """Рахує спрацьовані правила."""
    return len(fired_rules(i1, i2, i3, i4))


def fired_rules(i1: RuleState, i2: RuleState, i3: RuleState, i4: RuleState) -> tuple[str, ...]:
    """Повертає назви спрацьованих правил у фіксованому порядку I1, I2, I3, I4."""
    states = (i1, i2, i3, i4)
    return tuple(name for name, state in zip(_RULE_NAMES, states, strict=True) if state is RuleState.FIRED)


def assess(
    *,
    series_sum_crosses_threshold: int | None,
    in_salient_band_1pct: int | None,
    buyer_hhi_window: float | None,
    buyer_history_support_365d: int | None,
    pair_prior_count_365d: int | None,
    regime_date: date,
    deferred_censor_end: date,
    rules: WatchlistRules = DEFAULT_RULES,
) -> WatchlistAssessment:
    """Оцінює процедуру за правилами I1-I4 над сирими входами."""
    i1 = series_crossing_state(series_sum_crosses_threshold)
    i2 = salient_band_state(in_salient_band_1pct)
    i3 = buyer_concentration_state(
        buyer_hhi_window, buyer_history_support_365d, regime_date, deferred_censor_end, rules
    )
    i4 = pair_repeat_state(pair_prior_count_365d, rules)
    names = fired_rules(i1, i2, i3, i4)
    return WatchlistAssessment(
        i1=i1, i2=i2, i3=i3, i4=i4, level=indicator_level(i1, i2, i3, i4), fired_count=len(names), fired_rules=names
    )


def queue_sort_key(
    level: IndicatorLevel, fired_count: int, regime_date: date, tender_id: str
) -> tuple[int, int, int, str]:
    """Повертає ключ сортування черги: рівень ↑, кількість правил ↓, дата ↓, tender_id ↑."""
    return (level.value, -fired_count, -regime_date.toordinal(), tender_id)


def _flag_state(name: str, flag: int | None) -> RuleState:
    """Перетворює прапорець 0/1/NULL на стан правила."""
    if flag is None:
        return RuleState.UNKNOWN
    if flag not in (0, 1):
        raise SchemaError(f"watchlist: {name} має бути 0, 1 або NULL, отримано {flag}")
    return RuleState.FIRED if flag == 1 else RuleState.NOT_FIRED


def _check_count(name: str, count: int | None) -> None:
    """Відхиляє від'ємний лічильник процедур."""
    if count is not None and count < 0:
        raise SchemaError(f"watchlist: {name} має бути невід'ємним, отримано {count}")
