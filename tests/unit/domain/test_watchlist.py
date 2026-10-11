from datetime import date

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.indicators.watchlist import (
    IndicatorLevel,
    RuleState,
    WatchlistAssessment,
    WatchlistRules,
    assess,
    buyer_concentration_state,
    fired_count,
    fired_rules,
    indicator_level,
    pair_repeat_state,
    queue_sort_key,
    salient_band_state,
    series_crossing_state,
)

_F = RuleState.FIRED
_N = RuleState.NOT_FIRED
_U = RuleState.UNKNOWN
_L1 = IndicatorLevel.I1
_L2 = IndicatorLevel.I2
_L3 = IndicatorLevel.I3

# Кінець смуги відкладеного розкриття приходить ззовні; тут - значення з довідника порогів.
_CENSOR_END = date(2022, 10, 18)
_AFTER_CENSOR = date(2024, 3, 1)
_INSIDE_CENSOR_WINDOW = date(2023, 5, 1)


def _concentration(
    hhi: float | None = 0.4,
    support: int | None = 10,
    regime_date: date = _AFTER_CENSOR,
    rules: WatchlistRules | None = None,
) -> RuleState:
    """Стан правила I3 з типовими входами; тест перевизначає лише те, що перевіряє."""
    return buyer_concentration_state(hhi, support, regime_date, _CENSOR_END, rules or WatchlistRules())


def _assess(**overrides: object) -> WatchlistAssessment:
    """Оцінка процедури з типовими сирими входами; перевизначається лише те, що перевіряє тест."""
    fields: dict[str, object] = {
        "series_sum_crosses_threshold": 1,
        "in_salient_band_1pct": 0,
        "buyer_hhi_window": 0.3,
        "buyer_history_support_365d": 6,
        "pair_prior_count_365d": 3,
        "regime_date": _AFTER_CENSOR,
        "deferred_censor_end": _CENSOR_END,
    }
    fields.update(overrides)
    return assess(**fields)  # type: ignore[arg-type]  # словник перевизначень типізувати нічим


def test_rules_when_defaults_used_then_published_rule_set():
    rules = WatchlistRules()

    published = (rules.hhi_min, rules.min_buyer_procedures, rules.pair_min, rules.version)

    assert published == (0.25, 5, 3, "rules_v1")


# ── I1: серія перетинає поріг ──────────────────────────────────────────────


def test_series_crossing_when_flag_is_one_then_fired():
    flag = 1

    state = series_crossing_state(flag)

    assert state is RuleState.FIRED


def test_series_crossing_when_flag_is_zero_then_not_fired():
    flag = 0

    state = series_crossing_state(flag)

    assert state is RuleState.NOT_FIRED


def test_series_crossing_when_flag_is_null_then_unknown():
    flag = None

    state = series_crossing_state(flag)

    assert state is RuleState.UNKNOWN


@pytest.mark.parametrize("flag", [2, -1])
def test_series_crossing_when_flag_outside_zero_one_then_schema_error(flag: int) -> None:
    with pytest.raises(SchemaError):
        series_crossing_state(flag)


# ── I2: сума в смузі 1 % під порогом ───────────────────────────────────────


def test_salient_band_when_flag_is_one_then_fired():
    flag = 1

    state = salient_band_state(flag)

    assert state is RuleState.FIRED


def test_salient_band_when_flag_is_zero_then_not_fired():
    flag = 0

    state = salient_band_state(flag)

    assert state is RuleState.NOT_FIRED


def test_salient_band_when_flag_is_null_then_unknown():
    flag = None

    state = salient_band_state(flag)

    assert state is RuleState.UNKNOWN


@pytest.mark.parametrize("flag", [2, -1])
def test_salient_band_when_flag_outside_zero_one_then_schema_error(flag: int) -> None:
    with pytest.raises(SchemaError):
        salient_band_state(flag)


# ── I3: концентрація витрат замовника ──────────────────────────────────────


def test_buyer_concentration_when_hhi_above_minimum_and_support_sufficient_then_fired():
    hhi, support = 0.4, 10

    state = _concentration(hhi=hhi, support=support)

    assert state is RuleState.FIRED


def test_buyer_concentration_when_hhi_below_minimum_then_not_fired():
    hhi = 0.1

    state = _concentration(hhi=hhi)

    assert state is RuleState.NOT_FIRED


def test_buyer_concentration_when_minimum_raised_by_rules_then_not_fired():
    rules = WatchlistRules(hhi_min=0.5)

    state = _concentration(hhi=0.4, rules=rules)

    assert state is RuleState.NOT_FIRED


def test_buyer_concentration_when_support_minimum_raised_by_rules_then_not_fired():
    rules = WatchlistRules(min_buyer_procedures=20)

    state = _concentration(support=10, rules=rules)

    assert state is RuleState.NOT_FIRED


def test_buyer_concentration_when_full_monopoly_then_fired():
    hhi = 1.0

    state = _concentration(hhi=hhi)

    assert state is RuleState.FIRED


def test_buyer_concentration_when_censor_end_passed_later_then_window_follows_parameter():
    # 31.01.2023 + 365 днів = 31.01.2024: вікно ще торкається смуги, наступний день - уже ні.
    censor_end = date(2023, 1, 31)

    touching = buyer_concentration_state(0.4, 10, date(2024, 1, 31), censor_end)
    clear = buyer_concentration_state(0.4, 10, date(2024, 2, 1), censor_end)

    assert (touching, clear) == (RuleState.UNKNOWN, RuleState.FIRED)


def test_buyer_concentration_when_hhi_is_null_then_unknown():
    hhi = None

    state = _concentration(hhi=hhi)

    assert state is RuleState.UNKNOWN


def test_buyer_concentration_when_hhi_null_and_support_low_then_unknown_not_not_fired():
    hhi, support = None, 2

    state = _concentration(hhi=hhi, support=support)

    assert state is RuleState.UNKNOWN


def test_buyer_concentration_when_support_is_null_then_unknown():
    support = None

    state = _concentration(hhi=0.9, support=support)

    assert state is RuleState.UNKNOWN


def test_buyer_concentration_when_regime_date_inside_deferred_band_then_unknown():
    regime_date = date(2022, 6, 1)

    state = _concentration(hhi=0.9, regime_date=regime_date)

    assert state is RuleState.UNKNOWN


def test_buyer_concentration_when_window_overlaps_deferred_and_support_low_then_unknown_not_not_fired():
    # Без цензури мала кількість процедур дала б not_fired; цензура вікна має пріоритет.
    hhi, support = 0.1, 2

    state = _concentration(hhi=hhi, support=support, regime_date=_INSIDE_CENSOR_WINDOW)

    assert state is RuleState.UNKNOWN


@pytest.mark.parametrize("hhi", [1.2, -0.1, float("nan")])
def test_buyer_concentration_when_hhi_outside_unit_interval_then_schema_error(hhi: float) -> None:
    with pytest.raises(SchemaError):
        _concentration(hhi=hhi)


def test_buyer_concentration_when_support_negative_then_schema_error():
    with pytest.raises(SchemaError):
        _concentration(support=-1)


def test_buyer_concentration_when_hhi_equals_minimum_then_fired():
    hhi = 0.25

    state = _concentration(hhi=hhi)

    assert state is RuleState.FIRED


def test_buyer_concentration_when_hhi_just_below_minimum_then_not_fired():
    hhi = 0.2499

    state = _concentration(hhi=hhi)

    assert state is RuleState.NOT_FIRED


def test_buyer_concentration_when_support_equals_minimum_then_fired():
    support = 5

    state = _concentration(hhi=0.9, support=support)

    assert state is RuleState.FIRED


def test_buyer_concentration_when_support_one_below_minimum_then_not_fired():
    support = 4

    state = _concentration(hhi=0.9, support=support)

    assert state is RuleState.NOT_FIRED


def test_buyer_concentration_when_window_starts_on_censor_end_then_unknown():
    # 18.10.2023 - 365 днів = 18.10.2022, тобто останній день смуги ще у вікні.
    regime_date = date(2023, 10, 18)

    state = _concentration(hhi=0.9, regime_date=regime_date)

    assert state is RuleState.UNKNOWN


def test_buyer_concentration_when_window_starts_after_censor_end_then_evaluated():
    regime_date = date(2023, 10, 19)

    state = _concentration(hhi=0.9, regime_date=regime_date)

    assert state is RuleState.FIRED


# ── I4: повторна пара ──────────────────────────────────────────────────────


def test_pair_repeat_when_many_prior_contracts_then_fired():
    count = 7

    state = pair_repeat_state(count)

    assert state is RuleState.FIRED


def test_pair_repeat_when_no_prior_contracts_then_not_fired():
    count = 0

    state = pair_repeat_state(count)

    assert state is RuleState.NOT_FIRED


def test_pair_repeat_when_minimum_raised_by_rules_then_not_fired():
    rules = WatchlistRules(pair_min=5)

    state = pair_repeat_state(4, rules)

    assert state is RuleState.NOT_FIRED


def test_pair_repeat_when_count_is_null_then_unknown():
    count = None

    state = pair_repeat_state(count)

    assert state is RuleState.UNKNOWN


def test_pair_repeat_when_count_negative_then_schema_error():
    with pytest.raises(SchemaError):
        pair_repeat_state(-1)


def test_pair_repeat_when_count_equals_minimum_then_fired():
    count = 3

    state = pair_repeat_state(count)

    assert state is RuleState.FIRED


def test_pair_repeat_when_count_one_below_minimum_then_not_fired():
    count = 2

    state = pair_repeat_state(count)

    assert state is RuleState.NOT_FIRED


# ── Рівні черги ────────────────────────────────────────────────────────────


def test_indicator_level_when_subject_and_context_rules_fired_then_level_one():
    states = (_F, _N, _F, _N)

    level = indicator_level(*states)

    assert level is IndicatorLevel.I1


def test_indicator_level_when_only_subject_rule_fired_then_level_two():
    states = (_N, _F, _N, _N)

    level = indicator_level(*states)

    assert level is IndicatorLevel.I2


def test_indicator_level_when_only_context_rule_fired_then_level_three():
    states = (_N, _N, _N, _F)

    level = indicator_level(*states)

    assert level is IndicatorLevel.I3


def test_indicator_level_when_nothing_fired_then_none():
    states = (_N, _N, _N, _N)

    level = indicator_level(*states)

    assert level is None


def test_indicator_level_when_context_rules_unknown_then_not_promoted_to_level_one():
    states = (_F, _N, _U, _U)

    level = indicator_level(*states)

    assert level is IndicatorLevel.I2


def test_indicator_level_when_subject_rules_unknown_then_not_promoted_to_level_one():
    states = (_U, _U, _F, _N)

    level = indicator_level(*states)

    assert level is IndicatorLevel.I3


def test_indicator_level_when_all_rules_unknown_then_none():
    states = (_U, _U, _U, _U)

    level = indicator_level(*states)

    assert level is None


# Очікування виписано вручну: I-1 - (I1|I2) і (I3|I4); I-2 - лише I1|I2; I-3 - лише I3|I4.
_LEVEL_TABLE: list[tuple[RuleState, RuleState, RuleState, RuleState, IndicatorLevel | None]] = [
    (_F, _F, _F, _F, _L1),
    (_F, _F, _F, _N, _L1),
    (_F, _F, _F, _U, _L1),
    (_F, _F, _N, _F, _L1),
    (_F, _F, _N, _N, _L2),
    (_F, _F, _N, _U, _L2),
    (_F, _F, _U, _F, _L1),
    (_F, _F, _U, _N, _L2),
    (_F, _F, _U, _U, _L2),
    (_F, _N, _F, _F, _L1),
    (_F, _N, _F, _N, _L1),
    (_F, _N, _F, _U, _L1),
    (_F, _N, _N, _F, _L1),
    (_F, _N, _N, _N, _L2),
    (_F, _N, _N, _U, _L2),
    (_F, _N, _U, _F, _L1),
    (_F, _N, _U, _N, _L2),
    (_F, _N, _U, _U, _L2),
    (_F, _U, _F, _F, _L1),
    (_F, _U, _F, _N, _L1),
    (_F, _U, _F, _U, _L1),
    (_F, _U, _N, _F, _L1),
    (_F, _U, _N, _N, _L2),
    (_F, _U, _N, _U, _L2),
    (_F, _U, _U, _F, _L1),
    (_F, _U, _U, _N, _L2),
    (_F, _U, _U, _U, _L2),
    (_N, _F, _F, _F, _L1),
    (_N, _F, _F, _N, _L1),
    (_N, _F, _F, _U, _L1),
    (_N, _F, _N, _F, _L1),
    (_N, _F, _N, _N, _L2),
    (_N, _F, _N, _U, _L2),
    (_N, _F, _U, _F, _L1),
    (_N, _F, _U, _N, _L2),
    (_N, _F, _U, _U, _L2),
    (_N, _N, _F, _F, _L3),
    (_N, _N, _F, _N, _L3),
    (_N, _N, _F, _U, _L3),
    (_N, _N, _N, _F, _L3),
    (_N, _N, _N, _N, None),
    (_N, _N, _N, _U, None),
    (_N, _N, _U, _F, _L3),
    (_N, _N, _U, _N, None),
    (_N, _N, _U, _U, None),
    (_N, _U, _F, _F, _L3),
    (_N, _U, _F, _N, _L3),
    (_N, _U, _F, _U, _L3),
    (_N, _U, _N, _F, _L3),
    (_N, _U, _N, _N, None),
    (_N, _U, _N, _U, None),
    (_N, _U, _U, _F, _L3),
    (_N, _U, _U, _N, None),
    (_N, _U, _U, _U, None),
    (_U, _F, _F, _F, _L1),
    (_U, _F, _F, _N, _L1),
    (_U, _F, _F, _U, _L1),
    (_U, _F, _N, _F, _L1),
    (_U, _F, _N, _N, _L2),
    (_U, _F, _N, _U, _L2),
    (_U, _F, _U, _F, _L1),
    (_U, _F, _U, _N, _L2),
    (_U, _F, _U, _U, _L2),
    (_U, _N, _F, _F, _L3),
    (_U, _N, _F, _N, _L3),
    (_U, _N, _F, _U, _L3),
    (_U, _N, _N, _F, _L3),
    (_U, _N, _N, _N, None),
    (_U, _N, _N, _U, None),
    (_U, _N, _U, _F, _L3),
    (_U, _N, _U, _N, None),
    (_U, _N, _U, _U, None),
    (_U, _U, _F, _F, _L3),
    (_U, _U, _F, _N, _L3),
    (_U, _U, _F, _U, _L3),
    (_U, _U, _N, _F, _L3),
    (_U, _U, _N, _N, None),
    (_U, _U, _N, _U, None),
    (_U, _U, _U, _F, _L3),
    (_U, _U, _U, _N, None),
    (_U, _U, _U, _U, None),
]


def test_level_table_when_enumerated_then_covers_every_state_combination_once():
    combinations = [row[:4] for row in _LEVEL_TABLE]

    unique = set(combinations)

    assert (len(combinations), len(unique)) == (81, 81)


@pytest.mark.parametrize(("i1", "i2", "i3", "i4", "expected"), _LEVEL_TABLE)
def test_indicator_level_when_states_from_table_then_expected_level(
    i1: RuleState, i2: RuleState, i3: RuleState, i4: RuleState, expected: IndicatorLevel | None
) -> None:
    states = (i1, i2, i3, i4)

    level = indicator_level(*states)

    assert level is expected


@pytest.mark.parametrize(
    ("level", "expected"), [(IndicatorLevel.I1, "I-1"), (IndicatorLevel.I2, "I-2"), (IndicatorLevel.I3, "I-3")]
)
def test_level_label_when_rendered_then_hyphenated_name(level: IndicatorLevel, expected: str) -> None:
    label = level.label

    assert label == expected


# ── Підсумок спрацювань ────────────────────────────────────────────────────


def test_fired_count_when_all_rules_fired_then_four():
    states = (_F, _F, _F, _F)

    count = fired_count(*states)

    assert count == 4


def test_fired_count_when_mixed_states_then_only_fired_counted():
    states = (_F, _U, _N, _F)

    count = fired_count(*states)

    assert count == 2


def test_fired_count_when_all_rules_unknown_then_zero():
    states = (_U, _U, _U, _U)

    count = fired_count(*states)

    assert count == 0


def test_fired_rules_when_all_rules_fired_then_fixed_order():
    states = (_F, _F, _F, _F)

    names = fired_rules(*states)

    assert names == ("I1", "I2", "I3", "I4")


def test_fired_rules_when_middle_rules_fired_then_names_in_rule_order():
    states = (_N, _F, _F, _U)

    names = fired_rules(*states)

    assert names == ("I2", "I3")


def test_fired_rules_when_nothing_fired_then_empty():
    states = (_U, _N, _U, _N)

    names = fired_rules(*states)

    assert names == ()


# ── Наскрізна оцінка ───────────────────────────────────────────────────────


def test_assess_when_series_concentration_and_pair_fired_then_level_one_with_three_rules():
    expected = WatchlistAssessment(
        i1=_F, i2=_N, i3=_F, i4=_F, level=IndicatorLevel.I1, fired_count=3, fired_rules=("I1", "I3", "I4")
    )

    result = _assess()

    assert result == expected


def test_assess_when_only_salient_band_fired_then_level_two():
    expected = WatchlistAssessment(
        i1=_N, i2=_F, i3=_N, i4=_N, level=IndicatorLevel.I2, fired_count=1, fired_rules=("I2",)
    )

    result = _assess(
        series_sum_crosses_threshold=0, in_salient_band_1pct=1, buyer_hhi_window=0.1, pair_prior_count_365d=1
    )

    assert result == expected


def test_assess_when_custom_rules_passed_then_thresholds_follow_rules():
    rules = WatchlistRules(hhi_min=0.5, pair_min=10)

    result = _assess(rules=rules)

    assert (result.i3, result.i4, result.level) == (_N, _N, IndicatorLevel.I2)


def test_assess_when_all_inputs_null_then_unknown_states_and_no_level():
    expected = WatchlistAssessment(i1=_U, i2=_U, i3=_U, i4=_U, level=None, fired_count=0, fired_rules=())

    result = _assess(
        series_sum_crosses_threshold=None,
        in_salient_band_1pct=None,
        buyer_hhi_window=None,
        buyer_history_support_365d=None,
        pair_prior_count_365d=None,
    )

    assert result == expected


def test_assess_when_concentration_window_censored_then_level_from_remaining_rules():
    # I3 спрацював би (HHI 0,9 на 20 процедурах), але вікно торкається смуги відкладеного розкриття.
    result = _assess(
        regime_date=_INSIDE_CENSOR_WINDOW, buyer_hhi_window=0.9, buyer_history_support_365d=20, pair_prior_count_365d=2
    )

    assert (result.i3, result.level, result.fired_rules) == (_U, IndicatorLevel.I2, ("I1",))


# ── Ключ сортування черги ──────────────────────────────────────────────────


def test_queue_sort_key_when_sorting_synthetic_queue_then_level_count_date_desc_id_order():
    # Очікуваний порядок: рівень ↑, кількість правил ↓, дата ↓, tender_id ↑.
    rows = [
        ("level2", IndicatorLevel.I2, 2, date(2024, 1, 10), "T-b"),
        ("old_l1", IndicatorLevel.I1, 2, date(2023, 12, 1), "T-z"),
        ("three_rules", IndicatorLevel.I1, 3, date(2023, 11, 1), "T-y"),
        ("fresh_x", IndicatorLevel.I1, 2, date(2024, 2, 1), "T-x"),
        ("fresh_a", IndicatorLevel.I1, 2, date(2024, 2, 1), "T-a"),
        ("level3", IndicatorLevel.I3, 1, date(2025, 1, 1), "T-c"),
    ]

    ordered = sorted(rows, key=lambda row: queue_sort_key(row[1], row[2], row[3], row[4]))

    assert [row[0] for row in ordered] == ["three_rules", "fresh_a", "fresh_x", "old_l1", "level2", "level3"]
