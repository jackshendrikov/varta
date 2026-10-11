from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError
from tests.watchlist_api_fixtures import (
    DATASET_ID,
    TENDER_1,
    TENDER_2,
    THRESHOLDS_SHA,
    WATCHLIST_ID,
    entry,
    legal_rule,
    publication,
    series_entry,
)

from varta.api.watchlist_presenters import (
    DISCLOSURE_LABELS,
    NO_CATEGORY_REASON,
    NO_RULE_REASON,
    NO_THRESHOLD_REASON,
    NOT_UAH_REASON,
    OBLIGATION_LABELS,
    card_indicators,
    disclosure_label,
    legal_context,
    legal_key,
    obligation_label,
    rule_states,
    watchlist_item,
    watchlist_rules,
    watchlist_summary,
)
from varta.core.exceptions import ApiError
from varta.models.api.indicators import LegalContext

_UAH_ROW = {"currency": "UAH", "threshold_applied": "50000.00", "category": "goods", "regime_date": date(2024, 3, 1)}


@pytest.mark.parametrize(
    ("code", "label"),
    [
        ("report", "Прямий договір зі звітом про договір"),
        ("simplified", "Спрощена закупівля"),
        ("open_tender", "Відкриті торги"),
        ("law_applies", "Закон застосовується в повному обсязі"),
    ],
)
def test_obligation_label_when_known_code_then_ukrainian_wording_from_reference(code, label):
    assert obligation_label(code) == label


def test_obligation_label_when_unknown_code_then_code_verbatim():
    assert obligation_label("ecatalog") == "ecatalog"


def test_labels_when_reference_vocabulary_then_every_value_is_covered():
    assert set(OBLIGATION_LABELS) == {"report", "simplified", "open_tender", "law_applies"}
    assert set(DISCLOSURE_LABELS) == {"mandatory", "voluntary", "deferred"}
    assert disclosure_label("other") == "other"


def test_item_when_band_rule_fired_then_money_level_and_threshold_evidence_mapped():
    # Act
    item = watchlist_item(entry())

    # Assert
    assert (item.level, item.level_label, item.fired_count, item.buyer_rank) == (2, "I-2", 1, 1)
    assert item.amount.amount == Decimal("99500.00") and item.amount.currency == "UAH"
    assert item.buyer is not None and item.buyer.id == "11111111"
    assert item.rule_states.model_dump() == {"i1": "not_fired", "i2": "fired", "i3": "unknown", "i4": "not_fired"}
    [rule] = item.rules
    assert (rule.code, rule.state) == ("I2", "fired")
    assert rule.threshold is not None and rule.threshold.basis == "band"
    assert rule.threshold.value_to_threshold_ratio == 0.995
    assert "99 500.00 грн" in rule.summary and "0.995" in rule.summary and "100 000.00 грн" in rule.summary
    assert (rule.series, rule.buyer, rule.pair) == (None, None, None)


def test_item_when_no_buyer_then_buyer_null_and_buyer_rank_null():
    # Arrange
    row = entry(
        buyer_id=None,
        buyer_name=None,
        buyer_rank=None,
        level=3,
        i2_state="not_fired",
        i4_state="fired",
        pair_prior_count_365d=3,
        pair_censored_365d=False,
        threshold_amount=None,
        threshold_basis=None,
        value_to_threshold_ratio=None,
    )

    # Act
    item = watchlist_item(row)

    # Assert
    assert item.buyer is None and item.buyer_rank is None
    assert item.level_label == "I-3"


def test_rules_when_series_and_buyer_fired_then_series_threshold_and_buyer_evidence_present():
    # Act
    rules = watchlist_rules(series_entry())

    # Assert
    assert [rule.code for rule in rules] == ["I1", "I3"]
    first, second = rules
    assert first.threshold is not None and first.threshold.basis == "series"
    assert first.series is not None and first.series.total is not None
    assert (first.series.series_id, first.series.n_members) == ("S1", 2)
    assert first.series.total.amount == Decimal("120000.00")
    assert first.series.member_ids == [TENDER_1, TENDER_2]
    assert second.buyer is not None
    assert (second.buyer.hhi, second.buyer.top_supplier_share, second.buyer.procedures_365d) == (0.4, 0.8, 12)
    assert "80 %" in second.summary.replace(" ", " ") or "80%" in second.summary


def test_rules_when_series_and_band_both_fired_then_both_prepared_thresholds_present():
    # Arrange
    row = series_entry(i2_state="fired", threshold_basis="band", value_to_threshold_ratio=0.995)

    # Act
    rules = {rule.code: rule for rule in watchlist_rules(row)}

    # Assert
    assert rules["I1"].threshold is not None and rules["I1"].threshold.basis == "series"
    assert rules["I2"].threshold is not None and rules["I2"].threshold.basis == "band"


def test_rules_when_pair_window_censored_then_lower_bound_stated():
    # Arrange
    row = entry(i2_state="not_fired", i4_state="fired", pair_prior_count_365d=3, pair_censored_365d=True)

    # Act
    [rule] = watchlist_rules(row)

    # Assert
    assert rule.pair is not None and (rule.pair.prior_count_365d, rule.pair.censored) == (3, True)
    assert "нижня оцінка" in rule.summary


def test_rules_when_states_unknown_or_not_fired_then_not_listed():
    assert watchlist_rules(entry(i2_state="unknown")) == []


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan"), float("inf")])
def test_rules_when_buyer_share_implausible_then_null_not_zero(bad):
    # Act
    rules = watchlist_rules(series_entry(buyer_hhi_window=bad, top_supplier_share_window=bad))

    # Assert
    buyer = next(rule.buyer for rule in rules if rule.code == "I3")
    assert buyer is not None and buyer.hhi is None and buyer.top_supplier_share is None


def test_rule_states_when_row_then_all_four_states_exposed():
    assert rule_states(series_entry()).model_dump() == {
        "i1": "fired",
        "i2": "not_fired",
        "i3": "fired",
        "i4": "not_fired",
    }


def test_item_when_state_outside_vocabulary_then_rejected():
    with pytest.raises(ValidationError):
        watchlist_item(entry(i1_state="maybe"))


def test_rules_when_series_member_ids_missing_then_empty_list():
    [rule] = watchlist_rules(series_entry(i3_state="not_fired", series_member_ids=None))
    assert rule.series is not None and rule.series.member_ids == []


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"currency": "USD"}, NOT_UAH_REASON),
        ({"currency": None}, NOT_UAH_REASON),
        ({"threshold_applied": None}, NO_THRESHOLD_REASON),
        ({"category": None}, NO_CATEGORY_REASON),
        ({"category": ""}, NO_CATEGORY_REASON),
    ],
)
def test_legal_key_when_lookup_impossible_then_reason_text(overrides, expected):
    assert legal_key({**_UAH_ROW, **overrides}) == expected


def test_legal_key_when_applicable_then_date_category_and_exact_decimal():
    assert legal_key(_UAH_ROW) == (date(2024, 3, 1), "goods", Decimal("50000.00"))


def test_legal_context_when_rule_found_then_range_labels_period_and_source_mapped():
    # Act
    context = legal_context(legal_rule(), series_entry())

    # Assert
    assert isinstance(context, LegalContext)
    assert context.threshold.amount == Decimal("50000.00")
    assert context.range.upper is not None
    assert (context.range.lower.amount, context.range.upper.amount) == (Decimal("50000.00"), Decimal("100000.00"))
    assert (context.obligation, context.obligation_label) == ("report", "Прямий договір зі звітом про договір")
    assert (context.disclosure, context.disclosure_label) == ("mandatory", "Оприлюднення обов'язкове")
    assert (context.valid_from, context.valid_to) == (date(2022, 10, 19), date(2026, 8, 31))
    assert (context.legal_source, context.legal_article) == ("Постанова КМУ від 12.10.2022 № 1178", "п. 11")
    assert context.rule_version == THRESHOLDS_SHA
    assert context.value_to_threshold_ratio == 1.99
    assert context.ratio_threshold is not None and context.ratio_threshold.amount == Decimal("50000.00")


def test_legal_context_when_open_ended_range_without_article_then_nulls_not_empty_strings():
    # Act
    context = legal_context(
        legal_rule(upper_threshold=None, valid_to=None, legal_article="", obligation="ecatalog"), None
    )

    # Assert
    assert context.range.upper is None and context.valid_to is None and context.legal_article is None
    assert context.obligation_label == "ecatalog"
    assert context.value_to_threshold_ratio is None and context.ratio_threshold is None


def test_legal_context_when_entry_without_threshold_then_ratio_null():
    # Arrange
    row = entry(legal_threshold=None, legal_value_to_threshold_ratio=None)

    # Act
    context = legal_context(legal_rule(), row)

    # Assert
    assert context.value_to_threshold_ratio is None and context.ratio_threshold is None


def test_card_when_no_entry_and_no_rule_then_level_null_rules_empty_and_default_reason():
    # Act
    card = card_indicators(None, None, None)

    # Assert
    assert card.indicator_level is None and card.watchlist_rules == [] and card.legal_context is None
    assert card.legal_context_unavailable_reason == NO_RULE_REASON


def test_card_when_entry_and_rule_then_level_rules_and_context_without_reason():
    # Act
    card = card_indicators(entry(), legal_rule(), None)

    # Assert
    assert card.indicator_level == 2 and [r.code for r in card.watchlist_rules] == ["I2"]
    assert card.legal_context is not None and card.legal_context_unavailable_reason is None


def test_card_when_reason_given_then_context_null_with_that_reason():
    card = card_indicators(None, None, NOT_UAH_REASON)
    assert card.legal_context is None and card.legal_context_unavailable_reason == NOT_UAH_REASON


def test_summary_when_manifest_complete_then_levels_rules_and_coverage_carried_over():
    # Act
    summary = watchlist_summary(publication())

    # Assert
    assert (summary.watchlist.dataset_id, summary.watchlist.watchlist_id) == (DATASET_ID, WATCHLIST_ID)
    assert [(item.level, item.level_label, item.count, item.share) for item in summary.levels] == [
        (1, "I-1", 10, 0.1),
        (2, "I-2", 30, 0.3),
        (3, "I-3", 5, 0.05),
    ]
    assert [(r.code, r.fired, r.not_fired, r.unknown) for r in summary.rules][0] == ("I1", 12, 80, 8)
    assert summary.coverage.candidates == 100 and summary.coverage.queue_rows == 45
    assert summary.coverage.default_list_rows == 30 and summary.coverage.buyers == 20
    assert (summary.coverage.without_features_row, summary.coverage.i1_without_series) == (3, 1)
    assert summary.coverage.funnel["fact_tender"] == 1000


def test_summary_when_level_share_missing_then_null_share():
    # Arrange
    row = publication()
    row["manifest"]["coverage"]["levels"]["I-1"]["share"] = None

    # Act
    summary = watchlist_summary(row)

    # Assert
    assert summary.levels[0].share is None


@pytest.mark.parametrize("missing", ["coverage", "levels", "rules", "candidates", "queue", "i1_series", "funnel"])
def test_summary_when_manifest_section_missing_then_typed_unavailable(missing):
    # Arrange
    row = publication()
    if missing == "coverage":
        del row["manifest"]["coverage"]
    else:
        del row["manifest"]["coverage"][missing]

    # Act / Assert
    with pytest.raises(ApiError) as caught:
        watchlist_summary(row)
    assert (caught.value.status_code, caught.value.code) == (503, "watchlist_unavailable")


def test_summary_when_manifest_counter_not_numeric_then_typed_unavailable():
    # Arrange
    row = publication()
    row["manifest"]["coverage"]["candidates"]["n"] = "many"

    # Act / Assert
    with pytest.raises(ApiError) as caught:
        watchlist_summary(row)
    assert caught.value.code == "watchlist_unavailable"
