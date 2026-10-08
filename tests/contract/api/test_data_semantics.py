import json
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from varta.api.buyer_presenters import buyer_summary
from varta.api.presenters import explanation_data, subject_signals, tender_detail, tender_summary
from varta.core.exceptions import ApiError
from varta.domain.features import FEATURES
from varta.models.api.common import Meta
from varta.models.api.data import Contribution, ExplanationData, SubjectSignals, TenderSummary
from varta.models.api.queries import StatsParams, TenderParams
from varta.repository.models import SUBJECT_SIGNAL_FEATURES, DatasetSnapshot


@pytest.fixture
def meta():
    payload = json.loads(Path("tests/fixtures/api/ux.json").read_text(encoding="utf-8"))
    return Meta.model_validate(payload["meta"])


@pytest.mark.parametrize("field", ["tail_share", "top_1pct", "score_unavailable_reason"])
def test_summary_when_reference_inconsistent_then_rejected(meta, field):
    data = {
        "id": "synthetic",
        "code": "SYNTHETIC",
        "title": None,
        "buyer": None,
        "regime_date": "2023-11-01",
        "cpv": None,
        "region": None,
        "category": None,
        "segment": "A",
        "procurement_method_type": "reporting",
        "tender_value": None,
        "disclosure": "mandatory",
        "enriched": True,
        "score": "0.500000000",
        "score_unavailable_reason": None,
        "tail_count": meta.reference_n,
        "reference_n": meta.reference_n,
        "tail_share": 1.0,
        "top_1pct": False,
    }
    data[field] = {"tail_share": 0.0, "top_1pct": True, "score_unavailable_reason": "unknown"}[field]
    with pytest.raises(ValidationError):
        TenderSummary.model_validate(data)


def test_explanation_when_imputed_then_observation_and_model_value_remain_distinct(meta):
    row = {
        "score_final": "0.500000000",
        "indicators": {
            "model_id": meta.model_id,
            "explanation_space": "log_odds",
            "base_value": 0.0,
            "raw_score": 0.0,
            "output_link": "sigmoid",
            "contributions": {"amount": {"value": 2.0, "contribution": 0.0, "observed": False}},
        },
    }
    result = explanation_data(row, {"indicator_values": {"amount": None}}, meta, ["amount"])
    item = result.explanation.contributions[0]
    assert item.model_value == 2.0
    assert item.raw_value is None
    assert not item.observed
    assert item.raw_unavailable_reason


def test_explanation_when_categorical_source_available_then_original_text_preserved(meta):
    row = {
        "score_final": "0.500000000",
        "indicators": {
            "model_id": meta.model_id,
            "explanation_space": "log_odds",
            "base_value": 0.0,
            "raw_score": 0.0,
            "output_link": "sigmoid",
            "contributions": {"method_code": {"value": 2.0, "contribution": 0.0, "observed": True}},
        },
    }
    features = {"indicator_values": {"method_code": 2}, "source_fields": {"procurement_method_type": "reporting"}}
    result = explanation_data(row, features, meta, ["method_code"])
    item = result.explanation.contributions[0]
    assert item.model_value == 2.0
    assert item.raw_value == "reporting"


@pytest.mark.parametrize("corruption", ["model", "additivity", "link", "score", "extra_feature", "missing_feature"])
def test_explanation_when_corrupted_then_safe_unavailable(meta, corruption):
    row = {
        "score_final": "0.500000000",
        "indicators": {
            "model_id": meta.model_id,
            "explanation_space": "log_odds",
            "base_value": 0.0,
            "raw_score": 0.0,
            "output_link": "sigmoid",
            "contributions": {"amount": {"value": 2.0, "contribution": 0.0, "observed": False}},
        },
    }
    payload = row["indicators"]
    if corruption == "model":
        payload["model_id"] = "different"
    elif corruption == "additivity":
        payload["base_value"] = 1.0
    elif corruption == "link":
        payload["output_link"] = "identity"
    elif corruption == "score":
        row["score_final"] = "0.9"
    elif corruption == "extra_feature":
        payload["contributions"]["other"] = deepcopy(payload["contributions"]["amount"])
    else:
        payload["contributions"] = {}
    with pytest.raises(ApiError) as caught:
        explanation_data(row, {}, meta, ["amount"])
    assert caught.value.status_code == 503


@pytest.mark.parametrize(
    "values",
    [
        {"population": "catalog", "score_min": "0.1"},
        {"population": "catalog", "sort": "score_desc"},
        {"date_from": "2023-11-02", "date_to": "2023-11-01"},
        {"indicator": "imaginary", "indicator_state": "signal"},
    ],
)
def test_query_when_incompatible_then_rejected(values):
    with pytest.raises(ValidationError):
        TenderParams.model_validate(values).query()


def test_statistics_when_default_monthly_then_comparable_only():
    query = StatsParams().query("monthly")
    assert query.comparable is True
    assert query.currency == "UAH"
    assert StatsParams(comparison="all").query("monthly").comparable is None


@pytest.mark.parametrize("model", [TenderSummary, Contribution, ExplanationData])
def test_openapi_examples_when_declared_then_match_public_contract(model):
    for example in model.model_json_schema(mode="serialization")["examples"]:
        model.model_validate(example)


def _row(**overrides):
    row = {
        "tender_id": "synthetic",
        "tender_code": "SYNTHETIC",
        "regime_date": "2025-03-01",
        "segment": "A",
        "procurement_method_type": "reporting",
        "enriched": True,
        "score_final": "0.500000000",
        "tail_count": 3,
        "tail_share": 0.03,
        "top_1pct": False,
        "stratum": "A:50k_100k",
        "stratum_n": 100,
        "stratum_percentile": 0.97,
        "priority_band": "B",
    }
    return {**row, **overrides}


def test_summary_when_stratified_then_tail_is_checked_against_stratum_not_dataset(meta):
    summary = tender_summary(_row(), meta)

    assert (summary.stratum, summary.stratum_n, summary.priority_band) == ("A:50k_100k", 100, "B")
    assert summary.reference_n == meta.reference_n != summary.stratum_n


@pytest.mark.parametrize(
    "overrides",
    [
        {"tail_share": 0.5},
        {"tail_count": 101, "tail_share": 1.01},
        {"top_1pct": True},
        {"priority_band": None},
        {"stratum": None},
        {"stratum_percentile": 1.5},
        {"priority_band": "D"},
    ],
)
def test_summary_when_stratum_inconsistent_then_rejected(meta, overrides):
    with pytest.raises(ValidationError):
        tender_summary(_row(**overrides), meta)


def test_summary_when_tail_inside_top_percent_of_stratum_then_top_flag_true(meta):
    summary = tender_summary(_row(tail_count=1, tail_share=0.01, top_1pct=True, priority_band="A"), meta)

    assert summary.top_1pct is True


def test_summary_when_unscored_then_stratum_fields_dropped_even_if_row_carries_them(meta):
    row = _row(score_final=None, score_unavailable_reason="outside_model_support")
    row |= {"tail_count": None, "tail_share": None, "top_1pct": None}

    summary = tender_summary(row, meta)

    assert summary.score_unavailable_reason == "outside_model_support"
    assert (summary.stratum, summary.stratum_n, summary.stratum_percentile, summary.priority_band) == (None,) * 4


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("outside_model_support", "outside_model_support"),
        ("insufficient_inputs", "insufficient_inputs"),
        ("unknown", "unknown"),
        ("not_scored", "unknown"),
        (None, "unknown"),
    ],
)
def test_summary_when_unscored_then_reason_is_known_literal_or_unknown(meta, reason, expected):
    row = _row(score_final=None, score_unavailable_reason=reason, tail_count=None, tail_share=None, top_1pct=None)

    assert tender_summary(row, meta).score_unavailable_reason == expected


def test_summary_when_legacy_row_without_stratum_then_reference_n_denominator_kept(meta):
    row = _row(tail_count=meta.reference_n, tail_share=1.0, top_1pct=False)
    for key in ("stratum", "stratum_n", "stratum_percentile", "priority_band"):
        row.pop(key)

    summary = tender_summary(row, meta)

    assert summary.stratum is None and summary.subject_signals is None


def test_subject_signals_when_values_published_then_binary_and_ratio_mapped():
    result = subject_signals(
        {
            "in_salient_band_1pct": 1.0,
            "series_sum_crosses_threshold": 0,
            "pair_first_time": True,
            "buyer_hhi_window": 0.25,
            "top_supplier_share_window": 1,
        }
    )

    assert result == SubjectSignals(
        threshold_band=True,
        series_sum_crosses_threshold=False,
        pair_first_time=True,
        buyer_hhi_window=0.25,
        top_supplier_share_window=1.0,
    )


@pytest.mark.parametrize("bad", [None, "yes", 2.0, -1, float("nan"), float("inf")])
def test_subject_signals_when_value_missing_or_implausible_then_null_not_zero(bad):
    result = subject_signals(
        {
            "in_salient_band_1pct": bad,
            "series_sum_crosses_threshold": bad,
            "pair_first_time": bad,
            "buyer_hhi_window": bad,
            "top_supplier_share_window": bad,
        }
    )

    assert result == SubjectSignals(**dict.fromkeys(SubjectSignals.model_fields))


def test_subject_signals_when_rounding_noise_above_one_then_clamped():
    assert subject_signals({"buyer_hhi_window": 1.0000000000001}).buyer_hhi_window == 1.0


def test_subject_signals_when_features_registered_then_names_exist_in_domain_registry():
    assert set(SUBJECT_SIGNAL_FEATURES) <= set(FEATURES)


def test_summary_when_row_has_signal_values_then_block_present_and_absent_row_gives_none(meta):
    with_block = tender_summary(_row(subject_signals={"buyer_hhi_window": 0.4}), meta)
    without_block = tender_summary(_row(), meta)

    assert with_block.subject_signals == SubjectSignals(buyer_hhi_window=0.4)
    assert without_block.subject_signals is None


def test_detail_when_indicator_values_published_then_subject_signals_filled_from_them(meta):
    snapshot = DatasetSnapshot(
        "synthetic",
        {"source_sha256": {"features": "f", "thresholds": "t"}, "builder_sha256": "b", "feature_names": ["amount"]},
        {},
        {},
    )

    detail = tender_detail(_row(), {"indicator_values": {"pair_first_time": 1.0, "amount": 2.0}}, meta, snapshot)
    empty = tender_detail(_row(), {}, meta, snapshot)

    assert detail.subject_signals == SubjectSignals(pair_first_time=True)
    assert empty.subject_signals is None


def test_buyer_summary_when_rate_published_then_exposed_next_to_raw_share():
    row = {
        "buyer_id": "11111111",
        "buyer_name": "Синтетичний замовник",
        "n_catalog": 30,
        "n_scored": 30,
        "n_top_1pct": 1,
        "max_score": None,
        "first_date": None,
        "last_date": None,
        "priority_rate": 2 / 130,
    }

    summary = buyer_summary(row, [])

    assert summary.smoothed_top_share == pytest.approx(2 / 130)
    assert summary.top_share == pytest.approx(1 / 30)
    assert buyer_summary({**row, "priority_rate": None}, []).smoothed_top_share is None


def test_params_when_scored_default_then_buyer_diversification_and_explicit_none_preserved():
    assert TenderParams().query().diversify == "buyer"
    assert TenderParams(population="catalog").query().diversify == "none"
    assert TenderParams(diversify="none").query().diversify == "none"
    assert TenderParams(per_buyer=5).query().per_buyer == 5


def test_params_when_percentile_sort_then_query_orders_by_percentile():
    assert TenderParams(sort="percentile_desc").query().ordering == "percentile"
    assert TenderParams().query().ordering == "score"
    assert TenderParams(population="catalog").query().ordering == "date"


@pytest.mark.parametrize(
    "values",
    [
        {"population": "catalog", "priority_band": "A"},
        {"population": "catalog", "sort": "percentile_desc"},
        {"population": "scored", "sort": "date_desc"},
        {"per_buyer": 11},
    ],
)
def test_params_when_band_or_sort_incompatible_then_rejected(values):
    with pytest.raises(ValidationError):
        TenderParams.model_validate(values).query()
