import json
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from varta.api.presenters import explanation_data
from varta.core.exceptions import ApiError
from varta.models.api.common import Meta
from varta.models.api.data import Contribution, ExplanationData, TenderSummary
from varta.models.api.queries import StatsParams, TenderParams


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
