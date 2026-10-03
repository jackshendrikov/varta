import json
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import pytest

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "api" / "ux.json"


@pytest.fixture(scope="module")
def examples():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_reference_when_scores_tie_then_badges_use_full_fixed_population(examples):
    rows = examples["catalog"]
    scored = [r for r in rows if r["score"] is not None]
    assert len(scored) == examples["meta"]["reference_n"] == 200
    assert len({r["id"] for r in rows}) == len(rows)
    for row in scored:
        count = sum(Decimal(r["score"]) >= Decimal(row["score"]) for r in scored)
        assert row["tail_count"] == count
        assert row["tail_share"] == count / len(scored)
        assert row["top_1pct"] == (count * 100 <= len(scored))
    assert sum(r["top_1pct"] for r in scored) == 2
    assert {r["tail_count"] for r in scored if r["score"] == "0.860000000"} == {5}
    for row in rows:
        if row["score"] is None:
            assert row["score_unavailable_reason"]
            assert row["tail_count"] is row["tail_share"] is row["top_1pct"] is None


def test_aggregates_when_catalog_contains_unknown_and_unscored_then_denominators_reconcile(examples):
    rows = examples["catalog"]
    overview = examples["overview"]["data"]
    assert overview["n_catalog"] == len(rows)
    assert overview["n_scored"] == sum(r["score"] is not None for r in rows)
    totals = defaultdict(Decimal)
    for row in rows:
        amount = row["tender_value"]
        assert isinstance(amount["amount"], str)
        totals[amount["currency"]] += Decimal(amount["amount"])
    assert {m["currency"]: Decimal(m["amount"]) for m in overview["amounts"]} == dict(totals)
    for buyer in examples["buyers"]["items"]:
        selected = [r for r in rows if r["buyer"] and r["buyer"]["id"] == buyer["id"]]
        scored = [r for r in selected if r["score"] is not None]
        top = sum(bool(r["top_1pct"]) for r in scored)
        assert buyer["n_catalog"] == len(selected)
        assert buyer["n_scored"] == len(scored)
        assert buyer["n_top_1pct"] == top
        assert buyer["top_share"] == (top / len(scored) if scored else None)
    assert sum(b["n_catalog"] for b in examples["buyers"]["items"]) + sum(r["buyer"] is None for r in rows) == len(rows)


def test_explanation_when_contributions_have_both_signs_then_link_reproduces_score(examples):
    explanation = examples["explanation"]["data"]["explanation"]
    contributions = explanation["contributions"]
    assert any(c["contribution"] < 0 for c in contributions)
    assert any(c["contribution"] > 0 for c in contributions)
    assert any(not c["observed"] and c["raw_value"] is None for c in contributions)
    raw = explanation["base_value"] + math.fsum(c["contribution"] for c in contributions)
    assert raw == pytest.approx(explanation["raw_score"], abs=1e-9)
    assert 1 / (1 + math.exp(-raw)) == pytest.approx(float(explanation["score"]), abs=1e-9)
    assert not {"buyer_hhi_window", "series_length", "pair_prior_count_365d"} & {c["feature"] for c in contributions}


def test_time_when_history_has_gaps_and_late_conclusions_then_missing_is_not_zero(examples):
    points = examples["activity"]["data"]["points"]
    assert any(p["state"] == "observed" and p["count"] == 0 for p in points)
    assert any(p["state"] == "unobserved" and p["count"] is None and p["amount"] is None for p in points)
    for point in points:
        if point["state"] == "observed":
            selected = [
                r
                for r in examples["catalog"]
                if r["buyer"] and r["buyer"]["id"] == "00000001" and r["regime_date"].startswith(point["month"])
            ]
            assert point["count"] == len(selected)
            assert Decimal(point["amount"]["amount"]) == sum(
                (Decimal(r["tender_value"]["amount"]) for r in selected), Decimal(0)
            )
    for event in examples["monitorings"]["items"]:
        if event["conclusion_published_at"] is None:
            assert event["available_to_model"] is None
            assert event["temporal_relation"] == "unknown"
            continue
        before = event["conclusion_published_at"][:10] < event["focal_date"]
        assert event["available_to_model"] is before
    unknown = examples["edge_cases"]["unknown_monitoring"]
    assert unknown["status"] == "unknown" and unknown["conclusion"] is None
    assert unknown["temporal_relation"] == "unknown" and unknown["available_to_model"] is None


def test_series_when_members_and_multiple_suppliers_exist_then_amounts_are_not_duplicated(examples):
    series = examples["series"]["items"][0]
    members = examples["series_members"]["items"]
    assert len({m["id"] for m in members}) == series["n_members"]
    assert Decimal(series["amount"]["amount"]) == sum(Decimal(m["tender_value"]["amount"]) for m in members)
    for member in members:
        assert member["buyer"]["id"] == series["buyer_id"]
        assert member["cpv"] == series["cpv"]
        assert series["window_start"] <= member["regime_date"] <= series["focal_date"]
    multi = examples["edge_cases"]["multi_supplier"]
    assert multi["allocated_amount"] is None
    assert multi["unattributed_amount"] == multi["procedure_amount"]


def test_supplier_summary_when_allocation_is_unknown_then_known_money_stays_visible(examples):
    summary = examples["suppliers"]["summary"]
    multi = examples["edge_cases"]["multi_supplier"]
    rows = [r for r in examples["catalog"] if r["buyer"] and r["buyer"]["id"] == summary["buyer_id"]]
    matched = next(r for r in rows if r["id"] == multi["tender_id"])
    assert matched["buyer"]["id"] == multi["buyer_id"] == summary["buyer_id"]
    assert matched["tender_value"] == summary["unattributed_amount"] == multi["procedure_amount"]
    assert summary["n_procedures"] == len(rows)
    total = Decimal(summary["procedure_amount"]["amount"])
    assert total == sum(Decimal(r["tender_value"]["amount"]) for r in rows)
    allocated = sum(Decimal(s["amount"]["amount"]) for s in examples["suppliers"]["items"])
    assert allocated == Decimal(summary["attributed_amount"]["amount"])
    assert allocated + Decimal(summary["unattributed_amount"]["amount"]) == total
    assert sum(s["n_tenders"] for s in examples["suppliers"]["items"]) + summary["unattributed_n_procedures"] == len(
        rows
    )
    for supplier in examples["suppliers"]["items"]:
        assert supplier["share"] == pytest.approx(float(Decimal(supplier["amount"]["amount"]) / total))


def test_examples_when_used_for_design_then_demo_and_errors_are_explicit(examples):
    assert examples["synthetic"] is examples["meta"]["demo"] is True
    assert examples["meta"]["model_artifact_sha256"] == "0" * 64
    assert examples["meta"]["source_time"]["observed_at"] is None
    assert examples["edge_cases"]["empty_buyer"]["top_share"] is None
    pages = examples["tender_pages"]
    assert all(len(p["items"]) <= 100 for p in pages)
    assert all(p["has_more"] == (p["next_cursor"] is not None) for p in pages)
    paginated = [r["id"] for p in pages for r in p["items"]]
    assert paginated == [r["id"] for r in examples["catalog"] if r["score"] is not None]
    assert len(set(paginated)) == len(paginated)
    assert {e["status"] for e in examples["errors"]} >= {401, 409, 422, 429}
    for error in examples["errors"]:
        assert error["body"]["correlation_id"]
        if error["status"] == 429:
            assert error["headers"]["Retry-After"] == "60"
