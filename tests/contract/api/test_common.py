import json
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from varta.models.api.common import Coverage, Meta, Money, Page, SourceTime

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "api" / "ux1.json"


def test_meta_when_fixture_validated_then_contract_preserved():
    payload = json.loads(_FIXTURE.read_text(encoding="utf-8"))["meta"]

    meta = Meta.model_validate(payload)

    assert meta.model_dump(mode="json", by_alias=True) == payload


@pytest.mark.parametrize("amount", ["0.00", "186000.00", "9999999999999999.99"])
def test_money_when_decimal_string_then_exact_round_trip(amount):
    money = Money(amount=Decimal(amount), currency="UAH")

    assert money.model_dump(mode="json") == {"amount": amount, "currency": "UAH"}


@pytest.mark.parametrize("amount", [0.1, float("nan"), "NaN", "Infinity", "0.001", "-0.01"])
def test_money_when_invalid_amount_then_rejected(amount):
    with pytest.raises(ValidationError):
        Money.model_validate({"amount": amount, "currency": "UAH"})


def test_source_time_when_naive_timestamp_then_rejected():
    with pytest.raises(ValidationError):
        SourceTime.model_validate(
            {"observed_at": "2025-06-01T12:00:00", "as_of": None, "source": "prozorro", "unknown_reason": None}
        )


@pytest.mark.parametrize(
    "observed,eligible,status,reason",
    [(2, 1, "complete", None), (1, 2, "complete", None), (0, 0, "unknown", None), (-1, 2, "partial", "missing")],
)
def test_coverage_when_inconsistent_then_rejected(observed, eligible, status, reason):
    with pytest.raises(ValidationError):
        Coverage(observed=observed, eligible=eligible, unit="procedures", status=status, reason=reason)


@pytest.mark.parametrize("cursor,has_more", [(None, True), ("cursor", False)])
def test_page_when_cursor_disagrees_with_has_more_then_rejected(cursor, has_more):
    meta = json.loads(_FIXTURE.read_text(encoding="utf-8"))["meta"]

    with pytest.raises(ValidationError):
        Page[str].model_validate(
            {
                "items": ["00000001"],
                "next_cursor": cursor,
                "has_more": has_more,
                "dataset_id": meta["dataset_id"],
                "meta": meta,
            }
        )


def test_page_when_dataset_differs_from_meta_then_rejected():
    meta = json.loads(_FIXTURE.read_text(encoding="utf-8"))["meta"]

    with pytest.raises(ValidationError):
        Page[str].model_validate(
            {"items": [], "next_cursor": None, "has_more": False, "dataset_id": "other", "meta": meta}
        )
