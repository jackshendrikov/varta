from datetime import date
from decimal import Decimal

import pytest

from varta.api.pagination import HmacCursorCodec
from varta.core.exceptions import ApiError
from varta.repository.buyer_repo import buyer_statement
from varta.repository.models import BuyerQuery, DatasetSnapshot, StatsQuery, TenderQuery
from varta.repository.stats_repo import stats_statement
from varta.repository.tender_repo import tender_statement

_SNAPSHOT = DatasetSnapshot("synthetic", {}, {}, {})
_CODEC = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")


def test_statement_when_all_filters_then_parameters_bound_and_no_count_or_offset():
    query = TenderQuery(
        buyer_id="00001234",
        q="'; DROP TABLE fact_tender; --",
        from_date=date(2025, 1, 1),
        to_date=date(2025, 12, 31),
        region="Kyiv",
        cpv5="09130",
        category="goods",
        segment="A",
        procurement_method_type="reporting",
        currency="UAH",
        amount_min=Decimal("1.00"),
        amount_max=Decimal("2.00"),
        disclosure="mandatory",
        enriched=True,
        score_min=Decimal("0.25"),
        top_1pct=True,
        monitoring_status="active",
    )
    statement, params = tender_statement(query, _SNAPSHOT, _CODEC)
    rendered = statement.as_string()
    assert query.q not in rendered
    assert query.q in params
    assert "OFFSET" not in rendered and "COUNT(" not in rendered.upper()
    assert "IS NOT NULL" in rendered and "EXISTS" in rendered
    assert 'regime_date" <= %s' in rendered
    assert params[-1] == 51


@pytest.mark.parametrize(
    "factory,query,sort,key",
    [
        (tender_statement, TenderQuery(), "tenders:score", ("NaN", "id")),
        (tender_statement, TenderQuery(), "tenders:score", ("2", "id")),
        (tender_statement, TenderQuery(), "tenders:score", (None, "id")),
        (tender_statement, TenderQuery(), "tenders:score", ("0.5", None)),
        (tender_statement, TenderQuery(), "tenders:score", ("0.5",)),
        (tender_statement, TenderQuery(population="catalog"), "tenders:date", ("invalid-date", "id")),
        (buyer_statement, BuyerQuery(), "buyers:priority", ("-1", "0.5", "id")),
        (buyer_statement, BuyerQuery(), "buyers:priority", ("1", "Infinity", "id")),
        (buyer_statement, BuyerQuery(), "buyers:priority", (None, None, "id")),
        (stats_statement, StatsQuery(), "stats:key", ("key", None, "mandatory")),
        (stats_statement, StatsQuery(), "stats:key", ("key", "UAH", "")),
        (stats_statement, StatsQuery(), "stats:key", ("x" * 257, "UAH", "mandatory")),
    ],
)
def test_statement_when_signed_key_wrong_shape_then_safe_validation_error(factory, query, sort, key):
    token = _CODEC.encode(_SNAPSHOT.dataset_id, sort, query.filters(), key)
    with pytest.raises(ApiError) as error:
        factory(query.model_copy(update={"cursor": token}), _SNAPSHOT, _CODEC)
    assert error.value.code == "invalid_cursor"


def test_buyers_when_filtered_then_query_has_bound_filters():
    query = BuyerQuery(q="'; SELECT 1; --", min_top_count=2)
    statement, params = buyer_statement(query, _SNAPSHOT, _CODEC)
    assert query.q not in statement.as_string()
    assert params == ["synthetic", "synthetic", query.q, "synthetic", query.q, 2, 51]


def test_stats_when_filtered_then_all_partition_filters_applied():
    query = StatsQuery(dimension="monthly", currency="UAH", disclosure="mandatory", comparable=True)
    statement, params = stats_statement(query, _SNAPSHOT, _CODEC)
    assert params == ["synthetic", "monthly", "UAH", "mandatory", True, 51]
    assert "ORDER BY key, currency, disclosure" in statement.as_string()
