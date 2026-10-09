from datetime import date
from decimal import Decimal

import pytest

from varta.api.pagination import HmacCursorCodec
from varta.core.exceptions import ApiError
from varta.models.api.queries import TenderParams
from varta.repository.buyer_repo import buyer_statement
from varta.repository.models import BuyerQuery, DatasetSnapshot, StatsQuery, TenderQuery
from varta.repository.stats_repo import stats_statement
from varta.repository.tender_repo import INITIAL_PREFIX, SELECTION_FIELDS, tender_statement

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
    assert params[-2:] == [51, "synthetic"]


@pytest.mark.parametrize(
    "factory,query,sort,key",
    [
        (tender_statement, TenderQuery(), "tenders:score", ("NaN", "id")),
        (tender_statement, TenderQuery(), "tenders:score", ("2", "id")),
        (tender_statement, TenderQuery(), "tenders:score", (None, "id")),
        (tender_statement, TenderQuery(), "tenders:score", ("0.5", None)),
        (tender_statement, TenderQuery(), "tenders:score", ("0.5",)),
        (tender_statement, TenderQuery(population="catalog"), "tenders:date", ("invalid-date", "id")),
        (tender_statement, TenderQuery(sort="percentile"), "tenders:percentile", ("NaN", "0.5", "id")),
        (tender_statement, TenderQuery(sort="percentile"), "tenders:percentile", ("1.5", "0.5", "id")),
        (tender_statement, TenderQuery(sort="percentile"), "tenders:percentile", ("0.5", "2", "id")),
        (tender_statement, TenderQuery(sort="percentile"), "tenders:percentile", (None, "0.5", "id")),
        (tender_statement, TenderQuery(sort="percentile"), "tenders:percentile", ("0.5", "0.5", None)),
        (tender_statement, TenderQuery(sort="percentile"), "tenders:percentile", ("0.5", "id")),
        (buyer_statement, BuyerQuery(), "buyers:priority", ("-0.1", "id")),
        (buyer_statement, BuyerQuery(), "buyers:priority", ("Infinity", "id")),
        (buyer_statement, BuyerQuery(), "buyers:priority", ("2", "id")),
        (buyer_statement, BuyerQuery(), "buyers:priority", ("0.5", None)),
        (buyer_statement, BuyerQuery(), "buyers:priority", ("0.5", "0.4", "id")),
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


def test_diversify_when_default_percentile_feed_then_buyer_rank_limit_bound_without_window() -> None:
    statement, params = tender_statement(TenderQuery(sort="percentile"), _SNAPSHOT, _CODEC)
    rendered = statement.as_string()

    assert TenderQuery().diversify == "buyer" and TenderQuery(population="catalog").diversify == "none"
    assert "t.buyer_rank IS NULL OR t.buyer_rank <= %s" in rendered
    assert "row_number" not in rendered and "WITH" not in rendered
    assert params == ["synthetic", 3, 51]


def test_diversify_when_http_defaults_then_currency_default_does_not_leave_the_fast_path() -> None:
    query = TenderParams(sort="percentile_desc").query()

    statement, params = tender_statement(query, _SNAPSHOT, _CODEC)
    rendered = statement.as_string()

    assert query.currency == "UAH"
    assert "t.buyer_rank IS NULL OR t.buyer_rank <= %s" in rendered and "row_number" not in rendered
    assert params == ["synthetic", "UAH", 3, 51]


def test_diversify_when_currency_not_uah_then_window_path_and_explicit_filter_kept() -> None:
    statement, params = tender_statement(TenderQuery(sort="percentile", currency="EUR"), _SNAPSHOT, _CODEC)
    rendered = statement.as_string()

    assert "buyer_rank" not in rendered and "row_number" in rendered
    assert params == ["synthetic", "EUR", INITIAL_PREFIX, 3, 51, "synthetic"]


def test_diversify_when_score_sort_then_window_even_without_filters() -> None:
    statement, _ = tender_statement(TenderQuery(), _SNAPSHOT, _CODEC)

    assert "buyer_rank" not in statement.as_string() and "row_number" in statement.as_string()


def test_diversify_when_window_then_ranking_runs_over_ordered_bounded_prefix_not_the_whole_set() -> None:
    statement, params = tender_statement(TenderQuery(category="goods"), _SNAPSHOT, _CODEC, prefix=500)
    rendered = statement.as_string()

    prefix_end = rendered.index('ORDER BY "t"."score_final" DESC, "t"."tender_id" DESC LIMIT %s) t) t')
    assert rendered.index("FROM fact_tender t WHERE") < prefix_end < rendered.index("buyer_pos <= %s")
    assert "count(*) OVER () AS prefix_size" in rendered and rendered.count("t.prefix_size") == 1
    assert params == ["synthetic", "goods", 500, 3, 51, "synthetic"]


def test_diversify_when_no_window_then_no_prefix_bound_or_size_column() -> None:
    for query in (TenderQuery(diversify="none"), TenderQuery(sort="percentile")):
        statement, _ = tender_statement(query, _SNAPSHOT, _CODEC)

        assert "prefix_size" not in statement.as_string()


@pytest.mark.parametrize(
    "values",
    [
        {"cpv5": "22222"},
        {"from_date": date(2025, 1, 1)},
        {"region": "Kyiv"},
        {"segment": "A"},
        {"q": "oil"},
        {"enriched": True},
        {"priority_band": "A"},
        {"score_min": Decimal("0.1")},
    ],
)
def test_diversify_when_any_selection_filter_then_rank_computed_after_filtering(values: dict[str, object]) -> None:
    statement, params = tender_statement(TenderQuery(**values), _SNAPSHOT, _CODEC)
    rendered = statement.as_string()

    assert "buyer_rank" not in rendered
    assert 'row_number() OVER (PARTITION BY t.buyer_id ORDER BY "t"."score_final" DESC, "t"."tender_id" DESC)' in (
        rendered
    )
    assert "t.buyer_id IS NULL OR t.buyer_pos <= %s" in rendered
    assert params[-3:] == [3, 51, "synthetic"]


def test_diversify_when_filtered_and_percentile_then_window_orders_by_the_page_key() -> None:
    statement, _ = tender_statement(TenderQuery(cpv5="22222", sort="percentile"), _SNAPSHOT, _CODEC)
    rendered = statement.as_string()

    assert (
        'PARTITION BY t.buyer_id ORDER BY "t"."stratum_percentile" DESC, "t"."score_final" DESC, '
        '"t"."tender_id" DESC' in rendered
    )
    assert "t.stratum_percentile IS NOT NULL" in rendered


def test_diversify_when_filtered_with_cursor_then_keyset_applies_outside_the_ranking() -> None:
    query = TenderQuery(cpv5="22222")
    token = _CODEC.encode(_SNAPSHOT.dataset_id, "tenders:score", query.filters(), ("0.5", "id-1"))

    statement, params = tender_statement(query.model_copy(update={"cursor": token}), _SNAPSHOT, _CODEC)
    rendered = statement.as_string()

    assert rendered.index("row_number()") < rendered.index('("t"."score_final", "t"."tender_id") < (%s, %s)')
    assert params == ["synthetic", "22222", INITIAL_PREFIX, 3, Decimal("0.5"), "id-1", 51, "synthetic"]


def test_diversify_when_buyer_filter_then_default_is_none_and_explicit_buyer_is_kept() -> None:
    assert TenderQuery(buyer_id="00001234").diversify == "none"
    assert TenderQuery(buyer_id="00001234", diversify="buyer").diversify == "buyer"
    assert TenderQuery(cpv5="22222").diversify == "buyer"


def test_tender_query_when_field_added_then_it_is_classified_for_the_diversify_fast_path() -> None:
    controls = {"limit", "cursor", "population", "sort", "diversify", "per_buyer"}

    assert set(TenderQuery.model_fields) == controls | set(SELECTION_FIELDS)


def test_cursor_when_snapshot_revision_changes_after_signing_then_statement_rejected() -> None:
    before = DatasetSnapshot("synthetic", {"score_refresh": {"revision": "delta-1"}}, {}, {})
    after = DatasetSnapshot("synthetic", {"score_refresh": {"revision": "delta-2"}}, {}, {})
    query = TenderQuery()
    token = _CODEC.encode(
        before.dataset_id, "tenders:score", query.filters(), ("0.8", "t1"), score_revision=before.score_revision
    )

    tender_statement(query.model_copy(update={"cursor": token}), before, _CODEC)
    with pytest.raises(ApiError) as error:
        tender_statement(query.model_copy(update={"cursor": token}), after, _CODEC)
    assert error.value.code == "dataset_changed"


@pytest.mark.parametrize(
    ("manifest", "expected"),
    [
        ({}, None),
        ({"score_refresh": None}, None),
        ({"score_refresh": {"state": "running"}}, None),
        ({"score_refresh": {"revision": ""}}, None),
        ({"score_refresh": {"revision": "delta-1"}}, "delta-1"),
    ],
)
def test_snapshot_when_manifest_has_refresh_then_score_revision_read(manifest, expected) -> None:
    assert DatasetSnapshot("synthetic", manifest, {}, {}).score_revision == expected


def test_diversify_when_explicitly_none_then_no_buyer_limit() -> None:
    statement, params = tender_statement(TenderQuery(diversify="none"), _SNAPSHOT, _CODEC)

    assert "buyer_rank" not in statement.as_string()
    assert params == ["synthetic", 51]


def test_diversify_when_custom_limit_then_bound_parameter_and_cursor_context_differ() -> None:
    _, params = tender_statement(TenderQuery(per_buyer=5), _SNAPSHOT, _CODEC)

    assert params == ["synthetic", INITIAL_PREFIX, 5, 51, "synthetic"]
    assert TenderQuery(per_buyer=5).filters() != TenderQuery().filters()


def test_percentile_sort_when_first_page_then_orders_by_percentile_score_and_id_with_index_predicate() -> None:
    statement, params = tender_statement(TenderQuery(sort="percentile"), _SNAPSHOT, _CODEC)
    rendered = statement.as_string()

    assert 'ORDER BY "t"."stratum_percentile" DESC, "t"."score_final" DESC, "t"."tender_id" DESC' in rendered
    assert "t.stratum_percentile IS NOT NULL" in rendered
    assert "OFFSET" not in rendered
    assert params == ["synthetic", 3, 51]


def test_percentile_sort_when_cursor_then_three_part_row_comparison() -> None:
    query = TenderQuery(sort="percentile")
    token = _CODEC.encode(_SNAPSHOT.dataset_id, "tenders:percentile", query.filters(), ("0.75", "0.512345678", "id-1"))

    statement, params = tender_statement(query.model_copy(update={"cursor": token}), _SNAPSHOT, _CODEC)

    assert '("t"."stratum_percentile", "t"."score_final", "t"."tender_id") < (%s, %s, %s)' in statement.as_string()
    assert params[-4:-1] == [0.75, Decimal("0.512345678"), "id-1"]


def test_percentile_cursor_when_used_with_score_sort_then_rejected_as_other_sort() -> None:
    percentile = TenderQuery(sort="percentile")
    token = _CODEC.encode(_SNAPSHOT.dataset_id, "tenders:percentile", percentile.filters(), ("0.5", "0.5", "id"))

    with pytest.raises(ApiError) as error:
        tender_statement(TenderQuery(cursor=token), _SNAPSHOT, _CODEC)

    assert error.value.code == "invalid_cursor"


def test_priority_band_when_filtered_then_equality_clause_bound() -> None:
    statement, params = tender_statement(TenderQuery(priority_band="A"), _SNAPSHOT, _CODEC)

    assert '"t"."priority_band" = %s' in statement.as_string()
    assert "A" in params


@pytest.mark.parametrize(
    "values",
    [
        {"population": "catalog", "priority_band": "A"},
        {"population": "catalog", "sort": "percentile"},
        {"population": "scored", "sort": "date"},
        {"priority_band": "D"},
        {"per_buyer": 0},
        {"population": "catalog", "diversify": "buyer"},
    ],
)
def test_tender_query_when_incompatible_then_rejected(values: dict[str, object]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        TenderQuery.model_validate(values)


def test_buyers_when_priority_cursor_with_rate_then_keyset_places_null_rates_last() -> None:
    query = BuyerQuery()
    token = _CODEC.encode(_SNAPSHOT.dataset_id, "buyers:priority", query.filters(), ("0.0125", "00000007"))

    statement, params = buyer_statement(query.model_copy(update={"cursor": token}), _SNAPSHOT, _CODEC)
    rendered = statement.as_string()

    assert "(priority_rate, buyer_id) < (%s, %s) OR priority_rate IS NULL" in rendered
    assert "ORDER BY priority_rate DESC NULLS LAST, buyer_id DESC" in rendered
    assert params[-3:-1] == [0.0125, "00000007"]


def test_buyers_when_priority_cursor_with_null_rate_then_only_unrated_tail_remains() -> None:
    query = BuyerQuery()
    token = _CODEC.encode(_SNAPSHOT.dataset_id, "buyers:priority", query.filters(), (None, "00000007"))

    statement, params = buyer_statement(query.model_copy(update={"cursor": token}), _SNAPSHOT, _CODEC)

    assert "priority_rate IS NULL AND buyer_id < %s" in statement.as_string()
    assert params[-2:-1] == ["00000007"]
