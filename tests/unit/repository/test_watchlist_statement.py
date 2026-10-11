from datetime import date
from decimal import Decimal
from typing import get_args

import pytest

from varta.api.pagination import HmacCursorCodec
from varta.core.exceptions import ApiError
from varta.repository.models import DatasetSnapshot, WatchlistAmountBand, WatchlistQuery
from varta.repository.watchlist_repo import SORT, legal_rule_statement, watchlist_statement
from varta.services.etl._product_strata import AMOUNT_BAND_LABELS, UNKNOWN_BAND_LABEL

_SNAPSHOT = DatasetSnapshot("synthetic", {}, {}, {})
_CODEC = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")
_WATCHLIST = "w" * 64
_KEY = ("2", "1", "2024-03-01", "00000000000000000000000000000005")


def _cursor(query: WatchlistQuery, key=_KEY, *, watchlist_id=_WATCHLIST, dataset_id="synthetic") -> str:
    return _CODEC.encode(dataset_id, SORT, query.filters(), key, score_revision=watchlist_id)


def _render(query: WatchlistQuery):
    statement, params = watchlist_statement(query, _SNAPSHOT, _WATCHLIST, _CODEC)
    return statement.as_string(), params


def test_statement_when_default_then_typical_levels_with_buyer_limit_in_fixed_order():
    # Act
    rendered, params = _render(WatchlistQuery())

    # Assert
    assert '"w"."level" <= %s' not in rendered
    assert "w.level <= %s" in rendered and "w.buyer_rank <= %s" in rendered
    assert 'ORDER BY "w"."level", "w"."fired_count" DESC, "w"."regime_date" DESC, "w"."tender_id"' in rendered
    assert params == ["synthetic", 2, 3, 51, "synthetic"]


def test_statement_when_no_cursor_then_no_offset_count_or_user_values_in_text():
    # Act
    rendered, params = _render(WatchlistQuery(region="'; DROP TABLE x; --", limit=10))

    # Assert
    assert "OFFSET" not in rendered and "COUNT(" not in rendered.upper()
    assert "DROP TABLE" not in rendered
    assert "'; DROP TABLE x; --" in params
    assert params[-2:] == [11, "synthetic"]


@pytest.mark.parametrize("level", [1, 2])
def test_statement_when_typical_level_requested_then_buyer_limit_stays(level):
    # Act
    rendered, params = _render(WatchlistQuery(level=level))

    # Assert
    assert "w.level = %s" in rendered and "w.buyer_rank <= %s" in rendered
    assert params[:3] == ["synthetic", level, 3]


def test_statement_when_level_three_then_buyer_limit_is_not_applied():
    # Act
    rendered, params = _render(WatchlistQuery(level=3))

    # Assert
    assert "w.buyer_rank <=" not in rendered
    assert params == ["synthetic", 3, 51, "synthetic"]


@pytest.mark.parametrize("rule", ["i1", "i2", "i3", "i4"])
def test_statement_when_rule_filter_then_only_fired_state_of_that_rule(rule):
    # Act
    rendered, _ = _render(WatchlistQuery(rule=rule))

    # Assert
    assert f'"w"."{rule}_state" = \'fired\'' in rendered


def test_statement_when_band_region_and_cpv_filters_then_bound_as_parameters():
    # Act
    rendered, params = _render(WatchlistQuery(amount_band="50k_100k", region="Київ", cpv2="09"))

    # Assert
    assert '"w"."amount_band" = %s' in rendered and '"w"."region" = %s' in rendered and '"w"."cpv2" = %s' in rendered
    assert params[3:6] == ["50k_100k", "Київ", "09"]


def test_statement_when_cursor_valid_then_keyset_expanded_for_mixed_directions():
    # Arrange
    query = WatchlistQuery(cursor=_cursor(WatchlistQuery()))

    # Act
    rendered, params = _render(query)

    # Assert
    assert "w.level > %s OR (w.level = %s AND (w.fired_count < %s" in rendered
    assert params[3:10] == [2, 2, 1, 1, date(2024, 3, 1), date(2024, 3, 1), _KEY[3]]


@pytest.mark.parametrize(
    "key",
    [
        ("0", "1", "2024-03-01", "t"),
        ("4", "1", "2024-03-01", "t"),
        ("1", "5", "2024-03-01", "t"),
        ("1", "x", "2024-03-01", "t"),
        ("1", "1", "not-a-date", "t"),
        ("1", "1", None, "t"),
        ("1", "1", "2024-03-01", None),
        ("1", "1", "2024-03-01", ""),
        ("1", "1", "2024-03-01"),
    ],
)
def test_statement_when_cursor_key_malformed_then_invalid_cursor(key):
    # Arrange
    query = WatchlistQuery(cursor=_cursor(WatchlistQuery(), key))

    # Act / Assert
    with pytest.raises(ApiError) as caught:
        _render(query)
    assert (caught.value.status_code, caught.value.code) == (422, "invalid_cursor")


def test_statement_when_cursor_reused_with_other_filter_then_rejected():
    # Arrange
    token = _cursor(WatchlistQuery(rule="i1"))

    # Act / Assert
    with pytest.raises(ApiError) as caught:
        _render(WatchlistQuery(rule="i2", cursor=token))
    assert caught.value.code == "invalid_cursor"


def test_statement_when_cursor_reused_with_other_level_then_rejected():
    # Arrange
    token = _cursor(WatchlistQuery(level=1))

    # Act / Assert
    with pytest.raises(ApiError) as caught:
        _render(WatchlistQuery(level=3, cursor=token))
    assert caught.value.code == "invalid_cursor"


def test_statement_when_watchlist_republished_then_old_cursor_reports_dataset_changed():
    # Arrange
    token = _cursor(WatchlistQuery(), watchlist_id="x" * 64)

    # Act / Assert
    with pytest.raises(ApiError) as caught:
        _render(WatchlistQuery(cursor=token))
    assert (caught.value.status_code, caught.value.code) == (409, "dataset_changed")


def test_statement_when_cursor_from_other_dataset_then_dataset_changed():
    # Arrange
    token = _cursor(WatchlistQuery(), dataset_id="other")

    # Act / Assert
    with pytest.raises(ApiError) as caught:
        _render(WatchlistQuery(cursor=token))
    assert caught.value.status_code == 409


def test_statement_when_cursor_from_other_sort_then_rejected():
    # Arrange
    token = _CODEC.encode("synthetic", "tenders:score", WatchlistQuery().filters(), _KEY, score_revision=_WATCHLIST)

    # Act / Assert
    with pytest.raises(ApiError) as caught:
        _render(WatchlistQuery(cursor=token))
    assert caught.value.code == "invalid_cursor"


def test_query_when_limit_changes_then_cursor_context_unchanged():
    # Arrange
    token = _cursor(WatchlistQuery(limit=5))

    # Act
    _, params = _render(WatchlistQuery(limit=7, cursor=token))

    # Assert
    assert params[-2:] == [8, "synthetic"]


def test_amount_bands_when_compared_with_builder_then_literal_matches_published_labels():
    assert get_args(WatchlistAmountBand.__value__) == (*AMOUNT_BAND_LABELS, UNKNOWN_BAND_LABEL)


def test_legal_rule_statement_when_built_then_lookup_is_parameterized_and_ordered_specific_first():
    # Act
    statement, params = legal_rule_statement(_SNAPSHOT, date(2024, 3, 1), "goods", Decimal("50000.00"))
    text = statement.as_string()

    # Assert
    assert "OFFSET" not in text and "goods" not in text
    assert "ORDER BY (r.category = 'all') LIMIT 1" in text
    assert params == [
        ["goods", "all"],
        date(2024, 3, 1),
        date(2024, 3, 1),
        "synthetic",
        "general",
        ["goods", "all"],
        Decimal("50000.00"),
        date(2024, 3, 1),
        date(2024, 3, 1),
    ]
