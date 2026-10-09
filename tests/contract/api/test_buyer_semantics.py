from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from varta.api.buyer_presenters import activity_data, concentration_data, next_month
from varta.api.routes.buyers import chart_range
from varta.core.exceptions import ApiError
from varta.models.api.common import Period
from varta.models.api.queries import BuyerChartParams, BuyerParams, BuyerSeriesParams


@pytest.mark.parametrize(
    "day,expected",
    [
        (date(2024, 2, 29), date(2024, 3, 1)),
        (date(2023, 2, 28), date(2023, 3, 1)),
        (date(2024, 12, 31), date(2025, 1, 1)),
    ],
)
def test_month_boundary_when_leap_year_or_year_end_then_next_calendar_month(day, expected):
    assert next_month(day) == expected


@pytest.mark.parametrize("left,deferred", [(False, False), (True, False), (False, True)])
def test_concentration_when_censored_then_hidden_without_averaging(left, deferred):
    day = date(2024, 1, 1)
    row = {
        "as_of": day,
        "window_start": day - timedelta(days=365),
        "hhi": 0.625,
        "top_supplier_share": 0.75,
        "n_candidates": 4,
        "n_observed": 2,
        "left_censored": left,
        "deferred_censored": deferred,
        "award_dates_observed": 0,
    }
    result = concentration_data([row], day, day).points[0]
    assert result.hhi == (None if left or deferred else 0.625)
    assert result.state == ("censored" if left or deferred else "observed")
    assert result.coverage.observed == 2 and result.coverage.eligible == 4
    assert result.award_dates_observed == 0


def test_concentration_when_zero_portfolio_or_unobserved_then_missing_not_zero():
    day = date(2024, 1, 1)
    row = {
        "as_of": day,
        "window_start": day - timedelta(days=365),
        "hhi": None,
        "top_supplier_share": None,
        "n_candidates": 0,
        "n_observed": 0,
        "left_censored": False,
        "deferred_censored": False,
        "award_dates_observed": 0,
    }
    for rows in ([row], []):
        point = concentration_data(rows, day, day).points[0]
        assert point.hhi is None and point.top_supplier_share is None
        assert point.state == "missing" and point.reason


def test_activity_when_disclosure_deferred_then_comparable_excludes_and_all_censors():
    day = date(2023, 11, 1)
    row = {"month": day, "n_catalog": 2, "n_amount": 1, "total_value": "100.00", "disclosure": "deferred"}
    comparable = activity_data([row], day, day, "UAH", comparable=True)
    assert comparable.points[0].state == "unobserved"
    assert comparable.points[0].count is None
    assert comparable.exclusions[0].count == 2
    all_data = activity_data([row], day, day, "UAH", comparable=False)
    assert all_data.points[0].state == "censored"
    assert all_data.points[0].count is None and all_data.points[0].amount is None


def test_chart_when_long_dataset_then_default_48_and_explicit_oversized_rejected():
    period = Period.model_validate({"from": "2017-01-26", "to": "2025-12-31"})
    assert chart_range(BuyerChartParams(), period) == (date(2022, 1, 1), date(2025, 12, 31))
    assert chart_range(BuyerChartParams(), period, concentration=True) == (date(2022, 2, 1), date(2026, 1, 1))
    with pytest.raises(ApiError):
        chart_range(BuyerChartParams(date_from=date(2017, 1, 26)), period)
    with pytest.raises(ApiError):
        chart_range(BuyerChartParams(date_from=date(2023, 11, 10)), period)
    with pytest.raises(ApiError):
        chart_range(BuyerChartParams(date_to=date(2025, 12, 31)), period, concentration=True)


@pytest.mark.parametrize(
    "values", [{"population": "catalog", "sort": "priority"}, {"population": "catalog", "min_top_count": 1}]
)
def test_buyer_query_when_incompatible_then_rejected(values):
    with pytest.raises(ValidationError):
        BuyerParams.model_validate(values).query()


@pytest.mark.parametrize("raw", ["30", "90", "365"])
def test_series_view_days_when_query_string_then_parsed_as_allowed_window(raw):
    # Arrange: HTTP-параметр завжди приходить рядком, а дозволені вікна задано цілими.
    values = {"view_days": raw}

    # Act
    params = BuyerSeriesParams.model_validate(values)

    # Assert
    assert params.view_days == int(raw)


@pytest.mark.parametrize("raw", ["31", "abc", "-30"])
def test_series_view_days_when_not_allowed_window_then_rejected(raw):
    # Arrange
    values = {"view_days": raw}

    # Act / Assert
    with pytest.raises(ValidationError):
        BuyerSeriesParams.model_validate(values)
