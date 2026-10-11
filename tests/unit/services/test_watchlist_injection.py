from datetime import date
from pathlib import Path

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.watchlist_injection import compute_watchlist_injection
from varta.services.etl.external import load_threshold_rows

_START = date(2022, 10, 19)


def _resolver() -> ThresholdResolver:
    return ThresholdResolver(load_threshold_rows(Path("data/external/thresholds.csv")))


def test_injection_when_outside_support_scope_then_boundaries_and_negative_controls() -> None:
    # Act
    result = compute_watchlist_injection(
        _resolver(),
        Path("sql/indicators_splitting.sql"),
        (),
        window=(date(2024, 1, 1), date(2024, 12, 31)),
        mandatory_start=_START,
        support_min_kop=9_955_000,
        support_max_kop=10_490_400_000,
        cases=30,
        seeds=(1,),
    )

    # Assert
    assert result["splitting"][0]["eligible_cases"] > 0
    assert result["splitting"][0]["recall"]["point"] == 1.0
    by_delta = {point["delta_bp"]: point for point in result["threshold_shift"]}
    assert by_delta[100]["eligible_cases"] > 0
    assert by_delta[100]["recall"]["point"] == 1.0
    assert by_delta[101]["recall"]["point"] == 0.0
    assert by_delta[10]["eligible_cases"] == 0
    assert by_delta[10]["recall"]["point"] is None
    assert all(control["false_positive_fraction"]["point"] == 0.0 for control in result["negative_controls"])
    assert all(control["false_positive_fraction"]["denominator"] > 0 for control in result["negative_controls"])


def test_injection_when_invalid_support_then_schema_error() -> None:
    with pytest.raises(SchemaError):
        compute_watchlist_injection(
            _resolver(),
            Path("sql/indicators_splitting.sql"),
            (),
            window=(date(2024, 1, 1), date(2024, 12, 31)),
            mandatory_start=_START,
            support_min_kop=9,
            support_max_kop=1,
            cases=1,
            seeds=(1,),
        )


def test_injection_when_window_starts_before_mandatory_start_then_schema_error() -> None:
    with pytest.raises(SchemaError, match="обов'язкового"):
        compute_watchlist_injection(
            _resolver(),
            Path("sql/indicators_splitting.sql"),
            (),
            window=(date(2024, 1, 1), date(2024, 12, 31)),
            mandatory_start=date(2024, 6, 1),
            support_min_kop=9_955_000,
            support_max_kop=10_490_400_000,
            cases=1,
            seeds=(1,),
        )
