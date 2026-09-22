from datetime import UTC, date, datetime
from typing import Any

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.services.analysis.audit_history_features import (
    AUDIT_HISTORY_FEATURES,
    build_audit_history_features,
    conclusions_from_details,
)

_FOCAL_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "buyer_id": pl.String,
    "regime_date": pl.Date,
}
_CONCLUSION_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "buyer_id": pl.String,
    "published_date": pl.Date,
    "outcome": pl.Int8,
}
_DETAIL_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "monitoring_id": pl.String,
    "tender_id": pl.String,
    "status": pl.String,
    "violation_occurred": pl.Boolean,
    "violation_types": pl.List(pl.String),
    "conclusion_published_at": pl.Datetime("us", "UTC"),
    "exclusion_reason": pl.String,
}
_MAPPING: dict[str, bool] = {"corruptionAwarded": True}


def _focal(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_FOCAL_SCHEMA)


def _conclusions(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_CONCLUSION_SCHEMA)


def _row(features: pl.DataFrame, tender_id: str) -> dict[str, Any]:
    return features.filter(pl.col("tender_id") == tender_id).to_dicts()[0]


def test_single_prior_when_positive_outcome_inside_window_then_laplace_two_thirds():
    # Arrange
    focal = _focal([{"tender_id": "focal", "buyer_id": "00000001", "regime_date": date(2024, 3, 1)}])
    conclusions = _conclusions(
        [{"tender_id": "prior", "buyer_id": "00000001", "published_date": date(2023, 11, 22), "outcome": 1}]
    )

    # Act
    features = build_audit_history_features(focal, conclusions)

    # Assert
    row = _row(features, "focal")
    assert row["audit_known_outcomes_365d"] == 1
    assert row["audit_positive_outcomes_365d"] == 1
    assert row["audit_laplace_rate_365d"] == pytest.approx(2 / 3)
    assert row["audit_published_conclusions_365d"] == 1
    assert row["audit_days_since_last_conclusion"] == pytest.approx(100.0)
    assert row["audit_no_prior_audit"] == 0
    # Найраніший висновок замовника пізніший за початок вікна, тому нуль подій до нього не спостережений.
    assert row["audit_history_365d_censored"] == 1


def test_window_edge_when_conclusion_exactly_365_days_before_then_excluded_from_window():
    # Arrange
    # 2024 рік високосний, тому 365 днів до 2024-03-01 - це 2023-03-02, а не 2023-03-01
    focal = _focal([{"tender_id": "focal", "buyer_id": "00000001", "regime_date": date(2024, 3, 1)}])
    conclusions = _conclusions(
        [{"tender_id": "prior", "buyer_id": "00000001", "published_date": date(2023, 3, 2), "outcome": 1}]
    )

    # Act
    features = build_audit_history_features(focal, conclusions)

    # Assert
    row = _row(features, "focal")
    assert row["audit_known_outcomes_365d"] == 0
    assert row["audit_positive_outcomes_365d"] == 0
    assert row["audit_published_conclusions_365d"] == 0
    assert row["audit_laplace_rate_365d"] == pytest.approx(0.5)
    assert row["audit_no_prior_audit"] == 1
    # Подія рівно на межі у вікно не входить, але доводить спостереження від початку вікна.
    assert row["audit_days_since_last_conclusion"] == pytest.approx(365.0)
    assert row["audit_history_365d_censored"] == 0


def test_future_conclusion_when_published_after_regime_date_then_not_counted():
    # Arrange
    focal = _focal([{"tender_id": "focal", "buyer_id": "00000001", "regime_date": date(2024, 3, 1)}])
    conclusions = _conclusions(
        [
            {"tender_id": "later", "buyer_id": "00000001", "published_date": date(2024, 3, 1), "outcome": 1},
            {"tender_id": "much_later", "buyer_id": "00000001", "published_date": date(2024, 9, 1), "outcome": 0},
        ]
    )

    # Act
    features = build_audit_history_features(focal, conclusions)

    # Assert
    row = _row(features, "focal")
    assert row["audit_known_outcomes_365d"] == 0
    assert row["audit_positive_outcomes_365d"] == 0
    assert row["audit_published_conclusions_365d"] == 0
    assert row["audit_days_since_last_conclusion"] is None
    assert row["audit_no_prior_audit"] == 1
    assert row["audit_history_365d_censored"] == 1


def test_focal_tender_and_other_buyer_when_present_in_conclusions_then_excluded():
    # Arrange
    focal = _focal([{"tender_id": "focal", "buyer_id": "00000001", "regime_date": date(2024, 3, 1)}])
    conclusions = _conclusions(
        [
            {"tender_id": "focal", "buyer_id": "00000001", "published_date": date(2024, 1, 10), "outcome": 1},
            {"tender_id": "alien", "buyer_id": "00000002", "published_date": date(2024, 1, 10), "outcome": 1},
        ]
    )

    # Act
    features = build_audit_history_features(focal, conclusions)

    # Assert
    row = _row(features, "focal")
    assert row["audit_published_conclusions_365d"] == 0
    assert row["audit_known_outcomes_365d"] == 0
    assert row["audit_days_since_last_conclusion"] is None


def test_empty_history_when_buyer_never_audited_then_no_prior_audit_and_censored():
    # Arrange
    focal = _focal([{"tender_id": "focal", "buyer_id": "00000009", "regime_date": date(2024, 3, 1)}])
    conclusions = _conclusions([])

    # Act
    features = build_audit_history_features(focal, conclusions)

    # Assert
    row = _row(features, "focal")
    assert row["audit_known_outcomes_365d"] == 0
    assert row["audit_positive_outcomes_365d"] == 0
    assert row["audit_laplace_rate_365d"] == pytest.approx(0.5)
    assert row["audit_published_conclusions_365d"] == 0
    assert row["audit_days_since_last_conclusion"] is None
    assert row["audit_no_prior_audit"] == 1
    # Жодного спостереженого висновку - нуль подій і відсутність спостереження не розрізняються.
    assert row["audit_history_365d_censored"] == 1


def test_censoring_when_history_reaches_before_window_start_then_not_censored():
    # Arrange
    focal = _focal(
        [
            {"tender_id": "long_history", "buyer_id": "00000001", "regime_date": date(2024, 3, 1)},
            {"tender_id": "short_history", "buyer_id": "00000002", "regime_date": date(2024, 3, 1)},
        ]
    )
    conclusions = _conclusions(
        [
            {"tender_id": "old", "buyer_id": "00000001", "published_date": date(2022, 6, 1), "outcome": 0},
            {"tender_id": "recent", "buyer_id": "00000001", "published_date": date(2024, 1, 5), "outcome": 1},
            {"tender_id": "only", "buyer_id": "00000002", "published_date": date(2024, 1, 5), "outcome": 1},
        ]
    )

    # Act
    features = build_audit_history_features(focal, conclusions)

    # Assert
    long_history = _row(features, "long_history")
    short_history = _row(features, "short_history")
    assert long_history["audit_history_365d_censored"] == 0
    assert long_history["audit_known_outcomes_365d"] == 1
    assert long_history["audit_positive_outcomes_365d"] == 1
    # Остання подія рахується по всій попередній історії, а не лише у вікні 365 днів.
    assert long_history["audit_days_since_last_conclusion"] == pytest.approx(56.0)
    assert short_history["audit_history_365d_censored"] == 1


def test_unknown_outcome_when_conclusion_published_then_counted_only_as_published():
    # Arrange
    focal = _focal([{"tender_id": "focal", "buyer_id": "00000001", "regime_date": date(2024, 3, 1)}])
    conclusions = _conclusions(
        [
            {"tender_id": "unknown", "buyer_id": "00000001", "published_date": date(2024, 1, 5), "outcome": None},
            {"tender_id": "negative", "buyer_id": "00000001", "published_date": date(2024, 2, 5), "outcome": 0},
        ]
    )

    # Act
    features = build_audit_history_features(focal, conclusions)

    # Assert
    row = _row(features, "focal")
    assert row["audit_published_conclusions_365d"] == 2
    assert row["audit_known_outcomes_365d"] == 1
    assert row["audit_positive_outcomes_365d"] == 0
    assert row["audit_laplace_rate_365d"] == pytest.approx(1 / 3)
    assert row["audit_no_prior_audit"] == 0


def test_column_contract_when_features_built_then_exactly_seven_named_columns():
    # Arrange
    focal = _focal([{"tender_id": "focal", "buyer_id": "00000001", "regime_date": date(2024, 3, 1)}])
    conclusions = _conclusions([])

    # Act
    features = build_audit_history_features(focal, conclusions)

    # Assert
    assert features.columns == ["tender_id", *AUDIT_HISTORY_FEATURES]
    assert features.height == 1


def test_missing_column_when_focal_without_buyer_then_schema_error():
    # Arrange
    focal = pl.DataFrame({"tender_id": ["focal"], "regime_date": [date(2024, 3, 1)]})
    conclusions = _conclusions([])

    # Act / Assert
    with pytest.raises(SchemaError):
        build_audit_history_features(focal, conclusions)


# ── зведення моніторингів у події рівня процедури ───────────────────────────


def _detail(
    monitoring_id: str,
    tender_id: str,
    *,
    status: str,
    occurred: bool | None,
    types: list[str] | None,
    published: datetime | None,
    reason: str | None = None,
) -> dict[str, Any]:
    return {
        "monitoring_id": monitoring_id,
        "tender_id": tender_id,
        "status": status,
        "violation_occurred": occurred,
        "violation_types": types,
        "conclusion_published_at": published,
        "exclusion_reason": reason,
    }


def test_conflicting_monitorings_when_one_confirms_violation_then_single_positive_event():
    # Arrange: та сама процедура з двома моніторингами - підтвердження і заперечення порушення
    details = pl.DataFrame(
        [
            _detail(
                "m1",
                "prior",
                status="completed",
                occurred=True,
                types=["corruptionAwarded"],
                published=datetime(2024, 1, 10, 9, 0, tzinfo=UTC),
            ),
            _detail(
                "m2",
                "prior",
                status="closed",
                occurred=False,
                types=[],
                published=datetime(2024, 2, 20, 9, 0, tzinfo=UTC),
            ),
        ],
        schema=_DETAIL_SCHEMA,
    )
    buyers = pl.DataFrame({"tender_id": ["prior"], "buyer_id": ["00000001"]})

    # Act
    conclusions = conclusions_from_details(details, buyers, mapping=_MAPPING)

    # Assert: одна подія рівня процедури, датована підтвердженням порушення
    assert conclusions.height == 1
    row = conclusions.to_dicts()[0]
    assert row["outcome"] == 1
    assert row["published_date"] == date(2024, 1, 10)
    assert row["buyer_id"] == "00000001"


def test_unresolved_monitoring_when_conclusion_published_then_event_without_outcome():
    # Arrange
    details = pl.DataFrame(
        [
            _detail(
                "m3",
                "prior",
                status="stopped",
                occurred=None,
                types=[],
                published=datetime(2024, 1, 10, 9, 0, tzinfo=UTC),
                reason="unknown_outcome",
            )
        ],
        schema=_DETAIL_SCHEMA,
    )
    buyers = pl.DataFrame({"tender_id": ["prior"], "buyer_id": ["00000001"]})

    # Act
    conclusions = conclusions_from_details(details, buyers, mapping=_MAPPING)

    # Assert
    row = conclusions.to_dicts()[0]
    assert row["outcome"] is None
    assert row["published_date"] == date(2024, 1, 10)


def test_monitoring_without_conclusion_when_active_then_no_event():
    # Arrange
    details = pl.DataFrame(
        [_detail("m4", "prior", status="active", occurred=None, types=[], published=None, reason="no_conclusion")],
        schema=_DETAIL_SCHEMA,
    )
    buyers = pl.DataFrame({"tender_id": ["prior"], "buyer_id": ["00000001"]})

    # Act
    conclusions = conclusions_from_details(details, buyers, mapping=_MAPPING)

    # Assert
    assert conclusions.height == 0
    assert conclusions.columns == ["tender_id", "buyer_id", "published_date", "outcome"]


def test_kyiv_calendar_when_conclusion_published_late_utc_evening_then_next_local_day():
    # Arrange: 22:30 UTC 9 січня - це 00:30 10 січня за київським часом
    details = pl.DataFrame(
        [
            _detail(
                "m5",
                "prior",
                status="closed",
                occurred=False,
                types=[],
                published=datetime(2024, 1, 9, 22, 30, tzinfo=UTC),
            )
        ],
        schema=_DETAIL_SCHEMA,
    )
    buyers = pl.DataFrame({"tender_id": ["prior"], "buyer_id": ["00000001"]})

    # Act
    conclusions = conclusions_from_details(details, buyers, mapping=_MAPPING)

    # Assert
    assert conclusions.to_dicts()[0]["published_date"] == date(2024, 1, 10)


def test_tender_without_known_buyer_when_absent_in_silver_then_dropped():
    # Arrange
    details = pl.DataFrame(
        [
            _detail(
                "m6",
                "orphan",
                status="closed",
                occurred=False,
                types=[],
                published=datetime(2024, 1, 10, 9, 0, tzinfo=UTC),
            )
        ],
        schema=_DETAIL_SCHEMA,
    )
    buyers = pl.DataFrame({"tender_id": ["other"], "buyer_id": ["00000001"]})

    # Act
    conclusions = conclusions_from_details(details, buyers, mapping=_MAPPING)

    # Assert: без замовника подія не приписується жодній історії
    assert conclusions.height == 0
