from datetime import UTC, date, datetime
from decimal import Decimal

import polars as pl
import pytest

from varta.core.exceptions import ManualReviewError
from varta.services.analysis.watchlist_manual_review import (
    WatchlistReviewExport,
    export_watchlist_review,
    review_metrics,
)

_HIDDEN = {"level", "rank", "group", "fired_count", "buyer_id", "i1_state", "i2_state", "i3_state", "i4_state"}


def _frame(rows: int = 80, levels: int = 35) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "tender_id": [f"t{i:03d}" for i in range(rows)],
            "tender_code": [f"UA-2024-01-01-{i:06d}-a" for i in range(rows)],
            "buyer_id": [f"{i:08d}" for i in range(rows)],
            "regime_date": [date(2024, 1, 1)] * rows,
            "published_date": [datetime(2024, 1, 1, tzinfo=UTC)] * rows,
            "procurement_method_type": ["reporting"] * rows,
            "category": ["goods"] * rows,
            "currency": ["UAH"] * rows,
            "disclosure": ["mandatory"] * rows,
            "region": ["Київська область"] * rows,
            "cpv2": ["09"] * rows,
            "cpv5": ["09130"] * rows,
            "tender_value": [Decimal("60000.00")] * rows,
            "award_value": [Decimal("60000.00")] * rows,
            "cause_title": [None] * rows,
            "level": [1] * levels + [None] * (rows - levels),
            "fired_count": [2] * levels + [0] * (rows - levels),
            **{f"i{index}_state": ["not_fired"] * rows for index in range(1, 5)},
        },
        schema_overrides={"cause_title": pl.String, "level": pl.Int16, "fired_count": pl.Int16},
    )


def _export(frame: pl.DataFrame | None = None, *, per_group: int = 30) -> WatchlistReviewExport:
    return export_watchlist_review(
        (_frame() if frame is None else frame).lazy(), seed=7, per_group=per_group, per_buyer=3
    )


def test_review_export_when_large_pool_then_disjoint_blind_deterministic_groups() -> None:
    # Act
    first = _export()
    second = _export()

    # Assert
    assert first.blind_frame.equals(second.blind_frame)
    assert first.blind_frame.height == 60
    assert first.key_frame["tender_id"].n_unique() == 60
    assert not _HIDDEN & set(first.blind_frame.columns)
    assert first.key_frame.group_by("group").len().sort("group")["len"].to_list() == [30, 30]
    assert first.complete is True
    groups = first.key_frame.sort("review_id")["group"].to_list()
    assert groups != sorted(groups)
    assert first.blind_frame["source_url"][0].startswith("https://prozorro.gov.ua/uk/tender/UA-")


def test_review_export_when_buyer_has_many_i1_then_at_most_per_buyer_selected() -> None:
    # Arrange
    frame = _frame().with_columns(
        pl.when(pl.int_range(pl.len()) < 10).then(pl.lit("00000001")).otherwise(pl.col("buyer_id")).alias("buyer_id")
    )

    # Act
    export = _export(frame, per_group=12)

    # Assert
    top = export.key_frame.filter(pl.col("group") == "I-1")
    assert top.height == 12
    assert top.filter(pl.col("buyer_id") == "00000001").height == 3


def test_review_export_when_context_incomplete_then_row_excluded_from_both_groups() -> None:
    # Arrange
    frame = _frame().with_columns(
        pl.when(pl.col("tender_id").is_in(["t000", "t050"]))
        .then(pl.lit("  "))
        .otherwise(pl.col("region"))
        .alias("region")
    )

    # Act
    export = _export(frame)

    # Assert
    assert not {"t000", "t050"} & set(export.key_frame["tender_id"].to_list())
    assert export.pool_rows == 78
    assert export.i1_eligible_rows == 34


def test_review_export_when_context_column_missing_then_error() -> None:
    with pytest.raises(ManualReviewError, match="tender_code"):
        _export(_frame().drop("tender_code"))


def test_review_export_when_small_pool_then_no_fabricated_rows() -> None:
    # Act
    export = _export(_frame().head(5))

    # Assert
    assert export.blind_frame.height == 5
    assert export.requested_per_group == 30
    assert export.complete is False


def _review(export: WatchlistReviewExport, verdicts: dict[str, list[str]]) -> pl.DataFrame:
    key = export.key_frame.sort("review_id")
    pending = {group: list(values) for group, values in verdicts.items()}
    filled = [pending[group].pop(0) for group in key["group"].to_list()]
    return (
        export.blind_frame.join(key.select("review_id", "group"), on="review_id")
        .sort("review_id")
        .with_columns(pl.Series("verdict", filled))
        .drop("group")
    )


def test_review_metrics_when_complete_then_scenario_bounds_and_crosswise_lift() -> None:
    # Arrange
    export = _export()
    top = ["risk_confirmed"] * 10 + ["insufficient_info"] * 5 + ["risk_not_confirmed"] * 15
    control = ["risk_confirmed"] * 3 + ["insufficient_info"] * 3 + ["risk_not_confirmed"] * 24
    review = _review(export, {"I-1": top, "control": control})

    # Act
    metrics = review_metrics(review, export.key_frame)

    # Assert
    assert metrics["status"] == "reviewed"
    assert metrics["I-1"]["risk_lower"]["point"] == pytest.approx(10 / 30)
    assert metrics["I-1"]["risk_upper"]["point"] == pytest.approx(15 / 30)
    assert metrics["control"]["risk_upper"]["point"] == pytest.approx(6 / 30)
    assert metrics["lift_lower"] == pytest.approx((10 / 30) / (6 / 30))
    assert metrics["lift_upper"] == pytest.approx(5.0)
    assert metrics["reliable"] is True


def test_review_metrics_when_insufficient_verdict_then_bounds_and_unreliable() -> None:
    # Arrange
    export = _export()
    review = export.blind_frame.with_columns(pl.lit("insufficient_info").alias("verdict"))

    # Act
    metrics = review_metrics(review, export.key_frame)

    # Assert
    assert metrics["I-1"]["risk_lower"]["point"] == 0.0
    assert metrics["I-1"]["risk_upper"]["point"] == 1.0
    assert metrics["I-1"]["reliable"] is False
    assert metrics["lift_lower"] == 0.0
    assert metrics["lift_upper"] is None


def test_review_metrics_when_partial_verdicts_then_error_without_group_results() -> None:
    # Arrange
    export = _export()
    review = export.blind_frame.with_columns(
        pl.when(pl.col("review_id") == 1).then(None).otherwise(pl.lit("risk_confirmed")).alias("verdict")
    )

    # Act / Assert
    with pytest.raises(ManualReviewError, match="59 з 60"):
        review_metrics(review, export.key_frame)


def test_review_metrics_when_tender_does_not_match_key_then_error() -> None:
    # Arrange
    export = _export()
    review = export.blind_frame.with_columns(
        pl.lit("risk_confirmed").alias("verdict"),
        pl.when(pl.col("review_id") == 1).then(pl.lit("other")).otherwise(pl.col("tender_id")).alias("tender_id"),
    )

    # Act / Assert
    with pytest.raises(ManualReviewError, match="tender_id"):
        review_metrics(review, export.key_frame)


def test_review_metrics_when_unknown_id_then_error() -> None:
    # Arrange
    export = _export()
    review = pl.DataFrame({"review_id": [999], "tender_id": ["x"], "verdict": ["risk_confirmed"]})

    # Act / Assert
    with pytest.raises(ManualReviewError):
        review_metrics(review, export.key_frame)


def test_review_metrics_when_unknown_verdict_then_error() -> None:
    # Arrange
    export = _export()
    review = export.blind_frame.with_columns(pl.lit("maybe").alias("verdict"))

    # Act / Assert
    with pytest.raises(ManualReviewError, match="вердикт"):
        review_metrics(review, export.key_frame)
