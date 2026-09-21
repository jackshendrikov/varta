from datetime import date

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.indicators.supplier_history import (
    SupplierHistoryFeatures,
    SupplierObservation,
    left_censor_window,
    observed_history,
)
from varta.domain.thresholds import ThresholdResolver, ThresholdRow

# Вікно лівого цензурування реального довідника: від початку каркаса до кінця смуги deferred.
_WINDOW = (date(2022, 1, 1), date(2022, 10, 18))


def _observation(tender_id: str, supplier_id: str, day: date) -> SupplierObservation:
    """Одне спостереження постачальника в каркасі."""
    return SupplierObservation(tender_id=tender_id, supplier_id=supplier_id, retrospective_reference_date=day)


def _floor(valid_from: date, valid_to: date | None, disclosure: str) -> ThresholdRow:
    """Рядок підлоги all/general: у резолвері саме він задає режим розкриття на дату."""
    return ThresholdRow(
        valid_from=valid_from,
        valid_to=valid_to,
        category="all",
        buyer_kind="general",
        threshold_uah=0,
        obligation="none",
        disclosure=disclosure,
        legal_source="test",
    )


def test_observed_history_when_supplier_has_earlier_rows_then_age_from_first_appearance():
    # Arrange
    observations = [
        _observation("t1", "00000001", date(2023, 1, 1)),
        _observation("t2", "00000001", date(2023, 2, 1)),
        _observation("t3", "00000001", date(2023, 3, 2)),
    ]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert: 2023-03-02 мінус 2023-01-01 = 31 + 28 + 1 = 60 днів
    assert history[2] == SupplierHistoryFeatures(
        tender_id="t3", observed_age_days=60, support=2, left_censored=False, no_previous_history=False
    )


def test_observed_history_when_single_earlier_row_then_support_one():
    # Arrange
    observations = [
        _observation("t1", "00000001", date(2023, 5, 10)),
        _observation("t2", "00000001", date(2023, 5, 20)),
    ]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert
    assert history[1].observed_age_days == 10
    assert history[1].support == 1
    assert history[1].no_previous_history is False


def test_observed_history_when_first_observation_then_no_previous_history():
    # Arrange
    observations = [_observation("t1", "00000001", date(2023, 1, 1)), _observation("t2", "00000001", date(2023, 2, 1))]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert
    assert history[0] == SupplierHistoryFeatures(
        tender_id="t1", observed_age_days=None, support=0, left_censored=False, no_previous_history=True
    )


def test_observed_history_when_same_date_events_then_they_do_not_see_each_other():
    # Arrange
    observations = [
        _observation("t1", "00000001", date(2023, 4, 4)),
        _observation("t2", "00000001", date(2023, 4, 4)),
        _observation("t3", "00000001", date(2023, 4, 4)),
    ]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert
    assert [item.support for item in history] == [0, 0, 0]
    assert [item.observed_age_days for item in history] == [None, None, None]
    assert all(item.no_previous_history for item in history)


def test_observed_history_when_same_date_and_earlier_rows_then_only_earlier_counted():
    # Arrange
    observations = [
        _observation("t1", "00000001", date(2023, 1, 1)),
        _observation("t2", "00000001", date(2023, 6, 1)),
        _observation("t3", "00000001", date(2023, 6, 1)),
    ]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert: 2023-06-01 мінус 2023-01-01 = 31 + 28 + 31 + 30 + 31 = 151 день
    assert [item.support for item in history] == [0, 1, 1]
    assert [item.observed_age_days for item in history] == [None, 151, 151]


def test_observed_history_when_suppliers_differ_then_histories_independent():
    # Arrange
    observations = [
        _observation("t1", "00000001", date(2023, 1, 1)),
        _observation("t2", "00000002", date(2023, 3, 1)),
        _observation("t3", "00000001", date(2023, 3, 1)),
    ]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert: 2023-03-01 мінус 2023-01-01 = 31 + 28 = 59 днів
    assert history[1] == SupplierHistoryFeatures(
        tender_id="t2", observed_age_days=None, support=0, left_censored=False, no_previous_history=True
    )
    assert history[2].observed_age_days == 59


def test_observed_history_when_input_order_shuffled_then_values_unchanged():
    # Arrange
    early = _observation("t1", "00000001", date(2023, 1, 1))
    late = _observation("t2", "00000001", date(2023, 3, 1))

    # Act
    forward = observed_history([early, late], left_censor_window=_WINDOW)
    backward = observed_history([late, early], left_censor_window=_WINDOW)

    # Assert
    assert forward[1] == backward[0]
    assert forward[0] == backward[1]


def test_observed_history_when_later_rows_appended_then_earlier_values_unchanged():
    # Arrange
    base = [
        _observation("t1", "00000001", date(2023, 1, 1)),
        _observation("t2", "00000001", date(2023, 2, 1)),
        _observation("t3", "00000001", date(2023, 3, 1)),
    ]
    later = [_observation("t4", "00000001", date(2024, 1, 1)), _observation("t5", "00000001", date(2025, 6, 1))]

    # Act
    before = observed_history(base, left_censor_window=_WINDOW)
    after = observed_history([*base, *later], left_censor_window=_WINDOW)

    # Assert
    assert after[: len(before)] == before


def test_observed_history_when_first_appearance_inside_deferred_window_then_left_censored():
    # Arrange
    observations = [
        _observation("t1", "00000001", date(2022, 5, 10)),
        _observation("t2", "00000001", date(2023, 5, 10)),
    ]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert: 2022-05-10 -> 2023-05-10 рівно рік, 365 днів
    assert history[1].observed_age_days == 365
    assert history[1].left_censored is True


def test_observed_history_when_first_appearance_after_window_then_not_left_censored():
    # Arrange
    observations = [
        _observation("t1", "00000001", date(2022, 10, 19)),
        _observation("t2", "00000001", date(2023, 10, 19)),
    ]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert
    assert history[1].left_censored is False


def test_observed_history_when_no_history_inside_window_then_left_censored():
    # Arrange: без попередніх появ усередині вікна відсутність історії ні про що не свідчить
    observations = [_observation("t1", "00000001", date(2022, 3, 1))]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert
    assert history[0].no_previous_history is True
    assert history[0].left_censored is True


def test_observed_history_when_no_history_after_window_then_not_left_censored():
    # Arrange
    observations = [_observation("t1", "00000001", date(2024, 3, 1))]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert
    assert history[0].no_previous_history is True
    assert history[0].left_censored is False


def test_observed_history_when_window_boundary_day_then_included():
    # Arrange: межі вікна включні з обох боків
    observations = [
        _observation("t1", "00000001", date(2022, 10, 18)),
        _observation("t2", "00000001", date(2024, 1, 1)),
    ]

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert
    assert history[1].left_censored is True


def test_observed_history_when_no_observations_then_empty_result():
    # Arrange
    observations: list[SupplierObservation] = []

    # Act
    history = observed_history(observations, left_censor_window=_WINDOW)

    # Assert
    assert history == []


def test_observed_history_when_supplier_id_empty_then_schema_error():
    # Arrange
    observations = [_observation("t1", "", date(2023, 1, 1))]

    # Act / Assert
    with pytest.raises(SchemaError, match="код постачальника"):
        observed_history(observations, left_censor_window=_WINDOW)


def test_observed_history_when_window_reversed_then_schema_error():
    # Arrange
    observations = [_observation("t1", "00000001", date(2023, 1, 1))]

    # Act / Assert
    with pytest.raises(SchemaError, match="вікно"):
        observed_history(observations, left_censor_window=(date(2022, 10, 18), date(2022, 1, 1)))


def test_left_censor_window_when_reference_has_deferred_band_then_window_ends_with_it():
    # Arrange
    resolver = ThresholdResolver(
        [
            _floor(date(2022, 1, 1), date(2022, 2, 27), "mandatory"),
            _floor(date(2022, 2, 28), date(2022, 10, 18), "deferred"),
            _floor(date(2022, 10, 19), None, "voluntary"),
        ]
    )

    # Act
    window = left_censor_window(resolver)

    # Assert
    assert window == (date(2022, 1, 1), date(2022, 10, 18))


def test_left_censor_window_when_no_deferred_band_then_only_frame_start():
    # Arrange
    resolver = ThresholdResolver(
        [_floor(date(2022, 1, 1), date(2022, 10, 18), "mandatory"), _floor(date(2022, 10, 19), None, "mandatory")]
    )

    # Act
    window = left_censor_window(resolver)

    # Assert
    assert window == (date(2022, 1, 1), date(2022, 1, 1))
