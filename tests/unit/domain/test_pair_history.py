from datetime import date

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.indicators.pair_history import (
    PairExclusion,
    PairHistoryFeatures,
    PairObservation,
    PairWindowFeatures,
    pair_history,
)
from varta.domain.indicators.supplier_history import left_censor_window
from varta.domain.thresholds import ThresholdResolver, ThresholdRow

# Вікно лівого цензурування реального довідника: від початку каркаса до кінця смуги deferred.
_CENSOR = (date(2022, 1, 1), date(2022, 10, 18))


def _observation(
    tender_id: str,
    buyer_id: str,
    supplier_id: str,
    day: date,
    *,
    value_kop: int | None = None,
    currency: str | None = "UAH",
    disclosure: str | None = "mandatory",
) -> PairObservation:
    """Одна подія пари: сума в цілих копійках, коди вже нормалізовані викликом."""
    return PairObservation(
        tender_id=tender_id,
        buyer_id=buyer_id,
        supplier_id=supplier_id,
        retrospective_reference_date=day,
        currency=currency,
        award_value_kop=value_kop,
        disclosure=disclosure,
    )


def _manual_frame() -> list[PairObservation]:
    """Ручний каркас: фокус B1/S1 на 2024-06-01, історія навмисно розкладена по межах вікон.

    90-денне вікно фокуса - [2024-03-03, 2024-05-31], 365-денне - [2023-06-02, 2024-05-31].
    """
    return [
        _observation("b2s3", "B1", "S3", date(2023, 7, 1), value_kop=400_000),
        _observation("b2s1", "B2", "S1", date(2024, 2, 1), value_kop=400_000),
        _observation("a3", "B1", "S1", date(2024, 3, 2), value_kop=100_000),
        _observation("a2", "B1", "S1", date(2024, 3, 3), value_kop=200_000),
        _observation("b1s2", "B1", "S2", date(2024, 4, 1), value_kop=500_000),
        _observation("a1", "B1", "S1", date(2024, 5, 1), value_kop=300_000),
        _observation("focal", "B1", "S1", date(2024, 6, 1), value_kop=700_000),
    ]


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


def test_pair_history_when_manual_frame_then_matches_hand_computed_values():
    # Arrange
    observations = _manual_frame()

    # Act
    history = pair_history(observations, censor_window=_CENSOR)

    # Assert: 90 днів - пара 200000+300000 з портфеля 200000+500000+300000; 365 днів - пара 600000 з 1500000
    assert history[6] == PairHistoryFeatures(
        tender_id="focal",
        pair_first_time=False,
        pair_days_since_last=31,
        windows=(
            PairWindowFeatures(
                window_days=90,
                pair_prior_count=2,
                pair_prior_value_kop=500_000,
                supplier_share_in_buyer=0.5,
                buyer_supplier_diversity=2,
                supplier_buyer_diversity=1,
                buyer_history_support=3,
                censored=False,
            ),
            PairWindowFeatures(
                window_days=365,
                pair_prior_count=3,
                pair_prior_value_kop=600_000,
                supplier_share_in_buyer=0.4,
                buyer_supplier_diversity=3,
                supplier_buyer_diversity=2,
                buyer_history_support=5,
                censored=False,
            ),
        ),
        excluded_reason=None,
    )


def test_pair_history_when_manual_frame_then_first_row_has_empty_history():
    # Arrange
    observations = _manual_frame()

    # Act
    history = pair_history(observations, censor_window=_CENSOR)

    # Assert
    assert history[0].pair_first_time is True
    assert history[0].pair_days_since_last is None
    assert history[0].window(90).pair_prior_count == 0
    assert history[0].window(90).buyer_history_support == 0


def test_pair_history_when_rows_returned_then_order_follows_input():
    # Arrange
    observations = _manual_frame()

    # Act
    history = pair_history(observations, censor_window=_CENSOR)

    # Assert
    assert [item.tender_id for item in history] == ["b2s3", "b2s1", "a3", "a2", "b1s2", "a1", "focal"]


def test_pair_history_when_buyer_has_other_suppliers_then_share_is_pair_over_buyer_total():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 10), value_kop=250_000),
        _observation("e2", "B1", "S2", date(2024, 1, 20), value_kop=750_000),
        _observation("focal", "B1", "S1", date(2024, 2, 1), value_kop=100_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert: пара дала 250000 копійок із портфеля 1000000, тобто частка 0.25
    assert history[2].window(90).supplier_share_in_buyer == 0.25
    assert history[2].window(90).pair_prior_value_kop == 250_000
    assert history[2].window(90).buyer_supplier_diversity == 2


def test_pair_history_when_supplier_serves_other_buyers_then_supplier_diversity_counts_them():
    # Arrange
    observations = [
        _observation("e1", "B2", "S1", date(2024, 1, 10), value_kop=100_000),
        _observation("e2", "B3", "S1", date(2024, 1, 20), value_kop=100_000),
        _observation("focal", "B1", "S1", date(2024, 2, 1), value_kop=100_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert: постачальник бачений у двох інших замовників, але з поточним не працював
    assert history[2].window(90).supplier_buyer_diversity == 2
    assert history[2].window(90).pair_prior_count == 0
    assert history[2].window(90).buyer_history_support == 0
    assert history[2].pair_first_time is True


def test_pair_history_when_pair_has_earlier_events_then_days_since_last_from_latest():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2022, 12, 1), value_kop=100_000),
        _observation("e2", "B1", "S1", date(2024, 5, 1), value_kop=100_000),
        _observation("focal", "B1", "S1", date(2024, 6, 1), value_kop=100_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert: 2024-06-01 мінус 2024-05-01 = 31 день
    assert history[2].pair_days_since_last == 31
    assert history[2].pair_first_time is False


def test_pair_history_when_last_pair_event_outside_windows_then_days_since_last_still_measured():
    # Arrange: подія старша за 365 днів у вікна не входить, але історія пари не є порожньою
    observations = [
        _observation("e1", "B1", "S1", date(2022, 6, 1), value_kop=100_000),
        _observation("focal", "B1", "S1", date(2024, 6, 1), value_kop=100_000),
    ]

    # Act
    history = pair_history(observations, censor_window=_CENSOR)

    # Assert: 2022-06-01 -> 2024-06-01 - два роки, з них 2024 високосний: 365 + 366 = 731
    assert history[1].pair_days_since_last == 731
    assert history[1].pair_first_time is False
    assert history[1].window(365).pair_prior_count == 0


def test_pair_history_when_window_boundary_day_then_event_included():
    # Arrange: 2024-03-03 - рівно d-90, тому належить вікну [d-90, d-1]
    observations = [
        _observation("e1", "B1", "S1", date(2024, 3, 3), value_kop=100_000),
        _observation("focal", "B1", "S1", date(2024, 6, 1), value_kop=100_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[1].window(90).pair_prior_count == 1
    assert history[1].window(90).pair_prior_value_kop == 100_000


def test_pair_history_when_day_before_window_start_then_event_excluded():
    # Arrange: 2024-03-02 - d-91, у 90-денне вікно вже не входить
    observations = [
        _observation("e1", "B1", "S1", date(2024, 3, 2), value_kop=100_000),
        _observation("focal", "B1", "S1", date(2024, 6, 1), value_kop=100_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[1].window(90).pair_prior_count == 0
    assert history[1].window(90).pair_prior_value_kop == 0
    assert history[1].pair_first_time is False


def test_pair_history_when_year_window_boundary_day_then_event_included():
    # Arrange: 2023-06-02 - рівно d-365 для 2024-06-01 (2024 високосний)
    observations = [
        _observation("e1", "B1", "S1", date(2023, 6, 2), value_kop=100_000),
        _observation("focal", "B1", "S1", date(2024, 6, 1), value_kop=100_000),
    ]

    # Act
    history = pair_history(observations, windows=(365,), censor_window=_CENSOR)

    # Assert
    assert history[1].window(365).pair_prior_count == 1


def test_pair_history_when_day_before_year_window_then_event_excluded():
    # Arrange: 2023-06-01 - d-366
    observations = [
        _observation("e1", "B1", "S1", date(2023, 6, 1), value_kop=100_000),
        _observation("focal", "B1", "S1", date(2024, 6, 1), value_kop=100_000),
    ]

    # Act
    history = pair_history(observations, windows=(365,), censor_window=_CENSOR)

    # Assert
    assert history[1].window(365).pair_prior_count == 0


def test_pair_history_when_same_day_events_then_they_do_not_see_each_other():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2024, 4, 4), value_kop=100_000),
        _observation("e2", "B1", "S1", date(2024, 4, 4), value_kop=200_000),
        _observation("e3", "B1", "S2", date(2024, 4, 4), value_kop=300_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert [item.window(90).pair_prior_count for item in history] == [0, 0, 0]
    assert [item.window(90).buyer_history_support for item in history] == [0, 0, 0]
    assert all(item.pair_first_time for item in history)


def test_pair_history_when_same_day_and_earlier_events_then_only_earlier_counted():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2024, 3, 1), value_kop=100_000),
        _observation("e2", "B1", "S1", date(2024, 4, 4), value_kop=200_000),
        _observation("e3", "B1", "S1", date(2024, 4, 4), value_kop=300_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert [item.window(90).pair_prior_count for item in history] == [0, 1, 1]
    assert [item.window(90).pair_prior_value_kop for item in history] == [0, 100_000, 100_000]


def test_pair_history_when_multi_supplier_tender_then_money_not_doubled():
    # Arrange: одна процедура з двома постачальниками - два рядки, кожен зі своєю сумою
    observations = [
        _observation("multi", "B1", "S1", date(2024, 1, 1), value_kop=500_000),
        _observation("multi", "B1", "S2", date(2024, 1, 1), value_kop=300_000),
        _observation("focal", "B1", "S1", date(2024, 2, 1), value_kop=100_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert: 500000 / 800000 = 0.625; портфель замовника не отримує суму процедури двічі
    assert history[2].window(90).pair_prior_value_kop == 500_000
    assert history[2].window(90).supplier_share_in_buyer == 0.625
    assert history[2].window(90).buyer_history_support == 2
    assert history[2].window(90).buyer_supplier_diversity == 2


def test_pair_history_when_duplicate_row_repeated_then_counted_once():
    # Arrange: той самий (tender_id, buyer_id, supplier_id) двічі - дубль входу, а не дві події
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000),
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000),
        _observation("focal", "B1", "S1", date(2024, 2, 1), value_kop=500_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[2].window(90).pair_prior_count == 1
    assert history[2].window(90).pair_prior_value_kop == 100_000
    assert history[2].window(90).buyer_history_support == 1


def test_pair_history_when_duplicate_row_disagrees_then_schema_error():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000),
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=900_000),
    ]

    # Act / Assert
    with pytest.raises(SchemaError, match="різними значеннями"):
        pair_history(observations, windows=(90,), censor_window=_CENSOR)


def test_pair_history_when_currency_not_uah_then_event_counted_without_value():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000, currency="EUR"),
        _observation("e2", "B1", "S1", date(2024, 1, 15), value_kop=300_000),
        _observation("focal", "B1", "S1", date(2024, 2, 1), value_kop=500_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[2].window(90).pair_prior_count == 2
    assert history[2].window(90).pair_prior_value_kop == 300_000


def test_pair_history_when_award_value_missing_then_event_counted_without_value():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1)),
        _observation("e2", "B1", "S1", date(2024, 1, 15), value_kop=300_000),
        _observation("focal", "B1", "S1", date(2024, 2, 1), value_kop=500_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[2].window(90).pair_prior_count == 2
    assert history[2].window(90).pair_prior_value_kop == 300_000


def test_pair_history_when_award_value_negative_then_event_counted_without_value():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=-1),
        _observation("e2", "B1", "S1", date(2024, 1, 15), value_kop=300_000),
        _observation("focal", "B1", "S1", date(2024, 2, 1), value_kop=500_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[2].window(90).pair_prior_count == 2
    assert history[2].window(90).pair_prior_value_kop == 300_000


def test_pair_history_when_buyer_window_total_is_zero_then_share_undefined():
    # Arrange: усі попередні суми невідомі, тому знаменник частки нульовий
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1)),
        _observation("focal", "B1", "S1", date(2024, 2, 1), value_kop=500_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[1].window(90).supplier_share_in_buyer is None
    assert history[1].window(90).pair_prior_count == 1


def test_pair_history_when_focal_row_deferred_then_features_absent_with_reason():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000),
        _observation("focal", "B1", "S1", date(2024, 3, 1), value_kop=500_000, disclosure="deferred"),
    ]

    # Act
    history = pair_history(observations, censor_window=_CENSOR)

    # Assert
    assert history[1] == PairHistoryFeatures(
        tender_id="focal",
        pair_first_time=None,
        pair_days_since_last=None,
        windows=(),
        excluded_reason=PairExclusion.DEFERRED_DISCLOSURE,
    )


def test_pair_history_when_focal_row_deferred_then_window_lookup_rejected():
    # Arrange
    observations = [_observation("focal", "B1", "S1", date(2024, 3, 1), value_kop=500_000, disclosure="deferred")]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    with pytest.raises(SchemaError, match="вікно 90"):
        history[0].window(90)


def test_pair_history_when_history_event_deferred_then_excluded_from_history():
    # Arrange: подія 2024-01-01 лежить у 90-денному вікні фокуса, але режим deferred її виключає
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000, disclosure="deferred"),
        _observation("focal", "B1", "S1", date(2024, 3, 1), value_kop=500_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[1].window(90).pair_prior_count == 0
    assert history[1].window(90).buyer_history_support == 0
    assert history[1].pair_first_time is True
    assert history[1].pair_days_since_last is None


def test_pair_history_when_disclosure_modes_mixed_then_history_is_shared():
    # Arrange: mandatory і voluntary - один потік історії, а не два незалежні
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000, disclosure="voluntary"),
        _observation("e2", "B1", "S1", date(2024, 2, 1), value_kop=300_000, disclosure="mandatory"),
        _observation("focal", "B1", "S1", date(2024, 3, 1), value_kop=500_000, disclosure="mandatory"),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[2].window(90).pair_prior_count == 2
    assert history[2].window(90).pair_prior_value_kop == 400_000
    assert history[2].window(90).supplier_share_in_buyer == 1.0


def test_pair_history_when_voluntary_focal_row_then_features_computed():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000, disclosure="mandatory"),
        _observation("focal", "B1", "S1", date(2024, 3, 1), value_kop=500_000, disclosure="voluntary"),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[1].excluded_reason is None
    assert history[1].window(90).pair_prior_count == 1


def test_pair_history_when_pairs_differ_then_histories_independent():
    # Arrange
    observations = [
        _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000),
        _observation("focal", "B1", "S2", date(2024, 2, 1), value_kop=500_000),
    ]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[1].pair_first_time is True
    assert history[1].window(90).pair_prior_count == 0
    assert history[1].window(90).buyer_history_support == 1
    assert history[1].window(90).supplier_share_in_buyer == 0.0


def test_pair_history_when_window_reaches_deferred_band_then_censored():
    # Arrange: 2023-01-16 мінус 90 днів = 2022-10-18, останній день смуги відкладеного розкриття
    observations = [_observation("focal", "B1", "S1", date(2023, 1, 16), value_kop=100_000)]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[0].window(90).censored is True


def test_pair_history_when_window_starts_after_deferred_band_then_not_censored():
    # Arrange: 2023-01-17 мінус 90 днів = 2022-10-19, перший день після смуги
    observations = [_observation("focal", "B1", "S1", date(2023, 1, 17), value_kop=100_000)]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=_CENSOR)

    # Assert
    assert history[0].window(90).censored is False


def test_pair_history_when_long_window_crosses_frame_start_then_only_it_censored():
    # Arrange: 2023-01-17 мінус 365 днів = 2022-01-17, усередині вікна цензурування
    observations = [_observation("focal", "B1", "S1", date(2023, 1, 17), value_kop=100_000)]

    # Act
    history = pair_history(observations, censor_window=_CENSOR)

    # Assert
    assert [item.censored for item in history[0].windows] == [False, True]


def test_pair_history_when_censor_window_built_from_resolver_then_deferred_band_marks_window():
    # Arrange
    resolver = ThresholdResolver(
        [
            _floor(date(2022, 1, 1), date(2022, 2, 27), "mandatory"),
            _floor(date(2022, 2, 28), date(2022, 10, 18), "deferred"),
            _floor(date(2022, 10, 19), None, "voluntary"),
        ]
    )
    observations = [_observation("focal", "B1", "S1", date(2023, 1, 16), value_kop=100_000)]

    # Act
    history = pair_history(observations, windows=(90,), censor_window=left_censor_window(resolver))

    # Assert
    assert history[0].window(90).censored is True


def test_pair_history_when_later_rows_appended_then_earlier_values_unchanged():
    # Arrange
    base = _manual_frame()
    later = [
        _observation("f1", "B1", "S1", date(2024, 9, 1), value_kop=900_000),
        _observation("f2", "B1", "S2", date(2025, 1, 1), value_kop=900_000),
    ]

    # Act
    before = pair_history(base, censor_window=_CENSOR)
    after = pair_history([*base, *later], censor_window=_CENSOR)

    # Assert
    assert after[: len(before)] == before


def test_pair_history_when_input_order_shuffled_then_values_unchanged():
    # Arrange
    early = _observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000)
    late = _observation("focal", "B1", "S1", date(2024, 2, 1), value_kop=500_000)

    # Act
    forward = pair_history([early, late], windows=(90,), censor_window=_CENSOR)
    backward = pair_history([late, early], windows=(90,), censor_window=_CENSOR)

    # Assert
    assert forward[1] == backward[0]
    assert forward[0] == backward[1]


def test_pair_history_when_no_observations_then_empty_result():
    # Arrange
    observations: list[PairObservation] = []

    # Act
    history = pair_history(observations, censor_window=_CENSOR)

    # Assert
    assert history == []


def test_pair_history_when_supplier_id_empty_then_schema_error():
    # Arrange
    observations = [_observation("e1", "B1", "", date(2024, 1, 1), value_kop=100_000)]

    # Act / Assert
    with pytest.raises(SchemaError, match="код постачальника"):
        pair_history(observations, windows=(90,), censor_window=_CENSOR)


def test_pair_history_when_buyer_id_empty_then_schema_error():
    # Arrange
    observations = [_observation("e1", "", "S1", date(2024, 1, 1), value_kop=100_000)]

    # Act / Assert
    with pytest.raises(SchemaError, match="код замовника"):
        pair_history(observations, windows=(90,), censor_window=_CENSOR)


def test_pair_history_when_windows_empty_then_schema_error():
    # Arrange
    observations = [_observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000)]

    # Act / Assert
    with pytest.raises(SchemaError, match="перелік вікон"):
        pair_history(observations, windows=(), censor_window=_CENSOR)


def test_pair_history_when_window_not_positive_then_schema_error():
    # Arrange
    observations = [_observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000)]

    # Act / Assert
    with pytest.raises(SchemaError, match="довжина вікна"):
        pair_history(observations, windows=(0, 365), censor_window=_CENSOR)


def test_pair_history_when_windows_repeat_then_schema_error():
    # Arrange: однакові вікна дали б дві колонки з тим самим іменем
    observations = [_observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000)]

    # Act / Assert
    with pytest.raises(SchemaError, match="вікна повторюються"):
        pair_history(observations, windows=(90, 90), censor_window=_CENSOR)


def test_pair_history_when_censor_window_reversed_then_schema_error():
    # Arrange
    observations = [_observation("e1", "B1", "S1", date(2024, 1, 1), value_kop=100_000)]

    # Act / Assert
    with pytest.raises(SchemaError, match="цензурування"):
        pair_history(observations, windows=(90,), censor_window=(date(2022, 10, 18), date(2022, 1, 1)))
