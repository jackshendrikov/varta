import csv
import json
from datetime import date
from pathlib import Path

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.indicators.bunching import (
    CONTROL_VALUES_KOP,
    DensityCell,
    Exclusion,
    TenderRecord,
    band_bounds,
    exclusions,
    in_voluntary_floor,
    is_above_band,
    is_ambiguous_window,
    is_below_band,
    leave_one_out_ratio,
    local_density_ratios,
    nearest_threshold,
    proximity,
    summarise,
)

_THRESHOLDS_CSV = Path(__file__).parents[3] / "data" / "external" / "thresholds.csv"

# Драбина постанови № 1178 у копійках: 50 000, 100 000, 200 000 і 1 500 000 грн
_LADDER = (5_000_000, 10_000_000, 20_000_000, 150_000_000)
_GOODS_LADDER = (5_000_000, 10_000_000)
_REGIME_DAY = date(2023, 6, 1)


def _record(value_kop: int, **overrides: object) -> TenderRecord:
    """Рядок із типовими значеннями режиму 1178; перевизначається лише те, що перевіряє тест."""
    fields: dict[str, object] = {
        "regime_date": _REGIME_DAY,
        "value_kop": value_kop,
        "currency": "UAH",
        "ladder": _LADDER,
        "category_ladder": _GOODS_LADDER,
        "floor_disclosure": "voluntary",
        "category": "goods",
        "cpv2": "09",
        "vat_included": None,
        "value_source": None,
        "n_lots": None,
    }
    fields.update(overrides)
    return TenderRecord(**fields)  # type: ignore[arg-type]  # словник перевизначень типізувати нічим


def _uniform(low: int, high: int, step: int, **overrides: object) -> list[TenderRecord]:
    """Рівномірна сітка сум із кроком step на піввідкритому проміжку [low, high)."""
    return [_record(value, **overrides) for value in range(low, high, step)]


def _cell(cells: tuple[DensityCell, ...], threshold_kop: int, **keys: object) -> DensityCell:
    """Єдина клітинка блоку із заданим порогом і ключами групи."""
    matched = [
        cell
        for cell in cells
        if cell.threshold_kop == threshold_kop and all(getattr(cell, name) == value for name, value in keys.items())
    ]
    assert len(matched) == 1
    return matched[0]


# ── nearest_threshold ───────────────────────────────────────────────────────


def test_nearest_threshold_when_value_between_two_steps_then_upper_step() -> None:
    value = 7_000_000

    result = nearest_threshold(value, _LADDER)

    assert result == 10_000_000


def test_nearest_threshold_when_value_equals_step_then_same_step() -> None:
    value = 5_000_000

    result = nearest_threshold(value, _LADDER)

    assert result == 5_000_000


def test_nearest_threshold_when_value_is_zero_then_lowest_step() -> None:
    value = 0

    result = nearest_threshold(value, _LADDER)

    assert result == 5_000_000


def test_nearest_threshold_when_value_above_top_step_then_none() -> None:
    value = 150_000_001

    result = nearest_threshold(value, _LADDER)

    assert result is None


def test_nearest_threshold_when_ladder_empty_then_none() -> None:
    value = 5_000_000

    result = nearest_threshold(value, ())

    assert result is None


def test_nearest_threshold_when_value_negative_then_schema_error() -> None:
    value = -1

    with pytest.raises(SchemaError):
        nearest_threshold(value, _LADDER)


def test_nearest_threshold_when_ladder_not_ascending_then_schema_error() -> None:
    ladder = (10_000_000, 5_000_000)

    with pytest.raises(SchemaError):
        nearest_threshold(5_000_000, ladder)


def test_nearest_threshold_when_ladder_repeats_step_then_schema_error() -> None:
    ladder = (5_000_000, 5_000_000)

    with pytest.raises(SchemaError):
        nearest_threshold(5_000_000, ladder)


def test_nearest_threshold_when_ladder_starts_with_zero_then_schema_error() -> None:
    # смуга-підлога 0 не є порогом: відстань до неї не визначена
    ladder = (0, 5_000_000)

    with pytest.raises(SchemaError):
        nearest_threshold(1_000, ladder)


# ── proximity ───────────────────────────────────────────────────────────────


def test_proximity_when_value_is_one_percent_below_step_then_distance_is_one_hundredth() -> None:
    value = 4_950_000

    result = proximity(value, _LADDER)

    assert result.distance_to_threshold == pytest.approx(0.01)


def test_proximity_when_value_equals_step_then_distance_is_zero() -> None:
    value = 10_000_000

    result = proximity(value, _LADDER)

    assert result.distance_to_threshold == pytest.approx(0.0)


def test_proximity_when_value_is_zero_then_distance_is_one() -> None:
    value = 0

    result = proximity(value, _LADDER)

    assert result.distance_to_threshold == pytest.approx(1.0)


def test_proximity_when_value_is_half_of_step_then_distance_is_one_half() -> None:
    value = 2_500_000

    result = proximity(value, _LADDER)

    assert result.distance_to_threshold == pytest.approx(0.5)


def test_proximity_when_value_at_one_percent_edge_then_in_band() -> None:
    value = 4_950_000

    result = proximity(value, _LADDER)

    assert result.in_band_1pct is True


def test_proximity_when_value_one_kopiyka_below_one_percent_edge_then_out_of_band() -> None:
    value = 4_949_999

    result = proximity(value, _LADDER)

    assert result.in_band_1pct is False


def test_proximity_when_value_equals_step_then_out_of_band() -> None:
    # поріг належить смузі над ним, а не під ним: інтервал [0,99T, T) піввідкритий
    value = 5_000_000

    result = proximity(value, _LADDER)

    assert result.in_band_1pct is False


def test_proximity_when_value_one_kopiyka_below_step_then_in_band() -> None:
    value = 9_999_999

    result = proximity(value, _LADDER)

    assert (result.threshold_kop, result.in_band_1pct) == (10_000_000, True)


def test_proximity_when_edge_is_fractional_then_boundary_is_exact_kopiyka() -> None:
    # 0,99 * 3_333_333 = 3_299_999,67 - смуга починається з наступної цілої копійки
    ladder = (3_333_333,)

    result = (proximity(3_299_999, ladder).in_band_1pct, proximity(3_300_000, ladder).in_band_1pct)

    assert result == (False, True)


def test_proximity_when_value_above_top_step_then_features_undefined() -> None:
    # за межами найвищого порога на дату індикатор не визначений
    value = 200_000_000

    result = proximity(value, _LADDER)

    assert (result.threshold_kop, result.distance_to_threshold, result.in_band_1pct) == (None, None, None)


def test_proximity_when_ladder_empty_then_features_undefined() -> None:
    result = proximity(5_000_000, ())

    assert (result.threshold_kop, result.distance_to_threshold, result.in_band_1pct) == (None, None, None)


# ── смуги щільності ─────────────────────────────────────────────────────────


def test_is_below_band_when_value_at_lower_edge_then_true() -> None:
    value = 4_500_000

    result = is_below_band(value, 5_000_000)

    assert result is True


def test_is_below_band_when_value_one_kopiyka_below_lower_edge_then_false() -> None:
    value = 4_499_999

    result = is_below_band(value, 5_000_000)

    assert result is False


def test_is_below_band_when_value_equals_threshold_then_false() -> None:
    value = 5_000_000

    result = is_below_band(value, 5_000_000)

    assert result is False


def test_is_below_band_when_lower_edge_is_fractional_then_boundary_is_exact_kopiyka() -> None:
    # 0,9 * 333_333 = 299_999,7 - у смугу входить лише 300_000 і вище
    result = (is_below_band(299_999, 333_333), is_below_band(300_000, 333_333))

    assert result == (False, True)


def test_is_above_band_when_value_equals_threshold_then_true() -> None:
    value = 5_000_000

    result = is_above_band(value, 5_000_000)

    assert result is True


def test_is_above_band_when_value_one_kopiyka_below_upper_edge_then_true() -> None:
    value = 5_499_999

    result = is_above_band(value, 5_000_000)

    assert result is True


def test_is_above_band_when_value_at_upper_edge_then_false() -> None:
    value = 5_500_000

    result = is_above_band(value, 5_000_000)

    assert result is False


def test_is_above_band_when_value_below_threshold_then_false() -> None:
    value = 4_999_999

    result = is_above_band(value, 5_000_000)

    assert result is False


# ── фільтри ─────────────────────────────────────────────────────────────────


def test_is_ambiguous_window_when_date_inside_window_then_true() -> None:
    days = (date(2022, 1, 1), date(2022, 1, 15), date(2022, 2, 27))

    result = [is_ambiguous_window(day) for day in days]

    assert result == [True, True, True]


def test_is_ambiguous_window_when_date_outside_window_then_false() -> None:
    days = (date(2021, 12, 31), date(2022, 2, 28), date(2023, 6, 1))

    result = [is_ambiguous_window(day) for day in days]

    assert result == [False, False, False]


def test_exclusions_when_record_is_clean_then_empty() -> None:
    record = _record(4_900_000)

    result = exclusions(record)

    assert result == frozenset()


def test_exclusions_when_currency_is_not_uah_then_non_uah() -> None:
    record = _record(4_900_000, currency="USD")

    result = exclusions(record)

    assert result == frozenset({Exclusion.NON_UAH})


def test_exclusions_when_currency_is_missing_then_non_uah() -> None:
    record = _record(4_900_000, currency=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NON_UAH})


def test_exclusions_when_date_inside_ambiguous_window_then_ambiguous_window() -> None:
    record = _record(
        4_900_000,
        regime_date=date(2022, 2, 10),
        ladder=(5_000_000, 20_000_000, 150_000_000),
        floor_disclosure="mandatory",
    )

    result = exclusions(record)

    assert result == frozenset({Exclusion.AMBIGUOUS_WINDOW})


def test_exclusions_when_floor_disclosure_is_deferred_then_deferred() -> None:
    record = _record(4_900_000, regime_date=date(2022, 8, 1), ladder=(5_000_000,), floor_disclosure="deferred")

    result = exclusions(record)

    assert result == frozenset({Exclusion.DEFERRED_DISCLOSURE})


def test_exclusions_when_ladder_is_empty_and_disclosure_is_deferred_then_only_deferred() -> None:
    # реальний ThresholdResolver.salient_thresholds() у вікні deferred повертає порожню драбину;
    # це вже пояснено DEFERRED_DISCLOSURE, тож NO_LADDER не повинен дублювати ту саму причину
    record = _record(4_900_000, regime_date=date(2022, 4, 1), ladder=(), floor_disclosure="deferred")

    result = exclusions(record)

    assert result == frozenset({Exclusion.DEFERRED_DISCLOSURE})


def test_exclusions_when_value_source_is_lot_with_two_lots_then_multi_lot() -> None:
    record = _record(4_900_000, value_source="lot", n_lots=2)

    result = exclusions(record)

    assert result == frozenset({Exclusion.MULTI_LOT_VALUE})


def test_exclusions_when_value_source_is_lot_with_one_lot_then_empty() -> None:
    record = _record(4_900_000, value_source="lot", n_lots=1)

    result = exclusions(record)

    assert result == frozenset()


def test_exclusions_when_value_source_is_tender_with_many_lots_then_empty() -> None:
    record = _record(4_900_000, value_source="tender", n_lots=5)

    result = exclusions(record)

    assert result == frozenset()


def test_exclusions_when_value_is_missing_then_no_value() -> None:
    record = TenderRecord(regime_date=_REGIME_DAY, value_kop=None, currency="UAH", ladder=_LADDER)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_VALUE})


def test_exclusions_when_value_is_negative_then_no_value() -> None:
    record = _record(-1)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_VALUE})


def test_exclusions_when_ladder_is_empty_then_no_ladder() -> None:
    # дата поза покриттям довідника: чинних порогів немає, зіставляти суму нема з чим
    record = _record(4_900_000, regime_date=date(2021, 11, 17), ladder=(), floor_disclosure=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_LADDER})


def test_exclusions_when_regime_date_is_missing_then_no_ladder() -> None:
    record = _record(4_900_000, regime_date=None, ladder=())

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_LADDER})


def test_exclusions_when_several_reasons_apply_then_all_reported() -> None:
    record = _record(4_900_000, currency="EUR", regime_date=date(2022, 8, 1), floor_disclosure="deferred")

    result = exclusions(record)

    assert result == frozenset({Exclusion.NON_UAH, Exclusion.DEFERRED_DISCLOSURE})


def test_in_voluntary_floor_when_value_below_lowest_step_and_regime_voluntary_then_true() -> None:
    result = in_voluntary_floor(4_900_000, _LADDER, "voluntary")

    assert result is True


def test_in_voluntary_floor_when_value_at_lowest_step_then_false() -> None:
    result = in_voluntary_floor(5_000_000, _LADDER, "voluntary")

    assert result is False


def test_in_voluntary_floor_when_regime_is_mandatory_then_false() -> None:
    result = in_voluntary_floor(4_900_000, _LADDER, "mandatory")

    assert result is False


def test_in_voluntary_floor_when_ladder_empty_then_false() -> None:
    result = in_voluntary_floor(4_900_000, (), "voluntary")

    assert result is False


# ── агрегація ───────────────────────────────────────────────────────────────


def test_summarise_when_values_uniform_then_density_ratio_is_one() -> None:
    records = _uniform(4_500_000, 5_500_000, 1_000)

    report = summarise(records)

    cell = _cell(report.salient, 5_000_000, year=2023)
    assert (cell.n_below, cell.n_above, cell.density_ratio) == (500, 500, 1.0)


def test_summarise_when_values_uniform_then_interval_covers_one() -> None:
    records = _uniform(4_500_000, 5_500_000, 1_000)

    report = summarise(records)

    interval = _cell(report.salient, 5_000_000, year=2023).confidence_interval
    assert interval == pytest.approx((0.8834140422326212, 1.131972045036476))


def test_summarise_when_values_bunch_below_threshold_then_ratio_exceeds_one() -> None:
    records = _uniform(4_500_000, 5_500_000, 5_000) + [_record(4_990_000) for _ in range(200)]

    report = summarise(records)

    cell = _cell(report.salient, 5_000_000, year=2023)
    assert (cell.n_below, cell.n_above, cell.density_ratio) == (300, 100, 3.0)


def test_summarise_when_values_bunch_below_threshold_then_interval_excludes_one() -> None:
    records = _uniform(4_500_000, 5_500_000, 5_000) + [_record(4_990_000) for _ in range(200)]

    report = summarise(records)

    interval = _cell(report.salient, 5_000_000, year=2023).confidence_interval
    assert interval == pytest.approx((2.392385494821123, 3.7619355323306385))


def test_summarise_when_bunching_at_real_threshold_then_control_values_stay_flat() -> None:
    # негативний контроль: сигнал має бути на порозі 50 000 грн і не має з'явитися на 75 000 грн
    records = (
        _uniform(4_500_000, 5_500_000, 10_000)
        + [_record(4_950_000) for _ in range(150)]
        + _uniform(6_750_000, 8_250_000, 10_000)
    )

    report = summarise(records)

    result = (
        _cell(report.salient, 5_000_000, year=2023).density_ratio,
        _cell(report.controls, 7_500_000, year=2023).density_ratio,
    )
    assert result == (4.0, 1.0)


def test_summarise_when_data_uniform_then_control_interval_covers_one() -> None:
    records = _uniform(6_750_000, 8_250_000, 1_000)

    report = summarise(records)

    cell = _cell(report.controls, 7_500_000, year=2023)
    assert (cell.n_below, cell.n_above, cell.confidence_interval) == (
        750,
        750,
        pytest.approx((0.9037396437425166, 1.1065133713276705)),
    )


def test_summarise_when_control_bands_are_empty_then_ratio_is_none() -> None:
    records = _uniform(4_500_000, 5_500_000, 10_000)

    report = summarise(records)

    cell = _cell(report.controls, 1_000_000, year=2023)
    assert (cell.n_below, cell.n_above, cell.density_ratio, cell.confidence_interval) == (0, 0, None, None)


def test_summarise_when_above_band_is_empty_then_ratio_is_none() -> None:
    records = [_record(4_950_000) for _ in range(10)]

    report = summarise(records)

    cell = _cell(report.salient, 5_000_000, year=2023)
    assert (cell.n_below, cell.n_above, cell.density_ratio, cell.confidence_interval) == (10, 0, None, None)


def test_summarise_when_below_band_is_empty_then_ratio_is_none() -> None:
    records = [_record(5_050_000) for _ in range(10)]

    report = summarise(records)

    cell = _cell(report.salient, 5_000_000, year=2023)
    assert (cell.n_below, cell.n_above, cell.density_ratio, cell.confidence_interval) == (0, 10, None, None)


def test_summarise_when_years_differ_then_cells_split_by_year() -> None:
    records = [_record(4_950_000) for _ in range(3)] + [
        _record(4_950_000, regime_date=date(2024, 3, 1)) for _ in range(7)
    ]

    report = summarise(records)

    result = (_cell(report.salient, 5_000_000, year=2023).n_below, _cell(report.salient, 5_000_000, year=2024).n_below)
    assert result == (3, 7)


def test_summarise_when_year_differs_from_publication_year_then_regime_date_wins() -> None:
    # рік береться з regime_date, бо саме ця дата обирає драбину порогів
    records = [_record(4_950_000, regime_date=date(2024, 1, 2))]

    report = summarise(records)

    assert [cell.year for cell in report.salient] == [2024] * len(report.salient)


def test_summarise_when_threshold_absent_from_ladder_of_row_then_row_not_counted() -> None:
    # клітинка порога рахує лише ті рядки, для яких цей поріг був чинним на їхню дату
    records = [_record(9_500_000, ladder=(5_000_000,)), _record(9_500_000)]

    report = summarise(records)

    result = (_cell(report.salient, 5_000_000, year=2023).n_total, _cell(report.salient, 10_000_000, year=2023).n_total)
    assert result == (2, 1)


def test_summarise_when_rows_excluded_then_bands_ignore_them() -> None:
    records = _uniform(4_500_000, 5_500_000, 10_000) + [_record(4_950_000, currency="USD") for _ in range(250)]

    report = summarise(records)

    cell = _cell(report.salient, 5_000_000, year=2023)
    assert (cell.n_below, cell.n_above, cell.density_ratio) == (50, 50, 1.0)


def test_summarise_when_exclusions_apply_then_counts_and_shares_measured() -> None:
    records = [
        *(_record(4_950_000, currency="USD") for _ in range(2)),
        _record(4_950_000, regime_date=date(2022, 2, 10), floor_disclosure="mandatory"),
        _record(4_950_000, regime_date=date(2022, 8, 1), ladder=(5_000_000,), floor_disclosure="deferred"),
        _record(4_950_000, value_source="lot", n_lots=2),
        *(_record(4_950_000) for _ in range(5)),
    ]

    report = summarise(records)

    result = {item.reason: (item.n_rows, item.share) for item in report.exclusions}
    assert result == {
        Exclusion.NON_UAH: (2, 0.2),
        Exclusion.AMBIGUOUS_WINDOW: (1, 0.1),
        Exclusion.DEFERRED_DISCLOSURE: (1, 0.1),
        Exclusion.MULTI_LOT_VALUE: (1, 0.1),
        Exclusion.NO_VALUE: (0, 0.0),
        Exclusion.NO_LADDER: (0, 0.0),
    }


def test_summarise_when_exclusions_apply_then_retained_rows_counted() -> None:
    records = [*(_record(4_950_000, currency="USD") for _ in range(2)), *(_record(4_950_000) for _ in range(5))]

    report = summarise(records)

    assert (report.input_rows, report.retained_rows, report.excluded_rows) == (7, 5, 2)


def test_summarise_when_no_records_then_report_is_empty() -> None:
    report = summarise([])

    result = (report.input_rows, report.retained_rows, report.salient, [item.share for item in report.exclusions])
    assert result == (0, 0, (), [0.0] * len(Exclusion))


def test_summarise_when_row_in_voluntary_floor_then_cell_marked_lower_bound() -> None:
    records = [_record(4_950_000) for _ in range(4)] + [_record(5_050_000) for _ in range(4)]

    report = summarise(records)

    cell = _cell(report.salient, 5_000_000, year=2023)
    assert (cell.n_below_voluntary, cell.lower_bound_estimate) == (4, True)


def test_summarise_when_band_lies_above_floor_then_cell_is_not_lower_bound() -> None:
    records = [_record(9_500_000) for _ in range(4)] + [_record(10_500_000) for _ in range(4)]

    report = summarise(records)

    cell = _cell(report.salient, 10_000_000, year=2023)
    assert (cell.n_below_voluntary, cell.lower_bound_estimate) == (0, False)


def test_summarise_when_control_threshold_entirely_below_floor_then_not_lower_bound() -> None:
    # 10 000 грн (контроль 1_000_000 коп) лежить цілком під реальним найнижчим порогом 50 000 грн:
    # обидві смуги, і нижня, і верхня, ушкоджені самовідбором однаково - напрям зсуву не однозначний
    records = [_record(950_000) for _ in range(4)] + [_record(1_050_000) for _ in range(4)]

    report = summarise(records)

    cell = _cell(report.controls, 1_000_000, year=2023)
    assert (cell.n_below_voluntary, cell.n_above_voluntary, cell.lower_bound_estimate) == (4, 4, False)


def test_summarise_when_above_band_is_empty_then_not_lower_bound_despite_below_voluntary() -> None:
    # n_above = 0 робить density_ratio невизначеним; називати неіснуюче відношення "нижньою оцінкою"
    # нема підстав, попри те що нижня смуга цілком у зоні самовідбору
    records = [_record(4_950_000) for _ in range(10)]

    report = summarise(records)

    cell = _cell(report.salient, 5_000_000, year=2023)
    assert (cell.n_below_voluntary, cell.n_above, cell.density_ratio, cell.lower_bound_estimate) == (10, 0, None, False)


def test_summarise_when_control_years_differ_then_cells_split_by_year() -> None:
    # контроль розбитий за роком так само, як реальні пороги - інакше річний шум ховається пулом
    records = [_record(950_000) for _ in range(3)] + [_record(950_000, regime_date=date(2024, 3, 1)) for _ in range(7)]

    report = summarise(records)

    result = (
        _cell(report.controls, 1_000_000, year=2023).n_below,
        _cell(report.controls, 1_000_000, year=2024).n_below,
    )
    assert result == (3, 7)


def test_summarise_when_regime_is_voluntary_then_rows_counted_as_lower_bound_population() -> None:
    records = [_record(4_950_000) for _ in range(4)] + [_record(9_500_000) for _ in range(6)]

    report = summarise(records)

    assert (report.voluntary_regime_rows, report.voluntary_floor_rows) == (10, 4)


def test_summarise_when_floor_regimes_differ_then_cell_lists_both() -> None:
    records = [_record(4_950_000), _record(5_050_000, floor_disclosure="mandatory")]

    report = summarise(records)

    assert _cell(report.salient, 5_000_000, year=2023).floor_disclosures == ("mandatory", "voluntary")


def test_summarise_when_floor_regime_unknown_then_cell_lists_no_regime() -> None:
    records = [_record(4_950_000, floor_disclosure=None), _record(5_050_000, floor_disclosure=None)]

    report = summarise(records)

    cell = _cell(report.salient, 5_000_000, year=2023)
    assert (cell.floor_disclosures, cell.lower_bound_estimate) == ((), False)


def test_summarise_when_category_ladder_given_then_categorical_cells_keyed_by_category() -> None:
    records = [_record(4_950_000) for _ in range(3)] + [
        _record(4_950_000, category="works", category_ladder=(5_000_000, 150_000_000)) for _ in range(5)
    ]

    report = summarise(records)

    result = (
        _cell(report.categorical, 5_000_000, category="goods", year=2023).n_below,
        _cell(report.categorical, 5_000_000, category="works", year=2023).n_below,
    )
    assert result == (3, 5)


def test_summarise_when_category_unknown_then_no_categorical_cells() -> None:
    records = [_record(4_950_000, category=None, category_ladder=()) for _ in range(3)]

    report = summarise(records)

    assert (report.categorical, len(report.salient)) == ((), len(_LADDER))


def test_summarise_when_vat_flag_known_then_cells_split_by_subgroup() -> None:
    records = (
        [_record(4_950_000, vat_included=True) for _ in range(3)]
        + [_record(4_950_000, vat_included=False) for _ in range(5)]
        + [_record(4_950_000) for _ in range(7)]
    )

    report = summarise(records)

    result = (
        _cell(report.by_vat, 5_000_000, vat_included=True, year=2023).n_below,
        _cell(report.by_vat, 5_000_000, vat_included=False, year=2023).n_below,
        report.vat_known_rows,
    )
    assert result == (3, 5, 8)


def test_summarise_when_vat_flag_unknown_then_row_absent_from_vat_block() -> None:
    records = [_record(4_950_000) for _ in range(4)]

    report = summarise(records)

    assert report.by_vat == ()


def test_summarise_when_cpv_groups_differ_then_local_density_split_by_group() -> None:
    records = (
        [_record(4_950_000) for _ in range(6)]
        + [_record(5_050_000) for _ in range(2)]
        + [_record(4_950_000, cpv2="45") for _ in range(1)]
        + [_record(5_050_000, cpv2="45") for _ in range(1)]
    )

    report = summarise(records)

    result = local_density_ratios(report.local_density)
    assert (result[("09", 2023, 5_000_000)], result[("45", 2023, 5_000_000)]) == (3.0, 1.0)


def test_summarise_when_cpv_group_missing_then_row_absent_from_local_density() -> None:
    records = [_record(4_950_000, cpv2=None) for _ in range(4)]

    report = summarise(records)

    assert (report.local_density, len(report.salient)) == ((), len(_LADDER))


def test_summarise_when_value_above_top_threshold_then_counted_as_undefined() -> None:
    records = [_record(200_000_000) for _ in range(3)] + [_record(4_950_000) for _ in range(2)]

    report = summarise(records)

    assert (report.above_top_threshold_rows, report.in_band_1pct_rows) == (3, 2)


def test_summarise_when_row_one_percent_below_threshold_then_counted_in_tight_band() -> None:
    records = [_record(4_950_000), _record(4_900_000), _record(9_950_000)]

    report = summarise(records)

    assert report.in_band_1pct_rows == 2


def test_local_density_ratios_when_cell_has_no_group_keys_then_skipped() -> None:
    cells = (
        DensityCell(
            threshold_kop=5_000_000,
            n_total=1,
            n_below=1,
            n_above=1,
            n_below_voluntary=0,
            n_above_voluntary=0,
            floor_disclosures=(),
        ),
    )

    result = local_density_ratios(cells)

    assert result == {}


def test_summarise_when_control_years_present_then_pooled_cell_also_reported() -> None:
    # окрім річних клітинок, блок controls містить пуловану (year=None) з сумою всіх років
    records = [_record(950_000) for _ in range(3)] + [_record(950_000, regime_date=date(2024, 3, 1)) for _ in range(7)]

    report = summarise(records)

    pooled = _cell(report.controls, 1_000_000, year=None)
    assert pooled.n_below == 10


# ── se_ln і band_bounds ───────────────────────────────────────────────────────


def test_se_ln_when_both_bands_are_filled_then_matches_binomial_formula() -> None:
    cell = DensityCell(
        threshold_kop=10_000_000,
        n_total=80,
        n_below=40,
        n_above=40,
        n_below_voluntary=0,
        n_above_voluntary=0,
        floor_disclosures=(),
    )

    result = cell.se_ln

    # sqrt(1/40 + 1/40) = sqrt(0,05)
    assert result == pytest.approx(0.2236068, abs=1e-7)


def test_se_ln_when_upper_band_is_empty_then_none() -> None:
    cell = DensityCell(
        threshold_kop=10_000_000,
        n_total=40,
        n_below=40,
        n_above=0,
        n_below_voluntary=0,
        n_above_voluntary=0,
        floor_disclosures=(),
    )

    result = cell.se_ln

    assert result is None


def test_band_bounds_when_threshold_is_round_then_edges_belong_to_bands() -> None:
    low, high = band_bounds(10_000_000)

    result = (low, high, is_below_band(low, 10_000_000), is_above_band(high, 10_000_000))

    assert result == (9_000_000, 10_999_999, True, True)


def test_band_bounds_when_threshold_is_not_divisible_then_edges_stay_inside_bands() -> None:
    threshold = 3_333_333

    low, high = band_bounds(threshold)

    result = (
        is_below_band(low, threshold),
        is_below_band(low - 1, threshold),
        is_above_band(high, threshold),
        is_above_band(high + 1, threshold),
    )
    assert result == (True, False, True, False)


# ── leave_one_out_ratio ───────────────────────────────────────────────────────


def test_leave_one_out_ratio_when_row_in_below_band_then_own_contribution_removed() -> None:
    result = leave_one_out_ratio(n_below=5, n_above=3, value_kop=4_950_000, threshold_kop=5_000_000)

    assert result == pytest.approx(4 / 3)


def test_leave_one_out_ratio_when_row_in_above_band_then_own_contribution_removed() -> None:
    result = leave_one_out_ratio(n_below=5, n_above=3, value_kop=5_050_000, threshold_kop=5_000_000)

    assert result == pytest.approx(5 / 2)


def test_leave_one_out_ratio_when_row_outside_both_bands_then_pool_unchanged() -> None:
    result = leave_one_out_ratio(n_below=5, n_above=3, value_kop=7_000_000, threshold_kop=5_000_000)

    assert result == pytest.approx(5 / 3)


def test_leave_one_out_ratio_when_own_removal_empties_below_band_then_none() -> None:
    result = leave_one_out_ratio(n_below=1, n_above=3, value_kop=4_950_000, threshold_kop=5_000_000)

    assert result is None


def test_leave_one_out_ratio_when_own_removal_empties_above_band_then_none() -> None:
    result = leave_one_out_ratio(n_below=5, n_above=1, value_kop=5_050_000, threshold_kop=5_000_000)

    assert result is None


# ── формат метрик ───────────────────────────────────────────────────────────


def test_as_metrics_when_report_built_then_blocks_present_and_serialisable() -> None:
    records = _uniform(4_500_000, 5_500_000, 10_000) + [_record(4_950_000, vat_included=True) for _ in range(5)]

    metrics = summarise(records).as_metrics()

    result = (sorted(metrics), metrics["input_rows"], len(json.dumps(metrics, ensure_ascii=False)) > 0)
    assert result == (
        sorted(
            [
                "input_rows",
                "retained_rows",
                "excluded_rows",
                "exclusions",
                "voluntary",
                "proximity",
                "vat_coverage",
                "controls",
                "control_values_kop",
                "salient",
                "categorical",
                "by_vat",
                "local_density",
                "notes",
            ]
        ),
        105,
        True,
    )


def test_as_metrics_when_cell_has_empty_band_then_ratio_and_interval_are_null() -> None:
    records = [_record(4_950_000) for _ in range(3)]

    metrics = summarise(records).as_metrics()

    cell = next(item for item in metrics["salient"] if item["threshold_kop"] == 5_000_000)
    assert (cell["density_ratio"], cell["ci_low"], cell["ci_high"], cell["n_below"]) == (None, None, None, 3)


def test_as_metrics_when_cell_belongs_to_subgroup_then_group_keys_present() -> None:
    records = [_record(4_950_000, vat_included=False) for _ in range(3)]

    metrics = summarise(records).as_metrics()

    cell = next(item for item in metrics["by_vat"] if item["threshold_kop"] == 5_000_000)
    # n_above = 0 (немає рядків над порогом у цій вибірці) - density_ratio невизначений,
    # тож lower_bound_estimate теж не виставляється, попри n_below_voluntary > 0
    assert (cell["vat_included"], cell["year"], cell["lower_bound_estimate"]) == (False, 2023, False)


# ── негативний контроль проти довідника ─────────────────────────────────────


def test_control_values_when_compared_with_reference_then_no_legal_threshold_matched() -> None:
    with _THRESHOLDS_CSV.open(encoding="utf-8", newline="") as handle:
        legal = {int(row["threshold_uah"]) * 100 for row in csv.DictReader(handle)}

    result = set(CONTROL_VALUES_KOP) & legal

    assert result == set()


def test_control_values_when_listed_then_six_values_surround_legal_range() -> None:
    result = (len(CONTROL_VALUES_KOP), min(CONTROL_VALUES_KOP), max(CONTROL_VALUES_KOP))

    assert result == (6, 1_000_000, 200_000_000)
