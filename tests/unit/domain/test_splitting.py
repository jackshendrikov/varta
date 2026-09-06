import json
from datetime import date

from varta.domain.indicators.splitting import Exclusion, SplittingRecord, crosses_threshold, exclusions, summarise

# Режим постанови № 1178: пороги 50 000, 100 000, 200 000 і 1 500 000 грн у копійках.
_FLOOR = 0
_T50K = 5_000_000
_T100K = 10_000_000

_SERIES_START = date(2023, 6, 1)
_REGIME_DAY = date(2023, 6, 20)


def _record(**overrides: object) -> SplittingRecord:
    """Рядок серії з типовими значеннями режиму 1178; перевизначається лише те, що перевіряє тест."""
    fields: dict[str, object] = {
        "buyer_id": "00000001",
        "supplier_id": "00000002",
        "cpv5": "09130",
        "currency": "UAH",
        "regime_date": _REGIME_DAY,
        "category": "goods",
        "value_kop": 3_000_000,
        "series_length": 3,
        "series_sum_kop": 9_000_000,
        "series_max_value_kop": 3_000_000,
        "series_start_date": _SERIES_START,
        "threshold_kop": _T50K,
        "regime_threshold_kop": _T50K,
        "floor_disclosure": "mandatory",
    }
    fields.update(overrides)
    return SplittingRecord(**fields)  # type: ignore[arg-type]  # словник перевизначень типізувати нічим


def _row(supplier_id: str, length: int, series_sum_kop: int, top_kop: int, threshold_kop: int) -> SplittingRecord:
    """Один рядок серії: вікно вже пораховане в SQL, тож усі числа задаються явно."""
    return _record(
        supplier_id=supplier_id,
        series_length=length,
        series_sum_kop=series_sum_kop,
        series_max_value_kop=top_kop,
        value_kop=top_kop,
        threshold_kop=threshold_kop,
        regime_threshold_kop=threshold_kop,
    )


def _three_groups() -> list[SplittingRecord]:
    """Три серії одного замовника: по 30 тис. грн у першій і другій, по 40 тис. грн у третій.

    Пороги - результат resolve() над сумою серії: до 50 тис. грн діє підлога 0, від 50 тис. - поріг
    50 тис., від 100 тис. - поріг 100 тис.
    """
    return [
        # серія з 1 договору: 30 тис. грн, підлога
        _row("00000002", 1, 3_000_000, 3_000_000, _FLOOR),
        # серія з 2 договорів: 30 + 30 = 60 тис. грн перетинає поріг 50 тис.
        _row("00000003", 1, 3_000_000, 3_000_000, _FLOOR),
        _row("00000003", 2, 6_000_000, 3_000_000, _T50K),
        # серія з 3 договорів: 40 + 40 + 40 = 120 тис. грн перетинає спершу 50 тис., далі 100 тис.
        _row("00000004", 1, 4_000_000, 4_000_000, _FLOOR),
        _row("00000004", 2, 8_000_000, 4_000_000, _T50K),
        _row("00000004", 3, 12_000_000, 4_000_000, _T100K),
    ]


# ── crosses_threshold ───────────────────────────────────────────────────────


def test_crosses_threshold_when_largest_contract_below_threshold_then_true() -> None:
    top = 4_900_000

    result = crosses_threshold(top, _T50K)

    assert result is True


def test_crosses_threshold_when_largest_contract_equals_threshold_then_false() -> None:
    # поріг, досягнутий окремим договором, знімає підозру: дробити не було потреби
    top = 5_000_000

    result = crosses_threshold(top, _T50K)

    assert result is False


def test_crosses_threshold_when_largest_contract_above_threshold_then_false() -> None:
    top = 5_100_000

    result = crosses_threshold(top, _T50K)

    assert result is False


def test_crosses_threshold_when_threshold_is_floor_then_false() -> None:
    # серія цілком під найнижчим порогом: resolve() повертає підлогу 0, перетинати нема чого
    top = 3_000_000

    result = crosses_threshold(top, _FLOOR)

    assert result is False


# ── виключення ──────────────────────────────────────────────────────────────


def test_exclusions_when_record_is_clean_then_empty() -> None:
    record = _record()

    result = exclusions(record)

    assert result == frozenset()


def test_exclusions_when_currency_is_not_uah_then_non_uah() -> None:
    record = _record(currency="USD")

    result = exclusions(record)

    assert result == frozenset({Exclusion.NON_UAH})


def test_exclusions_when_currency_is_missing_then_non_uah() -> None:
    record = _record(currency=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NON_UAH})


def test_exclusions_when_series_starts_inside_ambiguous_window_then_ambiguous_window() -> None:
    record = _record(series_start_date=date(2022, 2, 10), regime_date=date(2022, 3, 5))

    result = exclusions(record)

    assert result == frozenset({Exclusion.AMBIGUOUS_WINDOW})


def test_exclusions_when_series_starts_on_last_ambiguous_day_then_ambiguous_window() -> None:
    record = _record(series_start_date=date(2022, 2, 27), regime_date=date(2022, 3, 5))

    result = exclusions(record)

    assert result == frozenset({Exclusion.AMBIGUOUS_WINDOW})


def test_exclusions_when_series_starts_day_after_ambiguous_window_then_empty() -> None:
    record = _record(series_start_date=date(2022, 2, 28), regime_date=date(2022, 3, 5))

    result = exclusions(record)

    assert result == frozenset()


def test_exclusions_when_floor_disclosure_is_deferred_then_deferred() -> None:
    record = _record(floor_disclosure="deferred", series_start_date=date(2022, 8, 1), regime_date=date(2022, 8, 20))

    result = exclusions(record)

    assert result == frozenset({Exclusion.DEFERRED_DISCLOSURE})


def test_exclusions_when_supplier_is_missing_then_supplier_unknown() -> None:
    record = _record(supplier_id=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.SUPPLIER_UNKNOWN})


def test_exclusions_when_supplier_is_empty_string_then_supplier_unknown() -> None:
    # сервісний шар нормалізує заглушки ЄДРПОУ (edrpou_placeholders.csv) у порожній рядок/None
    # ще до побудови запису - домен лише бачить наслідок
    record = _record(supplier_id="")

    result = exclusions(record)

    assert result == frozenset({Exclusion.SUPPLIER_UNKNOWN})


def test_exclusions_when_category_is_missing_then_no_category() -> None:
    record = _record(category=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_CATEGORY})


def test_exclusions_when_value_is_missing_then_no_value() -> None:
    record = _record(value_kop=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_VALUE})


def test_exclusions_when_series_sum_is_missing_then_no_value() -> None:
    record = _record(series_sum_kop=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_VALUE})


def test_exclusions_when_series_max_is_missing_then_no_value() -> None:
    record = _record(series_max_value_kop=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_VALUE})


def test_exclusions_when_series_length_is_missing_then_no_value() -> None:
    record = _record(series_length=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_VALUE})


def test_exclusions_when_regime_date_is_missing_then_no_value() -> None:
    record = _record(regime_date=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_VALUE})


def test_exclusions_when_series_start_is_missing_then_no_value() -> None:
    record = _record(series_start_date=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_VALUE})


def test_exclusions_when_threshold_is_missing_then_no_threshold() -> None:
    # дата поза покриттям довідника: серію нема з чим зіставляти
    record = _record(threshold_kop=None, regime_threshold_kop=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_THRESHOLD})


def test_exclusions_when_threshold_missing_and_earlier_filter_fires_then_only_earlier_reason() -> None:
    # NO_THRESHOLD - залишковий випадок: він не дублює причину, яку вже назвав попередній фільтр
    record = _record(threshold_kop=None, regime_threshold_kop=None, currency="USD")

    result = exclusions(record)

    assert result == frozenset({Exclusion.NON_UAH})


def test_exclusions_when_regime_threshold_differs_then_regime_split() -> None:
    record = _record(threshold_kop=_T50K, regime_threshold_kop=_T100K)

    result = exclusions(record)

    assert result == frozenset({Exclusion.REGIME_SPLIT})


def test_exclusions_when_regime_threshold_equals_threshold_then_empty() -> None:
    record = _record(threshold_kop=_T100K, regime_threshold_kop=_T100K)

    result = exclusions(record)

    assert result == frozenset()


def test_exclusions_when_regime_split_overlaps_deferred_then_both_reasons() -> None:
    # Причини рахуються незалежно (див. _NOTES["exclusions"]): вікно, що перетнуло межу режиму
    # всередині deferred-періоду, підпадає під обидві одразу - regime_split не поглинається deferred.
    record = _record(
        floor_disclosure="deferred",
        series_start_date=date(2022, 10, 15),
        regime_date=date(2022, 10, 20),
        threshold_kop=_T50K,
        regime_threshold_kop=_T100K,
    )

    result = exclusions(record)

    assert result == frozenset({Exclusion.DEFERRED_DISCLOSURE, Exclusion.REGIME_SPLIT})


def test_exclusions_when_regime_threshold_is_missing_then_no_regime_split() -> None:
    # межу режиму видно лише за розбіжністю двох порогів; один невідомий - розбіжності не встановлено
    record = _record(regime_threshold_kop=None)

    result = exclusions(record)

    assert result == frozenset()


def test_exclusions_when_several_reasons_apply_then_all_reported() -> None:
    record = _record(currency="EUR", category=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NON_UAH, Exclusion.NO_CATEGORY})


def test_exclusions_when_deferred_series_lacks_values_then_both_reasons() -> None:
    record = _record(floor_disclosure="deferred", series_sum_kop=None, series_start_date=date(2022, 8, 1))

    result = exclusions(record)

    assert result == frozenset({Exclusion.DEFERRED_DISCLOSURE, Exclusion.NO_VALUE})


# ── агрегація ───────────────────────────────────────────────────────────────


def test_summarise_when_groups_have_different_lengths_then_groups_counted_by_maximum() -> None:
    records = _three_groups()

    report = summarise(records)

    result = (report.groups_total, report.groups_3plus, report.series_length_histogram)
    assert result == (3, 1, ((1, 1), (2, 1), (3, 1)))


def test_summarise_when_series_grows_past_thresholds_then_crossing_rows_counted() -> None:
    records = _three_groups()

    report = summarise(records)

    result = (report.retained_rows, report.crosses_threshold_rows, report.groups_crossing_threshold)
    # 3 рядки-вікна перетнули поріг (група 3: 1 рядок, група 4: 2 рядки), але груп лише 2 -
    # crosses_threshold_rows рахує вікна, groups_crossing_threshold - унікальні серії
    assert result == (6, 3, 2)


def test_summarise_when_five_contracts_in_one_series_then_group_counted_once_at_maximum() -> None:
    # серія з 5 договорів по 30 тис. грн за 20 днів: група одна, довжина - максимум по її рядках
    records = [
        _row("00000005", 1, 3_000_000, 3_000_000, _FLOOR),
        _row("00000005", 2, 6_000_000, 3_000_000, _T50K),
        _row("00000005", 3, 9_000_000, 3_000_000, _T50K),
        _row("00000005", 4, 12_000_000, 3_000_000, _T100K),
        _row("00000005", 5, 15_000_000, 3_000_000, _T100K),
    ]

    report = summarise(records)

    result = (report.groups_total, report.groups_3plus, report.series_length_histogram)
    assert result == (1, 1, ((5, 1),))


def test_summarise_when_group_has_two_isolated_length_1_windows_then_max_stays_1() -> None:
    # Домен не рахує сам 30-денний розрив (це робить SQL - tests/unit/analysis/test_splitting.py,
    # кейс "розрив 40 днів" з todo.md перевірено саме там): тут перевіряється лише те, що домен
    # бере МАКСИМУМ довжини по рядках групи, а не суму - два незалежні вікна довжини 1 у тій самій
    # групі (buyer, supplier, cpv5) не повинні дати довжину 2.
    records = [
        _record(
            supplier_id="00000006",
            regime_date=date(2023, 6, 1),
            series_start_date=date(2023, 6, 1),
            series_length=1,
            series_sum_kop=3_000_000,
            series_max_value_kop=3_000_000,
            value_kop=3_000_000,
            threshold_kop=_FLOOR,
            regime_threshold_kop=_FLOOR,
        ),
        _record(
            supplier_id="00000006",
            regime_date=date(2023, 7, 30),
            series_start_date=date(2023, 7, 30),
            series_length=1,
            series_sum_kop=3_000_000,
            series_max_value_kop=3_000_000,
            value_kop=3_000_000,
            threshold_kop=_FLOOR,
            regime_threshold_kop=_FLOOR,
        ),
    ]

    report = summarise(records)

    result = (report.groups_total, report.groups_3plus, report.series_length_histogram, report.crosses_threshold_rows)
    assert result == (1, 0, ((1, 1),), 0)


def test_summarise_when_same_triple_repeats_then_one_group() -> None:
    records = [_row("00000002", 2, 6_000_000, 3_000_000, _T50K) for _ in range(4)]

    report = summarise(records)

    assert (report.groups_total, report.retained_rows) == (1, 4)


def test_summarise_when_cpv_differs_then_groups_split() -> None:
    records = [
        _row("00000002", 2, 6_000_000, 3_000_000, _T50K),
        _record(cpv5="15110", series_length=2, series_sum_kop=6_000_000, series_max_value_kop=3_000_000),
    ]

    report = summarise(records)

    assert (report.groups_total, report.series_length_histogram) == (2, ((2, 2),))


def test_summarise_when_row_crosses_regime_boundary_then_excluded_and_not_counted() -> None:
    # серія накопичувалася в одному режимі порогів, а закривається вже в іншому: max < threshold,
    # але число все одно не має потрапити ні в retained_rows, ні в crosses_threshold_rows
    records = [_record(threshold_kop=_T100K, regime_threshold_kop=_T50K, series_max_value_kop=3_000_000)]

    report = summarise(records)

    result = (report.retained_rows, report.crosses_threshold_rows, report.groups_total)
    assert result == (0, 0, 0)


def test_summarise_when_rows_excluded_then_groups_ignore_them() -> None:
    # виключений рядок утворив би четверту групу з довжиною 4 - її не має бути ні в групах, ні в гістограмі
    excluded = _record(
        supplier_id="00000007",
        currency="USD",
        series_length=4,
        series_sum_kop=12_000_000,
        series_max_value_kop=3_000_000,
        threshold_kop=_T100K,
        regime_threshold_kop=_T100K,
    )
    records = [*_three_groups(), excluded]

    report = summarise(records)

    result = (report.input_rows, report.retained_rows, report.excluded_rows, report.groups_total, report.groups_3plus)
    assert result == (7, 6, 1, 3, 1)


def test_summarise_when_exclusions_apply_then_counts_and_shares_measured() -> None:
    records = [
        *(_record(currency="USD") for _ in range(2)),
        _record(series_start_date=date(2022, 2, 10), regime_date=date(2022, 3, 5)),
        _record(floor_disclosure="deferred", series_start_date=date(2022, 8, 1)),
        _record(supplier_id=None),
        _record(category=None),
        _record(series_sum_kop=None),
        _record(threshold_kop=None, regime_threshold_kop=None),
        _record(threshold_kop=_T100K, regime_threshold_kop=_T50K),
        *(_record() for _ in range(2)),
    ]
    total = len(records)

    report = summarise(records)

    result = {item.reason: (item.n_rows, item.share) for item in report.exclusions}
    assert result == {
        Exclusion.NON_UAH: (2, 2 / total),
        Exclusion.AMBIGUOUS_WINDOW: (1, 1 / total),
        Exclusion.DEFERRED_DISCLOSURE: (1, 1 / total),
        Exclusion.SUPPLIER_UNKNOWN: (1, 1 / total),
        Exclusion.NO_CATEGORY: (1, 1 / total),
        Exclusion.NO_VALUE: (1, 1 / total),
        Exclusion.NO_THRESHOLD: (1, 1 / total),
        Exclusion.REGIME_SPLIT: (1, 1 / total),
    }


def test_summarise_when_no_records_then_report_is_empty() -> None:
    report = summarise([])

    result = (
        report.input_rows,
        report.retained_rows,
        report.excluded_rows,
        report.groups_total,
        report.groups_3plus,
        report.series_length_histogram,
        report.crosses_threshold_rows,
        report.groups_crossing_threshold,
        [item.share for item in report.exclusions],
    )
    assert result == (0, 0, 0, 0, 0, (), 0, 0, [0.0] * len(Exclusion))


def test_summarise_when_all_rows_excluded_then_no_groups() -> None:
    records = [_record(currency="USD") for _ in range(3)]

    report = summarise(records)

    result = (report.retained_rows, report.groups_total, report.series_length_histogram)
    assert result == (0, 0, ())


# ── формат метрик ───────────────────────────────────────────────────────────


def test_as_metrics_when_report_built_then_blocks_present_and_serialisable() -> None:
    records = _three_groups()

    metrics = summarise(records).as_metrics()

    result = (sorted(metrics), metrics["input_rows"], len(json.dumps(metrics, ensure_ascii=False)) > 0)
    assert result == (
        sorted(
            [
                "input_rows",
                "retained_rows",
                "excluded_rows",
                "exclusions",
                "groups",
                "series_length_histogram",
                "crosses_threshold_rows",
                "groups_crossing_threshold",
                "notes",
            ]
        ),
        6,
        True,
    )


def test_as_metrics_when_groups_counted_then_histogram_sorted_by_length() -> None:
    records = _three_groups()

    metrics = summarise(records).as_metrics()

    assert metrics["series_length_histogram"] == [
        {"series_length": 1, "n_groups": 1},
        {"series_length": 2, "n_groups": 1},
        {"series_length": 3, "n_groups": 1},
    ]


def test_as_metrics_when_groups_counted_then_share_of_long_series_reported() -> None:
    records = _three_groups()

    metrics = summarise(records).as_metrics()

    assert metrics["groups"] == {"total": 3, "with_3_plus": 1, "share_3_plus": 1 / 3}
