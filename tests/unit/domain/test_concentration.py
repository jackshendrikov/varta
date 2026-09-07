import json

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.indicators.concentration import ConcentrationRecord, Exclusion, exclusions, herfindahl, summarise

_BUYER = "00000001"
_A = "00000002"
_B = "00000003"
_C = "00000004"

_FOOD = "09130"
_FUEL = "15110"


def _record(**overrides: object) -> ConcentrationRecord:
    """Рядок портфеля з типовими значеннями; перевизначається лише те, що перевіряє тест."""
    fields: dict[str, object] = {
        "buyer_id": _BUYER,
        "supplier_id": _A,
        "cpv5": _FOOD,
        "currency": "UAH",
        "value_kop": 1_000_000,
    }
    fields.update(overrides)
    return ConcentrationRecord(**fields)  # type: ignore[arg-type]  # словник перевизначень типізувати нічим


def _portfolio() -> list[ConcentrationRecord]:
    """Портфель одного замовника на 100 тис. грн із наперед відомими частками.

    Загалом: A - 60 тис., B - 30 тис., C - 10 тис. (частки 0,6 / 0,3 / 0,1, HHI = 0,46).
    У межах 09130 (50 тис.): A - 40 тис., B - 10 тис. (0,8 / 0,2, HHI = 0,68).
    У межах 15110 (50 тис.): A - 20 тис., B - 20 тис., C - 10 тис. (0,4 / 0,4 / 0,2, HHI = 0,36).
    """
    return [
        _record(supplier_id=_A, cpv5=_FOOD, value_kop=4_000_000),
        _record(supplier_id=_A, cpv5=_FUEL, value_kop=2_000_000),
        _record(supplier_id=_B, cpv5=_FOOD, value_kop=1_000_000),
        _record(supplier_id=_B, cpv5=_FUEL, value_kop=2_000_000),
        _record(supplier_id=_C, cpv5=_FUEL, value_kop=1_000_000),
    ]


# ── HHI ─────────────────────────────────────────────────────────────────────


def test_herfindahl_when_shares_are_60_30_10_then_046() -> None:
    # 0,6^2 + 0,3^2 + 0,1^2 = 0,36 + 0,09 + 0,01
    totals = [6_000_000, 3_000_000, 1_000_000]

    result = herfindahl(totals)

    assert result == pytest.approx(0.46)


def test_herfindahl_when_two_suppliers_are_equal_then_half() -> None:
    totals = [5_000_000, 5_000_000]

    result = herfindahl(totals)

    assert result == pytest.approx(0.5)


def test_herfindahl_when_four_suppliers_are_equal_then_quarter() -> None:
    totals = [2_500_000, 2_500_000, 2_500_000, 2_500_000]

    result = herfindahl(totals)

    assert result == pytest.approx(0.25)


def test_herfindahl_when_shares_are_80_20_then_068() -> None:
    totals = [4_000_000, 1_000_000]

    result = herfindahl(totals)

    assert result == pytest.approx(0.68)


def test_herfindahl_when_single_supplier_takes_everything_then_one() -> None:
    # верхня межа шкали 0..1: монополія в портфелі замовника
    totals = [10_000_000]

    result = herfindahl(totals)

    assert result == pytest.approx(1.0)


def test_herfindahl_when_portfolio_is_empty_then_none() -> None:
    result = herfindahl([])

    assert result is None


def test_herfindahl_when_every_value_is_zero_then_none() -> None:
    # частки 0/0 не визначені; нуль читався б як конкурентний портфель
    totals = [0, 0]

    result = herfindahl(totals)

    assert result is None


def test_herfindahl_when_a_value_is_negative_then_schema_error() -> None:
    # публічна функція домену: -500 з 1000 дав би HHI = 5.0, пробиваючи задокументовану шкалу 0..1
    with pytest.raises(SchemaError):
        herfindahl([-500, 1_000])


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


def test_exclusions_when_supplier_is_missing_then_supplier_unknown() -> None:
    # заглушки ЄДРПОУ нормалізовані сервісним шаром у None ще до побудови запису
    record = _record(supplier_id=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.SUPPLIER_UNKNOWN})


def test_exclusions_when_supplier_is_empty_string_then_supplier_unknown() -> None:
    record = _record(supplier_id="")

    result = exclusions(record)

    assert result == frozenset({Exclusion.SUPPLIER_UNKNOWN})


def test_exclusions_when_value_is_missing_then_no_value() -> None:
    record = _record(value_kop=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_VALUE})


def test_exclusions_when_value_is_negative_then_no_value() -> None:
    record = _record(value_kop=-1)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_VALUE})


def test_exclusions_when_value_is_zero_then_empty() -> None:
    # нуль - відома сума, а не її відсутність: рядок лишається в портфелі
    record = _record(value_kop=0)

    result = exclusions(record)

    assert result == frozenset()


def test_exclusions_when_buyer_is_empty_then_no_buyer() -> None:
    record = _record(buyer_id="")

    result = exclusions(record)

    assert result == frozenset({Exclusion.NO_BUYER})


def test_exclusions_when_several_reasons_apply_then_all_reported() -> None:
    record = _record(currency="EUR", supplier_id=None)

    result = exclusions(record)

    assert result == frozenset({Exclusion.NON_UAH, Exclusion.SUPPLIER_UNKNOWN})


def test_exclusions_when_floor_disclosure_is_deferred_then_deferred_disclosure() -> None:
    # вікно 28.02-18.10.2022: прямі договори не оприлюднювалися, склад портфеля непорівнянний
    record = _record(floor_disclosure="deferred")

    result = exclusions(record)

    assert result == frozenset({Exclusion.DEFERRED_DISCLOSURE})


def test_exclusions_when_floor_disclosure_is_mandatory_then_empty() -> None:
    record = _record(floor_disclosure="mandatory")

    result = exclusions(record)

    assert result == frozenset()


def test_exclusions_when_cpv5_is_missing_then_empty() -> None:
    # без CPV5 рядок не дає розрізу за категорією, але портфель замовника він формує
    record = _record(cpv5=None)

    result = exclusions(record)

    assert result == frozenset()


# ── портфель замовника ──────────────────────────────────────────────────────


def test_summarise_when_portfolio_has_known_shares_then_hhi_is_046() -> None:
    records = _portfolio()

    report = summarise(records)

    buyer = report.by_buyer[0]
    assert (buyer.buyer_id, buyer.n_suppliers, buyer.hhi) == (_BUYER, 3, pytest.approx(0.46))


def test_summarise_when_supplier_sells_in_two_cpv5_then_share_sums_over_portfolio() -> None:
    records = _portfolio()

    report = summarise(records)

    shares = {item.supplier_id: (item.total_value_kop, item.share) for item in report.by_buyer[0].shares}
    assert shares == {
        _A: (6_000_000, pytest.approx(0.6)),
        _B: (3_000_000, pytest.approx(0.3)),
        _C: (1_000_000, pytest.approx(0.1)),
    }


def test_summarise_when_portfolio_built_then_total_value_is_sum_of_kopiykas() -> None:
    records = _portfolio()

    report = summarise(records)

    assert report.by_buyer[0].total_value_kop == 10_000_000


def test_summarise_when_portfolio_built_then_largest_supplier_reported() -> None:
    records = _portfolio()

    report = summarise(records)

    buyer = report.by_buyer[0]
    assert (buyer.top_supplier_id, buyer.top_supplier_share) == (_A, pytest.approx(0.6))


def test_summarise_when_shares_computed_then_they_are_ordered_by_value() -> None:
    records = _portfolio()

    report = summarise(records)

    assert [item.supplier_id for item in report.by_buyer[0].shares] == [_A, _B, _C]


def test_summarise_when_same_supplier_repeats_then_values_summed() -> None:
    records = [
        _record(supplier_id=_A, value_kop=3_000_000),
        _record(supplier_id=_A, value_kop=1_000_000),
        _record(supplier_id=_B, value_kop=1_000_000),
    ]

    report = summarise(records)

    buyer = report.by_buyer[0]
    assert (buyer.n_suppliers, buyer.total_value_kop, buyer.hhi) == (2, 5_000_000, pytest.approx(0.68))


def test_summarise_when_buyers_differ_then_portfolios_are_independent() -> None:
    # той самий постачальник у двох замовників: частка рахується в межах кожного портфеля окремо
    records = [
        _record(buyer_id=_BUYER, supplier_id=_A, value_kop=1_000_000),
        _record(buyer_id=_BUYER, supplier_id=_B, value_kop=1_000_000),
        _record(buyer_id="00000009", supplier_id=_A, value_kop=8_000_000),
    ]

    report = summarise(records)

    result = [(item.buyer_id, item.n_suppliers, item.hhi) for item in report.by_buyer]
    assert result == [(_BUYER, 2, pytest.approx(0.5)), ("00000009", 1, pytest.approx(1.0))]


# ── портфель у межах CPV5 ───────────────────────────────────────────────────


def test_summarise_when_cpv5_groups_differ_then_hhi_computed_inside_each() -> None:
    records = _portfolio()

    report = summarise(records)

    result = [(item.buyer_id, item.cpv5, item.n_suppliers, item.hhi) for item in report.by_buyer_cpv5]
    assert result == [(_BUYER, _FOOD, 2, pytest.approx(0.68)), (_BUYER, _FUEL, 3, pytest.approx(0.36))]


def test_summarise_when_supplier_dominates_one_cpv5_then_share_differs_from_overall() -> None:
    records = _portfolio()

    report = summarise(records)

    food = next(item for item in report.by_buyer_cpv5 if item.cpv5 == _FOOD)
    shares = {item.supplier_id: item.share for item in food.shares}
    assert shares == {_A: pytest.approx(0.8), _B: pytest.approx(0.2)}


def test_summarise_when_cpv5_is_missing_then_row_counts_only_in_buyer_portfolio() -> None:
    # рядок без CPV5 формує портфель замовника, але CPV5-групи не утворює
    records = [
        _record(supplier_id=_A, cpv5=None, value_kop=3_000_000),
        _record(supplier_id=_B, cpv5=_FOOD, value_kop=1_000_000),
    ]

    report = summarise(records)

    buyer, cpv5_groups = report.by_buyer[0], report.by_buyer_cpv5
    result = (report.retained_rows, buyer.total_value_kop, buyer.n_suppliers, len(cpv5_groups))
    assert result == (2, 4_000_000, 2, 1)


# ── виключення в агрегації ──────────────────────────────────────────────────


def test_summarise_when_rows_excluded_then_they_do_not_shift_shares() -> None:
    # валютний договір на 900 тис. грн зсунув би частки, якби потрапив у портфель
    records = [*_portfolio(), _record(supplier_id=_C, currency="USD", value_kop=90_000_000)]

    report = summarise(records)

    buyer = report.by_buyer[0]
    result = (report.input_rows, report.retained_rows, report.excluded_rows, buyer.total_value_kop, buyer.hhi)
    assert result == (6, 5, 1, 10_000_000, pytest.approx(0.46))


def test_summarise_when_supplier_is_placeholder_then_row_leaves_the_group() -> None:
    # заглушка ЄДРПОУ, нормалізована в None, об'єднала б непов'язаних контрагентів у фіктивну монополію
    records = [_record(supplier_id=_A, value_kop=1_000_000), _record(supplier_id=None, value_kop=9_000_000)]

    report = summarise(records)

    buyer = report.by_buyer[0]
    result = (report.retained_rows, buyer.n_suppliers, buyer.total_value_kop, buyer.hhi)
    assert result == (1, 1, 1_000_000, pytest.approx(1.0))


def test_summarise_when_exclusions_apply_then_counts_and_shares_measured() -> None:
    records = [
        *(_record(currency="USD") for _ in range(2)),
        _record(supplier_id=None),
        _record(value_kop=None),
        _record(buyer_id=""),
        *(_record() for _ in range(2)),
    ]
    total = len(records)

    report = summarise(records)

    result = {item.reason: (item.n_rows, item.share) for item in report.exclusions}
    assert result == {
        Exclusion.NON_UAH: (2, 2 / total),
        Exclusion.SUPPLIER_UNKNOWN: (1, 1 / total),
        Exclusion.NO_VALUE: (1, 1 / total),
        Exclusion.NO_BUYER: (1, 1 / total),
        Exclusion.DEFERRED_DISCLOSURE: (0, 0.0),
    }


def test_summarise_when_row_has_two_reasons_then_each_counted_independently() -> None:
    records = [_record(currency="USD", value_kop=None)]

    report = summarise(records)

    result = {item.reason: item.n_rows for item in report.exclusions}
    assert (result[Exclusion.NON_UAH], result[Exclusion.NO_VALUE], report.excluded_rows) == (1, 1, 1)


def test_summarise_when_no_records_then_report_is_empty() -> None:
    report = summarise([])

    result = (
        report.input_rows,
        report.retained_rows,
        report.excluded_rows,
        report.by_buyer,
        report.by_buyer_cpv5,
        [item.share for item in report.exclusions],
    )
    assert result == (0, 0, 0, (), (), [0.0] * len(Exclusion))


def test_summarise_when_all_rows_of_buyer_excluded_then_buyer_absent_from_report() -> None:
    # свідомий вибір: замовник без жодного утриманого рядка у звіт не потрапляє, бо HHI без
    # жодної суми не визначений, а нуль читався б як конкурентний портфель
    records = [_record(currency="USD") for _ in range(3)]

    report = summarise(records)

    result = (report.input_rows, report.retained_rows, report.by_buyer, report.by_buyer_cpv5)
    assert result == (3, 0, (), ())


# ── граничні портфелі ───────────────────────────────────────────────────────


def test_summarise_when_buyer_has_single_supplier_then_hhi_is_one() -> None:
    records = [_record(supplier_id=_A, value_kop=7_000_000)]

    report = summarise(records)

    buyer = report.by_buyer[0]
    assert (buyer.n_suppliers, buyer.hhi, buyer.top_supplier_share) == (1, pytest.approx(1.0), pytest.approx(1.0))


def test_summarise_when_all_retained_values_are_zero_then_hhi_is_none() -> None:
    # портфель на нуль гривень: частки не визначені, індекс не рахується
    records = [_record(supplier_id=_A, value_kop=0), _record(supplier_id=_B, value_kop=0)]

    report = summarise(records)

    buyer = report.by_buyer[0]
    result = (buyer.n_suppliers, buyer.total_value_kop, buyer.hhi, buyer.top_supplier_share)
    assert result == (2, 0, None, None)


def test_summarise_when_portfolio_has_zero_value_row_then_it_does_not_change_shares() -> None:
    records = [
        _record(supplier_id=_A, value_kop=8_000_000),
        _record(supplier_id=_B, value_kop=2_000_000),
        _record(supplier_id=_C, value_kop=0),
    ]

    report = summarise(records)

    buyer = report.by_buyer[0]
    assert (buyer.n_suppliers, buyer.hhi) == (3, pytest.approx(0.68))


# ── формат метрик ───────────────────────────────────────────────────────────


def test_as_metrics_when_report_built_then_blocks_present_and_serialisable() -> None:
    records = _portfolio()

    metrics = summarise(records).as_metrics()

    result = (sorted(metrics), metrics["input_rows"], len(json.dumps(metrics, ensure_ascii=False)) > 0)
    assert result == (
        sorted(
            [
                "input_rows",
                "retained_rows",
                "excluded_rows",
                "exclusions",
                "summary",
                "by_buyer",
                "by_buyer_cpv5",
                "notes",
            ]
        ),
        5,
        True,
    )


def test_as_metrics_when_buyer_portfolio_built_then_entry_carries_hhi_and_top_share() -> None:
    records = _portfolio()

    metrics = summarise(records).as_metrics()

    assert metrics["by_buyer"] == [
        {
            "buyer_id": _BUYER,
            "n_suppliers": 3,
            "total_value_kop": 10_000_000,
            "hhi": pytest.approx(0.46),
            "top_supplier_id": _A,
            "top_supplier_share": pytest.approx(0.6),
        }
    ]


def test_as_metrics_when_cpv5_portfolios_built_then_entries_keyed_by_buyer_and_cpv5() -> None:
    records = _portfolio()

    metrics = summarise(records).as_metrics()

    result = [(item["buyer_id"], item["cpv5"], item["hhi"]) for item in metrics["by_buyer_cpv5"]]
    assert result == [(_BUYER, _FOOD, pytest.approx(0.68)), (_BUYER, _FUEL, pytest.approx(0.36))]


def test_as_metrics_when_exclusions_counted_then_reasons_serialised_as_strings() -> None:
    records = [_record(currency="USD"), *_portfolio()]

    metrics = summarise(records).as_metrics()

    result = {item["reason"]: item["n_rows"] for item in metrics["exclusions"]}
    assert result == {"non_uah": 1, "supplier_unknown": 0, "no_value": 0, "no_buyer": 0, "deferred_disclosure": 0}


def test_as_metrics_when_report_built_then_hhi_scale_documented() -> None:
    metrics = summarise(_portfolio()).as_metrics()

    result = metrics["notes"]
    assert "0..1" in result["hhi"]


# ── зведена статистика ──────────────────────────────────────────────────────


def test_as_metrics_when_two_buyers_then_summary_reports_mean_and_median() -> None:
    # HHI = 1.0 (монополія _BUYER2) і 0.46 (портфель _portfolio()) -> середнє 0.73, медіана теж 0.73
    records = [*_portfolio(), _record(buyer_id="00000009", supplier_id=_A, value_kop=5_000_000)]

    metrics = summarise(records).as_metrics()

    summary = metrics["summary"]
    assert (summary["n_buyers"], summary["n_buyers_with_hhi"]) == (2, 2)
    assert summary["hhi_mean"] == pytest.approx(0.73)
    assert summary["hhi_median"] == pytest.approx(0.73)


def test_as_metrics_when_one_of_two_buyers_is_monopoly_then_share_single_supplier_is_half() -> None:
    records = [*_portfolio(), _record(buyer_id="00000009", supplier_id=_A, value_kop=5_000_000)]

    metrics = summarise(records).as_metrics()

    assert metrics["summary"]["share_single_supplier"] == pytest.approx(0.5)


def test_as_metrics_when_no_buyer_has_hhi_then_summary_values_are_none() -> None:
    metrics = summarise([]).as_metrics()

    summary = metrics["summary"]
    assert (summary["n_buyers"], summary["hhi_mean"], summary["hhi_median"], summary["share_single_supplier"]) == (
        0,
        None,
        None,
        None,
    )
