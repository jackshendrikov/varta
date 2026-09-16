from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import ThresholdResolver, ThresholdRow
from varta.services.analysis.injection import (
    MIN_GROUP_ITEMS,
    PriceGroup,
    RecallPoint,
    ThresholdRecall,
    _Carrier,
    _injection_window,
    _price_detected,
    _price_pool,
    _shift_frame,
    _split_strata,
    compute_injection,
    detectable_dispersion,
    marked_up_amount,
    modified_z_score,
    robust_center,
    robust_dispersion,
    shifted_amount,
    split_amount,
)

_SQL_PATH = Path(__file__).resolve().parents[3] / "sql" / "indicators_splitting.sql"
_UAH = "UAH"
_CPV5 = "45000"
_CPV2 = "45"

# 100 000 і 1 500 000 грн у копійках - пороги синтетичного довідника нижче
_T100 = 10_000_000
_T1500 = 150_000_000

_SILVER_SCHEMA: dict[str, Any] = {
    "id": pl.String,
    "buyer_id": pl.String,
    "supplier_id": pl.String,
    "cpv5": pl.String,
    "cpv2": pl.String,
    "currency": pl.String,
    "regime_date": pl.Date,
    "category": pl.String,
    "tender_value_kop": pl.Int64,
    "year": pl.Int64,
    "value_source": pl.String,
    "n_lots": pl.Int64,
    "value_vat_included": pl.Boolean,
    "threshold_ambiguous": pl.Boolean,
}

_ITEM_SCHEMA: dict[str, Any] = {
    "id": pl.String,
    "classification_id": pl.String,
    "quantity": pl.Decimal(38, 10),
    "unit_value_amount_kop": pl.Int64,
}


def _threshold_row(
    valid_from: date, category: str, threshold_uah: int, disclosure: str, valid_to: date | None = None
) -> ThresholdRow:
    return ThresholdRow(
        valid_from=valid_from,
        valid_to=valid_to,
        category=category,
        buyer_kind="general",
        threshold_uah=threshold_uah,
        obligation="report" if threshold_uah == 0 else "open_tender",
        disclosure=disclosure,
        legal_source=f"test-{category}-{threshold_uah}",
    )


@pytest.fixture
def resolver() -> ThresholdResolver:
    """Мінімальний довідник: добровільна підлога all і три обов'язкові пороги кожної розв'язної категорії."""
    rows = [_threshold_row(date(2022, 10, 19), "all", 0, "voluntary")]
    for category in ("goods", "services", "works", "current_repair"):
        for threshold_uah in (50_000, 100_000, 1_500_000):
            rows.append(_threshold_row(date(2022, 10, 19), category, threshold_uah, "mandatory"))
    return ThresholdResolver(rows)


_ROW_SEQ = iter(range(1, 1_000_000))


def _row(buyer_id: str, supplier_id: str, regime_date: date, value_kop: int, category: str = "goods") -> dict[str, Any]:
    """Рядок silver з усіма колонками, які читають обидва індикатори."""
    return {
        "id": f"t{next(_ROW_SEQ)}",
        "buyer_id": buyer_id,
        "supplier_id": supplier_id,
        "cpv5": _CPV5,
        "cpv2": _CPV2,
        "currency": _UAH,
        "regime_date": regime_date,
        "category": category,
        "tender_value_kop": value_kop,
        "year": regime_date.year,
        "value_source": "tender",
        "n_lots": 1,
        "value_vat_included": None,
        "threshold_ambiguous": False,
    }


def _frame(*rows: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_SILVER_SCHEMA)


def _carrier_frame(n_rows: int = 24) -> pl.DataFrame:
    """Носій: реальні за структурою рядки, розтягнуті на два роки одного режиму порогів."""
    start = date(2023, 1, 1)
    return _frame(
        *(
            _row(f"1{index:07d}", f"2{index:07d}", start + timedelta(days=index * 30), 1_234_500 + index)
            for index in range(n_rows)
        )
    )


def _write(tmp_path: Path, frame: pl.DataFrame, name: str = "tenders.parquet") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / name
    frame.write_parquet(path)
    return path


def _items(*rows: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_ITEM_SCHEMA)


def _item(cpv5: str, price_kop: int, index: int) -> dict[str, Any]:
    return {"id": f"i{index}", "classification_id": f"{cpv5}000-1", "quantity": 2, "unit_value_amount_kop": price_kop}


def _tight_group_items(cpv5: str = "09132") -> list[dict[str, Any]]:
    """Група з майже однаковими одиничними цінами: MAD логарифма малий, але не нульовий."""
    return [_item(cpv5, 1_000 + step, step) for step in range(MIN_GROUP_ITEMS)]


def _wide_group_items(cpv5: str = "30190") -> list[dict[str, Any]]:
    """Група з цінами, що відрізняються на порядки: MAD логарифма великий."""
    return [_item(cpv5, 10**power, 100 + power) for power in range(MIN_GROUP_ITEMS)]


# ── Цілочисельна арифметика сум ──────────────────────────────────────────────


def test_split_amount_when_total_is_not_divisible_then_remainder_goes_to_last_part() -> None:
    parts = split_amount(100_003, 3)

    assert parts == (33_334, 33_334, 33_335)
    assert sum(parts) == 100_003


def test_split_amount_when_total_is_divisible_then_parts_are_equal() -> None:
    parts = split_amount(12_000_000, 4)

    assert parts == (3_000_000, 3_000_000, 3_000_000, 3_000_000)


def test_split_amount_when_parts_below_two_then_schema_error() -> None:
    with pytest.raises(SchemaError, match="щонайменше двох"):
        split_amount(100_000, 1)


def test_split_amount_when_total_is_not_positive_then_schema_error() -> None:
    with pytest.raises(SchemaError, match="додатною"):
        split_amount(0, 2)


def test_shifted_amount_when_delta_is_90_basis_points_then_value_is_991_promille_of_threshold() -> None:
    value = shifted_amount(_T100, 90)

    assert value == 9_910_000


def test_shifted_amount_when_delta_is_1000_basis_points_then_value_is_90_percent_of_threshold() -> None:
    value = shifted_amount(_T100, 1_000)

    assert value == 9_000_000


def test_shifted_amount_when_delta_is_100_basis_points_then_value_is_lower_edge_of_band() -> None:
    # Смуга скупчення - [0,99T, T), її нижній край замкнений, тому рівно 1 % ще належить смузі
    value = shifted_amount(_T100, 100)

    assert value == 9_900_000


def test_shifted_amount_when_delta_leaves_remainder_then_value_is_truncated_to_kopiyka() -> None:
    # 10 001 * 90 / 10 000 = 90,009 копійки; ділення цілочисельне, тому відкидається до 90
    value = shifted_amount(10_001, 90)

    assert value == 9_911


def test_shifted_amount_when_delta_is_not_positive_then_schema_error() -> None:
    with pytest.raises(SchemaError, match="базисних пунктах"):
        shifted_amount(_T100, 0)


def test_marked_up_amount_when_markup_is_50_percent_then_value_is_one_and_half_price() -> None:
    value = marked_up_amount(2_000, 50)

    assert value == 3_000


def test_marked_up_amount_when_markup_leaves_remainder_then_value_is_truncated_to_kopiyka() -> None:
    # 1 001 * 105 / 100 = 1 051,05 копійки; ділення цілочисельне, тому відкидається до 1 051
    value = marked_up_amount(1_001, 5)

    assert value == 1_051


def test_marked_up_amount_when_markup_is_not_positive_then_schema_error() -> None:
    with pytest.raises(SchemaError, match="націнка"):
        marked_up_amount(2_000, 0)


def test_detectable_dispersion_when_markup_doubles_price_then_scaled_log_shift_over_limit() -> None:
    # 0,6745 * ln 2 / 3 = 0,155843 - найбільший MAD, за якого подвоєння ціни ще дає |z_MAD| > 3
    assert detectable_dispersion(100) == pytest.approx(0.155843, abs=1e-6)


# ── Робастні статистики ──────────────────────────────────────────────────────


def test_robust_center_when_sample_is_odd_then_middle_order_statistic() -> None:
    assert robust_center([3.0, 1.0, 2.0]) == 2.0


def test_robust_center_when_sample_is_even_then_lower_order_statistic() -> None:
    # Нижня медіана - реально спостережене значення, тому центр групи лишається цілим у копійках
    assert robust_center([1.0, 2.0, 3.0, 4.0]) == 2.0


def test_robust_dispersion_when_sample_is_symmetric_then_median_absolute_deviation() -> None:
    assert robust_dispersion([1.0, 2.0, 3.0, 4.0, 5.0]) == 1.0


def test_robust_dispersion_when_all_values_equal_then_zero() -> None:
    assert robust_dispersion([7.0, 7.0, 7.0]) == 0.0


def test_modified_z_score_when_value_equals_center_then_zero() -> None:
    assert modified_z_score(3.0, 3.0, 1.0) == 0.0


def test_modified_z_score_when_deviation_equals_dispersion_then_scale_constant() -> None:
    assert modified_z_score(4.0, 3.0, 1.0) == 0.6745


def test_modified_z_score_when_dispersion_is_zero_then_undefined() -> None:
    assert modified_z_score(4.0, 3.0, 0.0) is None


# ── Повнота як агрегат по seed ───────────────────────────────────────────────


def test_recall_point_when_seeds_disagree_then_mean_and_spread_are_reported() -> None:
    point = RecallPoint(intensity=2.0, n_cases=10, detected_by_seed=(10, 6))

    assert point.recall_by_seed == (1.0, 0.6)
    assert point.recall_mean == 0.8
    assert point.recall_std == 0.2


def test_recall_point_when_no_case_detected_then_recall_is_zero() -> None:
    point = RecallPoint(intensity=6.0, n_cases=10, detected_by_seed=(0, 0))

    assert point.recall_mean == 0.0
    assert point.recall_std == 0.0


def test_threshold_recall_when_half_the_stratum_is_found_then_recall_is_half() -> None:
    item = ThresholdRecall(threshold_kop=_T100, n_cases=40, detected=20)

    assert item.recall == 0.5
    assert item.as_dict()["threshold_kop"] == _T100


# ── Вікно режиму ─────────────────────────────────────────────────────────────


def test_injection_window_when_data_span_crosses_regimes_then_last_regime_is_taken(resolver: ThresholdResolver) -> None:
    rows = [
        _threshold_row(date(2022, 1, 1), "all", 0, "mandatory", date(2022, 2, 27)),
        _threshold_row(date(2022, 2, 28), "all", 0, "deferred", date(2022, 10, 18)),
        _threshold_row(date(2022, 10, 19), "all", 0, "voluntary"),
    ]

    window = _injection_window(ThresholdResolver(rows), date(2022, 1, 5), date(2025, 12, 31))

    assert window == (date(2022, 10, 19), date(2025, 12, 31))


def test_injection_window_when_regime_defers_disclosure_then_schema_error() -> None:
    rows = [
        _threshold_row(date(2022, 1, 1), "all", 0, "mandatory", date(2022, 2, 27)),
        _threshold_row(date(2022, 2, 28), "all", 0, "deferred", date(2022, 10, 18)),
    ]

    with pytest.raises(SchemaError, match="deferred"):
        _injection_window(ThresholdResolver(rows), date(2022, 1, 5), date(2022, 6, 1))


# ── Генератор рядків дроблення ───────────────────────────────────────────────

_WINDOW = (date(2023, 1, 1), date(2024, 12, 31))


def _joined(strata: tuple[Any, ...]) -> pl.DataFrame:
    """Усі страти рівня в одному кадрі - для перевірок, яким поріг випадку неважливий."""
    return pl.concat([stratum.frame for stratum in strata])


def test_split_strata_when_four_parts_requested_then_each_case_is_one_group_of_four(
    resolver: ThresholdResolver,
) -> None:
    strata = _split_strata(np.random.default_rng(11), resolver, _WINDOW, 4, 5)

    frame = _joined(strata)
    assert frame.height == 20
    assert frame.get_column("buyer_id").n_unique() == 5
    assert sum(stratum.n_cases for stratum in strata) == 5
    assert frame.schema["tender_value_kop"] == pl.Int64


def test_split_strata_when_parts_generated_then_each_part_is_below_series_sum(resolver: ThresholdResolver) -> None:
    strata = _split_strata(np.random.default_rng(12), resolver, _WINDOW, 3, 5)

    totals = (
        _joined(strata)
        .group_by("buyer_id")
        .agg(pl.col("tender_value_kop").sum().alias("total"), pl.col("tender_value_kop").max().alias("top"))
    )
    assert bool((totals.get_column("total") > totals.get_column("top")).all())


def test_split_strata_when_six_parts_requested_then_every_part_stays_in_mandatory_band(
    resolver: ThresholdResolver,
) -> None:
    # Смуга до 50 000 грн розкривається добровільно; випадок, що в неї потрапив, вимірював би самовідбір
    strata = _split_strata(np.random.default_rng(14), resolver, _WINDOW, 6, 10)

    values = _joined(strata).get_column("tender_value_kop")
    assert int(values.min() or 0) >= 5_000_000


def test_split_strata_when_six_parts_requested_then_only_the_top_threshold_survives(
    resolver: ThresholdResolver,
) -> None:
    # 100 000 грн, поділені на шість, дають частини по 16-21 тис. - усі в добровільній смузі
    strata = _split_strata(np.random.default_rng(15), resolver, _WINDOW, 6, 10)

    assert [stratum.threshold_kop for stratum in strata] == [_T1500]


def test_split_strata_when_two_parts_requested_then_threshold_mix_is_reported(resolver: ThresholdResolver) -> None:
    strata = _split_strata(np.random.default_rng(16), resolver, _WINDOW, 2, 30)

    assert [stratum.threshold_kop for stratum in strata] == [_T100, _T1500]
    assert sum(stratum.n_cases for stratum in strata) == 30


def test_split_strata_when_window_is_shorter_than_series_then_schema_error(resolver: ThresholdResolver) -> None:
    window = (date(2023, 1, 1), date(2023, 1, 3))

    with pytest.raises(SchemaError, match="вікно режиму"):
        _split_strata(np.random.default_rng(13), resolver, window, 6, 2)


def test_split_strata_when_no_threshold_keeps_parts_mandatory_then_schema_error() -> None:
    # Довідник лише з добровільною підлогою і порогом 50 000: будь-яка частина падає у voluntary
    rows = [_threshold_row(date(2022, 10, 19), "all", 0, "voluntary")]
    rows += [_threshold_row(date(2022, 10, 19), category, 50_000, "mandatory") for category in ("goods", "works")]

    with pytest.raises(SchemaError, match="mandatory"):
        _split_strata(np.random.default_rng(17), ThresholdResolver(rows), _WINDOW, 4, 2)


# ── Індикатор дроблення на носії ─────────────────────────────────────────────


def test_splitting_detected_when_two_parts_fall_into_one_window_then_case_is_found(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # Дві частини по 55 000 грн: поодинці під порогом 100 000, разом 110 000 - над ним
    carrier = _Carrier(_carrier_frame(), tmp_path, resolver, _SQL_PATH, ())
    injected = _frame(
        _row("90000001", "80000001", date(2023, 5, 1), 5_500_000),
        _row("90000001", "80000001", date(2023, 5, 11), 5_500_000),
    )

    detected = carrier.splitting_detected(injected)

    assert detected == 1


def test_splitting_detected_when_parts_are_40_days_apart_then_case_escapes_window(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # Ті самі дві частини поза 30-денним вікном: поріг кожної окремо - 50 000, вона його не перетинає
    carrier = _Carrier(_carrier_frame(), tmp_path, resolver, _SQL_PATH, ())
    injected = _frame(
        _row("90000002", "80000002", date(2023, 5, 1), 5_500_000),
        _row("90000002", "80000002", date(2023, 6, 10), 5_500_000),
    )

    detected = carrier.splitting_detected(injected)

    assert detected == 0


def test_splitting_detected_when_injected_key_collides_with_carrier_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # Диз'юнктність ключів - єдина умова, за якої дельта агрегату дорівнює кількості виявлених випадків
    carrier = _Carrier(_carrier_frame(), tmp_path, resolver, _SQL_PATH, ())
    collision = _frame(
        _row("10000000", "20000000", date(2023, 5, 1), 5_500_000),
        _row("10000000", "20000000", date(2023, 5, 11), 5_500_000),
    )

    with pytest.raises(SchemaError, match="збігся з носієм"):
        carrier.splitting_detected(collision)


def test_splitting_detected_when_carrier_differs_then_recall_is_unchanged(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # Ключі ін'єкції не перетинаються з носієм, а агрегат адитивний по групах - дельта від носія не залежить
    injected = _joined(_split_strata(np.random.default_rng(21), resolver, _WINDOW, 2, 8))
    small = _Carrier(_carrier_frame(8), tmp_path / "small", resolver, _SQL_PATH, ())
    large = _Carrier(_carrier_frame(24), tmp_path / "large", resolver, _SQL_PATH, ())

    assert small.splitting_detected(injected) == large.splitting_detected(injected)


def test_splitting_detected_when_series_has_two_parts_then_every_case_is_found(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    carrier = _Carrier(_carrier_frame(), tmp_path, resolver, _SQL_PATH, ())
    strata = _split_strata(np.random.default_rng(22), resolver, carrier.window, 2, 12)

    assert sum(carrier.splitting_detected(stratum.frame) for stratum in strata) == 12


# ── Індикатор скупчення на носії ─────────────────────────────────────────────


def test_shift_detected_when_value_is_09_percent_below_threshold_then_case_is_found(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    carrier = _Carrier(_carrier_frame(), tmp_path, resolver, _SQL_PATH, ())
    injected = _frame(_row("90000003", "80000003", date(2023, 5, 1), 9_910_000))

    assert carrier.shift_detected(injected) == 1


def test_shift_detected_when_value_is_15_percent_below_threshold_then_case_is_missed(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    carrier = _Carrier(_carrier_frame(), tmp_path, resolver, _SQL_PATH, ())
    injected = _frame(_row("90000004", "80000004", date(2023, 5, 1), 9_850_000))

    assert carrier.shift_detected(injected) == 0


def test_shift_frame_when_delta_is_below_one_percent_then_every_case_is_found(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    carrier = _Carrier(_carrier_frame(), tmp_path, resolver, _SQL_PATH, ())
    injected = _shift_frame(np.random.default_rng(31), resolver, carrier.window, 90, 10)

    assert carrier.shift_detected(injected) == 10


def test_shift_frame_when_delta_is_above_one_percent_then_no_case_is_found(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    carrier = _Carrier(_carrier_frame(), tmp_path, resolver, _SQL_PATH, ())
    injected = _shift_frame(np.random.default_rng(32), resolver, carrier.window, 300, 10)

    assert carrier.shift_detected(injected) == 0


def test_shift_frame_when_delta_is_exactly_one_percent_then_every_case_is_found(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # Нижній кінець смуги [0,99T, T) замкнений, тому сума рівно на 1 % нижче порога ще в ній
    carrier = _Carrier(_carrier_frame(), tmp_path, resolver, _SQL_PATH, ())
    injected = _shift_frame(np.random.default_rng(33), resolver, carrier.window, 100, 10)

    assert carrier.shift_detected(injected) == 10


def test_shift_frame_when_delta_is_one_basis_point_past_the_band_then_no_case_is_found(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # Пара з попереднім тестом пришпилює межу смуги з точністю до базисного пункту
    carrier = _Carrier(_carrier_frame(), tmp_path, resolver, _SQL_PATH, ())
    injected = _shift_frame(np.random.default_rng(34), resolver, carrier.window, 101, 10)

    assert carrier.shift_detected(injected) == 0


def test_shift_frame_when_cases_generated_then_no_amount_lands_in_voluntary_band(resolver: ThresholdResolver) -> None:
    # Поріг 50 000 вибуває з розіграшу: сума під ним лежить у добровільній смузі
    frame = _shift_frame(np.random.default_rng(35), resolver, _WINDOW, 90, 30)

    assert int(frame.get_column("tender_value_kop").min() or 0) >= 5_000_000


def test_shift_frame_when_case_generated_then_threshold_belongs_to_its_own_category(
    resolver: ThresholdResolver,
) -> None:
    # Категорія й поріг розігруються спільно, тому категорійні клітинки звіту лишаються узгодженими
    rows = [_threshold_row(date(2022, 10, 19), "all", 0, "voluntary")]
    rows += [_threshold_row(date(2022, 10, 19), "goods", threshold, "mandatory") for threshold in (50_000, 100_000)]
    rows += [_threshold_row(date(2022, 10, 19), "works", threshold, "mandatory") for threshold in (50_000, 1_500_000)]

    frame = _shift_frame(np.random.default_rng(36), ThresholdResolver(rows), _WINDOW, 90, 40)

    # Сума, зсунута від 1 500 000, доступна лише категорії works; для goods стелею лишається 100 000
    goods = frame.filter(pl.col("category") == "goods").get_column("tender_value_kop")
    assert goods.is_empty() or int(goods.max() or 0) <= _T100


# ── Пул цінових груп і MAD-детектор ──────────────────────────────────────────


def test_price_pool_when_group_is_smaller_than_minimum_then_it_is_dropped(tmp_path: Path) -> None:
    rows = _tight_group_items() + [_item("44160", 500, 900 + step) for step in range(MIN_GROUP_ITEMS - 1)]
    path = _write(tmp_path, _items(*rows), "items.parquet")

    pool = _price_pool(path)

    assert [group.cpv5 for group in pool.groups] == ["09132"]
    assert pool.groups_total == 2


def test_price_pool_when_group_has_zero_dispersion_then_it_is_dropped(tmp_path: Path) -> None:
    rows = _tight_group_items() + [_item("44160", 500, 900 + step) for step in range(MIN_GROUP_ITEMS)]
    path = _write(tmp_path, _items(*rows), "items.parquet")

    pool = _price_pool(path)

    assert [group.cpv5 for group in pool.groups] == ["09132"]
    assert pool.groups_zero_dispersion == 1


def test_price_pool_when_unit_price_is_absent_then_item_is_not_counted(tmp_path: Path) -> None:
    rows = [
        *_tight_group_items(),
        {"id": "x", "classification_id": "09132000-1", "quantity": 2, "unit_value_amount_kop": None},
    ]
    path = _write(tmp_path, _items(*rows), "items.parquet")

    pool = _price_pool(path)

    assert pool.items_with_unit_price == MIN_GROUP_ITEMS


def test_price_pool_when_no_group_is_eligible_then_schema_error(tmp_path: Path) -> None:
    path = _write(tmp_path, _items(*[_item("44160", 500, step) for step in range(3)]), "items.parquet")

    with pytest.raises(SchemaError, match="жодна група"):
        _price_pool(path)


def test_price_detected_when_group_prices_are_tight_then_markup_is_flagged(tmp_path: Path) -> None:
    path = _write(tmp_path, _items(*_tight_group_items()), "items.parquet")
    pool = _price_pool(path)

    detected = _price_detected(pool.groups, np.random.default_rng(41), 5, 4)

    assert detected == 4


def test_price_detected_when_group_prices_span_orders_of_magnitude_then_markup_is_missed(tmp_path: Path) -> None:
    path = _write(tmp_path, _items(*_wide_group_items()), "items.parquet")
    pool = _price_pool(path)

    detected = _price_detected(pool.groups, np.random.default_rng(42), 100, 4)

    assert detected == 0


def test_price_detected_when_one_group_is_drawn_repeatedly_then_copies_do_not_mask_each_other(tmp_path: Path) -> None:
    # Пул з однієї групи: усі 8 випадків беруть її. Якби копії заливалися разом, вони перетягнули б
    # медіану на себе і жоден випадок не дав би |z_MAD| > 3 - повнота впала б до нуля.
    path = _write(tmp_path, _items(*_tight_group_items()), "items.parquet")
    pool = _price_pool(path)

    detected = _price_detected(pool.groups, np.random.default_rng(43), 100, 8)

    assert detected == 8


def test_price_pool_when_dispersion_measured_then_metrics_carry_the_number(tmp_path: Path) -> None:
    path = _write(tmp_path, _items(*_wide_group_items()), "items.parquet")

    metrics = _price_pool(path).as_dict()

    # Ціни від 1 до 10^9 копійок дають MAD логарифма рівно 2·ln 10 навколо медіани 10^4
    assert metrics["median_group_dispersion"] == pytest.approx(4.60517, abs=1e-5)
    assert metrics["groups_detectable_at_max_markup"] == 0


# ── Повний артефакт ──────────────────────────────────────────────────────────


def _compute(tmp_path: Path, resolver: ThresholdResolver, **kwargs: Any) -> Any:
    silver_path = _write(tmp_path, _carrier_frame())
    items_path = _write(tmp_path, _items(*_tight_group_items(), *_wide_group_items()), "items.parquet")
    return compute_injection(
        silver_path, items_path, resolver, _SQL_PATH, (), carrier_rows=24, cases_per_level=3, seeds=(1, 2), **kwargs
    )


def test_compute_injection_when_inputs_are_valid_then_every_pattern_has_a_curve(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    artifact = _compute(tmp_path, resolver)

    assert [curve.pattern for curve in artifact.curves] == ["splitting", "threshold_shift", "price_markup"]
    assert all(curve.points for curve in artifact.curves)


def test_compute_injection_when_seeds_are_given_then_every_point_reports_each_seed(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    artifact = _compute(tmp_path, resolver)

    lengths = {len(point.detected_by_seed) for curve in artifact.curves for point in curve.points}
    assert lengths == {2}


def test_compute_injection_when_recall_is_measured_then_it_stays_within_unit_interval(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    artifact = _compute(tmp_path, resolver)

    recalls = [point.recall_mean for curve in artifact.curves for point in curve.points]
    assert all(0.0 <= value <= 1.0 for value in recalls)


def test_compute_injection_when_run_twice_then_metrics_are_identical(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    first = _compute(tmp_path / "a", resolver)
    second = _compute(tmp_path / "b", resolver)

    assert first.as_metrics()["patterns"] == second.as_metrics()["patterns"]


def test_compute_injection_when_silver_lacks_column_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    silver_path = _write(tmp_path, _carrier_frame().drop("cpv2"))
    items_path = _write(tmp_path, _items(*_tight_group_items()), "items.parquet")

    with pytest.raises(SchemaError, match="cpv2"):
        compute_injection(silver_path, items_path, resolver, _SQL_PATH, (), carrier_rows=24, cases_per_level=3)


def test_compute_injection_when_items_file_is_missing_then_schema_error(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    silver_path = _write(tmp_path, _carrier_frame())

    with pytest.raises(SchemaError, match="не знайдено"):
        compute_injection(
            silver_path, tmp_path / "absent.parquet", resolver, _SQL_PATH, (), carrier_rows=24, cases_per_level=3
        )


def test_compute_injection_when_metrics_rendered_then_design_is_recorded(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    metrics = _compute(tmp_path, resolver).as_metrics()

    assert metrics["design"]["cases_per_level"] == 3
    assert metrics["design"]["seeds"] == [1, 2]
    assert metrics["design"]["disclosure"] == "mandatory"
    assert metrics["carrier"]["rows"] == 24


def test_compute_injection_when_splitting_measured_then_each_point_breaks_down_by_threshold(
    tmp_path: Path, resolver: ThresholdResolver
) -> None:
    # Зведене число рівня - зважене середнє по порогах, тому без розбивки воно описує розіграш, не індикатор
    curve = next(curve for curve in _compute(tmp_path, resolver).curves if curve.pattern == "splitting")

    for point in curve.points:
        assert point.by_threshold
        assert sum(item.n_cases for item in point.by_threshold) == point.n_cases * 2
        assert sum(item.detected for item in point.by_threshold) == sum(point.detected_by_seed)


def test_price_group_when_built_from_items_then_median_stays_integer_kopiyky(tmp_path: Path) -> None:
    path = _write(tmp_path, _items(*_tight_group_items()), "items.parquet")

    pool = _price_pool(path)

    group: PriceGroup = pool.groups[0]
    assert isinstance(group.median_kop, int)
    assert group.median_kop == 1_004
