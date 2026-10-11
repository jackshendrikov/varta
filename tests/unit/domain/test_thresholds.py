import csv
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import TIER0_AMBIGUOUS_WINDOW, Threshold, ThresholdResolver, ThresholdRow
from varta.services.etl.external import load_threshold_rows

_THRESHOLDS_CSV = Path(__file__).parents[3] / "data" / "external" / "thresholds.csv"

_LAW_922 = "Закон України «Про публічні закупівлі» № 922-VIII"
_RESOLUTION_169 = "Постанова КМУ від 28.02.2022 № 169"
_RESOLUTION_723 = "Постанова КМУ від 28.02.2022 № 169 в редакції постанови від 24.06.2022 № 723"
_RESOLUTION_1178 = "Постанова КМУ від 12.10.2022 № 1178"
_RESOLUTION_957 = "Постанова КМУ від 12.10.2022 № 1178 в редакції постанови від 15.07.2026 № 957"

_CATEGORIES = ("goods", "services", "works", "current_repair")


def _load_rows() -> list[ThresholdRow]:
    with _THRESHOLDS_CSV.open(encoding="utf-8", newline="") as handle:
        return [
            ThresholdRow(
                valid_from=date.fromisoformat(record["valid_from"]),
                valid_to=date.fromisoformat(record["valid_to"]) if record["valid_to"] else None,
                category=record["category"],
                buyer_kind=record["buyer_kind"],
                threshold_uah=int(record["threshold_uah"]),
                obligation=record["obligation"],
                disclosure=record["disclosure"],
                legal_source=record["legal_source"],
            )
            for record in csv.DictReader(handle)
        ]


@pytest.fixture
def resolver() -> ThresholdResolver:
    return ThresholdResolver(_load_rows())


# ── salient_thresholds ──────────────────────────────────────────────────────


def test_salient_thresholds_when_last_day_of_law_922_then_three_thresholds(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 2, 27)

    result = resolver.salient_thresholds(on_date)

    assert result == (5_000_000, 20_000_000, 150_000_000)


def test_salient_thresholds_when_resolution_169_takes_effect_then_empty(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 2, 28)

    result = resolver.salient_thresholds(on_date)

    assert result == ()


def test_salient_thresholds_when_day_after_resolution_169_then_empty(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 3, 1)

    result = resolver.salient_thresholds(on_date)

    assert result == ()


def test_salient_thresholds_when_inside_window_without_thresholds_then_empty_is_lawful_result(
    resolver: ThresholdResolver,
) -> None:
    on_date = date(2022, 4, 15)

    result = resolver.salient_thresholds(on_date)

    assert result == ()


def test_salient_thresholds_when_last_day_of_resolution_169_then_empty(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 6, 28)

    result = resolver.salient_thresholds(on_date)

    assert result == ()


def test_salient_thresholds_when_resolution_723_takes_effect_then_single_threshold(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 6, 29)

    result = resolver.salient_thresholds(on_date)

    assert result == (5_000_000,)


def test_salient_thresholds_when_day_after_resolution_723_then_single_threshold(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 6, 30)

    result = resolver.salient_thresholds(on_date)

    assert result == (5_000_000,)


def test_salient_thresholds_when_last_day_of_resolution_723_then_single_threshold(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 10, 18)

    result = resolver.salient_thresholds(on_date)

    assert result == (5_000_000,)


def test_salient_thresholds_when_resolution_1178_takes_effect_then_four_thresholds(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 10, 19)

    result = resolver.salient_thresholds(on_date)

    assert result == (5_000_000, 10_000_000, 20_000_000, 150_000_000)


def test_salient_thresholds_when_day_after_resolution_1178_then_four_thresholds(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 10, 20)

    result = resolver.salient_thresholds(on_date)

    assert result == (5_000_000, 10_000_000, 20_000_000, 150_000_000)


def test_salient_thresholds_when_last_day_of_resolution_1178_then_four_thresholds(resolver: ThresholdResolver) -> None:
    on_date = date(2026, 8, 31)

    result = resolver.salient_thresholds(on_date)

    assert result == (5_000_000, 10_000_000, 20_000_000, 150_000_000)


def test_salient_thresholds_when_resolution_957_takes_effect_then_three_thresholds(resolver: ThresholdResolver) -> None:
    on_date = date(2026, 9, 1)

    result = resolver.salient_thresholds(on_date)

    assert result == (5_000_000, 20_000_000, 150_000_000)


def test_salient_thresholds_when_day_after_resolution_957_then_three_thresholds(resolver: ThresholdResolver) -> None:
    on_date = date(2026, 9, 2)

    result = resolver.salient_thresholds(on_date)

    assert result == (5_000_000, 20_000_000, 150_000_000)


def test_salient_thresholds_when_date_outside_coverage_then_empty(resolver: ThresholdResolver) -> None:
    on_date = date(2021, 12, 31)

    result = resolver.salient_thresholds(on_date)

    assert result == ()


def test_salient_thresholds_when_period_has_utility_rows_then_utility_amounts_excluded(
    resolver: ThresholdResolver,
) -> None:
    on_date = date(2026, 9, 1)

    result = resolver.salient_thresholds(on_date)

    assert 100_000_000 not in result and 500_000_000 not in result


def test_salient_thresholds_when_rows_unordered_then_result_sorted_and_deduplicated() -> None:
    # рядки навмисно не за зростанням порогу; два рядки дають однакову суму
    unordered = ThresholdResolver(
        [
            ThresholdRow(date(2023, 1, 1), None, "works", "general", 1_500_000, "open_tender", "mandatory", "x"),
            ThresholdRow(date(2023, 1, 1), None, "all", "general", 0, "report", "voluntary", "x"),
            ThresholdRow(date(2023, 1, 1), None, "goods", "general", 100_000, "open_tender", "mandatory", "x"),
            ThresholdRow(date(2023, 1, 1), None, "services", "general", 100_000, "open_tender", "mandatory", "x"),
            ThresholdRow(date(2023, 1, 1), None, "goods", "general", 50_000, "report", "mandatory", "x"),
        ]
    )

    result = unordered.salient_thresholds(date(2023, 6, 1))

    assert result == (5_000_000, 10_000_000, 150_000_000)


def test_ambiguous_window_when_queried_then_salient_defined_but_resolve_refuses(resolver: ThresholdResolver) -> None:
    # навмисна асиметрія: множина порогів general для 10.02.2022 визначена, але resolve
    # відмовляє (тип замовника невідомий); індикатор близькості мусить виключати це вікно за TIER0_AMBIGUOUS_WINDOW
    on_date = date(2022, 2, 10)

    result = (resolver.salient_thresholds(on_date), resolver.resolve(on_date, "goods", 4_990_000))

    assert result == ((5_000_000, 20_000_000, 150_000_000), None)


# ── floor_disclosure ───────────────────────────────────────────────────────


def test_floor_disclosure_when_last_day_of_law_922_then_mandatory(resolver: ThresholdResolver) -> None:
    assert resolver.floor_disclosure(date(2022, 2, 27)) == "mandatory"


def test_floor_disclosure_when_resolution_169_takes_effect_then_deferred(resolver: ThresholdResolver) -> None:
    assert resolver.floor_disclosure(date(2022, 2, 28)) == "deferred"


def test_floor_disclosure_when_last_day_of_resolution_169_then_deferred(resolver: ThresholdResolver) -> None:
    assert resolver.floor_disclosure(date(2022, 6, 28)) == "deferred"


def test_floor_disclosure_when_resolution_723_takes_effect_then_still_deferred(resolver: ThresholdResolver) -> None:
    assert resolver.floor_disclosure(date(2022, 6, 29)) == "deferred"


def test_floor_disclosure_when_last_day_of_resolution_723_then_deferred(resolver: ThresholdResolver) -> None:
    assert resolver.floor_disclosure(date(2022, 10, 18)) == "deferred"


def test_floor_disclosure_when_resolution_1178_takes_effect_then_voluntary(resolver: ThresholdResolver) -> None:
    assert resolver.floor_disclosure(date(2022, 10, 19)) == "voluntary"


def test_floor_disclosure_when_inside_ambiguous_window_then_mandatory_not_none(resolver: ThresholdResolver) -> None:
    # resolve() у цьому вікні відмовляє, а disclosure підлоги однозначний
    result = [
        resolver.floor_disclosure(on_date) for on_date in (date(2022, 1, 1), date(2022, 1, 15), date(2022, 2, 27))
    ]

    assert result == ["mandatory", "mandatory", "mandatory"]


def test_floor_disclosure_when_date_outside_coverage_then_none(resolver: ThresholdResolver) -> None:
    assert resolver.floor_disclosure(date(2021, 12, 31)) is None


# ── band_disclosure ────────────────────────────────────────────────────────


def test_band_disclosure_when_inside_ambiguous_window_then_mandatory_while_resolve_refuses(
    resolver: ThresholdResolver,
) -> None:
    # 100 000 грн у смузі 50-200 тис. Закону 922: вибір ладдера general/utility невизначений,
    # але режим розкриття цієї смуги для general-замовника однозначний
    on_date = date(2022, 2, 15)

    result = (resolver.band_disclosure(on_date, "goods", 10_000_000), resolver.resolve(on_date, "goods", 10_000_000))

    assert result == ("mandatory", None)


def test_band_disclosure_when_after_reform_then_mandatory(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 11, 1)

    result = resolver.band_disclosure(on_date, "goods", 10_000_000)

    assert result == "mandatory"


def test_band_disclosure_when_below_fifty_thousand_after_reform_then_voluntary(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 11, 1)

    result = resolver.band_disclosure(on_date, "goods", 3_000_000)

    assert result == "voluntary"


def test_band_disclosure_when_inside_resolution_169_window_then_deferred(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 4, 15)

    result = resolver.band_disclosure(on_date, "goods", 10_000_000)

    assert result == "deferred"


def test_band_disclosure_when_categorical_row_is_mandatory_inside_deferred_window_then_deferred(
    resolver: ThresholdResolver,
) -> None:
    # 01.08.2022: рядок goods/50000 має disclosure = mandatory, але підлога вікна 169 - deferred,
    # і вікно 28.02-18.10.2022 виключається з часових порівнянь цілком
    on_date = date(2022, 8, 1)

    result = resolver.band_disclosure(on_date, "goods", 9_000_000)

    assert result == "deferred"


def test_band_disclosure_when_date_outside_coverage_then_none(resolver: ThresholdResolver) -> None:
    on_date = date(2021, 12, 31)

    result = resolver.band_disclosure(on_date, "goods", 10_000_000)

    assert result is None


# ── regime_boundaries ──────────────────────────────────────────────────────


def test_regime_boundaries_when_reference_loaded_then_change_dates_without_earliest(
    resolver: ThresholdResolver,
) -> None:
    result = resolver.regime_boundaries()

    # 2022-01-01 - початок покриття, а не зміна режиму, тому в перелік не входить
    assert result == (date(2022, 2, 28), date(2022, 6, 29), date(2022, 10, 19), date(2026, 9, 1))


def test_regime_boundaries_when_single_period_then_empty() -> None:
    single = ThresholdResolver([ThresholdRow(date(2023, 1, 1), None, "all", "general", 0, "report", "voluntary", "x")])

    result = single.regime_boundaries()

    assert result == ()


def test_band_disclosure_when_category_unknown_then_schema_error(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    with pytest.raises(SchemaError):
        resolver.band_disclosure(on_date, "не-категорія", 10_000_000)


def test_band_disclosure_when_amount_is_negative_then_schema_error(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    with pytest.raises(SchemaError):
        resolver.band_disclosure(on_date, "goods", -1)


# ── resolve: період 19.10.2022 - 31.08.2026 ─────────────────────────────────


def test_resolve_when_goods_exactly_at_50k_threshold_then_report_band(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    result = resolver.resolve(on_date, "goods", 5_000_000)

    assert result == Threshold(
        amount_kop=5_000_000,
        obligation="report",
        valid_from=date(2022, 10, 19),
        valid_to=date(2026, 8, 31),
        legal_source=_RESOLUTION_1178,
        disclosure="mandatory",
    )


def test_resolve_when_goods_one_kopiyka_below_50k_then_voluntary_floor_band(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    result = resolver.resolve(on_date, "goods", 4_999_999)

    assert result == Threshold(
        amount_kop=0,
        obligation="report",
        valid_from=date(2022, 10, 19),
        valid_to=date(2026, 8, 31),
        legal_source=_RESOLUTION_1178,
        disclosure="voluntary",
    )


def test_resolve_when_goods_exactly_at_100k_threshold_then_open_tender_band(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    result = resolver.resolve(on_date, "goods", 10_000_000)

    assert result == Threshold(
        amount_kop=10_000_000,
        obligation="open_tender",
        valid_from=date(2022, 10, 19),
        valid_to=date(2026, 8, 31),
        legal_source=_RESOLUTION_1178,
        disclosure="mandatory",
    )


def test_resolve_when_services_amount_is_zero_then_voluntary_floor_band(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    result = resolver.resolve(on_date, "services", 0)

    assert result == Threshold(
        amount_kop=0,
        obligation="report",
        valid_from=date(2022, 10, 19),
        valid_to=date(2026, 8, 31),
        legal_source=_RESOLUTION_1178,
        disclosure="voluntary",
    )


def test_resolve_when_works_below_own_open_tender_threshold_then_report_band(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    result = resolver.resolve(on_date, "works", 20_000_000)

    assert result == Threshold(
        amount_kop=5_000_000,
        obligation="report",
        valid_from=date(2022, 10, 19),
        valid_to=date(2026, 8, 31),
        legal_source=_RESOLUTION_1178,
        disclosure="mandatory",
    )


def test_resolve_when_works_exactly_at_1_5m_threshold_then_open_tender_band(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    result = resolver.resolve(on_date, "works", 150_000_000)

    assert result == Threshold(
        amount_kop=150_000_000,
        obligation="open_tender",
        valid_from=date(2022, 10, 19),
        valid_to=date(2026, 8, 31),
        legal_source=_RESOLUTION_1178,
        disclosure="mandatory",
    )


def test_resolve_when_current_repair_above_200k_then_open_tender_band(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    result = resolver.resolve(on_date, "current_repair", 25_000_000)

    assert result == Threshold(
        amount_kop=20_000_000,
        obligation="open_tender",
        valid_from=date(2022, 10, 19),
        valid_to=date(2026, 8, 31),
        legal_source=_RESOLUTION_1178,
        disclosure="mandatory",
    )


def test_resolve_when_current_repair_one_kopiyka_below_200k_then_report_band(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    result = resolver.resolve(on_date, "current_repair", 19_999_999)

    assert result == Threshold(
        amount_kop=5_000_000,
        obligation="report",
        valid_from=date(2022, 10, 19),
        valid_to=date(2026, 8, 31),
        legal_source=_RESOLUTION_1178,
        disclosure="mandatory",
    )


def test_resolve_when_last_day_before_957_then_1178_row_wins(resolver: ThresholdResolver) -> None:
    on_date = date(2026, 8, 31)

    result = resolver.resolve(on_date, "goods", 25_000_000)

    assert result == Threshold(
        amount_kop=10_000_000,
        obligation="open_tender",
        valid_from=date(2022, 10, 19),
        valid_to=date(2026, 8, 31),
        legal_source=_RESOLUTION_1178,
        disclosure="mandatory",
    )


def test_resolve_when_957_takes_effect_then_new_row_wins(resolver: ThresholdResolver) -> None:
    on_date = date(2026, 9, 1)

    result = resolver.resolve(on_date, "goods", 25_000_000)

    assert result == Threshold(
        amount_kop=20_000_000,
        obligation="open_tender",
        valid_from=date(2026, 9, 1),
        valid_to=None,
        legal_source=_RESOLUTION_957,
        disclosure="mandatory",
    )


def test_resolve_when_period_is_open_ended_then_valid_to_is_none(resolver: ThresholdResolver) -> None:
    on_date = date(2026, 9, 2)

    result = resolver.resolve(on_date, "goods", 25_000_000)

    assert result == Threshold(
        amount_kop=20_000_000,
        obligation="open_tender",
        valid_from=date(2026, 9, 1),
        valid_to=None,
        legal_source=_RESOLUTION_957,
        disclosure="mandatory",
    )


# ── resolve: фолбек на рядок all ────────────────────────────────────────────


def test_resolve_when_category_rows_absent_in_period_then_falls_back_to_all_row(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 4, 15)

    result = resolver.resolve(on_date, "goods", 10_000_000)

    assert result == Threshold(
        amount_kop=0,
        obligation="report",
        valid_from=date(2022, 2, 28),
        valid_to=date(2022, 6, 28),
        legal_source=_RESOLUTION_169,
        disclosure="deferred",
    )


def test_resolve_when_window_has_only_all_row_then_every_category_gets_deferred_floor(
    resolver: ThresholdResolver,
) -> None:
    on_date = date(2022, 4, 15)
    floor = Threshold(
        amount_kop=0,
        obligation="report",
        valid_from=date(2022, 2, 28),
        valid_to=date(2022, 6, 28),
        legal_source=_RESOLUTION_169,
        disclosure="deferred",
    )

    result = {category: resolver.resolve(on_date, category, 10_000_000) for category in _CATEGORIES}

    assert result == dict.fromkeys(_CATEGORIES, floor)


def test_resolve_when_current_repair_before_1178_then_falls_back_to_all_row(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 10, 18)

    result = resolver.resolve(on_date, "current_repair", 10_000_000)

    assert result == Threshold(
        amount_kop=0,
        obligation="report",
        valid_from=date(2022, 6, 29),
        valid_to=date(2022, 10, 18),
        legal_source=_RESOLUTION_723,
        disclosure="deferred",
    )


def test_resolve_when_categorical_row_ties_with_all_row_then_categorical_wins() -> None:
    tie_resolver = ThresholdResolver(
        [
            ThresholdRow(
                valid_from=date(2023, 1, 1),
                valid_to=None,
                category="all",
                buyer_kind="general",
                threshold_uah=0,
                obligation="report",
                disclosure="voluntary",
                legal_source="floor",
            ),
            ThresholdRow(
                valid_from=date(2023, 1, 1),
                valid_to=None,
                category="goods",
                buyer_kind="general",
                threshold_uah=0,
                obligation="law_applies",
                disclosure="mandatory",
                legal_source="categorical",
            ),
        ]
    )

    result = tie_resolver.resolve(date(2023, 6, 1), "goods", 100)

    assert result == Threshold(
        amount_kop=0,
        obligation="law_applies",
        valid_from=date(2023, 1, 1),
        valid_to=None,
        legal_source="categorical",
        disclosure="mandatory",
    )


# ── resolve: межі періодів ──────────────────────────────────────────────────


def test_resolve_when_day_before_resolution_723_then_deferred_floor(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 6, 28)

    result = resolver.resolve(on_date, "goods", 5_000_000)

    assert result == Threshold(
        amount_kop=0,
        obligation="report",
        valid_from=date(2022, 2, 28),
        valid_to=date(2022, 6, 28),
        legal_source=_RESOLUTION_169,
        disclosure="deferred",
    )


def test_resolve_when_resolution_723_takes_effect_then_simplified_mandatory_band(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 6, 29)

    result = resolver.resolve(on_date, "goods", 5_000_000)

    assert result == Threshold(
        amount_kop=5_000_000,
        obligation="simplified",
        valid_from=date(2022, 6, 29),
        valid_to=date(2022, 10, 18),
        legal_source=_RESOLUTION_723,
        disclosure="mandatory",
    )


def test_resolve_when_day_after_resolution_723_then_simplified_mandatory_band(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 6, 30)

    result = resolver.resolve(on_date, "goods", 5_000_000)

    assert result == Threshold(
        amount_kop=5_000_000,
        obligation="simplified",
        valid_from=date(2022, 6, 29),
        valid_to=date(2022, 10, 18),
        legal_source=_RESOLUTION_723,
        disclosure="mandatory",
    )


def test_resolve_when_day_before_1178_then_previous_row_wins(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 10, 18)

    result = resolver.resolve(on_date, "goods", 5_000_000)

    assert result == Threshold(
        amount_kop=5_000_000,
        obligation="simplified",
        valid_from=date(2022, 6, 29),
        valid_to=date(2022, 10, 18),
        legal_source=_RESOLUTION_723,
        disclosure="mandatory",
    )


def test_resolve_when_1178_takes_effect_then_new_row_wins(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 10, 19)

    result = resolver.resolve(on_date, "goods", 5_000_000)

    assert result == Threshold(
        amount_kop=5_000_000,
        obligation="report",
        valid_from=date(2022, 10, 19),
        valid_to=date(2026, 8, 31),
        legal_source=_RESOLUTION_1178,
        disclosure="mandatory",
    )


def test_resolve_when_first_day_after_ambiguous_window_then_deferred_floor(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 2, 28)

    result = resolver.resolve(on_date, "goods", 5_000_000)

    assert result == Threshold(
        amount_kop=0,
        obligation="report",
        valid_from=date(2022, 2, 28),
        valid_to=date(2022, 6, 28),
        legal_source=_RESOLUTION_169,
        disclosure="deferred",
    )


# ── resolve: відмови й некоректний вхід ─────────────────────────────────────


def test_resolve_when_date_outside_coverage_then_none(resolver: ThresholdResolver) -> None:
    on_date = date(2021, 12, 31)

    result = resolver.resolve(on_date, "goods", 5_000_000)

    assert result is None


def test_resolve_when_date_inside_ambiguous_window_then_none(resolver: ThresholdResolver) -> None:
    on_date = date(2022, 1, 15)

    result = resolver.resolve(on_date, "goods", 5_000_000)

    assert result is None


def test_resolve_when_date_on_ambiguous_window_edges_then_none(resolver: ThresholdResolver) -> None:
    edges = (date(2022, 1, 1), date(2022, 2, 27))

    result = [resolver.resolve(on_date, "goods", 5_000_000) for on_date in edges]

    assert result == [None, None]


def test_tier0_ambiguous_window_when_compared_to_csv_then_spans_early_2022_utility_rows() -> None:
    # константа не довільна: це рівно відрізок, де в довіднику співіснують рядки utility з іншим ладдером порогів
    rows = _load_rows()
    utility_2022 = [
        r for r in rows if r.buyer_kind == "utility" and r.valid_to is not None and r.valid_to < date(2022, 3, 1)
    ]
    starts = [r.valid_from for r in utility_2022]
    ends = [r.valid_to for r in utility_2022 if r.valid_to is not None]

    result = (min(starts), max(ends))

    assert result == TIER0_AMBIGUOUS_WINDOW


def test_resolve_when_category_unknown_then_schema_error(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    with pytest.raises(SchemaError):
        resolver.resolve(on_date, "не-категорія", 1)


def test_resolve_when_category_is_all_then_schema_error(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    with pytest.raises(SchemaError):
        resolver.resolve(on_date, "all", 1)


def test_resolve_when_amount_is_negative_then_schema_error(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    with pytest.raises(SchemaError):
        resolver.resolve(on_date, "goods", -1)


def test_resolve_when_category_is_valid_then_no_error(resolver: ThresholdResolver) -> None:
    on_date = date(2023, 6, 1)

    result = [resolver.resolve(on_date, category, 5_000_000) for category in _CATEGORIES]

    assert all(threshold is not None for threshold in result)


def test_resolve_when_reference_lacks_zero_floor_then_schema_error() -> None:
    # довідник, у якому рядок all/general не має нульового порогу: сума нижче за нього
    # не має застосовної смуги - це дефект даних, а не легітимний None
    broken = ThresholdResolver(
        [ThresholdRow(date(2023, 1, 1), None, "all", "general", 50_000, "report", "voluntary", "x")]
    )

    with pytest.raises(SchemaError):
        broken.resolve(date(2023, 6, 1), "goods", 1_000_000)


def test_reference_when_loaded_from_csv_then_every_row_is_structurally_sound() -> None:
    rows = _load_rows()

    result = (
        bool(rows),
        all(row.legal_source for row in rows),
        all(row.category in {"all", *_CATEGORIES} for row in rows),
        all(row.buyer_kind in {"general", "utility"} for row in rows),
        all(row.threshold_uah >= 0 for row in rows),
        any(row.valid_to is None for row in rows),
        _LAW_922 in {row.legal_source for row in rows},
    )

    assert result == (True, True, True, True, True, True, True)


# ── legal_article не змінює поведінку резолвера ─────────────────────────────

_GRID_DATES = (
    date(2022, 1, 1),
    date(2022, 2, 27),
    date(2022, 2, 28),
    date(2022, 6, 28),
    date(2022, 6, 29),
    date(2022, 10, 18),
    date(2022, 10, 19),
    date(2024, 5, 5),
    date(2026, 8, 31),
    date(2026, 9, 1),
)
_GRID_AMOUNTS = (0, 4_999_999, 5_000_000, 9_999_999, 10_000_000, 19_999_999, 20_000_000, 150_000_000, 900_000_000)


def test_resolver_when_rows_carry_legal_article_then_outputs_equal_rows_without_it() -> None:
    # Arrange: рядки без статті відтворюють форму ThresholdRow до розширення
    with_article = load_threshold_rows(_THRESHOLDS_CSV)
    without_article = [replace(row, legal_article="") for row in with_article]
    new, old = ThresholdResolver(with_article), ThresholdResolver(without_article)

    # Act
    fresh = [
        (
            new.resolve(day, category, amount),
            new.band_disclosure(day, category, amount),
            new.floor_disclosure(day),
            new.salient_thresholds(day),
        )
        for day in _GRID_DATES
        for category in _CATEGORIES
        for amount in _GRID_AMOUNTS
    ]
    baseline = [
        (
            old.resolve(day, category, amount),
            old.band_disclosure(day, category, amount),
            old.floor_disclosure(day),
            old.salient_thresholds(day),
        )
        for day in _GRID_DATES
        for category in _CATEGORIES
        for amount in _GRID_AMOUNTS
    ]

    # Assert
    assert fresh == baseline
    assert new.regime_boundaries() == old.regime_boundaries()
    assert any(row.legal_article for row in with_article)


def test_resolver_when_loaded_via_loader_then_equals_independent_csv_parse() -> None:
    # Arrange
    loader_rows = load_threshold_rows(_THRESHOLDS_CSV)

    # Act / Assert: порівняння рядків ігнорує статтю, тож незалежний розбір CSV дає той самий кортеж
    assert tuple(loader_rows) == tuple(_load_rows())


def test_threshold_row_when_only_article_differs_then_equal_and_same_hash() -> None:
    # Arrange
    base = ThresholdRow(date(2023, 1, 1), None, "all", "general", 0, "report", "voluntary", "x", "ст. 1")
    other = ThresholdRow(date(2023, 1, 1), None, "all", "general", 0, "report", "voluntary", "x", "ст. 2")

    # Assert
    assert base == other
    assert hash(base) == hash(other)
