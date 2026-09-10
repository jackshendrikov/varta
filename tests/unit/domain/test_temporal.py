from collections.abc import Mapping
from datetime import date

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.indicators.temporal import TemporalFeatures, TemporalRecord, anomaly_weight, features

_BUYER = "00000001"
_OTHER_BUYER = "00000009"
_SUPPLIER = "00000002"
_OTHER_SUPPLIER = "00000003"

_KYIV = "Київ"
_LVIV = "Львівська"


def _record(**overrides: object) -> TemporalRecord:
    """Рядок із типовими значеннями; перевизначається лише те, що перевіряє тест."""
    fields: dict[str, object] = {
        "tender_id": "t-1",
        "buyer_id": _BUYER,
        "supplier_id": _SUPPLIER,
        "regime_date": date(2023, 6, 15),
        "award_date": date(2023, 6, 20),
        "floor_disclosure": "mandatory",
        "buyer_region": _KYIV,
        "supplier_region": _KYIV,
    }
    fields.update(overrides)
    return TemporalRecord(**fields)  # type: ignore[arg-type]  # словник перевизначень типізувати нічим


def _year(
    counts: Mapping[int, int], *, year: int = 2023, buyer_id: str = _BUYER, disclosure: str = "mandatory"
) -> list[TemporalRecord]:
    """Рядки замовника за рік: рівно counts[month] процедур у кожному названому місяці, решта місяців порожні."""
    return [
        _record(
            tender_id=f"{buyer_id}-{year}-{month:02d}-{index}",
            buyer_id=buyer_id,
            regime_date=date(year, month, 5),
            award_date=None,
            floor_disclosure=disclosure,
        )
        for month, total in sorted(counts.items())
        for index in range(total)
    ]


def _weights(
    records: list[TemporalRecord], *, blackout_months: set[tuple[int, int]] | None = None
) -> dict[str, tuple[float | None, float | None]]:
    """Індекс tender_id -> (december_weight, q4_weight) для перевірки конкретного рядка набору."""
    return {
        item.tender_id: (item.december_weight, item.q4_weight)
        for item in features(records, blackout_months=blackout_months)
    }


def _one(record: TemporalRecord) -> TemporalFeatures:
    """Ознаки єдиного рядка набору."""
    return features([record])[0]


# ── формула аномальності місяця ─────────────────────────────────────────────


def test_anomaly_weight_when_december_spikes_over_flat_year_then_eight_thirds() -> None:
    # 8 місяців по 2, три порожніх, грудень 10: медіана 12 значень = 2, (10 - 2) / (2 + 1) = 8/3
    counts = [2] * 8 + [0, 0, 0, 10]

    result = anomaly_weight(counts)

    assert result == pytest.approx(8 / 3)


def test_anomaly_weight_when_month_equals_median_then_zero() -> None:
    counts = [2, 2, 2]

    result = anomaly_weight(counts)

    assert result == pytest.approx(0.0)


def test_anomaly_weight_when_month_is_below_median_then_zero() -> None:
    # (1 - 4) / 4 = -0,75; від'ємне зрізається, бо ознака вимірює сплеск, а не провал
    counts = [4, 4, 4, 1]

    result = anomaly_weight(counts)

    assert result == pytest.approx(0.0)


def test_anomaly_weight_when_median_is_zero_then_weight_scales_with_raw_activity() -> None:
    # розріджений замовник: медіана 0, згладжена в знаменнику (+1), тому 1 і 10 процедур не колапсують
    # в те саме число, як колапсувала б фіксована вага, - "освоєння бюджету" лишається розрізненним
    counts = [0, 0, 0, 3]

    result = anomaly_weight(counts)

    assert result == pytest.approx(3.0)


def test_anomaly_weight_when_median_is_zero_and_month_has_no_activity_then_zero() -> None:
    counts = [0, 0, 0, 0]

    result = anomaly_weight(counts)

    assert result == pytest.approx(0.0)


def test_anomaly_weight_when_only_one_month_observed_then_zero() -> None:
    # січень: медіана з одного спостереження дорівнює самому спостереженню
    counts = [7]

    result = anomaly_weight(counts)

    assert result == pytest.approx(0.0)


def test_anomaly_weight_when_counts_are_empty_then_schema_error() -> None:
    with pytest.raises(SchemaError):
        anomaly_weight([])


# ── ваги грудня і Q4 ────────────────────────────────────────────────────────


def test_december_weight_when_buyer_spikes_in_december_then_weight_is_eight_thirds() -> None:
    # місяці 9-11 без жодного рядка рахуються справжніми нулями (замовник уже відомий із січня):
    # база - [2]*8 + [0,0,0], медіана 2, вага (10 - 2) / (2 + 1) = 8/3
    records = _year(dict.fromkeys(range(1, 9), 2) | {12: 10})

    result = _weights(records)

    assert result[f"{_BUYER}-2023-12-0"] == (pytest.approx(8 / 3), pytest.approx(8 / 3))


def test_q4_weight_when_buyer_spikes_in_october_then_december_weight_stays_zero() -> None:
    # 9 місяців по 2, жовтень 6: медіана 10 значень = 2, (6 - 2) / (2 + 1) = 4/3
    records = _year(dict.fromkeys(range(1, 10), 2) | {10: 6})

    result = _weights(records)

    assert result[f"{_BUYER}-2023-10-0"] == (pytest.approx(0.0), pytest.approx(4 / 3))


def test_weights_when_spike_falls_outside_q4_then_both_are_zero() -> None:
    # аномальність червня = (10 - 2) / 2 = 4,0, але поза Q4 вона в ознаки не потрапляє
    records = _year(dict.fromkeys(range(1, 6), 2) | {6: 10})

    result = _weights(records)

    assert result[f"{_BUYER}-2023-06-0"] == (pytest.approx(0.0), pytest.approx(0.0))


def test_weights_when_month_is_january_then_q4_gate_zeroes_result_regardless_of_anomaly() -> None:
    # січень - не грудень і не Q4, тому ворота обнуляють обидві ваги ще до того, як anomaly_weight
    # (тут медіана з одного спостереження = саме спостереження, тобто 0) щось важить
    records = _year({1: 4})

    result = _weights(records)

    assert result[f"{_BUYER}-2023-01-0"] == (pytest.approx(0.0), pytest.approx(0.0))


def test_q4_weight_when_later_months_are_busier_then_they_do_not_enter_the_median() -> None:
    # місяці 1..9 дають медіану 2,5 і вагу (6 - 2,5) / (2,5 + 1) = 1,0; з листопадом і груднем
    # медіана піднялася б до 3,5, а вага впала б до (6-3,5)/(3,5+1)=5/9 - саме це й забороняє
    # анти-витокове вікно
    records = _year({1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 3, 7: 4, 8: 4, 9: 4, 10: 6, 11: 7, 12: 7})

    result = _weights(records)

    assert result[f"{_BUYER}-2023-10-0"] == (pytest.approx(0.0), pytest.approx(1.0))


def test_weights_when_buyers_differ_then_monthly_counts_are_not_shared() -> None:
    # обидва замовники присутні з січня (11 місяців по 2), тому базу медіани (2) видно чітко:
    # спільний пул дав би грудню обох сумарну активність 5+1=6 і однакову вагу (6-2)/(2+1)=4/3 для кожного;
    # роздільний підрахунок дає (5-2)/(2+1)=1,0 і (1-2)/(2+1)=-1/3, зрізане в 0,0
    records = _year(dict.fromkeys(range(1, 12), 2) | {12: 5}) + _year(
        dict.fromkeys(range(1, 12), 2) | {12: 1}, buyer_id=_OTHER_BUYER
    )

    result = _weights(records)

    assert (result[f"{_BUYER}-2023-12-0"][0], result[f"{_OTHER_BUYER}-2023-12-0"][0]) == (
        pytest.approx(1.0),
        pytest.approx(0.0),
    )


def test_weights_when_years_differ_then_monthly_counts_are_not_shared() -> None:
    # грудень 2022 - перший-єдиний спостережений місяць замовника: база звужується до нього самого
    # (січень-листопад 2022 випадають як "до першої появи"), тож (3-3)/3=0,0. У 2023 замовник уже
    # відомий із 2022 року, тому січень-листопад 2023 рахуються справжніми нулями: медіана 0,
    # активність у грудні (1) дає фіксовану вагу 1,0. Якби роки ділили один пул, обидва мали б інше число
    records = _year({12: 3}, year=2022) + _year({12: 1}, year=2023)

    result = _weights(records)

    assert (result[f"{_BUYER}-2022-12-0"][0], result[f"{_BUYER}-2023-12-0"][0]) == (
        pytest.approx(0.0),
        pytest.approx(1.0),
    )


def test_december_weight_when_month_is_still_running_then_later_days_are_not_counted() -> None:
    # 11 місяців по 2, у грудні одна процедура 02.12 і дев'ять 28.12. На 02.12 грудень має лічильник 1
    # (медіана 12 значень = 2, (1 - 2) / (2 + 1) зрізається в 0,0); повний грудень (10) дає
    # (10 - 2) / (2 + 1) = 8/3
    records = [
        *_year(dict.fromkeys(range(1, 12), 2)),
        _record(tender_id="december-02", regime_date=date(2023, 12, 2), award_date=None),
        *(
            _record(tender_id=f"december-28-{index}", regime_date=date(2023, 12, 28), award_date=None)
            for index in range(9)
        ),
    ]

    result = _weights(records)

    assert (result["december-02"][0], result["december-28-0"][0]) == (pytest.approx(0.0), pytest.approx(8 / 3))


def test_weights_when_month_has_only_deferred_rows_then_it_leaves_the_baseline_entirely() -> None:
    # березень-жовтень 2022 представлені самими deferred-рядками: місяць не спостережено, тому база
    # медіани - [2, 2, 2, 6] (січень, лютий, листопад, грудень) дає медіану 2 і вагу
    # (6 - 2) / (2 + 1) = 4/3. Ці місяці як нулі дали б іншу (нижчу) медіану, а отже й інше число:
    # обидва варіанти описували б дію закону, а не поведінку замовника
    records = [
        *_year({1: 2, 2: 2, 11: 2, 12: 6}, year=2022),
        *_year(dict.fromkeys(range(3, 11), 1), year=2022, disclosure="deferred"),
    ]

    result = _weights(records)

    assert result[f"{_BUYER}-2022-12-0"] == (pytest.approx(4 / 3), pytest.approx(4 / 3))


def test_weights_when_month_mixes_deferred_and_disclosed_rows_then_month_is_excluded() -> None:
    # реалістичний аналог - жовтень 2022 (deferred до 18-го, voluntary з 19-го, coverage_by_month.json:
    # disclosure "mixed"); тут відтворено синтетично в березні. Видима частина місяця (3 рядки) не
    # рятує його від виключення: раз є хоч один deferred-рядок, місяць випадає з бази цілком, як і
    # цілком нерозкритий. База без березня - [3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 6] (10 місяців + грудень),
    # медіана 1, вага (6 - 1) / (1 + 1) = 2,5. Якби видимий залишок місяця (3) рахувався в базу,
    # медіана піднялася б до 2, а вага впала б до (6-2)/(2+1)=4/3 - заниження сплеску через
    # частково прихований місяць
    records = [
        *_year({1: 3, 2: 3, 3: 3, 4: 3, 5: 3, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1, 11: 1, 12: 6}, year=2022),
        *(
            _record(
                tender_id=f"deferred-{index}",
                regime_date=date(2022, 3, 20),
                award_date=None,
                floor_disclosure="deferred",
            )
            for index in range(2)
        ),
    ]

    result = _weights(records)

    assert result[f"{_BUYER}-2022-12-0"] == (pytest.approx(2.5), pytest.approx(2.5))


def test_weights_when_month_has_no_rows_at_all_then_it_counts_as_a_genuine_zero() -> None:
    # березень-листопад не дали жодного рядка - ні розкритого, ні відкладеного: це виміряна відсутність
    # активності (на відміну від deferred-місяця вище, який із бази випадає повністю), тому вони входять
    # у базу нулями; переважна більшість нулів дає медіану 0, звідки вага (6-0)/(0+1)=6,0
    records = _year({1: 2, 2: 2, 12: 6})

    result = _weights(records)

    assert result[f"{_BUYER}-2023-12-0"] == (pytest.approx(6.0), pytest.approx(6.0))


def test_weights_when_row_is_inside_deferred_window_then_both_are_none() -> None:
    # 28.02-18.10.2022: прямі договори не оприлюднювалися, тому аномальність місяця не оцінити,
    # а 0.0 читався б як виміряна відсутність сплеску
    records = [*_year({1: 2, 12: 2}, year=2022), *_year({10: 1}, year=2022, disclosure="deferred")]

    result = _weights(records)

    assert result[f"{_BUYER}-2022-10-0"] == (None, None)


# ── місяці вікна deferred, названі сервісом ─────────────────────────────────


def test_weights_when_deferred_window_month_is_invisible_then_service_blackout_excludes_it_from_baseline() -> None:
    # Замовник у 2022 не має жодного рядка в лютому-жовтні: у вікні 28.02-18.10.2022 прямі договори
    # не оприлюднювалися, тож ці місяці невидимі, а не порожні. Сервіс називає їх у blackout_months,
    # і база стає [1 (січень), 0 (листопад)], медіана 3 значень із груднем (6) = 1, вага
    # (6 - 1) / (1 + 1) = 2,5. Замовник 2023 року з тією самою видимою картиною, де місяці 2-10
    # виключені наявними deferred-рядками, дає те саме число: невидимий місяць вікна і місяць із
    # deferred-рядком - одна подія. Без blackout_months база першого була б [1, 0*10] з медіаною 0
    # і вагою (6 - 0) / (0 + 1) = 6,0 - завищений сплеск
    invisible = _year({1: 1, 12: 6}, year=2022)
    deferred_twin = [
        *_year({1: 1, 12: 6}, year=2023, buyer_id=_OTHER_BUYER),
        *_year(dict.fromkeys(range(2, 11), 1), year=2023, buyer_id=_OTHER_BUYER, disclosure="deferred"),
    ]

    result = _weights(invisible + deferred_twin, blackout_months={(2022, month) for month in range(2, 11)})

    assert result[f"{_BUYER}-2022-12-0"] == (pytest.approx(2.5), pytest.approx(2.5))
    assert result[f"{_OTHER_BUYER}-2023-12-0"] == (pytest.approx(2.5), pytest.approx(2.5))


def test_weights_when_blackout_month_has_visible_rows_still_excluded_like_deferred_row() -> None:
    # Набір той самий, що й у змішаному березні вище, але жодного deferred-рядка немає: місяць названо
    # ззовні. Три видимі розкриті рядки березня його не рятують - смуга-підлога вікна накриває місяць
    # цілком (реалістичний аналог - жовтень 2022, deferred до 18-го, voluntary з 19-го). База без
    # березня - [3,3,3,3,1,1,1,1,1,1] + грудень 6: медіана 11 значень = 1, вага (6-1)/(1+1) = 2,5;
    # із березнем у базі медіана піднялася б до 2, а вага впала б до (6-2)/(2+1) = 4/3
    records = _year({1: 3, 2: 3, 3: 3, 4: 3, 5: 3, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1, 11: 1, 12: 6}, year=2022)

    result = _weights(records, blackout_months={(2022, 3)})

    assert result[f"{_BUYER}-2022-12-0"] == (pytest.approx(2.5), pytest.approx(2.5))


def test_weights_when_blackout_months_empty_then_behaviour_is_unchanged() -> None:
    # Набір із test_december_weight_when_buyer_spikes_in_december_...: база [2]*8 + [0,0,0], медіана 2,
    # вага (10 - 2) / (2 + 1) = 8/3. Порожня множина і відсутній аргумент мають давати одне число
    records = _year(dict.fromkeys(range(1, 9), 2) | {12: 10})

    result = (
        _weights(records, blackout_months=set())[f"{_BUYER}-2023-12-0"][0],
        _weights(records)[f"{_BUYER}-2023-12-0"][0],
    )

    assert result == (pytest.approx(8 / 3), pytest.approx(8 / 3))


def test_weights_when_buyer_active_outside_2022_window_then_blackout_does_not_touch_it() -> None:
    # Замовник цілком у 2023: місяці вікна 2022 року до його бази не належать. База [2, 2, 0*9] +
    # грудень 6: медіана 0, вага (6 - 0) / (0 + 1) = 6,0 - те саме число, що й без blackout_months
    records = _year({1: 2, 2: 2, 12: 6})

    result = _weights(records, blackout_months={(2022, month) for month in range(2, 11)})

    assert result[f"{_BUYER}-2023-12-0"] == (pytest.approx(6.0), pytest.approx(6.0))


def test_weights_when_non_blackout_2022_months_stay_genuine_zeros() -> None:
    # Листопад 2022 лежить поза вікном 28.02-18.10, тому його порожнеча виміряна й входить у базу
    # нулем. База [2 (січень), 0 (листопад)] + грудень 6: медіана 2, вага (6 - 2) / (2 + 1) = 4/3.
    # Якби blackout накрив і листопад, база звузилась би до [2, 6], медіана 4, вага (6-4)/(4+1) = 0,4
    records = _year({1: 2, 12: 6}, year=2022)

    result = _weights(records, blackout_months={(2022, month) for month in range(2, 11)})

    assert result[f"{_BUYER}-2022-12-0"] == (pytest.approx(4 / 3), pytest.approx(4 / 3))


def test_weights_when_row_month_is_named_by_blackout_then_both_are_none() -> None:
    # Розкритий "хвіст" жовтня 2022 (voluntary з 19-го) при deferred до 18-го: 18 днів місяця в даних
    # відсутні, тому q4_weight, порахований на видимих 13 днях, читався б як повноцінний Q4-сплеск.
    # Місяць названо в blackout_months, тож ваги невизначені - як і для рядка всередині вікна вище.
    # Без цього рядок відкриває навчальне вікно (train_start=19.10.2022) і псує fit scaler-а
    records = [
        *_year({1: 2}, year=2022),
        _record(
            tender_id="oct-tail",
            buyer_id=_BUYER,
            regime_date=date(2022, 10, 25),
            award_date=None,
            floor_disclosure="voluntary",
        ),
    ]

    result = _weights(records, blackout_months={(2022, month) for month in range(2, 11)})

    assert result["oct-tail"] == (None, None)


# ── інтервал публікація -> award ────────────────────────────────────────────


def test_days_to_award_when_award_follows_publication_then_interval_in_days() -> None:
    record = _record(regime_date=date(2023, 3, 1), award_date=date(2023, 3, 15))

    result = _one(record)

    assert result.days_to_award == 14


def test_days_to_award_when_award_crosses_year_boundary_then_days_counted_across() -> None:
    record = _record(regime_date=date(2023, 12, 20), award_date=date(2024, 1, 10))

    result = _one(record)

    assert result.days_to_award == 21


def test_days_to_award_when_award_is_signed_same_day_then_zero() -> None:
    record = _record(regime_date=date(2023, 3, 1), award_date=date(2023, 3, 1))

    result = _one(record)

    assert result.days_to_award == 0


def test_days_to_award_when_award_is_missing_then_none() -> None:
    # немає активного award: інтервалу до неіснуючої дати не існує, нуль читався б як миттєве підписання
    record = _record(award_date=None)

    result = _one(record)

    assert result.days_to_award is None


def test_days_to_award_when_award_precedes_publication_then_negative() -> None:
    # від'ємний інтервал не зрізається: це сигнал дефекту дат у джерелі, а не нульова затримка
    record = _record(regime_date=date(2023, 3, 10), award_date=date(2023, 3, 8))

    result = _one(record)

    assert result.days_to_award == -2


# ── вік постачальника ───────────────────────────────────────────────────────


def test_supplier_age_when_supplier_appears_first_time_then_zero() -> None:
    # вік рахується на award_date; тут договір підписано в день першої появи постачальника
    record = _record(regime_date=date(2023, 1, 1), award_date=date(2023, 1, 1))

    result = _one(record)

    assert result.supplier_age_days == 0


def test_supplier_age_when_supplier_was_seen_earlier_then_days_since_first_appearance() -> None:
    # award_date == regime_date в обох рядках, щоб вік не змішувався з інтервалом публікація->award
    records = [
        _record(tender_id="t-1", regime_date=date(2023, 1, 1), award_date=date(2023, 1, 1)),
        _record(tender_id="t-2", regime_date=date(2023, 4, 11), award_date=date(2023, 4, 11)),
    ]

    result = {item.tender_id: item.supplier_age_days for item in features(records)}

    assert result == {"t-1": 0, "t-2": 100}


def test_supplier_age_when_records_arrive_out_of_order_then_earliest_date_still_wins() -> None:
    records = [
        _record(tender_id="t-2", regime_date=date(2023, 4, 11), award_date=date(2023, 4, 11)),
        _record(tender_id="t-1", regime_date=date(2023, 1, 1), award_date=date(2023, 1, 1)),
    ]

    result = {item.tender_id: item.supplier_age_days for item in features(records)}

    assert result == {"t-2": 100, "t-1": 0}


def test_supplier_age_when_suppliers_differ_then_first_appearance_is_counted_per_supplier() -> None:
    # спільна перша поява дала б другому постачальнику 425 днів замість 60
    records = [
        _record(tender_id="t-1", supplier_id=_SUPPLIER, regime_date=date(2022, 1, 1), award_date=date(2022, 1, 1)),
        _record(
            tender_id="t-2", supplier_id=_OTHER_SUPPLIER, regime_date=date(2023, 1, 1), award_date=date(2023, 1, 1)
        ),
        _record(
            tender_id="t-3", supplier_id=_OTHER_SUPPLIER, regime_date=date(2023, 3, 2), award_date=date(2023, 3, 2)
        ),
    ]

    result = {item.tender_id: item.supplier_age_days for item in features(records)}

    assert result == {"t-1": 0, "t-2": 0, "t-3": 60}


def test_supplier_age_when_supplier_is_missing_then_none() -> None:
    # немає активного award: постачальник невідомий, віку в системі приписати нема кому
    record = _record(supplier_id=None)

    result = _one(record)

    assert result.supplier_age_days is None


def test_supplier_age_when_supplier_is_empty_string_then_none() -> None:
    # заглушку ЄДРПОУ сервісний шар нормалізує в порожній код; віку такий рядок не має
    record = _record(supplier_id="")

    result = _one(record)

    assert result.supplier_age_days is None


def test_supplier_age_when_award_order_differs_from_publication_order_then_award_axis_wins() -> None:
    # A оприлюднена раніше, але підписана пізніше за B. Перша поява на осі award_date - 15.06 (договір B),
    # тому A отримує 78 днів, а B - 0. На осі regime_date A мала б 123 дні, а B - 45, тобто вік від
    # договору, якого на дату підписання B ще не існувало.
    records = [
        _record(tender_id="a", regime_date=date(2023, 5, 1), award_date=date(2023, 9, 1)),
        _record(tender_id="b", regime_date=date(2023, 6, 1), award_date=date(2023, 6, 15)),
    ]

    result = {item.tender_id: item.supplier_age_days for item in features(records)}

    assert result == {"a": 78, "b": 0}


def test_supplier_age_when_earlier_row_has_no_award_then_it_does_not_set_first_appearance() -> None:
    # рядок без award_date не датує першу появу: на осі договорів його просто немає
    records = [
        _record(tender_id="t-1", regime_date=date(2023, 1, 1), award_date=None),
        _record(tender_id="t-2", regime_date=date(2023, 2, 1), award_date=date(2023, 3, 1)),
    ]

    result = {item.tender_id: item.supplier_age_days for item in features(records)}

    assert result == {"t-1": None, "t-2": 0}


def test_supplier_age_when_award_date_is_missing_then_none() -> None:
    # постачальник відомий, але дати договору немає: точки відліку для віку немає
    record = _record(award_date=None)

    result = _one(record)

    assert result.supplier_age_days is None


# ── міжрегіональність ───────────────────────────────────────────────────────


def test_is_cross_region_when_regions_differ_then_true() -> None:
    record = _record(buyer_region=_KYIV, supplier_region=_LVIV)

    result = _one(record)

    assert result.is_cross_region is True


def test_is_cross_region_when_regions_match_then_false() -> None:
    record = _record(buyer_region=_KYIV, supplier_region=_KYIV)

    result = _one(record)

    assert result.is_cross_region is False


def test_is_cross_region_when_buyer_region_is_missing_then_none() -> None:
    # регіон замовника невідомий: рівність регіонів не визначена, а False читався б як "той самий регіон"
    record = _record(buyer_region=None)

    result = _one(record)

    assert result.is_cross_region is None


def test_is_cross_region_when_supplier_region_is_missing_then_none() -> None:
    record = _record(supplier_region=None)

    result = _one(record)

    assert result.is_cross_region is None


# ── структура результату ────────────────────────────────────────────────────


def test_features_when_records_given_then_order_and_identity_preserved() -> None:
    records = [_record(tender_id=f"t-{index}", regime_date=date(2023, 5, 1)) for index in range(3)]

    result = features(records)

    assert [item.tender_id for item in result] == ["t-0", "t-1", "t-2"]


def test_features_when_record_is_complete_then_no_feature_is_missing() -> None:
    # усі п'ять значень різні, тому перестановка полів у TemporalFeatures ламає тест. jan-anchor задає
    # замовнику першу появу в січні, тому лютий-вересень рахуються справжніми нулями: база [1,0*8,2]
    # має медіану 0, а активний жовтень (2 процедури) дає (2-0)/(0+1)=2,0; грудневу - 0,0;
    # інтервал до договору - 14 днів, вік постачальника від договору 20.01 - 268 днів
    records = [
        _record(tender_id="prior", buyer_id=_OTHER_BUYER, regime_date=date(2023, 1, 10), award_date=date(2023, 1, 20)),
        _record(tender_id="jan-anchor", regime_date=date(2023, 1, 15), award_date=None),
        _record(tender_id="peer", supplier_id=_OTHER_SUPPLIER, regime_date=date(2023, 10, 1), award_date=None),
        _record(
            tender_id="target", regime_date=date(2023, 10, 1), award_date=date(2023, 10, 15), supplier_region=_LVIV
        ),
    ]

    result = {item.tender_id: item for item in features(records)}["target"]

    assert result.december_weight == pytest.approx(0.0)
    assert result.q4_weight == pytest.approx(2.0)
    assert result.days_to_award == 14
    assert result.supplier_age_days == 268
    assert result.is_cross_region is True


def test_weights_when_buyer_id_is_empty_then_none() -> None:
    # заглушку коду замовника (РНОКПП у полі buyer_id) сервісний шар нормалізує в "": рядок не має
    # з ким групуватися, тому ваги невідомі, а не помилково зараховані до чужого чи спільного пулу
    record = _record(buyer_id="")

    result = _one(record)

    assert (result.december_weight, result.q4_weight) == (None, None)


def test_weights_when_several_rows_share_empty_buyer_id_then_none_stays_none_for_each() -> None:
    # два різних замаскованих замовники з однаковим "" не повинні мовчки злитися в один пул лічильників,
    # який видав би їм справжню вагу замість None; заразом справжній замовник лишається незачепленим
    records = [
        _record(tender_id="masked-1", buyer_id="", regime_date=date(2023, 1, 1)),
        _record(tender_id="masked-2", buyer_id="", regime_date=date(2023, 12, 1)),
        *_year(dict.fromkeys(range(1, 12), 2) | {12: 2}),
    ]

    result = _weights(records)

    assert result["masked-1"] == (None, None)
    assert result["masked-2"] == (None, None)
    assert result[f"{_BUYER}-2023-12-0"] == (pytest.approx(0.0), pytest.approx(0.0))


def test_weights_when_month_is_before_buyers_first_appearance_then_it_is_excluded_from_the_baseline() -> None:
    # замовник уперше зʼявляється в даних 10.11 - січень-жовтень не є "виміряним нулем", а періодом,
    # де замовника в системі ще не було. База звужується до листопада (2), і грудень (6) дає
    # медіану 4 та вагу (6-4)/(4+1)=0,4; якби порожні місяці до першої появи рахувалися нулями (десять
    # нулів замість виключення), медіана впала б до 0, а вага перебільшила б до (6-0)/(0+1)=6,0
    records = [
        *(_record(tender_id=f"nov-{index}", regime_date=date(2023, 11, 10), award_date=None) for index in range(2)),
        *(_record(tender_id=f"dec-{index}", regime_date=date(2023, 12, 1), award_date=None) for index in range(6)),
    ]

    result = _weights(records)

    assert result["dec-0"] == (pytest.approx(0.4), pytest.approx(0.4))


def test_features_when_input_is_empty_then_result_is_empty() -> None:
    result = features([])

    assert result == []
