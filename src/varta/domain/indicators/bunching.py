from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from itertools import pairwise
from math import exp, sqrt
from typing import Any, Final

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import TIER0_AMBIGUOUS_WINDOW

_KOPIYKY_PER_UAH: Final = 100
_UAH: Final = "UAH"
_DEFERRED: Final = "deferred"
_VOLUNTARY: Final = "voluntary"
_LOT_VALUE_SOURCE: Final = "lot"

# Смуги щільності навколо порога T: [0,9T, T) під ним і [T, 1,1T) над ним; смуга скупчення - [0,99T, T).
# Множники цілочисельні, бо межа смуги в копійках не має округлюватися через float.
_BAND_NUMERATOR: Final = 9
_BAND_DENOMINATOR: Final = 10
_ABOVE_BAND_NUMERATOR: Final = 11
_TIGHT_NUMERATOR: Final = 99
_TIGHT_DENOMINATOR: Final = 100

Z_95: Final = 1.96

# Негативний контроль: суми, що не є порогом у жодному режимі довідника (легальні - 50k, 100k,
# 200k, 1M, 1,5M, 5M грн), але оточують той самий діапазон - сигнал на них є артефактом округлення.
CONTROL_VALUES_KOP: Final[tuple[int, ...]] = tuple(
    uah * _KOPIYKY_PER_UAH for uah in (10_000, 25_000, 75_000, 300_000, 750_000, 2_000_000)
)

_NOTES: Final[dict[str, str]] = {
    "undefined_proximity": (
        "Сума понад найвищий чинний на дату поріг лишає ознаки distance_to_threshold та in_band_1pct "
        "невизначеними: найближчого зверху порога не існує."
    ),
    "deferred": (
        "Вікно 28.02-18.10.2022 (disclosure = deferred у thresholds.csv) виключене повністю: прямі "
        "договори в ньому не оприлюднювалися, тому щільність під порогом там не вимірюється."
    ),
    "voluntary": (
        "Смуга до 50 тис. з 19.10.2022 розкривається добровільно (disclosure = voluntary). "
        "lower_bound_estimate = true лише там, де самовідбір ушкоджує саме нижню смугу порога, а верхня "
        "лишається повністю розкритою й непорожньою - так, як це відбувається на реальному порозі 50 "
        "тис. Прапорець не виставляється у двох випадках: (1) сума цілком лежить нижче добровільної межі "
        "(обидві смуги під нею, як у контрольних значень 10к і 25к) - напрям зсуву не однозначний; "
        "(2) верхня смуга порожня (n_above = 0, density_ratio = null) - називати неіснуюче відношення "
        "нижньою оцінкою нема підстав."
    ),
    "controls": (
        "Контрольні суми не є порогом у жодному режимі довідника. Відношення, відмінне від одиниці, "
        "означає артефакт округлення сум, а не реакцію на регулювання. Блок містить клітинки двох видів: "
        "з полем year - розбивка по роках (порівнювати річний шум контролю з річним трендом реального "
        "порога); без поля year - пул за всі роки (стабільніша оцінка базового рівня округлення, менш "
        "чутлива до розкиду окремого року)."
    ),
    "year": "Рік клітинки береться з regime_date, бо саме ця дата обирає чинну драбину порогів.",
    "exclusions": (
        "Кожне виключення рахується незалежно від інших, тому рядок може підпадати під кілька причин "
        "одночасно, а сума часток може перевищувати частку excluded_rows - це очікувано, а не помилка "
        "підрахунку."
    ),
    "by_vat": (
        "Розбивка за valueAddedTaxIncluded визначена лише на рядках, збагачених через API "
        "(vat_coverage.known_rows), а не на всій утриманій сукупності. Збагачення цілеспрямоване "
        "(стратифікована вибірка й суцільний кошик CPV 09130), не випадкова підвибірка, тому клітинки "
        "цього блоку - орієнтовні, не репрезентативні для повної сукупності."
    ),
    "multi_lot_coverage": (
        "Виключення multi_lot_value обчислюване лише там, де value_source і n_lots відомі зі збагачення "
        "API; для решти сукупності цей фільтр не може спрацювати за браком даних, тому його покриття "
        "асиметричне за CPV - саме тією віссю, яку порівнює блок local_density."
    ),
    "local_density": (
        "Клітинки цього блоку - річні агрегати за CPV і роком, призначені для огляду звіту, не для "
        "прямого приєднання як ознаки рядка: density_ratio групи включає доданок від самого рядка, якому "
        "ознака приписується. Для приєднання ознаки до конкретного рядка (напр. в IND-5) використовуй "
        "функцію leave_one_out_ratio(n_below, n_above, value_kop, threshold_kop) з тими самими n_below/"
        "n_above клітинки - вона виключає власний внесок рядка з тієї смуги, куди він потрапив."
    ),
    "year_2022_partial": (
        "Особливості 1178 діють з 19.10.2022 (01.01-18.10.2022 виключене фільтрами ambiguous_window і "
        "deferred_disclosure), тому клітинка року 2022 покриває щонайбільше 74 дні проти повного року в "
        "2023+ - навіть на суцільному масиві. n_total клітинки 2022 - єдиний надійний показник її "
        "фактичної потужності; порівнювати роки без огляду на n_total не можна. На вибірці data/samples "
        "(нарізка по перших рядках кожного файлу, не по датах - tools/samples.py) представленість "
        "грудня 2022 може додатково просісти незалежно від закону."
    ),
}


class Exclusion(StrEnum):
    """Причини виключення рядка з індикатора; кожна рахується окремо й звітується часткою."""

    NON_UAH = "non_uah"
    AMBIGUOUS_WINDOW = "ambiguous_window"
    DEFERRED_DISCLOSURE = "deferred_disclosure"
    MULTI_LOT_VALUE = "multi_lot_value"
    NO_VALUE = "no_value"
    NO_LADDER = "no_ladder"


@dataclass(slots=True, frozen=True)
class ThresholdProximity:
    """Ознаки близькості суми до порога: сам поріг, нормована відстань і потрапляння у смугу 1 %."""

    threshold_kop: int | None
    distance_to_threshold: float | None
    in_band_1pct: bool | None


@dataclass(slots=True, frozen=True)
class TenderRecord:
    """Процедура в термінах індикатора: усе, що потрібно для фільтрів, смуг і групування."""

    regime_date: date | None
    value_kop: int | None
    currency: str | None
    ladder: tuple[int, ...] = ()
    category_ladder: tuple[int, ...] = ()
    floor_disclosure: str | None = None
    category: str | None = None
    cpv2: str | None = None
    vat_included: bool | None = None
    value_source: str | None = None
    n_lots: int | None = None


@dataclass(slots=True)
class _Tally:
    """Накопичувач однієї клітинки; мутабельний, бо заповнюється в одному проході по рядках."""

    n_total: int = 0
    n_below: int = 0
    n_above: int = 0
    n_below_voluntary: int = 0
    n_above_voluntary: int = 0
    floor_disclosures: set[str] = field(default_factory=set)


@dataclass(slots=True, frozen=True)
class DensityCell:
    """Скупчення біля одного порога в одній групі: кількості під і над смугою, відношення й інтервал."""

    threshold_kop: int
    n_total: int
    n_below: int
    n_above: int
    n_below_voluntary: int
    n_above_voluntary: int
    floor_disclosures: tuple[str, ...]
    year: int | None = None
    category: str | None = None
    cpv2: str | None = None
    vat_included: bool | None = None

    @property
    def density_ratio(self) -> float | None:
        """Відношення щільностей n_below/n_above; порожня смуга робить його невизначеним, а не нескінченним."""
        if self.n_below == 0 or self.n_above == 0:
            return None
        return self.n_below / self.n_above

    @property
    def se_ln(self) -> float | None:
        """Стандартна похибка логарифма відношення; None там, де саме відношення невизначене."""
        if self.density_ratio is None:
            return None
        return sqrt(1 / self.n_below + 1 / self.n_above)

    @property
    def confidence_interval(self) -> tuple[float, float] | None:
        """95 % інтервал відношення на логарифмічній шкалі: se_ln = sqrt(1/n_below + 1/n_above)."""
        ratio, se_ln = self.density_ratio, self.se_ln
        if ratio is None or se_ln is None:
            return None
        return ratio * exp(-Z_95 * se_ln), ratio * exp(Z_95 * se_ln)

    @property
    def lower_bound_estimate(self) -> bool:
        """Нижня оцінка лише тоді, коли є саме відношення, самовідбір ушкоджує суто нижню смугу, а верхня
        лишається повною і непорожньою.

        Для сум, що цілком лежать нижче добровільної межі (обидві смуги під нею), самовідбір діє
        симетрично на n_below і n_above, тож напрям зсуву відношення не однозначний. Для порожньої
        верхньої смуги (n_above = 0) відношення й так невизначене (density_ratio = None) - називати
        неіснуючу величину "нижньою оцінкою" нема підстав.
        """
        return self.density_ratio is not None and self.n_below_voluntary > 0 and self.n_above_voluntary == 0

    def as_dict(self) -> dict[str, Any]:
        """Клітинка у форматі метрик; незастосовні до блоку ключі групи опускаються."""
        keys = {"year": self.year, "category": self.category, "cpv2": self.cpv2, "vat_included": self.vat_included}
        interval = self.confidence_interval
        return {name: value for name, value in keys.items() if value is not None} | {
            "threshold_kop": self.threshold_kop,
            "n_total": self.n_total,
            "n_below": self.n_below,
            "n_above": self.n_above,
            "density_ratio": self.density_ratio,
            "ci_low": interval[0] if interval is not None else None,
            "ci_high": interval[1] if interval is not None else None,
            "n_below_voluntary": self.n_below_voluntary,
            "n_above_voluntary": self.n_above_voluntary,
            "lower_bound_estimate": self.lower_bound_estimate,
            "floor_disclosures": list(self.floor_disclosures),
        }


@dataclass(slots=True, frozen=True)
class ExclusionCount:
    """Одне виключення: скільки рядків під нього підпадає і яка це частка входу."""

    reason: Exclusion
    n_rows: int
    share: float

    def as_dict(self) -> dict[str, Any]:
        """Виключення у форматі метрик."""
        return {"reason": str(self.reason), "n_rows": self.n_rows, "share": self.share}


@dataclass(slots=True, frozen=True)
class BunchingReport:
    """Результат індикатора: клітинки щільності по блоках і облік обов'язкових виключень."""

    input_rows: int
    retained_rows: int
    exclusions: tuple[ExclusionCount, ...]
    voluntary_regime_rows: int
    voluntary_floor_rows: int
    in_band_1pct_rows: int
    above_top_threshold_rows: int
    vat_known_rows: int
    salient: tuple[DensityCell, ...]
    categorical: tuple[DensityCell, ...]
    controls: tuple[DensityCell, ...]
    by_vat: tuple[DensityCell, ...]
    local_density: tuple[DensityCell, ...]

    @property
    def excluded_rows(self) -> int:
        """Скільки рядків не потрапило в індикатор через обов'язкові виключення."""
        return self.input_rows - self.retained_rows

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI."""
        return {
            "input_rows": self.input_rows,
            "retained_rows": self.retained_rows,
            "excluded_rows": self.excluded_rows,
            "exclusions": [item.as_dict() for item in self.exclusions],
            "voluntary": {
                "regime_rows": self.voluntary_regime_rows,
                "floor_rows": self.voluntary_floor_rows,
                "floor_share_of_retained": _share(self.voluntary_floor_rows, self.retained_rows),
            },
            "proximity": {
                "in_band_1pct_rows": self.in_band_1pct_rows,
                "above_top_threshold_rows": self.above_top_threshold_rows,
            },
            "vat_coverage": {"known_rows": self.vat_known_rows},
            "control_values_kop": list(CONTROL_VALUES_KOP),
            "notes": _NOTES,
            "salient": [cell.as_dict() for cell in self.salient],
            "categorical": [cell.as_dict() for cell in self.categorical],
            "controls": [cell.as_dict() for cell in self.controls],
            "by_vat": [cell.as_dict() for cell in self.by_vat],
            "local_density": [cell.as_dict() for cell in self.local_density],
        }


def nearest_threshold(value_kop: int, ladder: Sequence[int]) -> int | None:
    """Найменший поріг драбини, не менший за суму; None - сума понад найвищий поріг на дату."""
    _check(value_kop, ladder)
    index = bisect_left(ladder, value_kop)
    return ladder[index] if index < len(ladder) else None


def proximity(value_kop: int, ladder: Sequence[int]) -> ThresholdProximity:
    """Ознаки distance_to_threshold і in_band_1pct: відстань до найближчого зверху порога, нормована на нього."""
    threshold = nearest_threshold(value_kop, ladder)
    if threshold is None:
        return ThresholdProximity(threshold_kop=None, distance_to_threshold=None, in_band_1pct=None)
    return ThresholdProximity(
        threshold_kop=threshold,
        distance_to_threshold=(threshold - value_kop) / threshold,
        # Піввідкритий інтервал [0,99T, T): сам поріг належить уже смузі над ним
        in_band_1pct=threshold * _TIGHT_NUMERATOR <= value_kop * _TIGHT_DENOMINATOR < threshold * _TIGHT_DENOMINATOR,
    )


def band_bounds(threshold_kop: int) -> tuple[int, int]:
    """Крайні суми смуг навколо порога: найменша у [0,9T, T) і найбільша у [T, 1,1T)."""
    # Стеля для нижнього краю і остання ціла копійка під 1,1T - щоб обидва краї лишалися
    # всередині смуг за будь-якого порога, не кратного десяти копійкам.
    low = -(-threshold_kop * _BAND_NUMERATOR // _BAND_DENOMINATOR)
    high = (threshold_kop * _ABOVE_BAND_NUMERATOR - 1) // _BAND_DENOMINATOR
    return low, high


def is_below_band(value_kop: int, threshold_kop: int) -> bool:
    """Сума у смузі [0,9T, T) під порогом."""
    return threshold_kop * _BAND_NUMERATOR <= value_kop * _BAND_DENOMINATOR < threshold_kop * _BAND_DENOMINATOR


def is_above_band(value_kop: int, threshold_kop: int) -> bool:
    """Сума у смузі [T, 1,1T) над порогом."""
    return threshold_kop * _BAND_DENOMINATOR <= value_kop * _BAND_DENOMINATOR < threshold_kop * _ABOVE_BAND_NUMERATOR


def is_ambiguous_window(day: date) -> bool:
    """Дата у вікні 01.01-27.02.2022, де поріг залежить від типу замовника, а в датасеті його немає."""
    return TIER0_AMBIGUOUS_WINDOW[0] <= day <= TIER0_AMBIGUOUS_WINDOW[1]


def in_voluntary_floor(value_kop: int, ladder: Sequence[int], floor_disclosure: str | None) -> bool:
    """Сума нижча за найнижчий поріг дати, а підлога на цю дату розкривається добровільно - отже, самовідбір."""
    return floor_disclosure == _VOLUNTARY and bool(ladder) and value_kop < ladder[0]


def exclusions(record: TenderRecord) -> frozenset[Exclusion]:
    """Усі причини виключення рядка; рахуються незалежно, бо частка кожної звітується окремо."""
    reasons: set[Exclusion] = set()
    if record.currency != _UAH:
        reasons.add(Exclusion.NON_UAH)
    if record.floor_disclosure == _DEFERRED:
        reasons.add(Exclusion.DEFERRED_DISCLOSURE)
    # Сума лота при кількох лотах - це сума всіх лотів, а не вартість окремого лота
    if record.value_source == _LOT_VALUE_SOURCE and record.n_lots is not None and record.n_lots > 1:
        reasons.add(Exclusion.MULTI_LOT_VALUE)
    if record.value_kop is None or record.value_kop < 0:
        reasons.add(Exclusion.NO_VALUE)
    # Порожня драбина у вікні deferred уже врахована як DEFERRED_DISCLOSURE (порогів там немає за
    # законом - CLAUDE.md, коректний результат); NO_LADDER лишається лише для дати поза покриттям
    # довідника, де режим розкриття взагалі не визначений.
    if record.regime_date is None or (not record.ladder and record.floor_disclosure != _DEFERRED):
        reasons.add(Exclusion.NO_LADDER)
    if record.regime_date is not None and is_ambiguous_window(record.regime_date):
        reasons.add(Exclusion.AMBIGUOUS_WINDOW)
    return frozenset(reasons)


def summarise(records: Iterable[TenderRecord]) -> BunchingReport:
    """Один прохід по рядках: облік виключень, а на вцілілих - смуги біля кожного чинного порога."""
    counts: dict[Exclusion, int] = dict.fromkeys(Exclusion, 0)
    salient: dict[tuple[int, int], _Tally] = {}
    categorical: dict[tuple[tuple[str, int], int], _Tally] = {}
    controls: dict[tuple[int, int], _Tally] = {}
    controls_pooled: dict[tuple[None, int], _Tally] = {}
    by_vat: dict[tuple[tuple[bool, int], int], _Tally] = {}
    local: dict[tuple[tuple[str, int], int], _Tally] = {}
    input_rows = retained_rows = voluntary_regime = voluntary_floor = 0
    in_band = above_top = vat_known = 0

    for record in records:
        input_rows += 1
        reasons = exclusions(record)
        for reason in reasons:
            counts[reason] += 1
        value, day = record.value_kop, record.regime_date
        # Порожні value і regime_date вже дали NO_VALUE та NO_LADDER; перевірка лишається для звуження типу
        if reasons or value is None or day is None:
            continue

        retained_rows += 1
        year = day.year
        floor = record.floor_disclosure
        in_floor = in_voluntary_floor(value, record.ladder, floor)
        voluntary_regime += int(floor == _VOLUNTARY)
        voluntary_floor += int(in_floor)
        features = proximity(value, record.ladder)
        in_band += int(features.in_band_1pct is True)
        above_top += int(features.threshold_kop is None)

        _accumulate(salient, year, value, record.ladder, floor, in_floor)
        # Контроль звітується у двох розрізах. Річний (як salient) - щоб порівняти шум контролю
        # з річним трендом реального порога. Пулований за всі роки (year=None) - бо базовий рівень
        # округлення сум ~1,1-1,2 статистично значущий лише за сукупної потужності всіх років; розбитий
        # по роках він губиться в широких інтервалах кожної окремої клітинки.
        _accumulate(controls, year, value, CONTROL_VALUES_KOP, floor, in_floor)
        _accumulate(controls_pooled, None, value, CONTROL_VALUES_KOP, floor, in_floor)
        if record.category is not None:
            _accumulate(categorical, (record.category, year), value, record.category_ladder, floor, in_floor)
        if record.cpv2 is not None:
            _accumulate(local, (record.cpv2, year), value, record.ladder, floor, in_floor)
        if record.vat_included is not None:
            vat_known += 1
            _accumulate(by_vat, (record.vat_included, year), value, record.ladder, floor, in_floor)

    return BunchingReport(
        input_rows=input_rows,
        retained_rows=retained_rows,
        exclusions=tuple(
            ExclusionCount(reason=reason, n_rows=rows, share=_share(rows, input_rows))
            for reason, rows in counts.items()
        ),
        voluntary_regime_rows=voluntary_regime,
        voluntary_floor_rows=voluntary_floor,
        in_band_1pct_rows=in_band,
        above_top_threshold_rows=above_top,
        vat_known_rows=vat_known,
        salient=tuple(_cell(tally, threshold, year=year) for (year, threshold), tally in _ordered(salient)),
        categorical=tuple(
            _cell(tally, threshold, year=year, category=category)
            for ((category, year), threshold), tally in _ordered(categorical)
        ),
        controls=(
            tuple(_cell(tally, threshold, year=year) for (year, threshold), tally in _ordered(controls))
            + tuple(_cell(tally, threshold) for (_, threshold), tally in _ordered(controls_pooled))
        ),
        by_vat=tuple(
            _cell(tally, threshold, year=year, vat_included=vat) for ((vat, year), threshold), tally in _ordered(by_vat)
        ),
        local_density=tuple(
            _cell(tally, threshold, year=year, cpv2=cpv2) for ((cpv2, year), threshold), tally in _ordered(local)
        ),
    )


def local_density_ratios(cells: Iterable[DensityCell]) -> dict[tuple[str, int, int], float | None]:
    """Індекс (cpv2, рік, поріг) -> density_ratio групи; лише для огляду звіту, не для приєднання до рядків."""
    return {
        (cell.cpv2, cell.year, cell.threshold_kop): cell.density_ratio
        for cell in cells
        if cell.cpv2 is not None and cell.year is not None
    }


def leave_one_out_ratio(n_below: int, n_above: int, value_kop: int, threshold_kop: int) -> float | None:
    """local_density_ratio для одного рядка без власного внеску до тієї смуги, куди він сам потрапив."""
    below = n_below - 1 if is_below_band(value_kop, threshold_kop) else n_below
    above = n_above - 1 if is_above_band(value_kop, threshold_kop) else n_above
    if below <= 0 or above <= 0:
        return None
    return below / above


def _check(value_kop: int, ladder: Sequence[int]) -> None:
    """Драбина має бути строго зростаючим набором додатних порогів, а сума - невід'ємною."""
    if value_kop < 0:
        raise SchemaError(f"bunching: сума в копійках має бути невід'ємною, отримано {value_kop}")
    if ladder and ladder[0] <= 0:
        raise SchemaError(f"bunching: поріг має бути додатним, отримано {ladder[0]}")
    if any(nxt <= prev for prev, nxt in pairwise(ladder)):
        raise SchemaError(f"bunching: драбина порогів має бути строго зростаючою, отримано {tuple(ladder)}")


def _accumulate[K](
    tallies: dict[tuple[K, int], _Tally],
    group: K,
    value_kop: int,
    thresholds: Sequence[int],
    floor_disclosure: str | None,
    in_floor: bool,
) -> None:
    """Розкладає суму по смугах кожного порога групи; n_total рахує всі рядки, для яких поріг був чинним."""
    for threshold in thresholds:
        tally = tallies.setdefault((group, threshold), _Tally())
        tally.n_total += 1
        if floor_disclosure is not None:
            tally.floor_disclosures.add(floor_disclosure)
        if is_below_band(value_kop, threshold):
            tally.n_below += 1
            tally.n_below_voluntary += int(in_floor)
        elif is_above_band(value_kop, threshold):
            tally.n_above += 1
            tally.n_above_voluntary += int(in_floor)


def _ordered[K](tallies: dict[tuple[K, int], _Tally]) -> list[tuple[tuple[K, int], _Tally]]:
    """Клітинки у відтворюваному порядку: спершу ключ групи, далі поріг."""
    return sorted(tallies.items(), key=lambda item: (str(item[0][0]), item[0][1]))


def _cell(
    tally: _Tally,
    threshold_kop: int,
    *,
    year: int | None = None,
    category: str | None = None,
    cpv2: str | None = None,
    vat_included: bool | None = None,
) -> DensityCell:
    """Збирає клітинку з накопичувача, фіксуючи ключі групи."""
    return DensityCell(
        threshold_kop=threshold_kop,
        n_total=tally.n_total,
        n_below=tally.n_below,
        n_above=tally.n_above,
        n_below_voluntary=tally.n_below_voluntary,
        n_above_voluntary=tally.n_above_voluntary,
        floor_disclosures=tuple(sorted(tally.floor_disclosures)),
        year=year,
        category=category,
        cpv2=cpv2,
        vat_included=vat_included,
    )


def _share(part: int, total: int) -> float:
    """Частка від загальної кількості; порожній вхід дає 0.0, а не ділення на нуль."""
    return part / total if total else 0.0
