from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any, Final

from varta.domain.thresholds import TIER0_AMBIGUOUS_WINDOW

_UAH: Final = "UAH"
_DEFERRED: Final = "deferred"
_LONG_SERIES: Final = 3

_NOTES: Final[dict[str, str]] = {
    "window": (
        "Довжина, сума, максимум і початок серії надходять уже порахованими ковзним вікном "
        "30 днів (RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND CURRENT ROW). Кожен рядок silver "
        "дає власне вікно, тому група (buyer_id, supplier_id, cpv5) описується максимумом довжини "
        "по своїх рядках, а не сумою вікон."
    ),
    "crosses_threshold": (
        "Ознака означає, що сума серії потрапила у смугу порога, якого не досяг жоден окремий "
        "договір вікна: поодинці процедури лишалися під порогом, разом - ні. Поріг береться за сумою "
        "серії (найвищий, не більший за неї), а не за сумою окремого договору."
    ),
    "regime_split": (
        "Серія, що почалася в одному режимі порогів і закінчилася в іншому, виключається: поріг для "
        "її початку й для її закриття різний, тож твердження про перетин не визначене. Межі режимів "
        "не задані в коді датами - розбіжність threshold_kop і regime_threshold_kop виявляє їх сама, "
        "порівнюючи resolve() на початку й на кінці вікна. Причина рахується незалежно від інших "
        "(exclusions), тому рядок може одночасно підпадати під regime_split і, наприклад, під "
        "deferred_disclosure, якщо вікно перетинає межу режиму всередині вже виключеного deferred-"
        "періоду - нуль n_rows у конкретному прогоні означає лише, що жодна серія цих даних не "
        "перетнула межу, а не що механізм структурно на це нездатний."
    ),
    "exclusions": (
        "Кожне виключення рахується незалежно від інших, тому рядок може підпадати під кілька причин "
        "одночасно, а сума часток може перевищувати частку excluded_rows - це очікувано, а не помилка "
        "підрахунку. Виняток - no_threshold: він фіксується лише тоді, коли інших причин немає, бо "
        "інакше дублював би вже названу."
    ),
    "voluntary": (
        "Серії, що цілком лежать під найнижчим порогом, розкриваються добровільно з 19.10.2022 "
        "(disclosure = voluntary у thresholds.csv), тому їх кількість - нижня оцінка: саме дроблені "
        "дрібні договори мають найбільший стимул не потрапити у звітність."
    ),
}


class Exclusion(StrEnum):
    """Причини виключення рядка з індикатора; кожна рахується окремо й звітується часткою."""

    NON_UAH = "non_uah"
    AMBIGUOUS_WINDOW = "ambiguous_window"
    DEFERRED_DISCLOSURE = "deferred_disclosure"
    SUPPLIER_UNKNOWN = "supplier_unknown"
    NO_CATEGORY = "no_category"
    NO_VALUE = "no_value"
    NO_THRESHOLD = "no_threshold"
    REGIME_SPLIT = "regime_split"


@dataclass(slots=True, frozen=True)
class SplittingRecord:
    """Рядок серії (buyer_id, supplier_id, cpv5) разом із числами ковзного вікна, порахованими в SQL."""

    buyer_id: str
    supplier_id: str | None
    cpv5: str
    currency: str | None = None
    regime_date: date | None = None
    category: str | None = None
    value_kop: int | None = None
    series_length: int | None = None
    series_sum_kop: int | None = None
    series_max_value_kop: int | None = None
    series_start_date: date | None = None
    threshold_kop: int | None = None
    regime_threshold_kop: int | None = None
    floor_disclosure: str | None = None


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
class SplittingReport:
    """Результат індикатора: розподіл довжин серій за групами й облік обов'язкових виключень."""

    input_rows: int
    retained_rows: int
    exclusions: tuple[ExclusionCount, ...]
    groups_total: int
    groups_3plus: int
    series_length_histogram: tuple[tuple[int, int], ...]
    crosses_threshold_rows: int
    groups_crossing_threshold: int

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
            "groups": {
                "total": self.groups_total,
                "with_3_plus": self.groups_3plus,
                "share_3_plus": _share(self.groups_3plus, self.groups_total),
            },
            "series_length_histogram": [
                {"series_length": length, "n_groups": groups} for length, groups in self.series_length_histogram
            ],
            # crosses_threshold_rows рахує рядки-вікна (кожен договір серії дає власне вікно), тому
            # довша серія природно дає більше одиниць, ніж серій насправді перетнули поріг;
            # groups_crossing_threshold - скільки різних груп (серій) зробили це хоча б раз.
            "crosses_threshold_rows": self.crosses_threshold_rows,
            "groups_crossing_threshold": self.groups_crossing_threshold,
            "notes": _NOTES,
        }


def crosses_threshold(series_max_value_kop: int, threshold_kop: int) -> bool:
    """Поріг серії вищий за найбільший окремий договір вікна: поодинці під порогом, разом - над ним."""
    return threshold_kop > series_max_value_kop


def exclusions(record: SplittingRecord) -> frozenset[Exclusion]:
    """Усі причини виключення рядка; рахуються незалежно, бо частка кожної звітується окремо."""
    reasons: set[Exclusion] = set()
    start = record.series_start_date
    if record.currency != _UAH:
        reasons.add(Exclusion.NON_UAH)
    # Вікно 01.01-27.02.2022: поріг залежить від типу замовника, а його в датасеті немає
    if start is not None and TIER0_AMBIGUOUS_WINDOW[0] <= start <= TIER0_AMBIGUOUS_WINDOW[1]:
        reasons.add(Exclusion.AMBIGUOUS_WINDOW)
    if record.floor_disclosure == _DEFERRED:
        reasons.add(Exclusion.DEFERRED_DISCLOSURE)
    # Сервісний шар нормалізує заглушки edrpou_placeholders.csv (action=exclude) у None
    # ще до побудови запису: домен лише бачить наслідок - порожній код постачальника.
    # Без цього група (buyer, "0000000000", cpv5) об'єднала б непов'язаних контрагентів
    # у фіктивну серію дроблення.
    if not record.supplier_id:
        reasons.add(Exclusion.SUPPLIER_UNKNOWN)
    if record.category is None:
        reasons.add(Exclusion.NO_CATEGORY)
    # Порожнє будь-яке з полів вікна означає одне й те саме: рядок не отримав чисел від SQL
    if (
        record.value_kop is None
        or record.series_length is None
        or record.series_sum_kop is None
        or record.series_max_value_kop is None
        or record.regime_date is None
        or start is None
    ):
        reasons.add(Exclusion.NO_VALUE)
    # Залишковий випадок: дата поза покриттям довідника. Фіксується лише за відсутності інших
    # причин, бо там, де поріг не порахований через валюту, категорію чи брак чисел, причина вже названа.
    if not reasons and record.threshold_kop is None:
        reasons.add(Exclusion.NO_THRESHOLD)
    if (
        record.threshold_kop is not None
        and record.regime_threshold_kop is not None
        and record.threshold_kop != record.regime_threshold_kop
    ):
        reasons.add(Exclusion.REGIME_SPLIT)
    return frozenset(reasons)


def summarise(records: Iterable[SplittingRecord]) -> SplittingReport:
    """Один прохід по рядках: облік виключень, а на вцілілих - максимальна довжина серії за групами."""
    counts: dict[Exclusion, int] = dict.fromkeys(Exclusion, 0)
    longest: dict[tuple[str, str | None, str], int] = {}
    crossing_groups: set[tuple[str, str | None, str]] = set()
    input_rows = retained_rows = crossing_rows = 0

    for record in records:
        input_rows += 1
        reasons = exclusions(record)
        for reason in reasons:
            counts[reason] += 1
        length, top, threshold = record.series_length, record.series_max_value_kop, record.threshold_kop
        # Порожні поля вже дали NO_VALUE або NO_THRESHOLD; перевірка лишається для звуження типу
        if reasons or length is None or top is None or threshold is None:
            continue

        retained_rows += 1
        # Група описується найдовшим своїм вікном: сусідні рядки серії дають вкладені вікна
        group = (record.buyer_id, record.supplier_id, record.cpv5)
        longest[group] = max(longest.get(group, length), length)
        if crosses_threshold(top, threshold):
            crossing_rows += 1
            crossing_groups.add(group)

    histogram = Counter(longest.values())
    return SplittingReport(
        input_rows=input_rows,
        retained_rows=retained_rows,
        exclusions=tuple(
            ExclusionCount(reason=reason, n_rows=rows, share=_share(rows, input_rows))
            for reason, rows in counts.items()
        ),
        groups_total=len(longest),
        groups_3plus=sum(1 for length in longest.values() if length >= _LONG_SERIES),
        series_length_histogram=tuple(sorted(histogram.items())),
        crosses_threshold_rows=crossing_rows,
        groups_crossing_threshold=len(crossing_groups),
    )


def _share(part: int, total: int) -> float:
    """Частка від загальної кількості; порожній вхід дає 0.0, а не ділення на нуль."""
    return part / total if total else 0.0
