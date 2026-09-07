from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from statistics import median
from typing import Any, Final

from varta.core.exceptions import SchemaError

_UAH: Final = "UAH"
_DEFERRED: Final = "deferred"

_NOTES: Final[dict[str, str]] = {
    "hhi": (
        "Індекс Герфіндаля-Гіршмана подано у шкалі 0..1: сума квадратів часток постачальників за сумою "
        "портфеля. Один постачальник на 100 % дає 1.0, n рівних постачальників - 1/n. Множник 10^4 "
        "(шкала 0..10000) не застосовується ніде у звіті, тому числа не порівнюються напряму з галузевими "
        "порогами антимонопольних відомств, записаними у тій шкалі. Портфель із нульовою сумою дає null, "
        "а не нуль: частки 0/0 не визначені, а нуль читався б як гранично конкурентний портфель."
    ),
    "shares": (
        "Частки рахуються за сумою договору (award_value_kop, цілі копійки), а не за очікуваною вартістю "
        "(tender_value_kop) і не за кількістю договорів: концентрація - це вже сплачені гроші, а не заявка на "
        "закупівлю, тому конвенція 'поріг зіставляється з tender_value' (CLAUDE.md §3) сюди не переноситься. "
        "Частка завжди в межах одного портфеля: та сама пара (замовник, постачальник) в іншого замовника дає "
        "іншу частку. Частка кожного постачальника лишається в Portfolio.shares; у метрики виноситься лише "
        "найбільша, щоб обсяг звіту не залежав від кількості контрагентів."
    ),
    "placeholders": (
        "Заглушки ЄДРПОУ постачальника нормалізує сервісний шар у None ще до побудови запису: домен бачить "
        "лише наслідок - порожній код - і виключає рядок з групи (supplier_unknown). Без цього рядки "
        "непов'язаних контрагентів злилися б в одного фіктивного постачальника й дали б завищений HHI. Те саме "
        "виключення застосовується і до buyer_id: код, не підтверджений формою юрособи (IdentifierClassifier), "
        "нормалізується в None й дає no_buyer - у портфелі замовника не повинно лишитися РНОКПП чи паспортних "
        "форм (CLAUDE.md §4, персональні дані не потрапляють у reports/)."
    ),
    "exclusions": (
        "Кожне виключення рахується незалежно від інших, тому рядок може підпадати під кілька причин "
        "одночасно, а сума часток може перевищувати частку excluded_rows - це очікувано, а не помилка "
        "підрахунку."
    ),
    "cpv5": (
        "Рядок без CPV5 входить у портфель замовника загалом, але CPV5-групи не утворює: частка 'у межах "
        "CPV5' для невідомої категорії не визначена. Тому сума портфелів по CPV5 не зобов'язана дорівнювати "
        "портфелю замовника."
    ),
    "empty_portfolio": (
        "Замовник, усі рядки якого виключено, у звіті відсутній: нульовий портфель не показується як HHI = 0, "
        "бо це читалося б як досконала конкуренція замість відсутності даних."
    ),
    "deferred": (
        "Вікно 28.02-18.10.2022 (disclosure = deferred у thresholds.csv) виключене повністю: у ньому "
        "опубліковані лише самовідібрані прямі договори, тому склад портфеля замовника, який їх розкрив, і "
        "того, який не розкрив, непорівнянний - без фільтра HHI цих замовників стояли б поруч як однорідні."
    ),
    "period": (
        "Портфель рахується за весь період каркасу (2022-2025), без часової межі на дату процедури: це "
        "описовий агрегат для звіту, а не готова ознака. Пряме використання як ознаки IND-5 дало б витік "
        "майбутнього в кожен рядок замовника (todo.md IND-5 забороняє саме це для buyers.csv/suppliers.csv) - "
        "щоб уникнути того самого дефекту тут, IND-5 має перерахувати частки й HHI у вікні до дати процедури, "
        "а не читати цей звіт напряму."
    ),
}


class Exclusion(StrEnum):
    """Причини виключення рядка з індикатора; кожна рахується окремо й звітується часткою."""

    NON_UAH = "non_uah"
    SUPPLIER_UNKNOWN = "supplier_unknown"
    NO_VALUE = "no_value"
    NO_BUYER = "no_buyer"
    DEFERRED_DISCLOSURE = "deferred_disclosure"


@dataclass(slots=True, frozen=True)
class ConcentrationRecord:
    """Рядок портфеля: одна процедура замовника з нормалізованим кодом постачальника й сумою в копійках."""

    buyer_id: str
    supplier_id: str | None = None
    cpv5: str | None = None
    currency: str | None = None
    value_kop: int | None = None
    floor_disclosure: str | None = None


@dataclass(slots=True, frozen=True)
class SupplierShare:
    """Частка одного постачальника в портфелі за сумою; None - портфель із нульовою сумою."""

    supplier_id: str
    total_value_kop: int
    share: float | None


@dataclass(slots=True, frozen=True)
class Portfolio:
    """Портфель однієї групи: замовник загалом (cpv5 = None) або замовник у межах одного CPV5."""

    buyer_id: str
    cpv5: str | None
    supplier_totals: tuple[tuple[str, int], ...]

    @property
    def total_value_kop(self) -> int:
        """Сума портфеля в цілих копійках."""
        return sum(value for _, value in self.supplier_totals)

    @property
    def n_suppliers(self) -> int:
        """Скільки різних постачальників утримано в портфелі."""
        return len(self.supplier_totals)

    @property
    def shares(self) -> tuple[SupplierShare, ...]:
        """Частки постачальників за сумою, від найбільшої; нульова сума робить частку невизначеною."""
        total = self.total_value_kop
        return tuple(
            SupplierShare(supplier_id=supplier, total_value_kop=value, share=value / total if total else None)
            for supplier, value in self.supplier_totals
        )

    @property
    def hhi(self) -> float | None:
        """HHI портфеля у шкалі 0..1 (див. _NOTES['hhi'])."""
        return herfindahl(value for _, value in self.supplier_totals)

    @property
    def top_supplier_id(self) -> str | None:
        """Код найбільшого за сумою постачальника; None - порожній портфель."""
        return self.supplier_totals[0][0] if self.supplier_totals else None

    @property
    def top_supplier_share(self) -> float | None:
        """Частка найбільшого постачальника: концентрація одним числом поряд із HHI."""
        return self.shares[0].share if self.supplier_totals else None

    def as_dict(self) -> dict[str, Any]:
        """Портфель у форматі метрик; ключ cpv5 опускається для портфеля замовника загалом."""
        keys = {"cpv5": self.cpv5} if self.cpv5 is not None else {}
        return (
            {"buyer_id": self.buyer_id}
            | keys
            | {
                "n_suppliers": self.n_suppliers,
                "total_value_kop": self.total_value_kop,
                "hhi": self.hhi,
                "top_supplier_id": self.top_supplier_id,
                "top_supplier_share": self.top_supplier_share,
            }
        )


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
class ConcentrationReport:
    """Результат індикатора: портфелі замовників у двох розрізах і облік обов'язкових виключень."""

    input_rows: int
    retained_rows: int
    exclusions: tuple[ExclusionCount, ...]
    by_buyer: tuple[Portfolio, ...]
    by_buyer_cpv5: tuple[Portfolio, ...]

    @property
    def excluded_rows(self) -> int:
        """Скільки рядків не потрапило в індикатор через обов'язкові виключення."""
        return self.input_rows - self.retained_rows

    @property
    def _hhi_values(self) -> tuple[float, ...]:
        """HHI визначених (непорожніх, ненульових) портфелів замовників, без сортування."""
        return tuple(portfolio.hhi for portfolio in self.by_buyer if portfolio.hhi is not None)

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI.

        Summary - агреговані числа, які можна цитувати напряму: без нього єдиний спосіб отримати
        медіану чи частку монопольних портфелів - порахувати вручну з масиву by_buyer (CLAUDE.md §9,
        числа в reports/ не рахуються руками).
        """
        values = self._hhi_values
        return {
            "input_rows": self.input_rows,
            "retained_rows": self.retained_rows,
            "excluded_rows": self.excluded_rows,
            "exclusions": [item.as_dict() for item in self.exclusions],
            "summary": {
                "n_buyers": len(self.by_buyer),
                "n_buyers_with_hhi": len(values),
                "hhi_mean": sum(values) / len(values) if values else None,
                "hhi_median": median(values) if values else None,
                "share_single_supplier": sum(1 for v in values if v == 1.0) / len(values) if values else None,
            },
            "by_buyer": [item.as_dict() for item in self.by_buyer],
            "by_buyer_cpv5": [item.as_dict() for item in self.by_buyer_cpv5],
            "notes": _NOTES,
        }


def herfindahl(supplier_totals: Iterable[int]) -> float | None:
    """Сума квадратів часток постачальників за сумою портфеля, шкала 0..1 (не 0..10000).

    None - портфель порожній або має нульову суму: частки 0/0 не визначені.
    """
    values = tuple(supplier_totals)
    if any(value < 0 for value in values):
        raise SchemaError(f"concentration: сума постачальника має бути невід'ємною, отримано {values}")
    total = sum(values)
    if total <= 0:
        return None
    return sum((value / total) ** 2 for value in values)


def exclusions(record: ConcentrationRecord) -> frozenset[Exclusion]:
    """Усі причини виключення рядка; рахуються незалежно, бо частка кожної звітується окремо."""
    reasons: set[Exclusion] = set()
    if record.currency != _UAH:
        reasons.add(Exclusion.NON_UAH)
    # Заглушки ЄДРПОУ сервісний шар уже нормалізував у None: домен бачить лише порожній код
    if not record.supplier_id:
        reasons.add(Exclusion.SUPPLIER_UNKNOWN)
    # Нуль - відома сума, а не її відсутність, тому виключаються тільки порожня й від'ємна
    if record.value_kop is None or record.value_kop < 0:
        reasons.add(Exclusion.NO_VALUE)
    # buyer_id, не підтверджений формою юрособи (РНОКПП/паспорт/OTHER), сервісний шар теж нормалізував у None
    if not record.buyer_id:
        reasons.add(Exclusion.NO_BUYER)
    if record.floor_disclosure == _DEFERRED:
        reasons.add(Exclusion.DEFERRED_DISCLOSURE)
    return frozenset(reasons)


def summarise(records: Iterable[ConcentrationRecord]) -> ConcentrationReport:
    """Один прохід по рядках: облік виключень, а на вцілілих - суми за постачальниками у двох розрізах."""
    counts: dict[Exclusion, int] = dict.fromkeys(Exclusion, 0)
    by_buyer: defaultdict[str, Counter[str]] = defaultdict(Counter)
    by_cpv5: defaultdict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    input_rows = retained_rows = 0

    for record in records:
        input_rows += 1
        reasons = exclusions(record)
        for reason in reasons:
            counts[reason] += 1
        supplier, value = record.supplier_id, record.value_kop
        # Порожні поля вже дали причину; перевірка лишається для звуження типу
        if reasons or not supplier or value is None:
            continue

        retained_rows += 1
        by_buyer[record.buyer_id][supplier] += value
        # Рядок без CPV5 лишається в портфелі замовника, але розрізу за категорією не утворює
        if record.cpv5:
            by_cpv5[(record.buyer_id, record.cpv5)][supplier] += value

    return ConcentrationReport(
        input_rows=input_rows,
        retained_rows=retained_rows,
        exclusions=tuple(
            ExclusionCount(reason=reason, n_rows=rows, share=_share(rows, input_rows))
            for reason, rows in counts.items()
        ),
        by_buyer=tuple(_portfolio(buyer_id, None, totals) for buyer_id, totals in sorted(by_buyer.items())),
        by_buyer_cpv5=tuple(_portfolio(buyer_id, cpv5, totals) for (buyer_id, cpv5), totals in sorted(by_cpv5.items())),
    )


def _portfolio(buyer_id: str, cpv5: str | None, totals: Mapping[str, int]) -> Portfolio:
    """Портфель із сум за постачальниками; порядок - за спаданням суми, далі за кодом, щоб звіт був сталим."""
    ordered = tuple(sorted(totals.items(), key=lambda item: (-item[1], item[0])))
    return Portfolio(buyer_id=buyer_id, cpv5=cpv5, supplier_totals=ordered)


def _share(part: int, total: int) -> float:
    """Частка від загальної кількості; порожній вхід дає 0.0, а не ділення на нуль."""
    return part / total if total else 0.0
