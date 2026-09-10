from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from statistics import median
from typing import Final

from varta.core.exceptions import SchemaError

_DECEMBER: Final = 12
_Q4_MONTHS: Final = frozenset({10, 11, 12})
_DEFERRED: Final = "deferred"
_NO_DATES: Final[tuple[date, ...]] = ()


@dataclass(slots=True, frozen=True)
class TemporalRecord:
    """Процедура в термінах часових і контрагентських ознак: дати, замовник, постачальник, регіони."""

    tender_id: str
    buyer_id: str
    supplier_id: str | None
    # regime_date приходить із bronze уже в київському календарі (_date_expr конвертує момент у
    # Europe/Kyiv), тому місяць і квартал беруться з дати напряму, без повторної конвертації.
    regime_date: date
    award_date: date | None
    # Режим розкриття на дату процедури, як у TenderRecord bunching.py: mandatory | voluntary | deferred
    floor_disclosure: str | None
    buyer_region: str | None
    supplier_region: str | None


@dataclass(slots=True, frozen=True)
class TemporalFeatures:
    """Ознаки одного тендера; кожне None має рівно одну причину, названу тут."""

    tender_id: str
    december_weight: float | None
    q4_weight: float | None
    days_to_award: int | None
    supplier_age_days: int | None
    is_cross_region: bool | None


def anomaly_weight(monthly_counts: Sequence[int]) -> float:
    """Перевищення поточного місяця (останній елемент) над медіаною місяців 1..M, у частках згладженої медіани.

    Від'ємне перевищення зрізається в 0.0: ознака вимірює сплеск наприкінці року, а не провал. Медіана
    згладжена додаванням 1 у знаменнику (адитивне згладжування), а не зупинена на фіксованому значенні:
    "освоєння бюджету наприкінці року" саме й проявляється як сплеск на тлі майже нульової активності
    решту року, і замовник з 1 процедурою за рік і замовник із 40 у грудні мають лишатися розрізненними,
    а не колапсувати в те саме число. Розрідженого замовника (медіана 0) це залишає на іншій шкалі, ніж
    щільного, - вирівнювання шкал між ознаками відбувається пізніше, робастною нормалізацією IND-5.
    """
    if not monthly_counts:
        raise SchemaError("temporal: аномальність місяця не визначена для порожньої послідовності лічильників")
    baseline = median(monthly_counts)
    current = monthly_counts[-1]
    return max(0.0, (current - baseline) / (baseline + 1))


def features(
    records: Iterable[TemporalRecord], *, blackout_months: set[tuple[int, int]] | None = None
) -> list[TemporalFeatures]:
    """Ознаки на кожен вхідний рядок у порядку входу; групові статистики рахуються з усього набору.

    Аномальність місяця й вік постачальника рахуються відносно історії, наявної саме в цьому виклику:
    виклик на неповному зрізі (за рік, за партію) звужує базу для медіани й може обнулити вік
    постачальника, що вже мав історію поза зрізом. Для коректних значень виклик має отримувати повну
    релевантну історію замовника й постачальника, а не довільну партію.

    blackout_months - календарні (рік, місяць), що їх накриває смуга disclosure=deferred: місяць без
    жодного рядка в такому вікні не є виміряним нулем, а домен дат вікна не знає, тому їх називає сервіс.
    """
    rows = list(records)
    blackout = frozenset(blackout_months or ())
    monthly: dict[tuple[str, int, int], list[date]] = {}
    # Місяці, де трапився хоч один рядок deferred: у вікні 28.02-18.10.2022 прямі договори не
    # оприлюднювалися, тому їх кількість описує дію закону, а не активність замовника.
    # `voluntary` (сукупність до 50 тис. з 19.10.2022) свідомо не виключається так само: на відміну від
    # deferred вона не зникає з даних, а самовідбирається, тому лишається в базі як
    # нижня оцінка - той самий підхід, що й у bunching.py/splitting.py, а не мовчазний недогляд.
    deferred_months: set[tuple[str, int, int]] = set()
    # Перша поява замовника в цьому наборі: місяці до неї не є "виміряним нулем" - замовник у них
    # ще не з'явився в даних, тому базу медіани вони псували б так само, як deferred-місяці.
    buyer_first_seen: dict[str, date] = {}
    # Перша поява постачальника - мінімум award_date по всьому набору. Вік теж рахується на award_date,
    # і саме спільна вісь робить мінімум не пізнішим за дату рядка, тобто вільним від майбутнього.
    first_seen: dict[str, date] = {}
    for row in rows:
        if row.buyer_id:
            key = (row.buyer_id, row.regime_date.year, row.regime_date.month)
            if row.floor_disclosure == _DEFERRED:
                deferred_months.add(key)
            else:
                monthly.setdefault(key, []).append(row.regime_date)
            known_buyer = buyer_first_seen.get(row.buyer_id)
            if known_buyer is None or row.regime_date < known_buyer:
                buyer_first_seen[row.buyer_id] = row.regime_date
        # Рядок без award_date у кандидати не входить: датувати першу появу на цій осі нема чим
        if row.supplier_id and row.award_date is not None:
            known_supplier = first_seen.get(row.supplier_id)
            if known_supplier is None or row.award_date < known_supplier:
                first_seen[row.supplier_id] = row.award_date
    for dates in monthly.values():
        dates.sort()
    return [_row_features(row, monthly, deferred_months, blackout, buyer_first_seen, first_seen) for row in rows]


def _row_features(
    row: TemporalRecord,
    monthly: Mapping[tuple[str, int, int], Sequence[date]],
    deferred_months: set[tuple[str, int, int]],
    blackout_months: frozenset[tuple[int, int]],
    buyer_first_seen: Mapping[str, date],
    first_seen: Mapping[str, date],
) -> TemporalFeatures:
    """Ознаки одного рядка на вже порахованих групових статистиках."""
    december_weight, q4_weight = _month_weights(row, monthly, deferred_months, blackout_months, buyer_first_seen)
    return TemporalFeatures(
        tender_id=row.tender_id,
        december_weight=december_weight,
        q4_weight=q4_weight,
        # Від'ємний інтервал лишається як є: це сигнал дефекту дат у джерелі, а не нульова затримка
        days_to_award=None if row.award_date is None else (row.award_date - row.regime_date).days,
        # Вік - на дату договору (award_date), як заявлено в задачі; на цій же осі датується й перша
        # поява постачальника, інакше вік порівнював би дати з двох різних осей.
        supplier_age_days=(
            None
            if not row.supplier_id or row.award_date is None
            else (row.award_date - first_seen[row.supplier_id]).days
        ),
        is_cross_region=_cross_region(row.buyer_region, row.supplier_region),
    )


def _month_weights(
    row: TemporalRecord,
    monthly: Mapping[tuple[str, int, int], Sequence[date]],
    deferred_months: set[tuple[str, int, int]],
    blackout_months: frozenset[tuple[int, int]],
    buyer_first_seen: Mapping[str, date],
) -> tuple[float | None, float | None]:
    """Ваги грудня і Q4; None - код замовника невідомий або рядок у місяці вікна deferred (місяць видно неповністю)."""
    if not row.buyer_id or row.floor_disclosure == _DEFERRED:
        return None, None
    year, month = row.regime_date.year, row.regime_date.month
    # Календарний місяць рядка накритий смугою deferred (напр. розкритий "хвіст" жовтня 2022 після
    # 18-го чи 01-27.02.2022): решта місяця фізично відсутня в даних, тому й аномальність цього
    # місяця не оцінити - те саме None, що й для рядка з floor_disclosure=deferred. CLAUDE.md:
    # вікно 28.02-18.10.2022 виключається з усіх часових порівнянь.
    if (year, month) in blackout_months:
        return None, None
    first_seen = buyer_first_seen[row.buyer_id]
    # Вікно місяців 1..M цього ж року, без решти року: медіана з майбутніх місяців внесла б у ознаку
    # рядка інформацію, недоступну на дату процедури (заборона витоку - todo.md IND-5).
    counts = [
        count
        for index in range(1, month)
        if (count := _baseline(row.buyer_id, year, index, monthly, deferred_months, blackout_months, first_seen))
        is not None
    ]
    # Поточний місяць обрізається датою рядка включно: процедури, оприлюднені пізніше того ж місяця,
    # на цю дату ще не існували, тому в базу для порівняння не входять.
    counts.append(bisect_right(monthly.get((row.buyer_id, year, month), _NO_DATES), row.regime_date))
    weight = anomaly_weight(counts)
    return weight if month == _DECEMBER else 0.0, weight if month in _Q4_MONTHS else 0.0


def _baseline(
    buyer_id: str,
    year: int,
    month: int,
    monthly: Mapping[tuple[str, int, int], Sequence[date]],
    deferred_months: set[tuple[str, int, int]],
    blackout_months: frozenset[tuple[int, int]],
    buyer_first_seen: date,
) -> int | None:
    """Внесок завершеного місяця в базу медіани; None - місяць випадає з бази, а не зараховується нулем.

    Нуль тут означає справжню відсутність активності. Випадають випадки, які нулем не є: місяць,
    де трапився хоча б один deferred-рядок (чистий або змішаний з mandatory/voluntary на межі режиму,
    наприклад жовтень 2022 - deferred до 18-го, voluntary з 19-го: видимий залишок місяця описує
    закон, а не поведінку замовника, і рахувати його як повний місяць не можна); і місяць до першої
    появи замовника в цьому наборі (замовника ще немає в даних, а не немає активності). Місяць вікна
    deferred випадає й тоді, коли рядків у ньому немає зовсім, - але лише якщо сервіс назвав його в
    blackout_months, бо дат вікна домен не знає. Залишкова межа ознаки - тихі помісячні пропуски
    конкретного замовника поза вікном deferred: їх домен так само не відрізнить від виміряного нуля.
    """
    if date(year, month, 1) < buyer_first_seen.replace(day=1):
        return None
    key = (buyer_id, year, month)
    if key in deferred_months or (year, month) in blackout_months:
        return None
    dates = monthly.get(key)
    return len(dates) if dates else 0


def _cross_region(buyer_region: str | None, supplier_region: str | None) -> bool | None:
    """Регіони замовника й постачальника різні; None - хоча б один регіон невідомий."""
    if buyer_region is None or supplier_region is None:
        return None
    return buyer_region != supplier_region
