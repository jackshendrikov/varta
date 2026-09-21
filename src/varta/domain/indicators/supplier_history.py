from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import TIER0_AMBIGUOUS_WINDOW, ThresholdResolver

_DEFERRED = "deferred"


@dataclass(slots=True, frozen=True)
class SupplierObservation:
    """Поява постачальника в каркасі: рядок, код постачальника і ретроспективна дата відліку."""

    tender_id: str
    supplier_id: str
    # Дата відліку ретроспективної побудови - regime_date рядка. Вона може походити з dateModified, і
    # доступність полів процедури саме на цю дату не доведена, тому побудова називається ретроспективною,
    # а не прогнозною. Плейсхолдерні коди постачальника відсіює виклик: тут вони злилися б в одну історію.
    retrospective_reference_date: date


@dataclass(slots=True, frozen=True)
class SupplierHistoryFeatures:
    """Спостережена історія постачальника, видима рядкові на його дату відліку."""

    tender_id: str
    observed_age_days: int | None
    support: int
    left_censored: bool
    no_previous_history: bool


def observed_history(
    observations: Iterable[SupplierObservation], *, left_censor_window: tuple[date, date]
) -> list[SupplierHistoryFeatures]:
    """Ознаки історії на кожне вхідне спостереження в порядку входу; історія береться з усього набору.

    Рядкові видно лише появи строго раніші за його дату відліку: події одного дня не бачать одна одної, бо
    надійного порядку всередині дня в даних немає. Звідси append-future invariance - додавання пізніших
    рядків не змінює значень для ранішніх, тож перерахунок на розширеному каркасі відтворює попередні
    числа. Зворотне не так: набір, що починається пізніше, вкорочує спостережену історію, тому виклик має
    отримувати повний допустимий каркас, а не лише марковані чи збагачені рядки.
    """
    _check_window(left_censor_window)
    rows = list(observations)
    seen: dict[str, list[date]] = {}
    for row in rows:
        if not row.supplier_id:
            raise SchemaError("supplier_history: код постачальника обов'язковий - порожній злив би історії різних осіб")
        seen.setdefault(row.supplier_id, []).append(row.retrospective_reference_date)
    for dates in seen.values():
        dates.sort()
    return [_row_features(row, seen, left_censor_window) for row in rows]


def left_censor_window(resolver: ThresholdResolver) -> tuple[date, date]:
    """Вікно лівого цензурування: від початку каркаса до останнього дня смуги відкладеного розкриття.

    Дві причини дають те саме: до початку каркаса даних немає взагалі, а у вікні відкладеного розкриття
    прямі договори не оприлюднювалися. Перша поява в цих межах означає, що справжня могла бути й ранішою,
    тому вік постачальника там - нижня оцінка. Смуга deferred без наступної межі в довіднику кінця не має
    і вікна не подовжує: її тривалість була б здогадом.
    """
    start = TIER0_AMBIGUOUS_WINDOW[0]
    end = start
    for current, following in pairwise((start, *resolver.regime_boundaries())):
        if resolver.floor_disclosure(current) == _DEFERRED:
            end = max(end, following - timedelta(days=1))
    return start, end


def _row_features(
    row: SupplierObservation, seen: Mapping[str, Sequence[date]], window: tuple[date, date]
) -> SupplierHistoryFeatures:
    """Ознаки одного рядка на вже впорядкованих датах його постачальника."""
    dates = seen[row.supplier_id]
    # Ліва вставка відсікає рівні дати: подія того самого дня в історію рядка не входить.
    support = bisect_left(dates, row.retrospective_reference_date)
    first_seen = dates[0] if support else None
    return SupplierHistoryFeatures(
        tender_id=row.tender_id,
        observed_age_days=None if first_seen is None else (row.retrospective_reference_date - first_seen).days,
        support=support,
        # Без попередніх появ цензурування описує сам рядок: усередині вікна відсутність історії ні про
        # що не свідчить, бо ранішої історії там не видно нікому.
        left_censored=_in_window(first_seen or row.retrospective_reference_date, window),
        no_previous_history=support == 0,
    )


def _in_window(day: date, window: tuple[date, date]) -> bool:
    """Дата в межах вікна лівого цензурування; межі включні."""
    return window[0] <= day <= window[1]


def _check_window(window: tuple[date, date]) -> None:
    """Вікно лівого цензурування задається від ранішої дати до пізнішої."""
    if window[0] > window[1]:
        raise SchemaError(f"supplier_history: вікно цензурування {window[0]}..{window[1]} має від'ємну тривалість")
