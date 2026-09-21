from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from itertools import accumulate
from typing import Final

from varta.core.exceptions import SchemaError

_UAH: Final = "UAH"
_DEFERRED: Final = "deferred"


class PairExclusion(StrEnum):
    """Причина, з якої рядок лишається без ознак історії пари; відрізняє виключення від спостереженого нуля."""

    DEFERRED_DISCLOSURE = "deferred_disclosure"


@dataclass(slots=True, frozen=True)
class PairObservation:
    """Подія взаємодії пари (замовник, постачальник) у каркасі на ретроспективну дату відліку.

    Коди замовника й постачальника нормалізує виклик: заглушки та непідтверджені форми він уже звів до
    порожнього рядка, який тут відхиляється, бо злив би історії різних осіб в одну. Сума - цілі копійки.
    """

    tender_id: str
    buyer_id: str
    supplier_id: str
    retrospective_reference_date: date
    currency: str | None = None
    award_value_kop: int | None = None
    disclosure: str | None = None


@dataclass(slots=True, frozen=True)
class PairWindowFeatures:
    """Історія пари у вікні [d - window_days, d - 1] днів до дати відліку рядка."""

    window_days: int
    pair_prior_count: int
    pair_prior_value_kop: int
    supplier_share_in_buyer: float | None
    buyer_supplier_diversity: int
    supplier_buyer_diversity: int
    buyer_history_support: int
    censored: bool


@dataclass(slots=True, frozen=True)
class PairHistoryFeatures:
    """Ознаки історії взаємодії для одного рядка каркаса: віконні плюс дві безвіконні."""

    tender_id: str
    pair_first_time: bool | None
    pair_days_since_last: int | None
    windows: tuple[PairWindowFeatures, ...]
    # Непорожнє - рядок виключено з побудови, тому всі ознаки пакета відсутні за причиною, а не за даними.
    excluded_reason: PairExclusion | None = None

    def window(self, window_days: int) -> PairWindowFeatures:
        """Ознаки названого вікна; не рахованого вікна не існує, і мовчазним нулем воно не підміняється."""
        for item in self.windows:
            if item.window_days == window_days:
                return item
        raise SchemaError(f"pair_history: вікно {window_days} днів для рядка '{self.tender_id}' не рахувалося")


def pair_history(
    observations: Iterable[PairObservation], *, windows: Sequence[int] = (90, 365), censor_window: tuple[date, date]
) -> list[PairHistoryFeatures]:
    """Ознаки історії пари на кожен вхідний рядок у порядку входу; історія береться з усього набору.

    Рядкові видно лише події строго ранішого дня: надійного порядку всередині дня в даних немає, тому
    події однієї дати не бачать одна одної. Звідси append-future invariance - пізніші рядки не змінюють
    значень для ранішніх. Режим відкладеного розкриття виключається двічі: такий рядок не є спостереженою
    подією і сам ознак не дістає, бо прямі договори за постановою 169 не оприлюднювалися, і нуль у його
    історії означав би відсутність взаємодії замість відсутності даних. Натомість mandatory і voluntary
    спільну історію не розділяють: режим розкриття не є ключем партиціювання, інакше та сама пара мала б
    дві незалежні історії й обидві були б коротшими за спостережену. Різницю режимів несе censored.

    censor_window - вікно лівого цензурування (supplier_history.left_censor_window); вікно, що його
    досягає, позначається прапорцем, бо нуль подій у ньому не є спостереженим.
    """
    _check_windows(windows)
    _check_censor_window(censor_window)
    rows = list(observations)
    events = _admissible_events(rows)
    by_pair = _series(events, lambda event: (event.buyer_id, event.supplier_id))
    by_buyer = _series(events, lambda event: event.buyer_id)
    by_supplier = _series(events, lambda event: event.supplier_id)
    return [_row_features(row, windows, censor_window, by_pair, by_buyer, by_supplier) for row in rows]


@dataclass(slots=True, frozen=True)
class _Event:
    """Подія, допущена в історію: дата, контрагенти і сума, придатна до додавання."""

    day: date
    buyer_id: str
    supplier_id: str
    value_kop: int


@dataclass(slots=True, frozen=True)
class _Series:
    """Події однієї групи, впорядковані за датою, з префіксними сумами для зрізу вікна."""

    days: tuple[date, ...]
    buyers: tuple[str, ...]
    suppliers: tuple[str, ...]
    prefix_value_kop: tuple[int, ...]


_EMPTY: Final = _Series(days=(), buyers=(), suppliers=(), prefix_value_kop=(0,))


def _admissible_events(rows: Sequence[PairObservation]) -> list[_Event]:
    """Події історії з вхідних рядків: без відкладеного розкриття й без повторів того самого ключа.

    Ключ події - (процедура, замовник, постачальник). Повтор ключа означає дубль входу, а не другу
    взаємодію, і в історію входить один раз: інакше кількість і сума пари подвоїлися б. Та сама процедура
    з різними постачальниками дає різні ключі, тому багатопостачальницька процедура не зливається в одну
    подію, а її гроші не рахуються двічі - кожен рядок несе власну суму договору.
    """
    seen: dict[tuple[str, str, str], PairObservation] = {}
    for row in rows:
        _check_identifiers(row)
        if row.disclosure == _DEFERRED:
            continue
        key = (row.tender_id, row.buyer_id, row.supplier_id)
        kept = seen.setdefault(key, row)
        if kept != row:
            raise SchemaError(f"pair_history: подія '{row.tender_id}' повторюється з різними значеннями")
    return [
        _Event(
            day=row.retrospective_reference_date,
            buyer_id=row.buyer_id,
            supplier_id=row.supplier_id,
            value_kop=_value_kop(row),
        )
        for row in seen.values()
    ]


def _value_kop(row: PairObservation) -> int:
    """Сума, придатна до додавання: лише гривня і невід'ємне значення, решта дає нуль.

    Нуль тут - не нульовий договір: сума в іншій валюті непорівнянна (курсу на дату довідник не знає), а
    відсутня чи від'ємна - невідома. Подія однаково лишається в лічильнику, тож кількість поруч із сумою
    відрізняє невідому вартість від справді нульової.
    """
    value = row.award_value_kop
    if row.currency != _UAH or value is None or value < 0:
        return 0
    return value


def _series[K](events: Sequence[_Event], key: Callable[[_Event], K]) -> dict[K, _Series]:
    """Події, згруповані заданим ключем і впорядковані за датою, з префіксними сумами."""
    grouped: dict[K, list[_Event]] = {}
    for event in events:
        grouped.setdefault(key(event), []).append(event)
    return {name: _build_series(sorted(group, key=lambda event: event.day)) for name, group in grouped.items()}


def _build_series(events: Sequence[_Event]) -> _Series:
    """Паралельні кортежі однієї групи; префіксна сума дає суму вікна за дві операції."""
    return _Series(
        days=tuple(event.day for event in events),
        buyers=tuple(event.buyer_id for event in events),
        suppliers=tuple(event.supplier_id for event in events),
        prefix_value_kop=tuple(accumulate((event.value_kop for event in events), initial=0)),
    )


def _row_features(
    row: PairObservation,
    windows: Sequence[int],
    censor_window: tuple[date, date],
    by_pair: Mapping[tuple[str, str], _Series],
    by_buyer: Mapping[str, _Series],
    by_supplier: Mapping[str, _Series],
) -> PairHistoryFeatures:
    """Ознаки одного рядка на вже впорядкованих подіях; рядок відкладеного розкриття їх не дістає."""
    if row.disclosure == _DEFERRED:
        return PairHistoryFeatures(
            tender_id=row.tender_id,
            pair_first_time=None,
            pair_days_since_last=None,
            windows=(),
            excluded_reason=PairExclusion.DEFERRED_DISCLOSURE,
        )
    day = row.retrospective_reference_date
    pair = by_pair.get((row.buyer_id, row.supplier_id), _EMPTY)
    buyer = by_buyer.get(row.buyer_id, _EMPTY)
    supplier = by_supplier.get(row.supplier_id, _EMPTY)
    # Ліва вставка відсікає рівні дати: подія того самого дня в історію рядка не входить.
    prior = bisect_left(pair.days, day)
    return PairHistoryFeatures(
        tender_id=row.tender_id,
        # Перша взаємодія рахується на всій допустимій історії, а не у вікні: подія за межами 365 днів
        # робить пару знайомою, і нуль у вікні тоді описує паузу, а не початок стосунків.
        pair_first_time=prior == 0,
        pair_days_since_last=None if prior == 0 else (day - pair.days[prior - 1]).days,
        windows=tuple(_window_features(item, day, censor_window, pair, buyer, supplier) for item in windows),
    )


def _window_features(
    window_days: int, day: date, censor_window: tuple[date, date], pair: _Series, buyer: _Series, supplier: _Series
) -> PairWindowFeatures:
    """Ознаки одного вікна; межі [day - window_days, day - 1] включні з обох боків."""
    start = day - timedelta(days=window_days)
    pair_lo, pair_hi = _span(pair, start, day)
    buyer_lo, buyer_hi = _span(buyer, start, day)
    supplier_lo, supplier_hi = _span(supplier, start, day)
    pair_value = pair.prefix_value_kop[pair_hi] - pair.prefix_value_kop[pair_lo]
    buyer_value = buyer.prefix_value_kop[buyer_hi] - buyer.prefix_value_kop[buyer_lo]
    return PairWindowFeatures(
        window_days=window_days,
        pair_prior_count=pair_hi - pair_lo,
        pair_prior_value_kop=pair_value,
        # Портфель замовника з нульовою сумою робить частку невизначеною: 0/0 читалося б як нульова частка
        # постачальника, тобто як спостережена відсутність, а не як невідомі суми вікна.
        supplier_share_in_buyer=pair_value / buyer_value if buyer_value > 0 else None,
        buyer_supplier_diversity=len(set(buyer.suppliers[buyer_lo:buyer_hi])),
        supplier_buyer_diversity=len(set(supplier.buyers[supplier_lo:supplier_hi])),
        buyer_history_support=buyer_hi - buyer_lo,
        # Досить початку вікна: все, що лежить до кінця вікна цензурування, не вважаємо повністю
        # спостереженим. Окремо переданий початок фіксує коректність межі та покриває вікна до каркаса.
        censored=start <= censor_window[1],
    )


def _span(series: _Series, start: date, day: date) -> tuple[int, int]:
    """Межі зрізу подій групи: від першої події вікна до першої події дня відліку."""
    return bisect_left(series.days, start), bisect_left(series.days, day)


def _check_windows(windows: Sequence[int]) -> None:
    """Перелік вікон: непорожній, додатні довжини, без повторів (повтор дав би дві однойменні колонки)."""
    if not windows:
        raise SchemaError("pair_history: перелік вікон порожній - ознаки пакета не мали б жодної колонки")
    for window in windows:
        if window <= 0:
            raise SchemaError(f"pair_history: довжина вікна має бути додатною, отримано {window}")
    if len(set(windows)) != len(windows):
        raise SchemaError(f"pair_history: вікна повторюються: {tuple(windows)}")


def _check_censor_window(window: tuple[date, date]) -> None:
    """Вікно лівого цензурування задається від ранішої дати до пізнішої."""
    if window[0] > window[1]:
        raise SchemaError(f"pair_history: вікно цензурування {window[0]}..{window[1]} має від'ємну тривалість")


def _check_identifiers(row: PairObservation) -> None:
    """Обидва коди пари обов'язкові: порожній злив би історії різних замовників або постачальників."""
    if not row.supplier_id:
        raise SchemaError(f"pair_history: код постачальника обов'язковий, рядок '{row.tender_id}' його не має")
    if not row.buyer_id:
        raise SchemaError(f"pair_history: код замовника обов'язковий, рядок '{row.tender_id}' його не має")
