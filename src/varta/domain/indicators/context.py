from bisect import bisect_right
from datetime import date
from math import log1p
from typing import Final

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import ThresholdResolver

_UAH: Final = "UAH"
_KOPIYKY_PER_UAH: Final = 100


def log_amount(value_kop: int | None, currency: str | None) -> float | None:
    """log1p очікуваної вартості у гривнях; None - валюта не гривня або суми немає.

    Сума лишається цілими копійками скрізь, крім самої похідної ознаки: логарифм за побудовою дробовий.
    Процедури не в гривні дають None, а не перерахунок: курс на дату процедури в даних відсутній, а
    порівнювати номінали різних валют в одній шкалі означало б змішати сотні тисяч гривень із сотнями тисяч
    доларів. Нуль - законна сума (0 грн дає 0,0), тому від'ємне значення - дефект джерела, а не пропуск.
    """
    if value_kop is None or currency != _UAH:
        return None
    _check_amount(value_kop)
    return log1p(value_kop / _KOPIYKY_PER_UAH)


def amount_to_threshold_ratio(value_kop: int | None, threshold_kop: int | None, *, applicable: bool) -> float | None:
    """Відношення суми до застосовного порога; None - поріг незастосовний, невідомий або нульовий.

    Поріг зіставляється з очікуваною вартістю як опубліковано, без приведення до суми без ПДВ. Нульова
    підлога драбини (смуга без порога) відношення не задає: ділення на нуль не є нескінченним відношенням,
    а рядки з незастосовним порогом (валюта не гривня, вікно невизначеного типу замовника, дата поза
    покриттям довідника) лишаються без значення, а не з підставленою одиницею.
    """
    if value_kop is None:
        return None
    _check_amount(value_kop)
    if not applicable or threshold_kop is None or threshold_kop <= 0:
        return None
    return value_kop / threshold_kop


def threshold_period_id(reference_date: date, resolver: ThresholdResolver) -> int | None:
    """Порядковий номер періоду чинності правил на дату відліку; None - дата поза покриттям довідника.

    Це ідентифікатор набору правил, а не порядкова величина і не номер вартісної смуги: різниця між
    номерами 1 і 3 нічого не вимірює. Величина належить метаданим когорти, а не простору предикторів -
    на наявних межах довідника вона стала в межах кожного вікна оцінювання, тому як ознака моделі
    описувала б розбиття вибірки, а не поведінку замовника.
    """
    if resolver.floor_disclosure(reference_date) is None:
        return None
    return bisect_right(resolver.regime_boundaries(), reference_date)


def _check_amount(value_kop: int) -> None:
    """Сума в копійках має бути невід'ємною; від'ємна - дефект джерела, а не відсутність значення."""
    if value_kop < 0:
        raise SchemaError(f"context: сума в копійках має бути невід'ємною, отримано {value_kop}")
