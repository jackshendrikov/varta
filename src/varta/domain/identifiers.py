import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from varta.core.exceptions import SchemaError

_CHECKSUM_RULE_ID: Final = "edrpou_checksum"
_CHECKSUM_TOKEN: Final = "EDRPOU_CHECKSUM"

# Коди в цьому діапазоні історично перереєстровані й рахуються за зсунутим набором ваг.
_SPECIAL_RANGE_LOW: Final = 30_000_000
_SPECIAL_RANGE_HIGH: Final = 60_000_000

_BASE_WEIGHTS: Final = (1, 2, 3, 4, 5, 6, 7)
_BASE_WEIGHTS_RETRY: Final = (3, 4, 5, 6, 7, 8, 9)
_SPECIAL_WEIGHTS: Final = (7, 1, 2, 3, 4, 5, 6)
_SPECIAL_WEIGHTS_RETRY: Final = (9, 3, 4, 5, 6, 7, 8)

_MODULUS: Final = 11
_OVERFLOW_REMAINDER: Final = 10

# Назва-замінник для ФОП у вітрині: назва організації фізособи фактично є її ПІБ (CORE-8)
MASKED_SUPPLIER_NAME: Final = "Фізична особа-підприємець"


class IdentifierForm(StrEnum):
    """Форма ідентифікатора за структурою рядка, а не за задекларованою схемою."""

    LEGAL_ENTITY = "legal_entity"
    NATURAL_PERSON = "natural_person"
    PASSPORT = "passport"
    OTHER = "other"


@dataclass(slots=True, frozen=True)
class ValidationRule:
    """Рядок довідника edrpou_validation.csv у форматі, придатному для класифікатора."""

    rule_id: str
    kind: str
    pattern_or_rule: str
    applies_to: str


# Порядок класифікації фіксований: перша форма, чий шаблон збігся, і виграє.
_FORM_SEQUENCE: Final = (
    (IdentifierForm.LEGAL_ENTITY, "legal_entity_format"),
    (IdentifierForm.NATURAL_PERSON, "natural_person_format"),
    (IdentifierForm.PASSPORT, "passport_instead_of_rnokpp"),
)


class IdentifierClassifier:
    """Визначає форму ідентифікатора і перевіряє контрольну суму ЄДРПОУ над edrpou_validation.csv."""

    def __init__(self, rules: Sequence[ValidationRule]) -> None:
        by_id = {rule.rule_id: rule for rule in rules}
        missing = [rule_id for _, rule_id in _FORM_SEQUENCE if rule_id not in by_id]
        if _CHECKSUM_RULE_ID not in by_id:
            missing.append(_CHECKSUM_RULE_ID)
        if missing:
            raise SchemaError(f"edrpou_validation: бракує правил {', '.join(missing)}")
        checksum_token = by_id[_CHECKSUM_RULE_ID].pattern_or_rule
        if checksum_token != _CHECKSUM_TOKEN:
            raise SchemaError(
                f"edrpou_validation: правило '{_CHECKSUM_RULE_ID}' має містити токен "
                f"'{_CHECKSUM_TOKEN}', отримано '{checksum_token}'"
            )
        self._patterns: tuple[tuple[IdentifierForm, re.Pattern[str]], ...] = tuple(
            (form, re.compile(by_id[rule_id].pattern_or_rule)) for form, rule_id in _FORM_SEQUENCE
        )

    def form(self, code: str | None) -> IdentifierForm:
        """Форма ідентифікатора; None, порожнє й усе, що не збіглося з шаблонами, - OTHER."""
        if not code:
            return IdentifierForm.OTHER
        for form, pattern in self._patterns:
            if pattern.fullmatch(code):
                return form
        return IdentifierForm.OTHER

    def edrpou_checksum_ok(self, code: str | None) -> bool:
        """М'який прапорець: False лише коли код 8-значний і контрольна сума не сходиться."""
        if code is None or self.form(code) is not IdentifierForm.LEGAL_ENTITY:
            return True
        return self._checksum_matches(code)

    @staticmethod
    def _checksum_matches(code: str) -> bool:
        """Контрольна сума за модулем 11 з перерахунком при залишку 10 (edrpou_validation.csv)."""
        digits = [int(char) for char in code[:7]]
        control = int(code[7])
        in_special_range = _SPECIAL_RANGE_LOW <= int(code) <= _SPECIAL_RANGE_HIGH
        first_weights = _SPECIAL_WEIGHTS if in_special_range else _BASE_WEIGHTS
        retry_weights = _SPECIAL_WEIGHTS_RETRY if in_special_range else _BASE_WEIGHTS_RETRY

        remainder = _weighted_remainder(digits, first_weights)
        if remainder == _OVERFLOW_REMAINDER:
            remainder = _weighted_remainder(digits, retry_weights)
            if remainder == _OVERFLOW_REMAINDER:
                return control == 0
        return remainder == control


def should_mask_supplier_name(supplier_id: str | None, classifier: IdentifierClassifier) -> bool:
    """Чи є назва постачальника ПІБ фізособи - узгоджено з silver._with_pii (CORE-4/CORE-5).

    Маскується все, що не підтверджено формою LEGAL_ENTITY (РНОКПП, паспорт замість нього, вільний
    текст/OTHER) - той самий предикат, за яким silver вирішує, хешувати supplier_id чи лишити
    відкритим. Контрольна сума тут навмисно не перевіряється: `form()` визначає LEGAL_ENTITY за
    чистою структурою рядка (8 цифр), і 8-значний код з провальною контрольною сумою лишається
    LEGAL_ENTITY за формою - той самий код silver не хешує, gold не має маскувати інакше, бо
    інакше одна й та сама організація в різних шарах отримає протилежні рішення щодо ПІБ.
    Порожній код нічого не маскує - назви в такого рядка однаково немає.
    """
    if not supplier_id:
        return False
    return classifier.form(supplier_id) is not IdentifierForm.LEGAL_ENTITY


def _weighted_remainder(digits: Sequence[int], weights: Sequence[int]) -> int:
    """Залишок від ділення зваженої суми семи цифр на 11."""
    return sum(digit * weight for digit, weight in zip(digits, weights, strict=True)) % _MODULUS
