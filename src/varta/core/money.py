import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from varta.core.exceptions import SchemaError

KOPIYKY_PER_UAH = Decimal("100")

_KOPIYKA = Decimal("1")
_HRYVNIA_SCALE = Decimal("0.01")
_WHITESPACE_RE = re.compile(r"\s+")
_AMBIGUOUS_COMMA_RE = re.compile(r"^-?\d{1,3},\d{3}$")


def to_kopiyky(value: Decimal) -> int:
    """Конвертує суму в гривнях (Decimal) у цілу кількість копійок з банківським заокругленням."""
    if not value.is_finite():
        raise SchemaError(f"нескінченна сума: {value!r}")
    try:
        return int((value * KOPIYKY_PER_UAH).quantize(_KOPIYKA, rounding=ROUND_HALF_UP))
    except InvalidOperation as exc:
        raise SchemaError(f"сума поза діапазоном точного подання: {value!r}") from exc


def from_kopiyky(kop: int) -> Decimal:
    """Конвертує цілу кількість копійок у суму в гривнях (Decimal) з точністю до двох знаків."""
    try:
        return (Decimal(kop) / KOPIYKY_PER_UAH).quantize(_HRYVNIA_SCALE)
    except InvalidOperation as exc:
        raise SchemaError(f"сума поза діапазоном точного подання: {kop!r}") from exc


def parse_amount(value: str | float | Decimal) -> int:
    """Парсить грошову суму довільного типу та повертає ціле число копійок."""
    return to_kopiyky(_to_decimal(value))


def net_from_gross(gross_kop: int, vat_included: bool, amount_net: int | None) -> int | None:
    """Визначає суму без ПДВ (net) у копійках або повертає None, якщо ставку податку неможливо відновити."""
    if amount_net is not None:
        return amount_net
    if not vat_included:
        return gross_kop
    # Ставки ПДВ у джерелах немає, тому суму без податку не добудовуємо
    return None


def _to_decimal(value: str | float | Decimal) -> Decimal:
    """Приводить вхідне значення рядка, float або Decimal до валідного об'єкта Decimal."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, str):
        return _parse_string(value)
    # Decimal(float) переносить двійкову похибку подання, str() дає десяткову форму з джерела
    return Decimal(str(value))


def _parse_string(raw: str) -> Decimal:
    """Очищує та парсить текстове значення суми з валідацією неоднозначних роздільників."""
    stripped = raw.strip()
    if _AMBIGUOUS_COMMA_RE.match(stripped):
        raise SchemaError(f"неоднозначний роздільник: {raw!r}")

    cleaned = _WHITESPACE_RE.sub("", stripped)
    if not cleaned:
        raise SchemaError(f"порожня сума: {raw!r}")

    try:
        return Decimal(cleaned.replace(",", "."))
    except InvalidOperation as exc:
        raise SchemaError(f"нечислова сума: {raw!r}") from exc
