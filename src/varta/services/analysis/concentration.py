import hashlib
import hmac
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl
from pydantic import SecretStr

from varta.core.exceptions import SchemaError
from varta.domain.identifiers import IdentifierClassifier, IdentifierForm
from varta.domain.indicators.concentration import ConcentrationRecord, ConcentrationReport, summarise
from varta.domain.thresholds import ThresholdResolver
from varta.services.etl.external import PlaceholderRule

_SILVER_SOURCE: Final = "silver/tenders.parquet"
_SILVER_COLUMNS: Final = ("buyer_id", "supplier_id", "cpv5", "currency", "award_value_kop", "regime_date")
_EXCLUDE_ACTION: Final = "exclude"

# Підтверджено подвійним критерієм (провалена контрольна сума + частота > 99,9-го перцентиля)
# edrpou_placeholders.csv тримає це значення як action=candidate і не редагується
# Форма LEGAL_ENTITY (8 цифр) не хешується silver._with_pii, тому код лишається сирим і
# збігається з рядком напряму - на відміну від _NATURAL_PERSON_ZERO_PLACEHOLDER нижче.
_CONFIRMED_CANDIDATE_PLACEHOLDERS: Final[frozenset[str]] = frozenset({"88888888"})

# edrpou_placeholders.csv: ^0{10}$, action=exclude. Це форма natural_person (10 цифр) за
# IdentifierClassifier, тому silver._with_pii хешує це значення HMAC-SHA256 ще до того, як воно
# потрапляє в цей сервіс (silver.py:_with_pii маскує все, що не LEGAL_ENTITY) - порівнювати
# supplier_id з сирим рядком "0000000000" тут безглуздо, бо в silver такого рядка вже нема.
_NATURAL_PERSON_ZERO_PLACEHOLDER: Final = "0" * 10


@dataclass(slots=True, frozen=True)
class ConcentrationArtifact:
    """Звіт індикатора концентрації постачальника в портфелі замовника."""

    report: ConcentrationReport

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI."""
        return self.report.as_metrics()


def compute_concentration(
    silver_path: Path,
    resolver: ThresholdResolver,
    classifier: IdentifierClassifier,
    pii_hash_pepper: SecretStr,
    placeholders: Sequence[PlaceholderRule],
) -> ConcentrationArtifact:
    """Читає silver/tenders.parquet через Polars і рахує HHI/частку постачальника доменом."""
    _check_schema(silver_path)
    frame = pl.scan_parquet(silver_path).select(_SILVER_COLUMNS).collect()
    hashed_placeholders = frozenset({_hash_code(_NATURAL_PERSON_ZERO_PLACEHOLDER, pii_hash_pepper.get_secret_value())})
    return ConcentrationArtifact(
        report=summarise(_records(frame, resolver, classifier, placeholders, hashed_placeholders))
    )


def _check_schema(path: Path) -> None:
    """Перевіряє наявність потрібних колонок silver перед читанням."""
    if not path.exists():
        raise SchemaError(f"{_SILVER_SOURCE}: файл не знайдено - {path}")
    try:
        present = set(pl.scan_parquet(path).collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc
    missing = [name for name in _SILVER_COLUMNS if name not in present]
    if missing:
        raise SchemaError(f"{_SILVER_SOURCE}: бракує колонок {', '.join(missing)}")


def _records(
    frame: pl.DataFrame,
    resolver: ThresholdResolver,
    classifier: IdentifierClassifier,
    placeholders: Sequence[PlaceholderRule],
    hashed_placeholders: frozenset[str],
) -> Iterator[ConcentrationRecord]:
    """Перетворює рядки silver на доменні записи, нормалізуючи заглушки та неюрособові коди в None."""
    for row in frame.iter_rows(named=True):
        supplier_id: str | None = row["supplier_id"]
        if (
            _is_placeholder(supplier_id, placeholders)
            or supplier_id in _CONFIRMED_CANDIDATE_PLACEHOLDERS
            or supplier_id in hashed_placeholders
        ):
            supplier_id = None

        buyer_id: str | None = row["buyer_id"]
        if buyer_id is not None and classifier.form(buyer_id) is not IdentifierForm.LEGAL_ENTITY:
            buyer_id = None

        regime_date = row["regime_date"]
        floor_disclosure = resolver.floor_disclosure(regime_date) if regime_date is not None else None

        yield ConcentrationRecord(
            buyer_id=buyer_id if buyer_id is not None else "",
            supplier_id=supplier_id,
            cpv5=row["cpv5"],
            currency=row["currency"],
            value_kop=row["award_value_kop"],
            floor_disclosure=floor_disclosure,
        )


def _is_placeholder(code: str | None, placeholders: Sequence[PlaceholderRule]) -> bool:
    """Код збігається з безумовним правилом edrpou_placeholders.csv (action=exclude) для форми LEGAL_ENTITY."""
    if not code:
        return True
    return any(
        rule.action == _EXCLUDE_ACTION
        and (
            (rule.kind == "literal" and code == rule.value) or (rule.kind == "pattern" and re.search(rule.value, code))
        )
        for rule in placeholders
    )


def _hash_code(code: str, pepper: str) -> str:
    """HMAC-SHA256 коду з тим самим пеппером, яким silver._with_pii хешує неюрособові коди (ідентична формула)."""
    return hmac.new(pepper.encode(), code.encode(), hashlib.sha256).hexdigest()
