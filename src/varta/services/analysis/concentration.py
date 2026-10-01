import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl
from pydantic import SecretStr

from varta.core.crypto import hash_code as _hash_code
from varta.domain.enums import PlaceholderAction
from varta.domain.identifiers import IdentifierClassifier, IdentifierForm
from varta.domain.indicators.concentration import ConcentrationRecord, ConcentrationReport, summarise
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis._schema import check_parquet_schema
from varta.services.etl.external import PlaceholderRule, compile_placeholder_pattern

_SILVER_SOURCE: Final[str] = "silver/tenders.parquet"
_SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "buyer_id",
    "supplier_id",
    "cpv5",
    "currency",
    "award_value_kop",
    "regime_date",
)
_EXCLUDE_ACTION: Final[str] = PlaceholderAction.EXCLUDE.value

# LEGAL_ENTITY не маскується в silver, тому код зіставляється напряму.
_CONFIRMED_CANDIDATE_PLACEHOLDERS: Final[frozenset[str]] = frozenset({"88888888"})
# Natural person код у silver попередньо хешується HMAC-SHA256 через PII-маскування.
_NATURAL_PERSON_ZERO_PLACEHOLDER: Final[str] = "0" * 10


@dataclass(slots=True, frozen=True)
class ConcentrationArtifact:
    """Зберігає агрегований звіт розрахунку індикатора концентрації постачальників."""

    report: ConcentrationReport

    def as_metrics(self) -> dict[str, Any]:
        """Повертає словник метрик етапу без службових атрибутів."""
        return self.report.as_metrics()


def _check_schema(path: Path) -> None:
    """Перевіряє наявність обов'язкових колонок у схемі файлу шару silver."""
    check_parquet_schema(path, _SILVER_COLUMNS, _SILVER_SOURCE)


def _extract_exclude_matchers(
    placeholders: Sequence[PlaceholderRule],
) -> tuple[frozenset[str], tuple[re.Pattern[str], ...]]:
    """Розділяє правила виключення заглушок на множину точних значень і скомпільовані патерни."""
    literals: set[str] = set()
    patterns: list[re.Pattern[str]] = []
    for rule in placeholders:
        if rule.action != _EXCLUDE_ACTION:
            continue
        if rule.kind == "literal":
            literals.add(rule.value)
        elif rule.kind == "pattern":
            patterns.append(compile_placeholder_pattern(rule.value))
    return frozenset(literals), tuple(patterns)


def _records(
    frame: pl.DataFrame,
    resolver: ThresholdResolver,
    classifier: IdentifierClassifier,
    exclude_literals: frozenset[str],
    exclude_patterns: tuple[re.Pattern[str], ...],
    blocked_suppliers: frozenset[str],
) -> Iterator[ConcentrationRecord]:
    """Генерує доменні записи розрахунку концентрації з очищенням ідентифікаторів суб'єктів."""
    for row in frame.iter_rows(named=True):
        supplier_id: str | None = row["supplier_id"]
        if (
            not supplier_id
            or supplier_id in blocked_suppliers
            or supplier_id in exclude_literals
            or any(pattern.search(supplier_id) for pattern in exclude_patterns)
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


def compute_concentration(
    silver_path: Path,
    resolver: ThresholdResolver,
    classifier: IdentifierClassifier,
    pii_hash_pepper: SecretStr,
    placeholders: Sequence[PlaceholderRule],
) -> ConcentrationArtifact:
    """Обчислює показники ринкової концентрації постачальників на основі транзакцій silver-шару."""
    _check_schema(silver_path)
    frame = pl.scan_parquet(silver_path).select(_SILVER_COLUMNS).collect()

    hashed_zero = _hash_code(_NATURAL_PERSON_ZERO_PLACEHOLDER, pii_hash_pepper.get_secret_value())
    blocked_suppliers = _CONFIRMED_CANDIDATE_PLACEHOLDERS | {hashed_zero}
    exclude_literals, exclude_patterns = _extract_exclude_matchers(placeholders)

    records = _records(
        frame=frame,
        resolver=resolver,
        classifier=classifier,
        exclude_literals=exclude_literals,
        exclude_patterns=exclude_patterns,
        blocked_suppliers=blocked_suppliers,
    )
    return ConcentrationArtifact(report=summarise(records))
