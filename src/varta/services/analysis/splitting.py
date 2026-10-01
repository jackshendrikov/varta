import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import duckdb
import polars as pl

from varta.core.sql_utils import as_literal as _as_literal
from varta.domain.indicators.splitting import SplittingRecord, SplittingReport, summarise
from varta.domain.thresholds import RESOLVABLE_CATEGORIES, ThresholdResolver
from varta.services.analysis._schema import check_parquet_schema
from varta.services.etl.external import PlaceholderRule, compile_placeholder_pattern

_SILVER_SOURCE: Final[str] = "silver/tenders.parquet"
_SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "buyer_id",
    "supplier_id",
    "cpv5",
    "currency",
    "regime_date",
    "category",
    "tender_value_kop",
)
_EXCLUDE_ACTION: Final[str] = "exclude"


@dataclass(slots=True, frozen=True)
class SplittingArtifact:
    """Зберігає звіт розрахунку індикатора серій штучного дроблення закупівель."""

    report: SplittingReport

    def as_metrics(self) -> dict[str, Any]:
        """Повертає словник метрик етапу без службових атрибутів."""
        return self.report.as_metrics()


def _check_schema(path: Path) -> None:
    """Перевіряє наявність обов'язкових колонок у схемі файлу шару silver."""
    check_parquet_schema(path, _SILVER_COLUMNS, _SILVER_SOURCE)


def _stage_frame(silver_path: Path, sql_path: Path) -> pl.DataFrame:
    """Виконує параметризований SQL-запит розрахунку ковзних вікон у DuckDB та повертає результат."""
    template = sql_path.read_text(encoding="utf-8")
    with TemporaryDirectory() as tmp_dir:
        stage_path = Path(tmp_dir) / "splitting.parquet"
        sql = template.replace("__SILVER__", _as_literal(silver_path)).replace("__STAGE__", _as_literal(stage_path))
        connection = duckdb.connect()
        try:
            connection.execute(sql)
        finally:
            connection.close()
        return pl.read_parquet(stage_path)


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


def _is_placeholder(
    code: str | None, exclude_literals: frozenset[str], exclude_patterns: tuple[re.Pattern[str], ...]
) -> bool:
    """Перевіряє належність ідентифікатора до списку виключених заглушок або регулярних виразів."""
    if not code:
        return True
    return code in exclude_literals or any(pattern.search(code) for pattern in exclude_patterns)


def _resolve_amount(resolver: ThresholdResolver, day: date, category: str | None, amount_kop: int | None) -> int | None:
    """Визначає поріг для суми серії на конкретну дату за правилами резолвера."""
    if category not in RESOLVABLE_CATEGORIES or amount_kop is None or amount_kop < 0:
        return None
    threshold = resolver.resolve(day, category, amount_kop)
    return threshold.amount_kop if threshold is not None else None


def _records(
    frame: pl.DataFrame,
    resolver: ThresholdResolver,
    exclude_literals: frozenset[str],
    exclude_patterns: tuple[re.Pattern[str], ...],
) -> Iterator[SplittingRecord]:
    """Генерує доменні записи серій закупівель із розрахунком порогів та очищенням плейсхолдерів."""
    for row in frame.iter_rows(named=True):
        regime_date: date | None = row["regime_date"]
        series_start_date: date | None = row["series_start_date"]
        category: str | None = row["category"]
        series_sum_kop: int | None = row["series_sum_kop"]
        supplier_id: str | None = row["supplier_id"]

        if _is_placeholder(supplier_id, exclude_literals, exclude_patterns):
            supplier_id = None

        threshold_kop: int | None = None
        regime_threshold_kop: int | None = None
        floor_disclosure: str | None = None

        if regime_date is not None and series_start_date is not None:
            threshold_kop = _resolve_amount(resolver, series_start_date, category, series_sum_kop)
            regime_threshold_kop = _resolve_amount(resolver, regime_date, category, series_sum_kop)
            floor_disclosure = resolver.floor_disclosure(series_start_date)

        yield SplittingRecord(
            buyer_id=row["buyer_id"],
            supplier_id=supplier_id,
            cpv5=row["cpv5"],
            currency=row["currency"],
            regime_date=regime_date,
            category=category,
            value_kop=row["value_kop"],
            series_length=row["series_length"],
            series_sum_kop=series_sum_kop,
            series_max_value_kop=row["series_max_value_kop"],
            series_start_date=series_start_date,
            threshold_kop=threshold_kop,
            regime_threshold_kop=regime_threshold_kop,
            floor_disclosure=floor_disclosure,
        )


def compute_splitting(
    silver_path: Path, resolver: ThresholdResolver, sql_path: Path, placeholders: Sequence[PlaceholderRule]
) -> SplittingArtifact:
    """Обчислює показники 30-денних серій штучного дроблення на рівні пар замовник-постачальник."""
    _check_schema(silver_path)
    frame = _stage_frame(silver_path, sql_path)
    exclude_literals, exclude_patterns = _extract_exclude_matchers(placeholders)

    records = _records(
        frame=frame, resolver=resolver, exclude_literals=exclude_literals, exclude_patterns=exclude_patterns
    )
    return SplittingArtifact(report=summarise(records))
