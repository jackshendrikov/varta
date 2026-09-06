import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import duckdb
import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.indicators.splitting import SplittingRecord, SplittingReport, summarise
from varta.domain.thresholds import RESOLVABLE_CATEGORIES, ThresholdResolver
from varta.services.etl.external import PlaceholderRule

_SILVER_SOURCE: Final = "silver/tenders.parquet"
_SILVER_COLUMNS: Final = ("buyer_id", "supplier_id", "cpv5", "currency", "regime_date", "category", "tender_value_kop")
_EXCLUDE_ACTION: Final = "exclude"


@dataclass(slots=True, frozen=True)
class SplittingArtifact:
    """Звіт індикатора серій дроблення; на відміну від bunching тут нема готових колонок шару для звірки."""

    report: SplittingReport

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI."""
        return self.report.as_metrics()


def compute_splitting(
    silver_path: Path, resolver: ThresholdResolver, sql_path: Path, placeholders: Sequence[PlaceholderRule]
) -> SplittingArtifact:
    """30-денні серії (buyer, supplier, cpv5, currency) з DuckDB-вікна й доменна агрегація серій дроблення."""
    _check_schema(silver_path)
    frame = _stage_frame(silver_path, sql_path)
    return SplittingArtifact(report=summarise(_records(frame, resolver, placeholders)))


def _check_schema(path: Path) -> None:
    """Перевіряє наявність потрібних колонок silver перед запуском DuckDB SQL."""
    if not path.exists():
        raise SchemaError(f"{_SILVER_SOURCE}: файл не знайдено - {path}")
    try:
        present = set(pl.scan_parquet(path).collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc
    missing = [name for name in _SILVER_COLUMNS if name not in present]
    if missing:
        raise SchemaError(f"{_SILVER_SOURCE}: бракує колонок {', '.join(missing)}")


def _stage_frame(silver_path: Path, sql_path: Path) -> pl.DataFrame:
    """Виконує indicators_splitting.sql у DuckDB зі стрімом у проміжний Parquet і читає результат назад."""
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


def _as_literal(path: Path) -> str:
    """Шлях у формі, придатній для вставки в одинарні лапки рядкового літерала DuckDB."""
    return path.as_posix().replace("'", "''")


def _records(
    frame: pl.DataFrame, resolver: ThresholdResolver, placeholders: Sequence[PlaceholderRule]
) -> Iterator[SplittingRecord]:
    """Перетворює рядки DuckDB-вікна на доменні записи, резолвлячи пороги на межові дати серії.

    Вікно й сума серії вже пораховані SQL за сирим supplier_id, тому заглушка ЄДРПОУ (напр.
    "0000000000") могла об'єднати непов'язаних постачальників в одну фіктивну серію ще до цього
    кроку. Тут код нормалізується в None, і домен викидає такий рядок повністю (SUPPLIER_UNKNOWN,
    src/varta/domain/indicators/splitting.py) - зіпсоване вікно ніколи не потрапляє у groups_total
    чи crosses_threshold_rows.
    """
    for row in frame.iter_rows(named=True):
        regime_date: date | None = row["regime_date"]
        series_start_date: date | None = row["series_start_date"]
        category: str | None = row["category"]
        series_sum_kop: int | None = row["series_sum_kop"]
        supplier_id: str | None = row["supplier_id"]
        if _is_placeholder(supplier_id, placeholders):
            supplier_id = None

        threshold_kop: int | None = None
        regime_threshold_kop: int | None = None
        floor_disclosure: str | None = None
        # Рядок з NULL-гілки SQL (regime_date або tender_value_kop відсутні у джерелі) не має
        # серії, тому резолвер узагалі не викликається - пороги для нього не визначені.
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


def _resolve_amount(resolver: ThresholdResolver, day: date, category: str | None, amount_kop: int | None) -> int | None:
    """Поріг для суми серії на дату; невідома категорія чи від'ємна сума - None, а не виклик резолвера.

    SchemaError з resolve() свідомо не ловиться тут: після цієї перевірки він може означати лише
    дефект самого thresholds.csv (немає підлоги all/general на покриту дату) - таку помилку
    треба провалити, а не мовчки перетворити на метрику no_threshold.
    """
    if category not in RESOLVABLE_CATEGORIES or amount_kop is None or amount_kop < 0:
        return None
    threshold = resolver.resolve(day, category, amount_kop)
    return threshold.amount_kop if threshold is not None else None


def _is_placeholder(code: str | None, placeholders: Sequence[PlaceholderRule]) -> bool:
    """Код збігається з безумовним правилом edrpou_placeholders.csv (action=exclude).

    Кандидатні правила (action=candidate: однакові цифри, тестові послідовності) свідомо не
    враховуються - вони потребують емпіричного підтвердження подвійним критерієм (частота +
    провалена контрольна сума), а це задача IND-3, не IND-2.
    """
    if not code:
        return True
    return any(
        rule.action == _EXCLUDE_ACTION
        and (
            (rule.kind == "literal" and code == rule.value) or (rule.kind == "pattern" and re.search(rule.value, code))
        )
        for rule in placeholders
    )
