import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.diagnostics import MemorySampler
from varta.core.error_text import brief_exception as _brief
from varta.core.exceptions import IngestError, SchemaError
from varta.domain.constants import KOPIYKAS_PER_UAH

_VALUE_SCALE: Final = 6
_KYIV_TZ: Final = "Europe/Kyiv"
_KOPIYKAS_PER_UAH: Final = KOPIYKAS_PER_UAH

_MICRO_PER_UAH: Final = 1_000_000
_MICRO_PER_KOPIYKA: Final = _MICRO_PER_UAH // _KOPIYKAS_PER_UAH
_HALF_MICRO: Final = _MICRO_PER_KOPIYKA // 2

_STRING: Final = pl.String
_INT: Final = pl.Int64
_FLOAT: Final = pl.Float64
_MONEY: Final = pl.Decimal(precision=None, scale=_VALUE_SCALE)

BRONZE_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "tender_id": _STRING,
    "ocid": _STRING,
    "published_date": _STRING,
    "tender_start_date": _STRING,
    "tender_end_date": _STRING,
    "award_period_start": _STRING,
    "award_period_end": _STRING,
    "award_date": _STRING,
    "year": _INT,
    "month": _INT,
    "quarter": _INT,
    "day_of_week": _INT,
    "is_q4": _INT,
    "is_december": _INT,
    "is_weekend": _INT,
    "buyer_id": _STRING,
    "procuring_entity_id": _STRING,
    "locality": _STRING,
    "postal_code": _STRING,
    "supplier_id": _STRING,
    "procurement_method": _STRING,
    "main_procurement_category": _STRING,
    "award_criteria": _STRING,
    "main_cpv_code": _STRING,
    "main_cpv_2_digit": _STRING,
    "main_cpv_4_digit": _STRING,
    "tender_value": _MONEY,
    "award_value": _MONEY,
    "price_change_amount": _MONEY,
    "price_change_pct": _FLOAT,
    "currency": _STRING,
    "number_of_items": _INT,
    "number_of_tenderers": _INT,
    "number_of_bids": _INT,
    "number_of_awards": _INT,
    "number_of_contracts": _INT,
    "number_of_documents": _INT,
    "is_single_bidder": _INT,
    "is_competitive": _INT,
    "is_cross_region": _INT,
    "has_enquiries": _INT,
    "is_buyer_masked": _INT,
    "is_supplier_masked": _INT,
    "has_multiple_awards": _INT,
    "award_value_total": _MONEY,
    "award_value_max": _MONEY,
    "award_value_min": _MONEY,
    "award_value_mean": _MONEY,
    "award_value_std": _MONEY,
    "award_concentration": _FLOAT,
    "discount_percentage_avg": _FLOAT,
    "discount_percentage_max": _FLOAT,
    "has_unsuccessful_awards": _INT,
    "has_cancelled_awards": _INT,
    "active_awards_count": _INT,
}

_EXPECTED_COLUMNS: Final[tuple[str, ...]] = tuple(BRONZE_SCHEMA)

_ORG_ID_COLUMNS: Final = ("buyer_id", "procuring_entity_id", "supplier_id")
_DATE_COLUMNS: Final = (
    "published_date",
    "tender_start_date",
    "tender_end_date",
    "award_period_start",
    "award_period_end",
    "award_date",
)
_MONEY_COLUMNS: Final = (
    "tender_value",
    "award_value",
    "price_change_amount",
    "award_value_total",
    "award_value_max",
    "award_value_min",
    "award_value_mean",
    "award_value_std",
)

_EXPECTED_ROWS: Final[dict[str, int]] = {
    "tenders_2022.csv": 2385398,
    "tenders_2023.csv": 3491748,
    "tenders_2024.csv": 3389960,
    "tenders_2025.csv": 3610854,
}

_POLARS_READ_ERRORS: Final = (
    pl.exceptions.ColumnNotFoundError,
    pl.exceptions.NoDataError,
    pl.exceptions.ComputeError,
    pl.exceptions.InvalidOperationError,
    pl.exceptions.SchemaError,
)


@dataclass(slots=True, frozen=True)
class BronzeReport:
    """Зберігає результати валідації, метрики обсягу та профілювання побудови шару bronze."""

    total_rows: int
    rows_read: int
    rows_by_year: dict[int, int]
    rows_by_source_file: dict[str, int]
    expected_mismatch: dict[str, tuple[int, int]]
    duration_s: float
    peak_memory_bytes: int
    parquet_bytes: int
    csv_bytes: int

    def as_metrics(self) -> dict[str, Any]:
        """Конвертує метрики виконання у словник зі строковими ключами для JSON-серіалізації."""
        return {
            "total_rows": self.total_rows,
            "rows_read": self.rows_read,
            "rows_by_year": {str(year): count for year, count in self.rows_by_year.items()},
            "rows_by_source_file": self.rows_by_source_file,
            "expected_mismatch": {name: list(pair) for name, pair in self.expected_mismatch.items()},
            "duration_s": self.duration_s,
            "peak_memory_bytes": self.peak_memory_bytes,
            "peak_memory_mb": self.peak_memory_bytes / 1024 / 1024,
            "parquet_bytes": self.parquet_bytes,
            "csv_bytes": self.csv_bytes,
            "compression_ratio": self.csv_bytes / self.parquet_bytes if self.parquet_bytes else 0.0,
        }


def build_bronze(frame_paths: Sequence[Path], out_path: Path) -> BronzeReport:
    """Трансформує та зберігає вхідні CSV-файли каркаса у типізований Parquet без матеріалізації фрейму."""
    paths = list(frame_paths)
    if not paths:
        raise IngestError("Bronze: не задано жодного вхідного файлу")

    missing = [path for path in paths if not path.exists()]
    if missing:
        raise IngestError(f"Bronze: файл не знайдено: {', '.join(str(path) for path in missing)}")

    for path in paths:
        _check_header(path)

    csv_bytes = sum(path.stat().st_size for path in paths)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lazy = (
        pl.scan_csv(paths, schema=BRONZE_SCHEMA, infer_schema_length=0)
        .with_columns(
            pl.col("tender_id").alias("id"),
            *(org_id_expr(column) for column in _ORG_ID_COLUMNS),
            _cpv_expr("main_cpv_2_digit", 2),
            _cpv_expr("main_cpv_4_digit", 4),
            *(_money_expr(column) for column in _MONEY_COLUMNS),
            *(_date_expr(column) for column in _DATE_COLUMNS),
        )
        .select("id", *BRONZE_SCHEMA)
    )

    sampler = MemorySampler("bronze-mem-sampler")
    started = time.perf_counter()
    sampler.start()
    try:
        lazy.sink_parquet(out_path, compression="zstd")
    except _POLARS_READ_ERRORS as exc:
        raise SchemaError(f"Bronze: не вдалося побудувати Parquet ({_brief(exc)})") from exc
    finally:
        sampler.stop()
    duration_s = time.perf_counter() - started

    _check_published_date(out_path)
    rows_by_source_file, expected_mismatch = _count_sources(paths)
    rows_by_year = _count_years(out_path)

    return BronzeReport(
        total_rows=sum(rows_by_year.values()),
        rows_read=sum(rows_by_source_file.values()),
        rows_by_year=rows_by_year,
        rows_by_source_file=rows_by_source_file,
        expected_mismatch=expected_mismatch,
        duration_s=duration_s,
        peak_memory_bytes=sampler.peak,
        parquet_bytes=out_path.stat().st_size,
        csv_bytes=csv_bytes,
    )


def org_id_expr(column: str) -> pl.Expr:
    """Доповнює ідентифікатор організації провідними нулями до 8 символів або залишає Null."""
    col = pl.col(column)
    return pl.when(col.is_null() | (col == "")).then(None).otherwise(col.str.zfill(8)).alias(column)


def _cpv_expr(column: str, width: int) -> pl.Expr:
    """Доповнює код CPV нулями зліва до заданої довжини або повертає Null для порожніх значень."""
    col = pl.col(column)
    return pl.when(col.is_null() | (col == "")).then(None).otherwise(col.str.zfill(width)).alias(column)


def _money_expr(column: str) -> pl.Expr:
    """Конвертує грошове значення Decimal у ціле число копійок з округленням від нуля."""
    # Множення на 1e6 переводить значення в мікрогривні для уникнення похибок Banker's Rounding
    micro = (pl.col(column) * _MICRO_PER_UAH).cast(_INT)
    kopiykas = (micro.abs() + _HALF_MICRO) // _MICRO_PER_KOPIYKA
    return (kopiykas * micro.sign()).alias(column)


def _date_expr(column: str) -> pl.Expr:
    """Парсить часовий штамп UTC та трансформує його у часовий пояс Києва."""
    return (
        pl.col(column)
        .str.to_datetime(time_unit="us", time_zone="UTC", strict=False)
        .dt.convert_time_zone(_KYIV_TZ)
        .alias(column)
    )


def _check_header(path: Path) -> None:
    """Перевіряє відповідність та послідовність назв колонок CSV-файлу визначеній схемі."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        header = handle.readline().rstrip("\r\n")

    actual = header.split(",")
    for index, (found, wanted) in enumerate(zip(actual, _EXPECTED_COLUMNS, strict=False)):
        if found != wanted:
            raise SchemaError(f"Bronze: {path.name}: колонка {index} - очікувано '{wanted}', фактично '{found}'")
    if len(actual) != len(_EXPECTED_COLUMNS):
        raise SchemaError(f"Bronze: {path.name}: {len(actual)} колонок проти {len(_EXPECTED_COLUMNS)}")


def _check_published_date(out_path: Path) -> None:
    """Перевіряє відсутність порожніх значень у колонці published_date результуючого Parquet-файлу."""
    missing = int(pl.scan_parquet(out_path).select(pl.col("published_date").null_count()).collect().item())
    if missing:
        raise SchemaError(f"Bronze: published_date - {missing} значень не розпарсано, ймовірно змінився формат")


def _count_sources(paths: Sequence[Path]) -> tuple[dict[str, int], dict[str, tuple[int, int]]]:
    """Рахує кількість рядків у вхідних файлах та фіксує відхилення від очікуваного обсягу."""
    rows_by_source_file: dict[str, int] = {}
    expected_mismatch: dict[str, tuple[int, int]] = {}

    try:
        for path in paths:
            actual = int(
                pl.scan_csv(path, schema=BRONZE_SCHEMA, infer_schema_length=0).select(pl.len()).collect().item()
            )
            rows_by_source_file[path.name] = actual

            expected = _EXPECTED_ROWS.get(path.name)
            if expected is not None and expected != actual:
                expected_mismatch[path.name] = (expected, actual)
    except _POLARS_READ_ERRORS as exc:
        raise SchemaError(f"Bronze: не вдалося порахувати рядки джерела ({_brief(exc)})") from exc

    return rows_by_source_file, expected_mismatch


def _count_years(out_path: Path) -> dict[int, int]:
    """Обчислює агрегований розподіл кількості записів за роками з вихідного Parquet-файлу."""
    grouped = pl.scan_parquet(out_path).group_by("year").agg(pl.len().alias("n")).collect()
    counts = {int(row["year"]): int(row["n"]) for row in grouped.iter_rows(named=True) if row["year"] is not None}
    return dict(sorted(counts.items()))
