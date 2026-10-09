from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.prozorro._checkpoint import _checkpoint_path, _load_last_checkpoint

_NONCOMPETITIVE: frozenset[str] = frozenset({"reporting", "negotiation", "negotiation.quick"})
_STATUS_RANK: dict[str, int] = {"addressed": 5, "completed": 4, "declined": 3, "closed": 2, "active": 1, "stopped": 1}
_FRAME_COLUMNS: frozenset[str] = frozenset({"id", "tender_code", "procurement_method_type"})

_YEAR_NOTE = (
    "вікно disclosure=deferred (28.02-18.10.2022): прямі договори не публікувалися, "
    "моніторингів на них немає за побудовою - розріз 2022 непорівнюваний з 2023-2025"
)


def _count_dict(frame: pl.DataFrame, key: str) -> dict[str, int]:
    """Конвертує двоколонковий агрегат із колонкою підрахунку 'n' у словник."""
    return {str(row[key]): int(row["n"]) for row in frame.iter_rows(named=True)}


def _aggregate_method_type_year(frame: pl.DataFrame) -> dict[str, dict[str, int]]:
    """Групує кількість процедур у вкладений словник за типом методу закупівлі та роком."""
    result: dict[str, dict[str, int]] = {}
    aggregated = frame.group_by("method_type", "year").agg(pl.len().alias("n"))
    for row in aggregated.iter_rows(named=True):
        result.setdefault(str(row["method_type"]), {})[str(row["year"])] = int(row["n"])
    return result


def _calculate_noncompetitive_metrics(nc_frame: pl.DataFrame) -> tuple[dict[str, int], int]:
    """Обчислює розподіл статусів та кількість бінарних міток для неконкурентного сегмента."""
    nc_total = nc_frame.height
    addressed = nc_frame.filter(pl.col("status_rank") == _STATUS_RANK["addressed"]).height
    completed = nc_frame.filter(pl.col("status_rank") == _STATUS_RANK["completed"]).height
    declined = nc_frame.filter(pl.col("status_rank") == _STATUS_RANK["declined"]).height
    closed = nc_frame.filter(pl.col("status_rank") == _STATUS_RANK["closed"]).height
    other = nc_total - addressed - completed - declined - closed

    metrics = {
        "total": nc_total,
        "addressed": addressed,
        "declined": declined,
        "completed": completed,
        "closed": closed,
        "other": other,
    }
    return metrics, addressed + declined


def audit_coverage(index_path: Path, census_path: Path) -> dict[str, Any]:
    """Аналізує покриття індексу моніторингів даними перепису та повертає агреговані метрики."""
    if not census_path.exists():
        raise SchemaError(f"audit_coverage: перепис не знайдено ({census_path})")

    missing_columns = _FRAME_COLUMNS - set(pl.scan_parquet(census_path).collect_schema().names())
    if missing_columns:
        first_missing = next(iter(missing_columns))
        raise SchemaError(f"audit_coverage: у переписі {census_path} немає колонки '{first_missing}'")

    index = pl.scan_parquet(index_path).select("monitoring_id", "tender_id", "status")
    census = pl.scan_parquet(census_path).select(
        pl.col("id"),
        pl.col("tender_code").str.extract(r"UA-(\d{4})", 1).alias("year"),
        pl.col("procurement_method_type").alias("method_type"),
    )

    rank = pl.col("status").replace_strict(_STATUS_RANK, default=0, return_dtype=pl.Int32)
    joined = index.join(census, left_on="tender_id", right_on="id", how="left").with_columns(
        pl.col("year").fill_null("unknown"), rank.alias("status_rank")
    )

    per_proc = (
        joined.group_by("tender_id")
        .agg(
            pl.col("method_type").drop_nulls().first().alias("method_type"),
            pl.col("year").first().alias("year"),
            pl.col("status_rank").max().alias("status_rank"),
        )
        .collect()
    )
    status_dist = index.group_by("status").agg(pl.len().alias("n")).collect()
    monitorings_total = int(index.select(pl.len()).collect().item())

    matched_proc = per_proc.filter(pl.col("method_type").is_not_null())
    procedures_total = per_proc.height
    matched = matched_proc.height

    nc = matched_proc.filter(pl.col("method_type").is_in(list(_NONCOMPETITIVE)))
    nc_summary, binary_pairs = _calculate_noncompetitive_metrics(nc)

    last = _load_last_checkpoint(_checkpoint_path(index_path)) or {}

    return {
        "crawl_started_at": str(last.get("crawl_started_at") or datetime.now(UTC).isoformat()),
        "crawl_finished_at": last.get("crawl_finished_at"),
        "monitorings_total": monitorings_total,
        "procedures_total": procedures_total,
        "status_distribution": _count_dict(status_dist, "status"),
        "matched": matched,
        "unmatched": procedures_total - matched,
        "by_method_type": _count_dict(matched_proc.group_by("method_type").agg(pl.len().alias("n")), "method_type"),
        "by_year": _count_dict(matched_proc.group_by("year").agg(pl.len().alias("n")), "year"),
        "by_method_type_year": _aggregate_method_type_year(matched_proc),
        "noncompetitive": nc_summary,
        "binary_label_pairs": binary_pairs,
        "notes": [_YEAR_NOTE],
    }
