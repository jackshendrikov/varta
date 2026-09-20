import csv
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError

LABEL_POLICY_VERSION: Final = "dasu_conclusion_v1"
LABEL_SCHEMA_VERSION: Final = "v1"

_DETAIL_COLUMNS: Final = (
    "monitoring_id",
    "tender_id",
    "status",
    "violation_occurred",
    "violation_types",
    "conclusion_published_at",
    "exclusion_reason",
)

_LABEL_SCHEMA = pl.Schema(
    {
        "tender_id": pl.String(),
        "primary_label": pl.Int8(),
        "secondary_label": pl.Int8(),
        "unanimous_label": pl.Int8(),
        "status_compat_label": pl.Int8(),
        "status_terminal_label": pl.Int8(),
        "label_available_at": pl.Datetime("us", "UTC"),
        "label_policy_version": pl.String(),
        "label_reason": pl.String(),
        "monitoring_count": pl.UInt16(),
        "positive_count": pl.UInt16(),
        "negative_count": pl.UInt16(),
        "unknown_count": pl.UInt16(),
        "outcome_conflict": pl.Boolean(),
        "violation_types": pl.List(pl.String()),
        "unknown_violation_types": pl.List(pl.String()),
    }
)


@dataclass(slots=True, frozen=True)
class LabelBuildResult:
    audit: dict[str, Any]
    sensitivity: dict[str, Any]


def load_violation_type_mapping(path: Path) -> dict[str, bool]:
    """Читає версійний мапінг secondary target; невідомі коди не стають negative."""
    if not path.exists():
        raise SchemaError(f"audit labels: mapping не знайдено ({path})")
    result: dict[str, bool] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            code = (row.get("violation_type") or "").strip()
            relevant = (row.get("procurement_relevant") or "").strip().lower()
            if not code or relevant not in {"true", "false"} or code in result:
                raise SchemaError(f"audit labels: некоректний або дубльований mapping code '{code}'")
            result[code] = relevant == "true"
    if not result:
        raise SchemaError("audit labels: mapping порожній")
    return result


def _compatibility_label(statuses: set[str]) -> int | None:
    if "addressed" in statuses:
        return 1
    if "active" in statuses:
        return None
    if "declined" in statuses:
        return 0
    return None


def _terminal_status_label(statuses: set[str]) -> int | None:
    """Наперед задана sensitivity: addressed→completed і declined→closed без зміни primary target."""
    if statuses & {"addressed", "completed"}:
        return 1
    if "active" in statuses:
        return None
    if statuses & {"declined", "closed"}:
        return 0
    return None


def _aware_utc(value: object) -> datetime | None:
    if not isinstance(value, datetime) or value.tzinfo is None:
        return None
    return value.astimezone(UTC)


def _resolve_tender(rows: list[dict[str, Any]], mapping: dict[str, bool]) -> dict[str, Any]:
    positives = [
        row
        for row in rows
        if row["violation_occurred"] is True
        and _aware_utc(row["conclusion_published_at"]) is not None
        and bool(row["violation_types"])
    ]
    negatives = [
        row
        for row in rows
        if row["violation_occurred"] is False and _aware_utc(row["conclusion_published_at"]) is not None
    ]
    resolved_ids = {id(row) for row in (*positives, *negatives)}
    unknowns = [row for row in rows if id(row) not in resolved_ids]
    statuses = {str(row["status"]) for row in rows}
    types = sorted({str(code) for row in positives for code in (row["violation_types"] or [])})
    unknown_types = sorted(code for code in types if code not in mapping)
    conflict = bool(positives and negatives)

    primary: int | None
    available_at: datetime | None
    if positives:
        primary = 1
        available_at = min(
            timestamp for row in positives if (timestamp := _aware_utc(row["conclusion_published_at"])) is not None
        )
        reason = "confirmed_violation_with_conflict" if conflict else "confirmed_violation"
    elif unknowns:
        primary = None
        available_at = None
        reasons = sorted({str(row["exclusion_reason"] or "unknown_outcome") for row in unknowns})
        reason = "unresolved:" + ",".join(reasons)
    elif negatives:
        primary = 0
        available_at = max(
            timestamp for row in negatives if (timestamp := _aware_utc(row["conclusion_published_at"])) is not None
        )
        reason = "explicit_no_violation"
    else:
        primary = None
        available_at = None
        reason = "no_resolved_conclusion"

    if primary == 0:
        secondary: int | None = 0
    elif primary == 1 and any(mapping.get(code) is True for code in types):
        secondary = 1
    else:
        # Нерелевантні й невідомі positive-типи виключаються, а не стають controls.
        secondary = None

    unanimous: int | None = None if conflict else primary
    return {
        "tender_id": str(rows[0]["tender_id"]),
        "primary_label": primary,
        "secondary_label": secondary,
        "unanimous_label": unanimous,
        "status_compat_label": _compatibility_label(statuses),
        "status_terminal_label": _terminal_status_label(statuses),
        "label_available_at": available_at,
        "label_policy_version": LABEL_POLICY_VERSION,
        "label_reason": reason,
        "monitoring_count": len(rows),
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "unknown_count": len(unknowns),
        "outcome_conflict": conflict,
        "violation_types": types,
        "unknown_violation_types": unknown_types,
    }


def _policy_counts(labels: pl.DataFrame, column: str) -> dict[str, int]:
    return {
        "positive": labels.filter(pl.col(column) == 1).height,
        "negative": labels.filter(pl.col(column) == 0).height,
        "unknown": labels.filter(pl.col(column).is_null()).height,
    }


def _year_counts(labels: pl.DataFrame, cohort_path: Path | None) -> dict[str, dict[str, int]]:
    """Рахує primary target за роком закупівлі; відсутність cohort явно відображається у звіті."""
    if cohort_path is None:
        return {"not_assessed": _policy_counts(labels, "primary_label")}
    cohort = pl.scan_parquet(cohort_path)
    required = {"id", "regime_date"}
    missing = sorted(required - set(cohort.collect_schema().names()))
    if missing:
        raise SchemaError(f"audit labels: cohort без колонок {', '.join(missing)}")
    joined = labels.join(
        cohort.select(pl.col("id").alias("tender_id"), "regime_date").collect(), on="tender_id", how="left"
    ).with_columns(pl.col("regime_date").dt.year().cast(pl.String).fill_null("unmatched").alias("year"))
    result: dict[str, dict[str, int]] = {}
    for year, subset in joined.group_by("year"):
        result[str(year[0])] = _policy_counts(subset, "primary_label")
    return dict(sorted(result.items()))


def build_audit_labels(
    details_path: Path,
    mapping_path: Path,
    output_path: Path,
    audit_metrics_path: Path,
    sensitivity_metrics_path: Path,
    *,
    cohort_path: Path | None = None,
    collection_metrics: Mapping[str, int] | None = None,
) -> LabelBuildResult:
    """Згортає висновки моніторингу у версійні tender labels і перевірні sensitivity policies."""
    scan = pl.scan_parquet(details_path)
    missing = [name for name in _DETAIL_COLUMNS if name not in scan.collect_schema().names()]
    if missing:
        raise SchemaError(f"audit labels: у details бракує колонок {', '.join(missing)}")
    details = scan.select(_DETAIL_COLUMNS).collect().sort("monitoring_id")
    mapping = load_violation_type_mapping(mapping_path)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in details.iter_rows(named=True):
        tender_id = str(row["tender_id"] or "")
        if not tender_id:
            continue
        grouped.setdefault(tender_id, []).append(row)
    label_rows = [_resolve_tender(rows, mapping) for _, rows in sorted(grouped.items())]
    labels = pl.DataFrame(label_rows, schema=_LABEL_SCHEMA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp.parquet")
    labels.write_parquet(tmp, compression="zstd")
    tmp.replace(output_path)

    status_counts = Counter(str(value) for value in details.get_column("status").to_list())
    exclusion_counts = Counter(str(value or "resolved") for value in details.get_column("exclusion_reason").to_list())
    type_counts = Counter(
        str(code) for codes in details.get_column("violation_types").to_list() for code in (codes or [])
    )
    audit: dict[str, Any] = {
        "schema_version": LABEL_SCHEMA_VERSION,
        "policy_version": LABEL_POLICY_VERSION,
        "n_monitorings": details.height,
        "n_tenders": labels.height,
        "status_counts": dict(sorted(status_counts.items())),
        "outcome_counts": {
            "positive": details.filter(pl.col("violation_occurred") == True).height,  # noqa: E712
            "negative": details.filter(pl.col("violation_occurred") == False).height,  # noqa: E712
            "unknown": details.filter(pl.col("violation_occurred").is_null()).height,
        },
        "exclusion_reason_counts": dict(sorted(exclusion_counts.items())),
        "violation_type_counts": dict(sorted(type_counts.items())),
        "unknown_violation_types": sorted(code for code in type_counts if code not in mapping),
        "outcome_conflicts": labels.filter(pl.col("outcome_conflict")).height,
        "primary_label_by_year": _year_counts(labels, cohort_path),
        "label_parquet": str(output_path),
        "mapping": str(mapping_path),
        "availability_field": "conclusion.datePublished",
        "interpretation": "ретроспективна; prospective use потребує label_available_at <= fit cutoff",
        "collection": dict(collection_metrics) if collection_metrics is not None else None,
    }
    sensitivity: dict[str, Any] = {
        "policy_version": LABEL_POLICY_VERSION,
        "policies": {
            column: _policy_counts(labels, column)
            for column in (
                "primary_label",
                "secondary_label",
                "unanimous_label",
                "status_compat_label",
                "status_terminal_label",
            )
        },
        "primary_vs_status_common": labels.filter(
            pl.col("primary_label").is_not_null() & pl.col("status_compat_label").is_not_null()
        ).height,
        "primary_vs_status_disagreements": labels.filter(
            pl.col("primary_label").is_not_null()
            & pl.col("status_compat_label").is_not_null()
            & (pl.col("primary_label") != pl.col("status_compat_label"))
        ).height,
        "primary_vs_terminal_status_common": labels.filter(
            pl.col("primary_label").is_not_null() & pl.col("status_terminal_label").is_not_null()
        ).height,
        "primary_vs_terminal_status_disagreements": labels.filter(
            pl.col("primary_label").is_not_null()
            & pl.col("status_terminal_label").is_not_null()
            & (pl.col("primary_label") != pl.col("status_terminal_label"))
        ).height,
        "note": "Policies задано наперед і показано разом; downstream AUC не визначає вибір policy.",
    }
    for path, payload in ((audit_metrics_path, audit), (sensitivity_metrics_path, sensitivity)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return LabelBuildResult(audit=audit, sensitivity=sensitivity)


def binary_labels_from_audit(
    frame: pl.DataFrame, *, label_column: str = "primary_label", available_by: datetime | None = None
) -> dict[str, int]:
    """Читає визначені labels і за потреби обмежує їх prospective fit cutoff."""
    required = {"tender_id", label_column}
    if available_by is not None:
        required.add("label_available_at")
        if available_by.tzinfo is None:
            raise SchemaError("audit labels: available_by має містити часовий пояс")
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SchemaError(f"audit labels: бракує колонок {', '.join(missing)}")
    selected = frame.filter(pl.col(label_column).is_not_null())
    if available_by is not None:
        selected = selected.filter(pl.col("label_available_at") <= available_by.astimezone(UTC))
    return {
        str(row["tender_id"]): int(row[label_column])
        for row in selected.select("tender_id", label_column).iter_rows(named=True)
    }
