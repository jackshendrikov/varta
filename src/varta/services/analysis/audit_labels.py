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

LABEL_POLICY_VERSION: Final[str] = "dasu_conclusion_v1"
LABEL_SCHEMA_VERSION: Final[str] = "v1"

_DETAIL_COLUMNS: Final[tuple[str, ...]] = (
    "monitoring_id",
    "tender_id",
    "status",
    "violation_occurred",
    "violation_types",
    "conclusion_published_at",
    "exclusion_reason",
)
_DETAIL_COLUMNS_SET: Final[frozenset[str]] = frozenset(_DETAIL_COLUMNS)
_COHORT_REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset({"id", "regime_date"})

_STATUS_TERMINAL_POSITIVE: Final[frozenset[str]] = frozenset({"addressed", "completed"})
_STATUS_TERMINAL_NEGATIVE: Final[frozenset[str]] = frozenset({"declined", "closed"})

_LABEL_SCHEMA: Final[pl.Schema] = pl.Schema(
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
    """Завантажує версійний словник класифікації типів порушень із CSV-файлу."""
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
    """Визначає сумісну мітку результату на основі множини статусів моніторингу."""
    if "addressed" in statuses:
        return 1
    if "active" in statuses:
        return None
    if "declined" in statuses:
        return 0
    return None


def _terminal_status_label(statuses: set[str]) -> int | None:
    """Визначає термінальну евристичну мітку результату для аналізу чутливості."""
    if statuses & _STATUS_TERMINAL_POSITIVE:
        return 1
    if "active" in statuses:
        return None
    if statuses & _STATUS_TERMINAL_NEGATIVE:
        return 0
    return None


def _aware_utc(value: object) -> datetime | None:
    """Нормалізує часову мітку до UTC за наявності інформації про часовий пояс."""
    if not isinstance(value, datetime) or value.tzinfo is None:
        return None
    return value.astimezone(UTC)


def _resolve_primary_and_reason(
    positives: list[dict[str, Any]], negatives: list[dict[str, Any]], unknowns: list[dict[str, Any]], conflict: bool
) -> tuple[int | None, datetime | None, str]:
    """Визначає первинну цільову мітку, дату її публічності та текстову причину присвоєння."""
    if positives:
        available_at = min(
            timestamp for row in positives if (timestamp := _aware_utc(row["conclusion_published_at"])) is not None
        )
        reason = "confirmed_violation_with_conflict" if conflict else "confirmed_violation"
        return 1, available_at, reason

    if unknowns:
        reasons = sorted({str(row["exclusion_reason"] or "unknown_outcome") for row in unknowns})
        return None, None, f"unresolved:{','.join(reasons)}"

    if negatives:
        available_at = max(
            timestamp for row in negatives if (timestamp := _aware_utc(row["conclusion_published_at"])) is not None
        )
        return 0, available_at, "explicit_no_violation"

    return None, None, "no_resolved_conclusion"


def _resolve_tender(rows: list[dict[str, Any]], mapping: dict[str, bool]) -> dict[str, Any]:
    """Згортає моніторинги однієї процедури у вектор цільових міток та статистик."""
    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    unknowns: list[dict[str, Any]] = []
    statuses: set[str] = set()

    for row in rows:
        statuses.add(str(row["status"]))
        is_published = _aware_utc(row["conclusion_published_at"]) is not None
        if row["violation_occurred"] is True and is_published and bool(row["violation_types"]):
            positives.append(row)
        elif row["violation_occurred"] is False and is_published:
            negatives.append(row)
        else:
            unknowns.append(row)

    types = sorted({str(code) for row in positives for code in (row["violation_types"] or [])})
    unknown_types = sorted(code for code in types if code not in mapping)
    conflict = bool(positives and negatives)

    primary, available_at, reason = _resolve_primary_and_reason(positives, negatives, unknowns, conflict)

    if primary == 0:
        secondary: int | None = 0
    elif primary == 1 and any(mapping.get(code) is True for code in types):
        secondary = 1
    else:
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
    """Обчислює розподіл класів для зазначеної колонки міток."""
    return {
        "positive": labels.filter(pl.col(column) == 1).height,
        "negative": labels.filter(pl.col(column) == 0).height,
        "unknown": labels.filter(pl.col(column).is_null()).height,
    }


def _year_counts(labels: pl.DataFrame, cohort_path: Path | None) -> dict[str, dict[str, int]]:
    """Обчислює розподіл значень первинної мітки в розрізі років когорти закупівель."""
    if cohort_path is None:
        return {"not_assessed": _policy_counts(labels, "primary_label")}

    cohort = pl.scan_parquet(cohort_path)
    missing = sorted(_COHORT_REQUIRED_COLUMNS - set(cohort.collect_schema().names()))
    if missing:
        raise SchemaError(f"audit labels: cohort без колонок {', '.join(missing)}")

    joined = labels.join(
        cohort.select(pl.col("id").alias("tender_id"), "regime_date").collect(), on="tender_id", how="left"
    ).with_columns(pl.col("regime_date").dt.year().cast(pl.String).fill_null("unmatched").alias("year"))

    result: dict[str, dict[str, int]] = {
        str(year[0]): _policy_counts(subset, "primary_label") for year, subset in joined.group_by("year")
    }
    return dict(sorted(result.items()))


def _build_audit_report(
    details: pl.DataFrame,
    labels: pl.DataFrame,
    mapping: dict[str, bool],
    output_path: Path,
    mapping_path: Path,
    cohort_path: Path | None,
    collection_metrics: Mapping[str, int] | None,
) -> dict[str, Any]:
    """Генерує словник агрегованих показників та метаданих формування аудиторських міток."""
    status_counts = Counter(str(value) for value in details.get_column("status").to_list())
    exclusion_counts = Counter(str(value or "resolved") for value in details.get_column("exclusion_reason").to_list())
    type_counts = Counter(
        str(code) for codes in details.get_column("violation_types").to_list() for code in (codes or [])
    )

    return {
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


def _build_sensitivity_report(labels: pl.DataFrame) -> dict[str, Any]:
    """Генерує словник порівняльного аналізу узгодженості альтернативних політик міток."""
    return {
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
    """Агрегує деталі моніторингів у цільові мітки процедур і зберігає звіти валідації."""
    scan = pl.scan_parquet(details_path)
    missing = _DETAIL_COLUMNS_SET - set(scan.collect_schema().names())
    if missing:
        raise SchemaError(f"audit labels: у details бракує колонок {', '.join(sorted(missing))}")

    details = scan.select(_DETAIL_COLUMNS).collect().sort("monitoring_id")
    mapping = load_violation_type_mapping(mapping_path)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in details.iter_rows(named=True):
        tender_id = str(row["tender_id"] or "")
        if tender_id:
            grouped.setdefault(tender_id, []).append(row)

    label_rows = [_resolve_tender(rows, mapping) for _, rows in sorted(grouped.items())]
    labels = pl.DataFrame(label_rows, schema=_LABEL_SCHEMA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp.parquet")
    labels.write_parquet(tmp, compression="zstd")
    tmp.replace(output_path)

    audit = _build_audit_report(details, labels, mapping, output_path, mapping_path, cohort_path, collection_metrics)
    sensitivity = _build_sensitivity_report(labels)

    for path, payload in ((audit_metrics_path, audit), (sensitivity_metrics_path, sensitivity)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return LabelBuildResult(audit=audit, sensitivity=sensitivity)


def binary_labels_from_audit(
    frame: pl.DataFrame, *, label_column: str = "primary_label", available_by: datetime | None = None
) -> dict[str, int]:
    """Витягує бінарні мітки процедур з опціональною фільтрацією за граничним моментом доступності."""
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
