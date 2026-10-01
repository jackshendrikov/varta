import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final

import polars as pl

_FIELDS: Final[tuple[str, ...]] = (
    "contract_date_signed",
    "supplier_region",
    "procuring_entity_region",
    "procuring_entity_kind",
    "cause_code",
    "threshold_applied_kop",
    "category",
    "supplier_id",
    "buyer_id",
    "contract_amount_net_kop",
)
_THRESHOLD_FIELDS: Final[frozenset[str]] = frozenset({"threshold_applied_kop"})
_REQUIRED_POPULATION_COLUMNS: Final[frozenset[str]] = frozenset({"id", "segment", "regime_date", "enriched"})
_ATTRITION_COLUMNS: Final[tuple[str, ...]] = ("id", "segment", "regime_date", "window", "enriched")


def _labels(monitoring_path: Path | None) -> pl.LazyFrame:
    """Формує відфільтрований набір бінарних міток моніторингу за процедурами закупівель."""
    if monitoring_path is None:
        return pl.DataFrame(schema={"id": pl.String, "label": pl.Int8}).lazy()

    return (
        pl.scan_parquet(monitoring_path)
        .group_by("tender_id")
        .agg(
            (pl.col("status") == "addressed").any().alias("positive"),
            (pl.col("status") == "active").any().alias("active"),
            (pl.col("status") == "declined").any().alias("negative"),
        )
        .filter(pl.col("positive") | (~pl.col("active") & pl.col("negative")))
        .select(pl.col("tender_id").alias("id"), pl.col("positive").cast(pl.Int8).alias("label"))
    )


def _window(train_start: date, train_end: date, test_year: int) -> pl.Expr:
    """Повертає вираз категоризації процедури до навчального, тестового або іншого часового вікна."""
    day = pl.col("regime_date")
    return (
        pl.when(day.is_between(train_start, train_end))
        .then(pl.lit("train"))
        .when(day.dt.year() == test_year)
        .then(pl.lit("test"))
        .otherwise(pl.lit("other"))
        .alias("window")
    )


def _population(path: Path, labels: pl.LazyFrame, train_start: date, train_end: date, test_year: int) -> pl.LazyFrame:
    """Будує підготовлений аналітичний зріз сукупності silver-шару з приєднаними мітками."""
    scan = pl.scan_parquet(path)
    names = set(scan.collect_schema().names())
    missing = _REQUIRED_POPULATION_COLUMNS - names
    if missing:
        raise ValueError(f"Для звіту покриття silver потрібні колонки: {', '.join(sorted(missing))}")

    select_exprs: list[pl.Expr] = [pl.col(name) for name in sorted(_REQUIRED_POPULATION_COLUMNS)]
    for name in _FIELDS:
        select_exprs.append(pl.col(name) if name in names else pl.lit(None).alias(name))

    threshold_expr = (
        pl.col("threshold_applicable")
        if "threshold_applicable" in names
        else pl.lit(None).alias("threshold_applicable")
    )
    select_exprs.append(threshold_expr)

    return (
        scan.select(select_exprs)
        .join(labels, on="id", how="left")
        .with_columns(
            _window(train_start, train_end, test_year),
            pl.col("regime_date").dt.year().alias("year"),
            pl.col("enriched").fill_null(False),
            pl.when(pl.col("label") == 1)
            .then(pl.lit("positive"))
            .when(pl.col("label") == 0)
            .then(pl.lit("negative"))
            .otherwise(pl.lit("unlabeled"))
            .alias("label_group"),
        )
    )


def _aggregations() -> list[pl.Expr]:
    """Генерує перелік агрегаційних виразів для аналізу заповненості полів та збагачення."""
    expressions: list[pl.Expr] = [pl.len().alias("rows"), pl.col("enriched").sum().alias("enriched_rows")]
    for name in _FIELDS:
        missing = pl.col(name).is_null()
        inapplicable = (
            (pl.col("threshold_applicable") == False).fill_null(False)  # noqa: E712
            if name in _THRESHOLD_FIELDS
            else pl.lit(False)
        )
        expressions.extend(
            [
                pl.col(name).is_not_null().sum().alias(f"{name}__observed"),
                (missing & inapplicable).sum().alias(f"{name}__inapplicable"),
                (missing & ~inapplicable & ~pl.col("enriched")).sum().alias(f"{name}__no_enrichment"),
                (missing & ~inapplicable & pl.col("enriched")).sum().alias(f"{name}__not_observed"),
            ]
        )
    return expressions


def _record(row: dict[str, Any]) -> dict[str, Any]:
    """Трансформує плаский рядок агрегатів у структурований словник метрик покриття полів."""
    total = int(row["rows"])
    result = {key: value for key, value in row.items() if "__" not in key}
    result["enriched_share"] = row["enriched_rows"] / total if total else None
    result["fields"] = {
        name: {
            "denominator": total,
            "observed": row[f"{name}__observed"],
            "observed_share": row[f"{name}__observed"] / total if total else None,
            "missing_reasons": {
                reason: row[f"{name}__{reason}"] for reason in ("no_enrichment", "not_observed", "inapplicable")
            },
        }
        for name in _FIELDS
    }
    return result


def _compute_window_attrition(joined: pl.LazyFrame, window: str) -> dict[str, Any]:
    """Обчислює переходи мічених процедур між знімками для конкретного вікна сегмента A."""
    old_member = ((pl.col("segment") == "A") & (pl.col("window") == window)).fill_null(False)
    new_member = ((pl.col("segment_new") == "A") & (pl.col("window_new") == window)).fill_null(False)
    return (
        joined.select(
            old_member.sum().alias("previous_rows"),
            new_member.sum().alias("current_rows"),
            (old_member & new_member).sum().alias("retained_rows"),
            (old_member & ~new_member).sum().alias("left_rows"),
            (~old_member & new_member).sum().alias("entered_rows"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )


def _cohort_attrition(current: pl.LazyFrame, previous: pl.LazyFrame | None) -> dict[str, Any]:
    """Оцінює міграцію, стабільність дат та збереження збагачення між двома знімками даних."""
    if previous is None:
        return {"assessed": False, "reason": "Попередній snapshot silver не передано."}

    old = previous.filter(pl.col("label").is_not_null()).select(_ATTRITION_COLUMNS)
    new = current.filter(pl.col("label").is_not_null()).select(_ATTRITION_COLUMNS)

    joined = old.with_columns(pl.lit(True).alias("present")).join(
        new.with_columns(pl.lit(True).alias("present")), on="id", how="full", suffix="_new", coalesce=True
    )

    old_present = pl.col("present").fill_null(False)
    new_present = pl.col("present_new").fill_null(False)
    both = old_present & new_present
    old_enriched = pl.col("enriched").fill_null(False)
    new_enriched = pl.col("enriched_new").fill_null(False)

    summary = (
        joined.select(
            old_present.sum().alias("previous_labeled_rows"),
            new_present.sum().alias("current_labeled_rows"),
            (old_present & ~new_present).sum().alias("removed_rows"),
            (~old_present & new_present).sum().alias("added_rows"),
            (both & ~pl.col("regime_date").eq_missing(pl.col("regime_date_new"))).sum().alias("date_changed_rows"),
            (both & old_enriched & new_enriched).sum().alias("retained_enrichment_rows"),
            (old_enriched & ~new_enriched).sum().alias("lost_enrichment_rows"),
            (~old_enriched & new_enriched).sum().alias("gained_enrichment_rows"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )

    windows = {window: _compute_window_attrition(joined, window) for window in ("train", "test")}

    return {
        "assessed": True,
        "label_policy": "До обох snapshots застосовано ті самі поточні мітки моніторингу.",
        "summary": summary,
        "segment_A_windows": windows,
    }


def _render_attrition_markdown(attrition: dict[str, Any]) -> str:
    """Генерує текстовий звіт динаміки міченої когорти у форматі Markdown."""
    lines: list[str] = [
        "# Зміна labeled cohort",
        "",
        "Для обох snapshots використано однакову поточну політику міток моніторингу.",
        "",
    ]
    if not attrition["assessed"]:
        lines.append(f"Не оцінено: {attrition['reason']}")
        return "\n".join(lines) + "\n"

    lines.extend(["| Показник | Рядки |", "|---|---:|"])
    lines.extend(f"| {name} | {value} |" for name, value in attrition["summary"].items())
    lines.extend(
        [
            "",
            "| Вікно сегмента A | Попередні | Поточні | Збережені | Вийшли | Увійшли |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    columns = ("previous_rows", "current_rows", "retained_rows", "left_rows", "entered_rows")
    for window, counts in attrition["segment_A_windows"].items():
        values = " | ".join(str(counts[name]) for name in columns)
        lines.append(f"| {window} | {values} |")

    return "\n".join(lines) + "\n"


def _validate_window_parameters(train_start: date, train_end: date, test_year: int) -> None:
    """Перевіряє коректність часового діапазону та ізольованість тестового року."""
    if train_start > train_end or train_start.year <= test_year <= train_end.year:
        raise ValueError("Train-дати мають бути впорядковані й не перетинатися з test-роком.")


def _collect_coverage_scopes(
    current: pl.LazyFrame, aggregations: Sequence[pl.Expr]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Обчислює загальні та деталізовані за групами метрики покриття для вибірок."""
    summaries: dict[str, Any] = {}
    groups: list[dict[str, Any]] = []
    scopes = (("overall", current), ("segment_A", current.filter(pl.col("segment") == "A")))

    for scope, population in scopes:
        summary_row = population.select(aggregations).collect(engine="streaming").row(0, named=True)
        summaries[scope] = _record(summary_row)

        grouped = population.group_by("year", "window", "label_group").agg(aggregations)
        rows_iter = grouped.sort("year", "window", "label_group").collect(engine="streaming").iter_rows(named=True)
        for row in rows_iter:
            groups.append({"scope": scope, **_record(row)})

    return summaries, groups


def write_enrichment_coverage(
    silver_path: Path,
    monitoring_path: Path | None,
    previous_silver_path: Path | None,
    output_dir: Path,
    *,
    train_start: date,
    train_end: date,
    test_year: int,
) -> dict[str, Any]:
    """Формує та записує агреговані звіти покриття атрибутів і динаміки міченої когорти."""
    _validate_window_parameters(train_start, train_end, test_year)

    labels = _labels(monitoring_path)
    current = _population(silver_path, labels, train_start, train_end, test_year)
    aggregations = _aggregations()

    summaries, groups = _collect_coverage_scopes(current, aggregations)

    previous = (
        _population(previous_silver_path, labels, train_start, train_end, test_year)
        if previous_silver_path is not None
        else None
    )
    attrition = (
        _cohort_attrition(current, previous)
        if monitoring_path is not None
        else {"assessed": False, "reason": "Індекс моніторингів не передано; labeled cohort невідомий."}
    )

    unavailable_columns = sorted(set(_FIELDS) - set(pl.scan_parquet(silver_path).collect_schema().names()))

    report: dict[str, Any] = {
        "schema_version": 1,
        "labels_assessed": monitoring_path is not None,
        "label_policy": "addressed => 1; otherwise active => excluded; otherwise declined => 0; others excluded",
        "windows": {"train_start": train_start.isoformat(), "train_end": train_end.isoformat(), "test_year": test_year},
        "year_basis": "regime_date",
        "no_history": {"assessed": False, "reason": "Потрібна часова історія ознак, а не лише наявність полів silver."},
        "unavailable_columns": unavailable_columns,
        "summary": summaries,
        "groups": groups,
        "cohort_attrition": attrition,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "enrichment_coverage.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "cohort_attrition.md").write_text(_render_attrition_markdown(attrition), encoding="utf-8")

    return report
