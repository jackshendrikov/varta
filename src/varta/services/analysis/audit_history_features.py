from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis.audit_labels import _resolve_tender, load_violation_type_mapping

# Вікно історії замовника; та сама довжина, що й у віконних ознаках пари замовник-постачальник.
AUDIT_HISTORY_WINDOW_DAYS: Final = 365
AUDIT_HISTORY_FEATURES: Final[tuple[str, ...]] = (
    "audit_known_outcomes_365d",
    "audit_positive_outcomes_365d",
    "audit_laplace_rate_365d",
    "audit_published_conclusions_365d",
    "audit_days_since_last_conclusion",
    "audit_no_prior_audit",
    "audit_history_365d_censored",
)
# Київський календар, як у bronze._date_expr: момент публікації переводиться в локальний день.
_KYIV_TZ: Final = ZoneInfo("Europe/Kyiv")
_FOCAL_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "buyer_id", "regime_date")
_CONCLUSION_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "buyer_id", "published_date", "outcome")
_DETAIL_COLUMNS: Final[tuple[str, ...]] = (
    "monitoring_id",
    "tender_id",
    "status",
    "violation_occurred",
    "violation_types",
    "conclusion_published_at",
    "exclusion_reason",
)
_CONCLUSION_SCHEMA: Final = pl.Schema(
    {"tender_id": pl.String(), "buyer_id": pl.String(), "published_date": pl.Date(), "outcome": pl.Int8()}
)


def _require(frame: pl.DataFrame, columns: tuple[str, ...], *, what: str) -> None:
    """Відсутня колонка зупиняє побудову: мовчазний нуль у лічильнику історії не відрізнити від даних."""
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise SchemaError(f"audit history: у {what} бракує колонок {', '.join(missing)}")


def build_audit_history_features(
    focal: pl.DataFrame, conclusions: pl.DataFrame, *, window_days: int = AUDIT_HISTORY_WINDOW_DAYS
) -> pl.DataFrame:
    """Сім ознак попередньої історії моніторингу замовника на кожну процедуру focal-кадру.

    Одиниця обліку - процедура, а не моніторинг: кілька моніторингів однієї процедури описують ту саму
    подію, тож рахувати їх окремо означало б зважувати замовника за активністю ДАСУ. Враховуються лише
    події, чия київська календарна дата публікації строго раніша за regime_date процедури; сама
    процедура з власної історії виключається. Вікно відкрите з обох боків: подія рівно на межі
    regime_date - window_days у лічильники вікна не входить, але доводить, що історія спостерігається
    від початку вікна, тому прапорець цензурування вона знімає. Відстань до останньої події рахується
    по всій попередній історії, а не лише у вікні: пауза довша за вікно - теж спостереження.
    """
    _require(focal, _FOCAL_COLUMNS, what="focal-кадрі")
    _require(conclusions, _CONCLUSION_COLUMNS, what="кадрі висновків")
    window_start = pl.col("regime_date").dt.offset_by(f"-{window_days}d")
    in_window = pl.col("published_date") > window_start
    prior = (
        focal.select(_FOCAL_COLUMNS)
        .join(conclusions.select(_CONCLUSION_COLUMNS), on="buyer_id", how="inner", suffix="_prior")
        .filter(pl.col("published_date") < pl.col("regime_date"), pl.col("tender_id_prior") != pl.col("tender_id"))
    )
    aggregated = prior.group_by("tender_id").agg(
        (in_window & pl.col("outcome").is_not_null()).sum().alias("known"),
        (in_window & (pl.col("outcome") == 1)).sum().alias("positive"),
        in_window.sum().alias("published"),
        pl.col("published_date").max().alias("last_seen"),
        pl.col("published_date").min().alias("first_seen"),
    )
    joined = focal.select(_FOCAL_COLUMNS).join(aggregated, on="tender_id", how="left")
    known = pl.col("known").fill_null(0).cast(pl.Int64)
    positive = pl.col("positive").fill_null(0).cast(pl.Int64)
    return joined.select(
        pl.col("tender_id"),
        known.alias("audit_known_outcomes_365d"),
        positive.alias("audit_positive_outcomes_365d"),
        ((positive + 1) / (known + 2)).cast(pl.Float64).alias("audit_laplace_rate_365d"),
        pl.col("published").fill_null(0).cast(pl.Int64).alias("audit_published_conclusions_365d"),
        (pl.col("regime_date") - pl.col("last_seen"))
        .dt.total_days()
        .cast(pl.Float64)
        .alias("audit_days_since_last_conclusion"),
        (known == 0).cast(pl.Int8).alias("audit_no_prior_audit"),
        # Без жодної спостереженої події історія замовника не спостерігається взагалі, тому цензурована.
        (pl.col("first_seen").is_null() | (pl.col("first_seen") > window_start))
        .cast(pl.Int8)
        .alias("audit_history_365d_censored"),
    )


def _event(rows: list[dict[str, Any]], mapping: Mapping[str, bool]) -> tuple[datetime, int | None] | None:
    """Момент і результат однієї процедури за ADR-026; процедура без опублікованого висновку події не дає.

    Відомий результат датується моментом, на який він став публічним (label_available_at): датувати
    його ранішою публікацією означало б приписати замовникові знання, якого на ту дату не існувало.
    """
    resolved = _resolve_tender(rows, dict(mapping))
    outcome = resolved["primary_label"]
    available_at = resolved["label_available_at"]
    if outcome is not None and isinstance(available_at, datetime):
        return available_at, int(outcome)
    published = [
        value["conclusion_published_at"]
        for value in rows
        if isinstance(value["conclusion_published_at"], datetime) and value["conclusion_published_at"].tzinfo
    ]
    if not published:
        return None
    return min(published), None


def conclusions_from_details(
    details: pl.DataFrame, buyers: pl.DataFrame, *, mapping: Mapping[str, bool]
) -> pl.DataFrame:
    """Моніторинги ДАСУ -> події рівня процедури з київською датою публікації і результатом за ADR-026.

    Конфлікт кількох моніторингів однієї процедури розв'язується тим самим правилом, що й target:
    підтверджене порушення робить подію позитивною. Рахувати таку подію як невідому означало б міряти
    історію замовника за іншим критерієм, ніж той, що прогнозується.
    """
    _require(details, _DETAIL_COLUMNS, what="details моніторингів")
    _require(buyers, ("tender_id", "buyer_id"), what="довіднику замовників")
    by_tender = {
        str(row["tender_id"]): str(row["buyer_id"])
        for row in buyers.select("tender_id", "buyer_id").iter_rows(named=True)
        if row["buyer_id"] is not None
    }
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in details.select(_DETAIL_COLUMNS).sort("monitoring_id").iter_rows(named=True):
        tender_id = str(row["tender_id"] or "")
        # Процедура поза локальним каркасом не має замовника, тож події нема до кого приписати.
        if tender_id and tender_id in by_tender:
            grouped.setdefault(tender_id, []).append(row)
    rows: list[dict[str, Any]] = []
    for tender_id, monitorings in sorted(grouped.items()):
        event = _event(monitorings, mapping)
        if event is None:
            continue
        moment, outcome = event
        rows.append(
            {
                "tender_id": tender_id,
                "buyer_id": by_tender[tender_id],
                "published_date": moment.astimezone(_KYIV_TZ).date(),
                "outcome": outcome,
            }
        )
    return pl.DataFrame(rows, schema=_CONCLUSION_SCHEMA)


def read_audit_history_conclusions(details_path: Path, silver_path: Path, mapping_path: Path) -> pl.DataFrame:
    """Читає адресно зібрані conclusions і замовників каркаса -> події історії рівня процедури.

    Історія замовника береться з усіх сегментів silver, а не лише з неконкурентного: моніторинг
    конкурентної процедури того самого замовника - така сама попередня подія.
    """
    silver = pl.scan_parquet(silver_path)
    names = set(silver.collect_schema().names())
    missing = [name for name in ("id", "buyer_id") if name not in names]
    if missing:
        raise SchemaError(f"audit history: у {silver_path.name} бракує колонок {', '.join(missing)}")
    buyers = silver.select(pl.col("id").alias("tender_id"), pl.col("buyer_id").cast(pl.String)).collect()
    details = pl.read_parquet(details_path)
    return conclusions_from_details(details, buyers, mapping=load_violation_type_mapping(mapping_path))


def audit_history_coverage(conclusions: pl.DataFrame) -> dict[str, Any]:
    """Покриття зібраної історії: скільки подій, замовників і межі спостереженого проміжку."""
    dates: list[date] = conclusions.get_column("published_date").drop_nulls().to_list()
    return {
        "n_events": conclusions.height,
        "n_buyers": conclusions.get_column("buyer_id").n_unique(),
        "n_known_outcomes": conclusions.filter(pl.col("outcome").is_not_null()).height,
        "n_positive_outcomes": conclusions.filter(pl.col("outcome") == 1).height,
        "first_observed": min(dates).isoformat() if dates else None,
        "last_observed": max(dates).isoformat() if dates else None,
    }
