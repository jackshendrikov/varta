from calendar import monthrange
from datetime import date, timedelta
from decimal import Decimal

from varta.api.presenters import coverage, money
from varta.core.read_contract import CONCENTRATION_WINDOW_DAYS, SCORE_SCALE
from varta.models.api.buyers import (
    BuyerActivity,
    BuyerConcentration,
    BuyerSummary,
    ConcentrationPoint,
    Series,
    SupplierAmounts,
    SupplierSummary,
)
from varta.models.api.common import Coverage
from varta.models.api.data import Exclusion, MonthlyPoint
from varta.repository.models import DatasetSnapshot, Record


def unknown_coverage(unit: str) -> Coverage:
    return Coverage(
        observed=0, eligible=0, unit=unit, status="unknown", reason="Відповідні спостереження не опубліковано"
    )


def buyer_summary(row: Record, amounts: list[Record]) -> BuyerSummary:
    """Використовує знаменник оцінених процедур, не кількість у поточній сторінці."""
    scored, top = int(str(row["n_scored"])), int(str(row["n_top_1pct"]))
    selected = [value for value in amounts if value["buyer_id"] == row["buyer_id"]]
    return BuyerSummary.model_validate(
        {
            "id": row["buyer_id"],
            "name": row["buyer_name"],
            "region": None,
            "n_catalog": row["n_catalog"],
            "n_scored": scored,
            "n_top_1pct": top,
            "top_share": top / scored if scored else None,
            "smoothed_top_share": row.get("priority_rate"),
            "max_score": format(Decimal(str(row["max_score"])), f".{SCORE_SCALE}f")
            if row["max_score"] is not None
            else None,
            "top_amounts": [
                money(value["top_value"], value["currency"]) for value in selected if value["top_value"] is not None
            ],
            "total_amounts": [
                money(value["total_value"], value["currency"]) for value in selected if value["total_value"] is not None
            ],
            "coverage": coverage(scored, int(str(row["n_catalog"]))),
            "first_date": row["first_date"],
            "last_date": row["last_date"],
        }
    )


def next_month(day: date) -> date:
    """Переходить до початку наступного місяця через його календарну межу."""
    return day.replace(day=monthrange(day.year, day.month)[1]) + timedelta(days=1)


def months(start: date, end: date) -> list[date]:
    result = []
    current = start.replace(day=1)
    while current <= end:
        result.append(current)
        current = next_month(current)
    return result


def activity_data(rows: list[Record], start: date, end: date, currency: str, *, comparable: bool) -> BuyerActivity:
    """Доповнює відсутні місяці явними прогалинами, не нульовими закупівлями."""
    points = []
    excluded: dict[str, int] = {}
    for month in months(start, end):
        partitions = [row for row in rows if row["month"] == month]
        for row in partitions:
            if comparable and row["disclosure"] != "mandatory":
                reason = f"{row['disclosure']}_not_comparable"
                excluded[reason] = excluded.get(reason, 0) + int(str(row["n_catalog"]))
        selected = [row for row in partitions if not comparable or row["disclosure"] == "mandatory"]
        if not selected:
            points.append(
                MonthlyPoint(
                    month=month.strftime("%Y-%m"),
                    count=None,
                    amount=None,
                    disclosure="mandatory" if comparable else "unknown",
                    state="unobserved",
                    reason="Спостереження за цей місяць у вибраному режимі відсутні",
                    coverage=unknown_coverage("procedures"),
                )
            )
        for row in selected:
            censored = row["disclosure"] == "deferred"
            points.append(
                MonthlyPoint.model_validate(
                    {
                        "month": month.strftime("%Y-%m"),
                        "count": None if censored else row["n_catalog"],
                        "amount": None if censored else money(row["total_value"], currency),
                        "disclosure": row["disclosure"],
                        "state": "censored" if censored else "observed",
                        "reason": "Розкриття звітів відкладене; кількість і суми неповні"
                        if censored
                        else (
                            "Добровільне оприлюднення; самовідібрана сукупність"
                            if row["disclosure"] == "voluntary"
                            else None
                        ),
                        "coverage": coverage(int(str(row["n_amount"])), int(str(row["n_catalog"]))),
                    }
                )
            )
    return BuyerActivity(
        points=points,
        exclusions=[Exclusion(reason=reason, count=count) for reason, count in sorted(excluded.items())],
        currency=currency,
        date_from=start,
        date_to=end,
    )


def concentration_data(rows: list[Record], start: date, end: date) -> BuyerConcentration:
    """Зберігає готовий HHI та маскує цензуровану або неспостережену підтримку."""
    points = []
    for day in months(start, end):
        row = next((value for value in rows if value["as_of"] == day), None)
        left, deferred = bool(row and row["left_censored"]), bool(row and row["deferred_censored"])
        censored = left or deferred
        missing = row is None or row["hhi"] is None
        points.append(
            ConcentrationPoint.model_validate(
                {
                    "as_of": day,
                    "window_start": row["window_start"] if row else day - timedelta(days=CONCENTRATION_WINDOW_DAYS),
                    "hhi": row["hhi"] if row and not censored and not missing else None,
                    "top_supplier_share": row["top_supplier_share"] if row and not censored and not missing else None,
                    "support": row["n_observed"] if row else 0,
                    "state": "censored" if censored else ("missing" if missing else "observed"),
                    "reason": "Портфель перетинає неповний період спостереження або відкладене розкриття"
                    if censored
                    else ("Немає спостереженого додатного портфеля" if missing else None),
                    "coverage": coverage(int(str(row["n_observed"])), int(str(row["n_candidates"])), unit="awards")
                    if row
                    else unknown_coverage("awards"),
                    "award_dates_observed": row["award_dates_observed"] if row else 0,
                    "left_censored": left,
                    "deferred_censored": deferred,
                }
            )
        )
    return BuyerConcentration(points=points, date_from=start, date_to=end)


def supplier_amounts(row: Record | None, buyer_id: str, currency: str) -> SupplierAmounts:
    """Не видає відсутній валютний портфель за спостережену нульову суму."""
    count = int(str(row["n_procedures"])) if row else 0
    unknown = int(str(row["unattributed_n_procedures"])) if row else 0
    observed = int(str(row["n_amount"])) if row else 0
    return SupplierAmounts.model_validate(
        {
            "buyer_id": buyer_id,
            "n_procedures": count,
            **{
                name: money(row[name], currency) if row and observed else None
                for name in ("procedure_amount", "attributed_amount", "unattributed_amount")
            },
            "unattributed_n_procedures": unknown,
            "unattributed_tender_ids": row["unattributed_tender_ids"] if row else [],
            "coverage": coverage(count - unknown, count) if row else unknown_coverage("procedures"),
            "money_coverage": coverage(observed, count) if row else unknown_coverage("procedures"),
        }
    )


def supplier_summary(row: Record, summary: SupplierAmounts, currency: str) -> SupplierSummary:
    amount = money(row["award_value"], currency)
    denominator = summary.procedure_amount
    count, attributed = int(str(row["n_tenders"])), int(str(row["n_attributed"]))
    return SupplierSummary.model_validate(
        {
            "id_hash": row["supplier_id"],
            "name": None,
            "n_tenders": count,
            "amount": amount,
            "share": float(amount.amount / denominator.amount)
            if amount and denominator and denominator.amount
            else None,
            "attribution": "known" if attributed == count else "unattributed",
            "coverage": coverage(attributed, count),
        }
    )


def series_summary(row: Record, snapshot: DatasetSnapshot) -> Series:
    return Series.model_validate(
        {
            "id": row["series_id"],
            "buyer_id": row["buyer_id"],
            "supplier_id_hash": row["supplier_id"],
            "cpv": row["cpv5"],
            "currency": row["currency"],
            "focal_date": row["as_of"],
            "window_start": row["start_date"],
            "rule_version": snapshot.manifest["builder_sha256"],
            "n_members": row["n_members"],
            "amount": money(row["total_value"], row["currency"]),
            "crosses_threshold": row["crosses_threshold"] if row["attribution_known"] else None,
            "exclusions": row["exclusions"],
            "coverage": coverage(
                int(str(row["n_members"])) if row["attribution_known"] else 0, int(str(row["n_members"]))
            ),
        }
    )
