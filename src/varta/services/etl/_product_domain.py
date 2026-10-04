import json
import re
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from duckdb.func import FunctionNullHandling

from varta.domain.identifiers import IdentifierClassifier, IdentifierForm
from varta.domain.indicators.concentration import herfindahl
from varta.domain.indicators.splitting import SplittingRecord, crosses_threshold, exclusions
from varta.domain.thresholds import RESOLVABLE_CATEGORIES, ThresholdResolver
from varta.services.etl.external import (
    compile_placeholder_pattern,
    load_edrpou_placeholders,
    load_edrpou_validation_rows,
    load_threshold_rows,
)

if TYPE_CHECKING:
    import duckdb


def register_domain_functions(connection: "duckdb.DuckDBPyConnection", external: dict[str, Path]) -> None:
    """Підключає чинні доменні правила до обмеженого DuckDB-процесу."""
    classifier = IdentifierClassifier(load_edrpou_validation_rows(external["validation"]))
    placeholders = load_edrpou_placeholders(external["placeholders"])
    literals = {r.value for r in placeholders if r.action == "exclude" and r.kind == "literal"}
    patterns = [
        compile_placeholder_pattern(r.value) for r in placeholders if r.action == "exclude" and r.kind == "pattern"
    ]
    rows = load_threshold_rows(external["thresholds"])
    resolver = ThresholdResolver(rows)

    def legal_id(value: str | None) -> bool:
        return classifier.form(value) is IdentifierForm.LEGAL_ENTITY

    def safe_id(value: str | None) -> bool:
        return value is None or legal_id(value) or re.fullmatch(r"[0-9a-f]{64}", value) is not None

    def supplier_known(value: str | None) -> bool:
        return bool(value) and value not in literals and not any(p.search(value or "") for p in patterns)

    def deferred_window(start: date, end: date) -> bool:
        return any(
            r.category == "all"
            and r.buyer_kind == "general"
            and r.disclosure == "deferred"
            and r.valid_from < end
            and (r.valid_to is None or r.valid_to >= start)
            for r in rows
        )

    def series_evidence(
        buyer: str,
        supplier: str,
        cpv: str,
        currency: str | None,
        as_of: date,
        start: date,
        count: int,
        total: int,
        maximum: int,
        category: str | None,
    ) -> str:
        threshold = resolver.resolve(start, category, total) if category in RESOLVABLE_CATEGORIES else None
        current = resolver.resolve(as_of, category, total) if category in RESOLVABLE_CATEGORIES else None
        record = SplittingRecord(
            buyer_id=buyer,
            supplier_id=supplier,
            cpv5=cpv,
            currency=currency,
            regime_date=as_of,
            category=category,
            value_kop=maximum,
            series_length=count,
            series_sum_kop=total,
            series_max_value_kop=maximum,
            series_start_date=start,
            threshold_kop=threshold.amount_kop if threshold else None,
            regime_threshold_kop=current.amount_kop if current else None,
            floor_disclosure=resolver.floor_disclosure(start),
        )
        excluded = sorted(exclusions(record))
        return json.dumps(
            {
                "threshold_kop": record.threshold_kop,
                "crosses_threshold": crosses_threshold(maximum, threshold.amount_kop)
                if not excluded and threshold
                else None,
                "exclusions": excluded,
            }
        )

    connection.create_function("legal_id", legal_id, ["VARCHAR"], "BOOLEAN", null_handling=FunctionNullHandling.SPECIAL)
    connection.create_function("safe_id", safe_id, ["VARCHAR"], "BOOLEAN", null_handling=FunctionNullHandling.SPECIAL)
    connection.create_function(
        "supplier_known", supplier_known, ["VARCHAR"], "BOOLEAN", null_handling=FunctionNullHandling.SPECIAL
    )
    connection.create_function("deferred_window", deferred_window, ["DATE", "DATE"], "BOOLEAN")
    connection.create_function(
        "portfolio_hhi", herfindahl, ["BIGINT[]"], "DOUBLE", null_handling=FunctionNullHandling.SPECIAL
    )
    connection.create_function(
        "series_evidence",
        series_evidence,
        ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "DATE", "DATE", "BIGINT", "BIGINT", "BIGINT", "VARCHAR"],
        "VARCHAR",
        null_handling=FunctionNullHandling.SPECIAL,
    )
