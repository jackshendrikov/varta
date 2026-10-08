import math
from builtins import list as list_type
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Final

from psycopg import sql

from varta.repository._read import ReadConnection, cursor_error, cursor_key, fetch_records, make_page
from varta.repository.models import SUBJECT_SIGNAL_FEATURES, DatasetSnapshot, ReadPage, Record, TenderQuery
from varta.repository.protocols import CursorCodec

_LIST_COLUMNS = (
    "tender_id",
    "tender_code",
    "regime_date",
    "procurement_method_type",
    "segment",
    "cpv5",
    "category",
    "buyer_id",
    "buyer_name",
    "region",
    "supplier_id_hash",
    "supplier_name",
    "tender_value",
    "award_value",
    "currency",
    "disclosure",
    "enriched",
    "score_final",
    "tail_share",
    "tail_count",
    "top_1pct",
    "score_unavailable_reason",
    "supplier_attribution_known",
    "stratum",
    "stratum_n",
    "stratum_percentile",
    "priority_band",
)
_EQUALITY_FILTERS = (
    "buyer_id",
    "region",
    "cpv5",
    "category",
    "segment",
    "procurement_method_type",
    "currency",
    "disclosure",
    "enriched",
    "top_1pct",
    "priority_band",
)


def _filters(query: TenderQuery, dataset_id: str) -> tuple[list[sql.Composable], list[object]]:
    clauses: list[sql.Composable] = [sql.SQL("t.dataset_id = %s")]
    params: list[object] = [dataset_id]
    if query.population == "scored":
        clauses.append(sql.SQL("t.score_final IS NOT NULL"))
    for name in _EQUALITY_FILTERS:
        value = getattr(query, name)
        if value is not None:
            if value == "unknown" and name in {"buyer_id", "region"}:
                clauses.append(
                    sql.SQL("(t.region IS NULL OR btrim(t.region) = '')")
                    if name == "region"
                    else sql.SQL("t.buyer_id IS NULL")
                )
                continue
            clauses.append(sql.SQL("{} = %s").format(sql.Identifier("t", name)))
            params.append(value)
    for value, column, operator in (
        (query.from_date, "regime_date", ">="),
        (query.to_date, "regime_date", "<="),
        (query.amount_min, "tender_value", ">="),
        (query.amount_max, "tender_value", "<="),
        (query.score_min, "score_final", ">="),
    ):
        if value is not None:
            clauses.append(sql.SQL("{} {} %s").format(sql.Identifier("t", column), sql.SQL(operator)))
            params.append(value)
    if query.q is not None:
        clauses.append(
            sql.SQL("(t.search_tsv @@ websearch_to_tsquery('simple', %s) OR t.tender_id = %s OR t.tender_code = %s)")
        )
        params.extend([query.q] * 3)
    if query.monitoring_status is not None:
        clauses.append(
            sql.SQL(
                "EXISTS (SELECT 1 FROM tender_monitorings m WHERE m.dataset_id = t.dataset_id "
                "AND m.tender_id = t.tender_id AND m.status = %s)"
            )
        )
        params.append(query.monitoring_status)
    if query.indicator is not None:
        expression = {
            "observed": "f.features->'indicator_values'->>%s IS NOT NULL",
            "signal": "f.features->'indicator_values'->%s IN ('1'::jsonb, 'true'::jsonb)",
            "no_signal": "f.features->'indicator_values'->%s IN ('0'::jsonb, 'false'::jsonb)",
            "missing": "f.features->'indicator_values'->>%s IS NOT NULL",
        }[query.indicator_state or "observed"]
        prefix = "NOT EXISTS" if query.indicator_state == "missing" else "EXISTS"
        clauses.append(
            sql.SQL(
                "{} (SELECT 1 FROM tender_features f WHERE f.dataset_id = t.dataset_id "
                "AND f.tender_id = t.tender_id AND {})"
            ).format(sql.SQL(prefix), sql.SQL(expression))
        )
        params.append(query.indicator)
    return clauses, params


def _position(query: TenderQuery, key: tuple[str | None, ...]) -> list[object]:
    """Розбирає підписану позицію курсора у типізовані значення ключа сортування."""
    try:
        if key[-1] is None or not key[-1]:
            raise ValueError("Порожній ключ")
        if query.ordering == "date":
            return [date.fromisoformat(key[0] or ""), key[-1]]
        score = Decimal(key[-2] or "")
        if not score.is_finite() or not 0 <= score <= 1:
            raise ValueError("Невірний бал")
        if query.ordering == "score":
            return [score, key[-1]]
        percentile = float(key[0] or "")
        if not math.isfinite(percentile) or not 0 <= percentile <= 1:
            raise ValueError("Невірний процентиль")
        return [percentile, score, key[-1]]
    except (ValueError, InvalidOperation):
        raise cursor_error() from None


_ORDER_COLUMNS = {
    "score": ("score_final", "tender_id"),
    "percentile": ("stratum_percentile", "score_final", "tender_id"),
    "date": ("regime_date", "tender_id"),
}


# Поля, що звужують множину процедур; решта полів керують лише сторінкою й добіркою.
SELECTION_FIELDS: Final = (
    *_EQUALITY_FILTERS,
    "from_date",
    "to_date",
    "amount_min",
    "amount_max",
    "score_min",
    "q",
    "monitoring_status",
    "indicator",
    "indicator_state",
)


def _unfiltered(query: TenderQuery) -> bool:
    """Скорер оцінює лише гривневі процедури, тож UAH не звужує множину оцінених і швидкий шлях не закриває."""
    return all(
        getattr(query, name) is None or (name == "currency" and query.currency == "UAH") for name in SELECTION_FIELDS
    )


def tender_statement(
    query: TenderQuery, snapshot: DatasetSnapshot, codec: CursorCodec
) -> tuple[sql.Composed, list[object]]:
    """Будує параметризований запит; ліміт на замовника рахується після фільтрів у порядку сторінки."""
    ordering = query.ordering
    columns_order = _ORDER_COLUMNS[ordering]
    key = cursor_key(query, snapshot, codec, f"tenders:{ordering}", len(columns_order))
    clauses, params = _filters(query, snapshot.dataset_id)
    if ordering == "percentile":
        clauses.append(sql.SQL("t.stratum_percentile IS NOT NULL"))
    order = sql.SQL(", ").join(sql.SQL("{} DESC").format(sql.Identifier("t", name)) for name in columns_order)
    columns = sql.SQL(", ").join(sql.Identifier("t", name) for name in _LIST_COLUMNS)
    tail: list[sql.Composable] = []
    windowed = False
    if query.diversify == "buyer":
        if ordering == "percentile" and _unfiltered(query):
            # Готовий ранг пораховано в порядку percentile-видачі, тож без відбору він збігається з рангом у видачі
            tail.append(sql.SQL("(t.buyer_rank IS NULL OR t.buyer_rank <= %s)"))
        else:
            # Ранг має бути в межах відфільтрованої множини, тож обмеження стоїть над віконною функцією
            windowed = True
            tail.append(sql.SQL("(t.buyer_id IS NULL OR t.buyer_pos <= %s)"))
        params.append(query.per_buyer)
    if key is not None:
        tail.append(
            sql.SQL("({}) < ({})").format(
                sql.SQL(", ").join(sql.Identifier("t", name) for name in columns_order),
                sql.SQL(", ").join(sql.SQL("%s") for _ in columns_order),
            )
        )
        params.extend(_position(query, key))
    params.append(query.limit + 1)
    source: sql.Composable = sql.SQL("fact_tender t")
    if windowed:
        source = sql.SQL(
            "(SELECT {columns}, row_number() OVER (PARTITION BY t.buyer_id ORDER BY {order}) AS buyer_pos "
            "FROM fact_tender t WHERE {inner}) t"
        ).format(columns=columns, order=order, inner=sql.SQL(" AND ").join(clauses))
        clauses = []
    return sql.SQL("SELECT {columns} FROM {source} WHERE {where} ORDER BY {order} LIMIT %s").format(
        columns=columns, source=source, where=sql.SQL(" AND ").join([*clauses, *tail]), order=order
    ), params


class PostgresTenderRepository:
    """Читає процедури з індексованої вітрини за закріпленою публікацією."""

    def __init__(self, connection: ReadConnection, snapshot: DatasetSnapshot, codec: CursorCodec) -> None:
        self._connection, self._snapshot, self._codec = connection, snapshot, codec

    async def list(self, query: TenderQuery) -> ReadPage:
        statement, params = tender_statement(query, self._snapshot, self._codec)
        rows = await fetch_records(self._connection, statement, params)
        await self._attach_signals(rows)

        def key(row: Record) -> tuple[str, ...]:
            tender_id = str(row["tender_id"])
            if query.ordering == "date":
                return str(row["regime_date"]), tender_id
            if query.ordering == "percentile":
                return str(row["stratum_percentile"]), str(row["score_final"]), tender_id
            return str(row["score_final"]), tender_id

        return make_page(rows, query, self._snapshot, self._codec, f"tenders:{query.ordering}", key)

    async def _attach_signals(self, rows: list_type[Record]) -> None:
        """Додає до рядків уже збережені значення предметних ознак однією індексованою вибіркою."""
        if not rows:
            return
        found = await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT f.tender_id, jsonb_object_agg(e.key, e.value) AS signal_values FROM tender_features f "
                "CROSS JOIN LATERAL jsonb_each(f.features->'indicator_values') e "
                "WHERE f.dataset_id = %s AND f.tender_id = ANY(%s) AND e.key = ANY(%s) GROUP BY f.tender_id"
            ),
            [self._snapshot.dataset_id, [row["tender_id"] for row in rows], list_type(SUBJECT_SIGNAL_FEATURES)],
        )
        by_tender = {row["tender_id"]: row["signal_values"] for row in found}
        for row in rows:
            row["subject_signals"] = by_tender.get(row["tender_id"], {})

    async def get(self, tender_id: str) -> Record | None:
        rows = await fetch_records(
            self._connection,
            sql.SQL("SELECT t.* FROM fact_tender t WHERE t.dataset_id = %s AND t.tender_id = %s"),
            [self._snapshot.dataset_id, tender_id],
        )
        if not rows:
            return None
        rows[0].pop("search_tsv", None)
        return rows[0]
