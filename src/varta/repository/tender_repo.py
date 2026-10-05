from datetime import date
from decimal import Decimal, InvalidOperation

from psycopg import sql

from varta.repository._read import ReadConnection, cursor_error, cursor_key, fetch_records, make_page
from varta.repository.models import DatasetSnapshot, ReadPage, Record, TenderQuery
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


def tender_statement(
    query: TenderQuery, snapshot: DatasetSnapshot, codec: CursorCodec
) -> tuple[sql.Composed, list[object]]:
    """Будує параметризований запит із відбором представників до keyset-фільтра."""
    sort = f"tenders:{query.ordering}"
    key = cursor_key(query, snapshot, codec, sort, 2)
    clauses, params = _filters(query, snapshot.dataset_id)
    column = "score_final" if query.population == "scored" else "regime_date"
    ordering = sql.SQL("{} DESC, t.tender_id DESC").format(sql.Identifier("t", column))
    source: sql.Composable = sql.SQL("fact_tender t")
    prefix: sql.Composable = sql.SQL("")
    if query.diversify == "buyer":
        prefix = sql.SQL("WITH filtered AS NOT MATERIALIZED (SELECT t.* FROM fact_tender t WHERE {}) ").format(
            sql.SQL(" AND ").join(clauses)
        )
        source = sql.SQL("filtered t")
        clauses = [
            sql.SQL(
                "(t.buyer_id IS NULL OR NOT EXISTS (SELECT 1 FROM filtered b WHERE b.buyer_id = t.buyer_id "
                "AND (b.score_final, b.tender_id) > (t.score_final, t.tender_id)))"
            )
        ]
    if key is not None:
        try:
            if key[0] is None or key[1] is None or not key[1]:
                raise ValueError("Порожній ключ")
            position: Decimal | date = Decimal(key[0]) if query.population == "scored" else date.fromisoformat(key[0])
            if isinstance(position, Decimal) and (not position.is_finite() or not 0 <= position <= 1):
                raise ValueError("Невірний бал")
        except (ValueError, InvalidOperation):
            raise cursor_error() from None
        clauses.append(sql.SQL("({}, t.tender_id) < (%s, %s)").format(sql.Identifier("t", column)))
        params.extend([position, key[1]])
    params.append(query.limit + 1)
    columns = sql.SQL(", ").join(sql.Identifier("t", name) for name in _LIST_COLUMNS)
    return prefix + sql.SQL("SELECT {} FROM {} WHERE {} ORDER BY {} LIMIT %s").format(
        columns, source, sql.SQL(" AND ").join(clauses), ordering
    ), params


class PostgresTenderRepository:
    """Читає процедури з індексованої вітрини за закріпленою публікацією."""

    def __init__(self, connection: ReadConnection, snapshot: DatasetSnapshot, codec: CursorCodec) -> None:
        self._connection, self._snapshot, self._codec = connection, snapshot, codec

    async def list(self, query: TenderQuery) -> ReadPage:
        statement, params = tender_statement(query, self._snapshot, self._codec)
        rows = await fetch_records(self._connection, statement, params)

        def key(row: Record) -> tuple[str, str]:
            value = row["score_final"] if query.population == "scored" else row["regime_date"]
            return str(value), str(row["tender_id"])

        return make_page(rows, query, self._snapshot, self._codec, f"tenders:{query.ordering}", key)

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
