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
# Початковий розмір префікса видачі для рангу замовника, коефіцієнт розширення й стеля
INITIAL_PREFIX: Final = 200
PREFIX_GROWTH: Final = 8
MAX_PREFIX: Final = 1_048_576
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
        prefix = "NOT EXISTS" if query.indicator_state == "missing" else "EXISTS"
        clauses.append(
            sql.SQL("{} (SELECT 1 FROM indicator_matches f WHERE f.tender_id = t.tender_id)").format(sql.SQL(prefix))
        )
    return clauses, params


def _indicator_matches(query: TenderQuery, dataset_id: str) -> tuple[sql.Composable, list[object]]:
    """Відбирає вихідні значення через GIN один раз, не читаючи JSON для кожної процедури каталогу."""
    values = "f.features->'indicator_values'"
    if query.indicator_state in {"signal", "no_signal"}:
        number, boolean = ("1", "true") if query.indicator_state == "signal" else ("0", "false")
        condition = sql.SQL(
            f"({values} @> jsonb_build_object(%s::text, {number}) OR "
            f"{values} @> jsonb_build_object(%s::text, {boolean}))"
        )
        params: list[object] = [dataset_id, query.indicator, query.indicator]
    else:
        condition = sql.SQL(f"{values} ? %s AND {values}->>%s IS NOT NULL")
        params = [dataset_id, query.indicator, query.indicator]
    return sql.SQL(
        "indicator_matches AS MATERIALIZED (SELECT f.tender_id FROM tender_features f "
        "WHERE f.dataset_id = %s AND {condition})"
    ).format(condition=condition), params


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
_SELECTION_COLUMNS = ("tender_id", "buyer_id", "regime_date", "score_final", "stratum_percentile")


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


def uses_window(query: TenderQuery) -> bool:
    """Ранг замовника рахується віконною функцією, коли готового рангу в порядку видачі немає."""
    return query.diversify == "buyer" and not (query.ordering == "percentile" and _unfiltered(query))


def tender_statement(
    query: TenderQuery, snapshot: DatasetSnapshot, codec: CursorCodec, prefix: int = INITIAL_PREFIX
) -> tuple[sql.Composed, list[object]]:
    """Будує параметризований запит; ліміт на замовника рахується після фільтрів у порядку сторінки."""
    ordering = query.ordering
    columns_order = _ORDER_COLUMNS[ordering]
    key = cursor_key(query, snapshot, codec, f"tenders:{ordering}", len(columns_order))
    clauses, params = _filters(query, snapshot.dataset_id)
    if ordering == "percentile":
        clauses.append(sql.SQL("t.stratum_percentile IS NOT NULL"))
    order = sql.SQL(", ").join(sql.SQL("{} DESC").format(sql.Identifier("t", name)) for name in columns_order)
    full_columns = sql.SQL(", ").join(sql.Identifier("t", name) for name in _LIST_COLUMNS)
    # Широкі назви й поля картки читаємо лише після відбору сторінки, щоб фільтри могли працювати з індексу.
    windowed = uses_window(query)
    deferred = windowed or not _unfiltered(query)
    columns = sql.SQL(", ").join(sql.Identifier("t", name) for name in _SELECTION_COLUMNS) if deferred else full_columns
    tail: list[sql.Composable] = []
    if query.diversify == "buyer":
        if windowed:
            # Ранг має бути в межах відфільтрованої множини, тож обмеження стоїть над віконною функцією
            tail.append(sql.SQL("(t.buyer_id IS NULL OR t.buyer_pos <= %s)"))
            params.append(prefix)
        else:
            # Готовий ранг пораховано в порядку percentile-видачі, тож без відбору він збігається з рангом у видачі
            tail.append(sql.SQL("(t.buyer_rank IS NULL OR t.buyer_rank <= %s)"))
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
        # Вищі за позицією рядки вже в префіксі, тож ранг у ньому збігається з рангом у повній множині
        source = sql.SQL(
            "(SELECT {columns}, row_number() OVER (PARTITION BY t.buyer_id ORDER BY {order}) AS buyer_pos, "
            "count(*) OVER () AS prefix_size "
            "FROM (SELECT {columns} FROM fact_tender t WHERE {inner} ORDER BY {order} LIMIT %s) t) t"
        ).format(columns=columns, order=order, inner=sql.SQL(" AND ").join(clauses))
        clauses = []
        columns = sql.SQL("{}, t.prefix_size").format(columns)
    statement = sql.SQL("SELECT {columns} FROM {source} WHERE {where} ORDER BY {order} LIMIT %s").format(
        columns=columns, source=source, where=sql.SQL(" AND ").join([*clauses, *tail]), order=order
    )
    if deferred:
        params.append(snapshot.dataset_id)
        matches: sql.Composable = sql.SQL("")
        if query.indicator is not None:
            indicator_statement, indicator_params = _indicator_matches(query, snapshot.dataset_id)
            matches = sql.SQL("{}, ").format(indicator_statement)
            params = [*indicator_params, *params]
        statement = sql.SQL(
            "WITH {matches}page AS MATERIALIZED ({page}) SELECT {columns}{size} FROM page "
            "JOIN fact_tender t ON t.dataset_id = %s AND t.tender_id = page.tender_id ORDER BY {order}"
        ).format(
            page=statement,
            matches=matches,
            columns=full_columns,
            size=sql.SQL(", page.prefix_size") if windowed else sql.SQL(""),
            order=order,
        )
    elif query.indicator is not None:
        matches, indicator_params = _indicator_matches(query, snapshot.dataset_id)
        params = [*indicator_params, *params]
        statement = sql.SQL("WITH {matches} {statement}").format(matches=matches, statement=statement)
    return statement, params


class PostgresTenderRepository:
    """Читає процедури з індексованої вітрини за закріпленою публікацією."""

    def __init__(self, connection: ReadConnection, snapshot: DatasetSnapshot, codec: CursorCodec) -> None:
        self._connection, self._snapshot, self._codec = connection, snapshot, codec

    async def list(self, query: TenderQuery, *, signals: bool = True) -> ReadPage:
        rows = await self._select(query)
        # Предметні сигнали потрібні лише екрану; вивантаження їх не віддає, а добірка дорожча за сам відбір
        if signals:
            await self._attach_signals(rows)

        def key(row: Record) -> tuple[str, ...]:
            tender_id = str(row["tender_id"])
            if query.ordering == "date":
                return str(row["regime_date"]), tender_id
            if query.ordering == "percentile":
                return str(row["stratum_percentile"]), str(row["score_final"]), tender_id
            return str(row["score_final"]), tender_id

        return make_page(rows, query, self._snapshot, self._codec, f"tenders:{query.ordering}", key)

    async def _select(self, query: TenderQuery) -> list_type[Record]:
        """Для рангу замовника розширює префікс видачі, доки сторінка не наповниться або множина не вичерпається."""
        if not uses_window(query):
            statement, params = tender_statement(query, self._snapshot, self._codec)
            return await fetch_records(self._connection, statement, params)
        prefix = INITIAL_PREFIX
        while True:
            statement, params = tender_statement(query, self._snapshot, self._codec, prefix)
            rows = await fetch_records(self._connection, statement, params)
            # Без курсора порожня відповідь означає порожній префікс: непорожній завжди дає хоч один рядок
            exhausted = int(str(rows[0]["prefix_size"])) < prefix if rows else query.cursor is None
            for row in rows:
                row.pop("prefix_size")
            if len(rows) > query.limit or exhausted or prefix >= MAX_PREFIX:
                return rows
            prefix = min(prefix * PREFIX_GROWTH, MAX_PREFIX)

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
