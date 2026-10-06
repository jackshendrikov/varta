from builtins import list as list_type
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Final

from psycopg import sql

from varta.core.read_contract import JSON_SAFE_INTEGER_MAX, MAX_BUYER_ACTIVITY_ROWS
from varta.repository._read import ReadConnection, cursor_error, cursor_key, fetch_records, make_page
from varta.repository.models import (
    BuyerQuery,
    BuyerTabQuery,
    CursorKey,
    DatasetSnapshot,
    ReadPage,
    Record,
    SeriesMemberQuery,
)
from varta.repository.protocols import CursorCodec

_CATALOG_CURSOR_FIELDS: Final = 2
_PRIORITY_CURSOR_FIELDS: Final = 3
_NESTED_CURSOR_FIELDS: Final = 2


def buyer_statement(
    query: BuyerQuery, snapshot: DatasetSnapshot, codec: CursorCodec
) -> tuple[sql.Composed, list[object]]:
    """Будує порядок агрегатів із явним переходом до NULL-балів."""
    sort = f"buyers:{query.sort}"
    key = cursor_key(
        query, snapshot, codec, sort, _CATALOG_CURSOR_FIELDS if query.sort == "catalog" else _PRIORITY_CURSOR_FIELDS
    )
    clauses: list[sql.Composable] = [sql.SQL("dataset_id = %s")]
    params: list[object] = [snapshot.dataset_id]
    if query.q is not None:
        clauses.append(
            sql.SQL(
                "buyer_id IN (SELECT buyer_id FROM buyer_summary WHERE dataset_id=%s AND buyer_id=%s "
                "UNION SELECT buyer_id FROM buyer_summary WHERE dataset_id=%s AND "
                "to_tsvector('simple', coalesce(buyer_name, '')) @@ websearch_to_tsquery('simple', %s))"
            )
        )
        params.extend([snapshot.dataset_id, query.q, snapshot.dataset_id, query.q])
    if query.min_top_count is not None:
        clauses.append(sql.SQL("n_top_1pct >= %s"))
        params.append(query.min_top_count)
    if key is not None and query.sort == "catalog":
        try:
            count = int(key[0] or "")
            if not 0 <= count <= JSON_SAFE_INTEGER_MAX or not key[1]:
                raise ValueError("Невірний ключ")
        except ValueError:
            raise cursor_error() from None
        clauses.append(sql.SQL("(n_catalog, buyer_id) < (%s, %s)"))
        params.extend([count, key[1]])
    elif key is not None:
        try:
            if key[0] is None or key[2] is None or not key[2]:
                raise ValueError("Порожній ключ")
            count = int(key[0])
            score = Decimal(key[1]) if key[1] is not None else None
            if not 0 <= count <= JSON_SAFE_INTEGER_MAX or (
                score is not None and (not score.is_finite() or not 0 <= score <= 1)
            ):
                raise ValueError("Невірний ключ")
        except (ValueError, InvalidOperation):
            raise cursor_error() from None
        if score is None:
            clauses.append(sql.SQL("(n_top_1pct < %s OR (n_top_1pct = %s AND max_score IS NULL AND buyer_id < %s))"))
            params.extend([count, count, key[2]])
        else:
            clauses.append(
                sql.SQL("((n_top_1pct, max_score, buyer_id) < (%s, %s, %s) OR (n_top_1pct = %s AND max_score IS NULL))")
            )
            params.extend([count, score, key[2], count])
    params.append(query.limit + 1)
    order = (
        "n_catalog DESC, buyer_id DESC"
        if query.sort == "catalog"
        else "n_top_1pct DESC, max_score DESC NULLS LAST, buyer_id DESC"
    )
    return sql.SQL("SELECT * FROM buyer_summary WHERE {} ORDER BY {} LIMIT %s").format(
        sql.SQL(" AND ").join(clauses), sql.SQL(order)
    ), params


class PostgresBuyerRepository:
    """Читає агрегати замовників без трактування їх як валідованого buyer score."""

    def __init__(self, connection: ReadConnection, snapshot: DatasetSnapshot, codec: CursorCodec) -> None:
        self._connection, self._snapshot, self._codec = connection, snapshot, codec

    async def list(self, query: BuyerQuery) -> ReadPage:
        statement, params = buyer_statement(query, self._snapshot, self._codec)
        rows = await fetch_records(self._connection, statement, params)

        def key(row: Record) -> CursorKey:
            if query.sort == "catalog":
                return str(row["n_catalog"]), str(row["buyer_id"])
            return (
                str(row["n_top_1pct"]),
                None if row["max_score"] is None else str(row["max_score"]),
                str(row["buyer_id"]),
            )

        return make_page(rows, query, self._snapshot, self._codec, f"buyers:{query.sort}", key)

    async def get(self, buyer_id: str) -> Record | None:
        rows = await fetch_records(
            self._connection,
            sql.SQL("SELECT * FROM buyer_summary WHERE dataset_id = %s AND buyer_id = %s"),
            [self._snapshot.dataset_id, buyer_id],
        )
        return rows[0] if rows else None

    async def profile(self, query: BuyerTabQuery) -> tuple[Record, list_type[Record]]:
        """Агрегує лише індексований портфель відомого замовника без нового скорингу."""
        clauses = [sql.SQL("dataset_id=%s AND buyer_id=%s AND regime_date BETWEEN %s AND %s")]
        params: list[object] = [self._snapshot.dataset_id, query.buyer_id, query.date_from, query.date_to]
        if query.currency is not None:
            clauses.append(sql.SQL("currency=%s"))
            params.append(query.currency)
        if query.cpv is not None:
            clauses.append(sql.SQL("cpv5=%s"))
            params.append(query.cpv)
        where = sql.SQL(" AND ").join(clauses)
        rows = await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT count(*) AS n_catalog, count(score_final) AS n_scored, "
                "count(*) FILTER (WHERE top_1pct) AS n_top_1pct, max(score_final) AS max_score, "
                "min(regime_date) AS first_date, max(regime_date) AS last_date FROM fact_tender WHERE {}"
            ).format(where),
            params,
        )
        amounts = await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT buyer_id,currency,sum(tender_value) AS total_value, "
                "sum(tender_value) FILTER (WHERE top_1pct) AS top_value FROM fact_tender "
                "WHERE {} AND currency IS NOT NULL GROUP BY buyer_id,currency ORDER BY currency"
            ).format(where),
            params,
        )
        return rows[0], amounts

    async def amounts(self, buyer_ids: list_type[str]) -> list_type[Record]:
        """Сумує лише компактні місячні проєкції, окремо за валютою."""
        return await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT buyer_id, currency, sum(total_value) AS total_value, sum(top_value) AS top_value "
                "FROM buyer_activity_monthly WHERE dataset_id = %s AND buyer_id = ANY(%s) "
                "AND currency ~ '^[A-Z]{3}$' GROUP BY buyer_id, currency ORDER BY buyer_id, currency"
            ),
            [self._snapshot.dataset_id, buyer_ids],
        )

    async def timeline(self, query: BuyerTabQuery, *, concentration: bool = False) -> list_type[Record]:
        """Читає готові точки, не усереднюючи процедурні показники концентрації."""
        table = "buyer_concentration_monthly" if concentration else "buyer_activity_monthly"
        column = "as_of" if concentration else "month"
        clauses = [
            sql.SQL("dataset_id = %s AND buyer_id = %s"),
            sql.SQL("{} BETWEEN %s AND %s").format(sql.Identifier(column)),
        ]
        params: list[object] = [self._snapshot.dataset_id, query.buyer_id, query.date_from, query.date_to]
        if not concentration:
            clauses.append(sql.SQL("currency = %s"))
            params.append(query.currency)
        return await fetch_records(
            self._connection,
            sql.SQL("SELECT * FROM {} WHERE {} ORDER BY {}, {} LIMIT %s").format(
                sql.Identifier(table),
                sql.SQL(" AND ").join(clauses),
                sql.Identifier(column),
                sql.Identifier(column if concentration else "disclosure"),
            ),
            [*params, MAX_BUYER_ACTIVITY_ROWS + 1],
        )

    async def supplier_amounts(self, query: BuyerTabQuery) -> Record | None:
        rows = await fetch_records(
            self._connection,
            sql.SQL("SELECT * FROM buyer_supplier_amounts WHERE dataset_id = %s AND buyer_id = %s AND currency = %s"),
            [self._snapshot.dataset_id, query.buyer_id, query.currency],
        )
        return rows[0] if rows else None

    async def suppliers(self, query: BuyerTabQuery) -> ReadPage:
        """Пагінує участь постачальників без множення нерозподілених сум."""
        sort = "buyer_suppliers:count"
        key = cursor_key(query, self._snapshot, self._codec, sort, _NESTED_CURSOR_FIELDS)
        after = sql.SQL("")
        params: list[object] = [self._snapshot.dataset_id, query.buyer_id, query.currency]
        if key:
            try:
                count = int(key[0] or "")
                if not 0 <= count <= JSON_SAFE_INTEGER_MAX or not key[1]:
                    raise ValueError("Невірний ключ")
            except ValueError:
                raise cursor_error() from None
            after = sql.SQL("AND (n_tenders, supplier_id) < (%s, %s)")
            params.extend([count, key[1]])
        rows = await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT * FROM buyer_supplier_summary WHERE dataset_id = %s AND buyer_id = %s AND currency = %s {} "
                "ORDER BY n_tenders DESC, supplier_id DESC LIMIT %s"
            ).format(after),
            [*params, query.limit + 1],
        )
        return make_page(
            rows, query, self._snapshot, self._codec, sort, lambda row: (str(row["n_tenders"]), str(row["supplier_id"]))
        )

    async def series(self, query: BuyerTabQuery) -> ReadPage:
        """Відбирає focal-вікна без зміни їх складу та тридцятиденного правила."""
        sort = "buyer_series:date"
        key = cursor_key(query, self._snapshot, self._codec, sort, _NESTED_CURSOR_FIELDS)
        clauses = [sql.SQL("dataset_id = %s AND buyer_id = %s AND currency = %s AND as_of BETWEEN %s AND %s")]
        params: list[object] = [
            self._snapshot.dataset_id,
            query.buyer_id,
            query.currency,
            query.date_from,
            query.date_to,
        ]
        if query.cpv:
            clauses.append(sql.SQL("cpv5 = %s"))
            params.append(query.cpv)
        if key:
            try:
                day = date.fromisoformat(key[0] or "")
                if not key[1]:
                    raise ValueError("Порожній ключ")
            except ValueError:
                raise cursor_error() from None
            clauses.append(sql.SQL("(as_of, series_id) < (%s, %s)"))
            params.extend([day, key[1]])
        rows = await fetch_records(
            self._connection,
            sql.SQL("SELECT * FROM tender_series WHERE {} ORDER BY as_of DESC, series_id DESC LIMIT %s").format(
                sql.SQL(" AND ").join(clauses)
            ),
            [*params, query.limit + 1],
        )
        return make_page(
            rows, query, self._snapshot, self._codec, sort, lambda row: (str(row["as_of"]), str(row["series_id"]))
        )

    async def get_series(self, series_id: str) -> Record | None:
        rows = await fetch_records(
            self._connection,
            sql.SQL("SELECT * FROM tender_series WHERE dataset_id = %s AND series_id = %s"),
            [self._snapshot.dataset_id, series_id],
        )
        return rows[0] if rows else None

    async def members(self, query: SeriesMemberQuery) -> ReadPage:
        """Приєднує тільки членів заданої серії до каталогу тієї самої публікації."""
        sort = "series_members:date"
        key = cursor_key(query, self._snapshot, self._codec, sort, _NESTED_CURSOR_FIELDS)
        after = sql.SQL("")
        params: list[object] = [self._snapshot.dataset_id, query.series_id]
        if key:
            try:
                day = date.fromisoformat(key[0] or "")
                if not key[1]:
                    raise ValueError("Порожній ключ")
            except ValueError:
                raise cursor_error() from None
            after = sql.SQL("AND (t.regime_date, t.tender_id) < (%s, %s)")
            params.extend([day, key[1]])
        rows = await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT t.* FROM series_members m JOIN fact_tender t "
                "ON t.dataset_id=m.dataset_id AND t.tender_id=m.tender_id "
                "WHERE m.dataset_id=%s AND m.series_id=%s {} ORDER BY t.regime_date DESC,t.tender_id DESC LIMIT %s"
            ).format(after),
            [*params, query.limit + 1],
        )
        return make_page(
            rows, query, self._snapshot, self._codec, sort, lambda row: (str(row["regime_date"]), str(row["tender_id"]))
        )
