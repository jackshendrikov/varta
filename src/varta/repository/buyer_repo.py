from decimal import Decimal, InvalidOperation

from psycopg import sql

from varta.repository._read import ReadConnection, cursor_error, cursor_key, fetch_records, make_page
from varta.repository.models import BuyerQuery, CursorKey, DatasetSnapshot, ReadPage, Record
from varta.repository.protocols import CursorCodec


def buyer_statement(
    query: BuyerQuery, snapshot: DatasetSnapshot, codec: CursorCodec
) -> tuple[sql.Composed, list[object]]:
    """Будує порядок агрегатів із явним переходом до NULL-балів."""
    key = cursor_key(query, snapshot, codec, "buyers:priority", 3)
    clauses: list[sql.Composable] = [sql.SQL("dataset_id = %s")]
    params: list[object] = [snapshot.dataset_id]
    if query.q is not None:
        clauses.append(sql.SQL("(buyer_id = %s OR strpos(lower(coalesce(buyer_name, '')), lower(%s)) > 0)"))
        params.extend([query.q, query.q])
    if query.min_top_count is not None:
        clauses.append(sql.SQL("n_top_1pct >= %s"))
        params.append(query.min_top_count)
    if key is not None:
        try:
            if key[0] is None or key[2] is None or not key[2]:
                raise ValueError("Порожній ключ")
            count = int(key[0])
            score = Decimal(key[1]) if key[1] is not None else None
            if not 0 <= count <= 9_007_199_254_740_991 or (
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
    return sql.SQL(
        "SELECT * FROM buyer_summary WHERE {} "
        "ORDER BY n_top_1pct DESC, max_score DESC NULLS LAST, buyer_id DESC LIMIT %s"
    ).format(sql.SQL(" AND ").join(clauses)), params


class PostgresBuyerRepository:
    """Читає агрегати замовників без трактування їх як валідованого buyer score."""

    def __init__(self, connection: ReadConnection, snapshot: DatasetSnapshot, codec: CursorCodec) -> None:
        self._connection, self._snapshot, self._codec = connection, snapshot, codec

    async def list(self, query: BuyerQuery) -> ReadPage:
        statement, params = buyer_statement(query, self._snapshot, self._codec)
        rows = await fetch_records(self._connection, statement, params)

        def key(row: Record) -> CursorKey:
            return (
                str(row["n_top_1pct"]),
                None if row["max_score"] is None else str(row["max_score"]),
                str(row["buyer_id"]),
            )

        return make_page(rows, query, self._snapshot, self._codec, "buyers:priority", key)

    async def get(self, buyer_id: str) -> Record | None:
        rows = await fetch_records(
            self._connection,
            sql.SQL("SELECT * FROM buyer_summary WHERE dataset_id = %s AND buyer_id = %s"),
            [self._snapshot.dataset_id, buyer_id],
        )
        return rows[0] if rows else None
