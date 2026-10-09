from builtins import list as list_type

from psycopg import sql

from varta.repository._read import ReadConnection, cursor_error, cursor_key, fetch_records, make_page
from varta.repository.models import DatasetSnapshot, ReadPage, Record, StatsQuery
from varta.repository.protocols import CursorCodec


def stats_statement(
    query: StatsQuery, snapshot: DatasetSnapshot, codec: CursorCodec
) -> tuple[sql.Composed, list[object]]:
    """Зберігає валютні й disclosure-партиції у стабільному складеному ключі."""
    key = cursor_key(query, snapshot, codec, "stats:key", 3)
    clauses: list[sql.Composable] = [sql.SQL("dataset_id = %s"), sql.SQL("dimension = %s")]
    params: list[object] = [snapshot.dataset_id, query.dimension]
    for name in ("currency", "disclosure", "comparable"):
        value = getattr(query, name)
        if value is not None:
            clauses.append(sql.SQL("{} = %s").format(sql.Identifier(name)))
            params.append(value)
    if key is not None:
        if any(value is None or not value for value in key):
            raise cursor_error()
        clauses.append(sql.SQL("(key, currency, disclosure) > (%s, %s, %s)"))
        params.extend(key)
    params.append(query.limit + 1)
    return sql.SQL("SELECT * FROM macro_summary WHERE {} ORDER BY key, currency, disclosure LIMIT %s").format(
        sql.SQL(" AND ").join(clauses)
    ), params


class PostgresStatsRepository:
    """Надає опубліковані макроагрегати без нового розрахунку індикаторів."""

    def __init__(self, connection: ReadConnection, snapshot: DatasetSnapshot, codec: CursorCodec) -> None:
        self._connection, self._snapshot, self._codec = connection, snapshot, codec

    async def list(self, query: StatsQuery) -> ReadPage:
        statement, params = stats_statement(query, self._snapshot, self._codec)
        rows = await fetch_records(self._connection, statement, params)

        def key(row: Record) -> tuple[str, str, str]:
            return str(row["key"]), str(row["currency"]), str(row["disclosure"])

        return make_page(rows, query, self._snapshot, self._codec, "stats:key", key)

    async def regions(self, query: StatsQuery) -> list_type[Record]:
        clauses = [sql.SQL("dataset_id = %s"), sql.SQL("currency = %s")]
        params: list[object] = [self._snapshot.dataset_id, query.currency]
        if query.comparable:
            clauses.append(sql.SQL("disclosure = 'mandatory'"))
        if query.disclosure is not None:
            clauses.append(sql.SQL("disclosure = %s"))
            params.append(query.disclosure)
        return await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT NULLIF(region, '') AS region, SUM(n_catalog) AS n_catalog, "
                "SUM(n_scored) AS n_scored, SUM(n_top_1pct) AS n_top_1pct, "
                "SUM(n_amount) AS n_amount, SUM(total_value) AS total_value "
                "FROM region_summary WHERE {} GROUP BY region ORDER BY region"
            ).format(sql.SQL(" AND ").join(clauses)),
            params,
        )
