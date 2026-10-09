from datetime import date, datetime

from psycopg import sql

from varta.core.exceptions import ApiError
from varta.repository._read import ReadConnection, cursor_error, cursor_key, fetch_records, make_page
from varta.repository.models import DatasetSnapshot, NestedQuery, ReadPage, Record, StatsQuery
from varta.repository.protocols import CursorCodec

# Скільки збігів повнотекстового пошуку переглядається перед вибором п'яти найновіших
_SEARCH_CANDIDATES = 5000


class PostgresDetailRepository:
    """Читає вкладені списки й довідники в межах закріпленої публікації."""

    def __init__(self, connection: ReadConnection, snapshot: DatasetSnapshot, codec: CursorCodec) -> None:
        self._connection, self._snapshot, self._codec = connection, snapshot, codec

    async def features(self, tender_id: str) -> Record:
        rows = await fetch_records(
            self._connection,
            sql.SQL("SELECT features FROM tender_features WHERE dataset_id = %s AND tender_id = %s"),
            [self._snapshot.dataset_id, tender_id],
        )
        return rows[0] if rows else {}

    async def monitorings(self, query: NestedQuery, buyer_id: object) -> ReadPage:
        """Пагінує NULL timestamps окремою частиною ключа без порівняння SQL NULL."""
        sort = "monitorings:observed"
        key = cursor_key(query, self._snapshot, self._codec, sort, 4)
        clauses = [sql.SQL("m.dataset_id = %s")]
        params: list[object] = [self._snapshot.dataset_id]
        if query.scope == "tender":
            clauses.append(sql.SQL("m.tender_id = %s"))
            params.append(query.tender_id)
        else:
            clauses.append(
                sql.SQL(
                    "EXISTS (SELECT 1 FROM fact_tender t WHERE t.dataset_id = m.dataset_id "
                    "AND t.tender_id = m.tender_id AND t.buyer_id = %s) AND m.tender_id <> %s"
                )
            )
            params.extend([buyer_id, query.tender_id])
        if key:
            marker, timestamp, identifier, tender_id = key
            if marker not in {"0", "1"} or not identifier or not tender_id or (marker == "1" and timestamp is not None):
                raise cursor_error()
            if marker == "1":
                clauses.append(sql.SQL("m.api_observed_at IS NULL AND (m.monitoring_id, m.tender_id) < (%s, %s)"))
                params.extend([identifier, tender_id])
            else:
                try:
                    instant = datetime.fromisoformat(timestamp or "")
                    if instant.tzinfo is None:
                        raise ValueError("Час потребує зони")
                except ValueError:
                    raise cursor_error() from None
                clauses.append(
                    sql.SQL(
                        "(m.api_observed_at IS NULL OR "
                        "(m.api_observed_at, m.monitoring_id, m.tender_id) < (%s, %s, %s))"
                    )
                )
                params.extend([instant, identifier, tender_id])
        rows = await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT m.*, f.regime_date AS focal_date, f.tender_code FROM tender_monitorings m "
                "JOIN fact_tender f ON f.dataset_id = m.dataset_id AND f.tender_id = m.tender_id WHERE {} "
                "ORDER BY m.api_observed_at DESC NULLS LAST, m.monitoring_id DESC, m.tender_id DESC LIMIT %s"
            ).format(sql.SQL(" AND ").join(clauses)),
            [*params, query.limit + 1],
        )

        def position(row: Record) -> tuple[str, str | None, str, str]:
            value = row["api_observed_at"]
            return (
                "1" if value is None else "0",
                str(value) if value is not None else None,
                str(row["monitoring_id"]),
                str(row["tender_id"]),
            )

        return make_page(rows, query, self._snapshot, self._codec, sort, position)

    async def related(self, query: NestedQuery, focal: Record) -> ReadPage:
        """Повертає доказаний зв'язок серії або попередню взаємодію без дублювання процедур."""
        sort = "related:date"
        key = cursor_key(query, self._snapshot, self._codec, sort, 2)
        params: list[object] = [self._snapshot.dataset_id, query.tender_id]
        if query.relation == "series_member":
            relation = sql.SQL(
                "JOIN (SELECT s.tender_id, min(s.series_id) AS series_id FROM series_members s "
                "JOIN series_members f ON f.dataset_id = s.dataset_id AND f.series_id = s.series_id "
                "WHERE f.dataset_id = %s AND f.tender_id = %s "
                "GROUP BY s.tender_id) r ON r.tender_id = t.tender_id"
            )
            params = [self._snapshot.dataset_id, query.tender_id, *params]
            series = sql.SQL("r.series_id")
            extra = sql.SQL("")
        else:
            relation = sql.SQL("")
            series = sql.SQL("NULL::text AS series_id")
            extra = sql.SQL(
                " AND t.buyer_id = %s AND t.regime_date < %s AND EXISTS "
                "(SELECT 1 FROM tender_suppliers a JOIN tender_suppliers b "
                "ON a.dataset_id = b.dataset_id AND a.supplier_id = b.supplier_id "
                "WHERE a.dataset_id = t.dataset_id AND a.tender_id = t.tender_id "
                "AND b.tender_id = %s AND a.attribution_known AND b.attribution_known)"
            )
            params.extend([focal.get("buyer_id"), focal["regime_date"], query.tender_id])
        after = sql.SQL("")
        if key:
            try:
                day = date.fromisoformat(key[0] or "")
                if not key[1]:
                    raise ValueError("Порожній ID")
            except ValueError:
                raise cursor_error() from None
            after = sql.SQL(" AND (t.regime_date, t.tender_id) < (%s, %s)")
            params.extend([day, key[1]])
        rows = await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT t.*, {} FROM fact_tender t {} WHERE t.dataset_id = %s AND t.tender_id <> %s {} {} "
                "ORDER BY t.regime_date DESC, t.tender_id DESC LIMIT %s"
            ).format(series, relation, extra, after),
            [*params, query.limit + 1],
        )
        return make_page(
            rows, query, self._snapshot, self._codec, sort, lambda row: (str(row["regime_date"]), str(row["tender_id"]))
        )

    async def search(self, text: str) -> tuple[list[Record], list[Record]]:
        tenders = await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT t.* FROM fact_tender t WHERE dataset_id = %s AND "
                "(tender_id = %s OR tender_code = %s) "
                "ORDER BY (tender_id = %s OR tender_code = %s) DESC, regime_date DESC, tender_id DESC LIMIT 5"
            ),
            [self._snapshot.dataset_id, *([text] * 4)],
        )
        if not tenders:
            tenders = await fetch_records(
                self._connection,
                # Збіги беруться через GIN з верхньою межею до сортування: без неї планувальник іде
                # назад за індексом дати і перебирає весь набір, коли слово трапляється рідко
                sql.SQL(
                    "WITH hits AS MATERIALIZED (SELECT t.* FROM fact_tender t WHERE dataset_id = %s "
                    "AND search_tsv @@ websearch_to_tsquery('simple', %s) LIMIT %s) "
                    "SELECT * FROM hits ORDER BY regime_date DESC, tender_id DESC LIMIT 5"
                ),
                [self._snapshot.dataset_id, text, _SEARCH_CANDIDATES],
            )
        buyers = await fetch_records(
            self._connection,
            sql.SQL(
                "SELECT buyer_id, buyer_name FROM buyer_summary WHERE dataset_id = %s AND "
                "(buyer_id = %s OR to_tsvector('simple', coalesce(buyer_name, '')) "
                "@@ websearch_to_tsquery('simple', %s)) "
                "ORDER BY (buyer_id = %s) DESC, buyer_id DESC LIMIT 5"
            ),
            [self._snapshot.dataset_id, text, text, text],
        )
        return tenders, buyers

    async def dimensions(self) -> dict[str, list[Record]]:
        result = {}
        for table, key in (("product_cpv", "cpv5"), ("product_region", "region")):
            rows = await fetch_records(
                self._connection,
                sql.SQL(
                    "SELECT {} AS value, name_uk, known FROM {} WHERE dataset_id = %s ORDER BY {} LIMIT 10001"
                ).format(sql.Identifier(key), sql.Identifier(table), sql.Identifier(key)),
                [self._snapshot.dataset_id],
            )
            if len(rows) > 10000:
                raise ApiError(503, "filters_unavailable", "Довідник перевищує підтримуваний розмір")
            result[key] = rows
        return result

    async def stats_totals(self, query: StatsQuery) -> list[Record]:
        """Читає лише компактні overview-партиції для знаменників і виключень."""
        clauses = [sql.SQL("dataset_id = %s"), sql.SQL("dimension = 'overview'"), sql.SQL("currency = %s")]
        params: list[object] = [self._snapshot.dataset_id, query.currency]
        if query.disclosure is not None:
            clauses.append(sql.SQL("disclosure = %s"))
            params.append(query.disclosure)
        return await fetch_records(
            self._connection,
            sql.SQL("SELECT * FROM macro_summary WHERE {} LIMIT 10").format(sql.SQL(" AND ").join(clauses)),
            params,
        )
