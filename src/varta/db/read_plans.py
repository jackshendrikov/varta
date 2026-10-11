from datetime import UTC, date, datetime
from decimal import Decimal
from typing import TypedDict

from psycopg import Error, sql
from psycopg_pool import AsyncConnectionPool

from varta.core.exceptions import ApiError, PipelineError
from varta.repository._read import read_dataset
from varta.repository.buyer_repo import PostgresBuyerRepository, buyer_statement
from varta.repository.models import BuyerQuery, StatsQuery, TenderQuery, WatchlistQuery
from varta.repository.protocols import CursorCodec
from varta.repository.stats_repo import stats_statement
from varta.repository.tender_repo import PostgresTenderRepository, tender_statement
from varta.repository.watchlist_repo import PostgresWatchlistRepository, legal_rule_statement, watchlist_statement


class QueryPlanError(TypedDict):
    type: str
    message: str


class QueryPlanEntry(TypedDict, total=False):
    name: str
    sql: str
    plan: object
    error: QueryPlanError


class QueryPlanReport(TypedDict):
    dataset_id: str
    captured_at: str
    analyze: bool
    server_version: str | None
    plans: list[QueryPlanEntry]


async def collect_query_plans(conninfo: str, codec: CursorCodec, *, analyze: bool = False) -> QueryPlanReport:
    """Збирає плани та зберігає первинну причину помилки доступу для CLI."""
    try:
        return await _collect_query_plans(conninfo, codec, analyze=analyze)
    except ApiError as exc:
        if exc.__cause__ is None:
            raise
        cause = exc.__cause__
        raise PipelineError(f"Не вдалося зібрати плани запитів.\n{type(cause).__name__}: {cause}") from exc


async def _collect_query_plans(conninfo: str, codec: CursorCodec, *, analyze: bool) -> QueryPlanReport:
    """Зберігає плани справжніх запитів у незмінній транзакції без підрахунку всього каталогу."""
    async with (
        AsyncConnectionPool(
            conninfo, kwargs={"autocommit": True, "connect_timeout": 3}, min_size=0, max_size=1, timeout=5
        ) as pool,
        read_dataset(pool) as (connection, snapshot),
    ):
        await connection.execute("SELECT set_config('statement_timeout', '30000', true)")
        tenders = PostgresTenderRepository(connection, snapshot, codec)
        buyers = PostgresBuyerRepository(connection, snapshot, codec)
        scored = await tenders.list(TenderQuery(sort="percentile", limit=5))
        catalog = await tenders.list(TenderQuery(population="catalog"))
        buyer_page = await buyers.list(BuyerQuery())
        queries: list[tuple[str, sql.Composable, list[object]]] = [
            ("scored_first", *tender_statement(TenderQuery(sort="percentile"), snapshot, codec)),
            ("scored_score_window", *tender_statement(TenderQuery(), snapshot, codec)),
            ("catalog_first", *tender_statement(TenderQuery(population="catalog"), snapshot, codec)),
            ("buyers_first", *buyer_statement(BuyerQuery(), snapshot, codec)),
            ("stats_monthly", *stats_statement(StatsQuery(dimension="monthly"), snapshot, codec)),
            ("scored_distinct_buyers", *tender_statement(TenderQuery(sort="percentile", per_buyer=1), snapshot, codec)),
            ("scored_all_buyers", *tender_statement(TenderQuery(diversify="none"), snapshot, codec)),
            (
                "scored_percentile_window",
                *tender_statement(TenderQuery(sort="percentile", enriched=True), snapshot, codec),
            ),
            ("scored_band_a", *tender_statement(TenderQuery(priority_band="A"), snapshot, codec)),
        ]
        if scored.next_cursor is not None:
            queries.append(
                (
                    "scored_next",
                    *tender_statement(TenderQuery(sort="percentile", cursor=scored.next_cursor), snapshot, codec),
                )
            )
        if catalog.next_cursor is not None:
            queries.append(
                (
                    "catalog_next",
                    *tender_statement(TenderQuery(population="catalog", cursor=catalog.next_cursor), snapshot, codec),
                )
            )
        if buyer_page.next_cursor is not None:
            queries.append(
                ("buyers_next", *buyer_statement(BuyerQuery(cursor=buyer_page.next_cursor), snapshot, codec))
            )
        if scored.items and isinstance(scored.items[0]["buyer_id"], str):
            queries.append(
                ("scored_buyer", *tender_statement(TenderQuery(buyer_id=scored.items[0]["buyer_id"]), snapshot, codec))
            )
        watchlist = PostgresWatchlistRepository(connection, snapshot, codec)
        publication = await watchlist.publication()
        if publication is not None:
            watchlist_id = str(publication["watchlist_id"])
            queue = await watchlist.list(WatchlistQuery(limit=5))
            queries += [
                ("watchlist_first", *watchlist_statement(WatchlistQuery(), snapshot, watchlist_id, codec)),
                ("watchlist_level_3", *watchlist_statement(WatchlistQuery(level=3), snapshot, watchlist_id, codec)),
                ("watchlist_rule_i1", *watchlist_statement(WatchlistQuery(rule="i1"), snapshot, watchlist_id, codec)),
                ("legal_rule_lookup", *legal_rule_statement(snapshot, date(2024, 3, 1), "goods", Decimal(50000))),
            ]
            if queue.next_cursor is not None:
                queries.append(
                    (
                        "watchlist_next",
                        *watchlist_statement(WatchlistQuery(cursor=queue.next_cursor), snapshot, watchlist_id, codec),
                    )
                )
        prefix = (
            sql.SQL("EXPLAIN (ANALYZE, BUFFERS, SETTINGS, FORMAT JSON) ")
            if analyze
            else sql.SQL("EXPLAIN (SETTINGS, FORMAT JSON) ")
        )
        plans: list[QueryPlanEntry] = []
        for name, statement, params in queries:
            entry: QueryPlanEntry = {"name": name, "sql": statement.as_string()}
            try:
                async with connection.transaction():
                    cursor = await connection.execute(prefix + statement, params)
                    row = await cursor.fetchone()
                    assert row is not None
                    entry["plan"] = row[0]
            except Error as exc:
                entry["error"] = {"type": type(exc).__name__, "message": str(exc)}
            plans.append(entry)
        cursor = await connection.execute("SHOW server_version")
        version = await cursor.fetchone()
        return {
            "dataset_id": snapshot.dataset_id,
            "captured_at": datetime.now(UTC).isoformat(),
            "analyze": analyze,
            "server_version": str(version[0]) if version is not None else None,
            "plans": plans,
        }
