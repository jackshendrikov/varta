import asyncio
import json
from collections.abc import Callable, Coroutine, Iterator
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import psycopg
import pytest
from fastapi import Depends
from httpx import ASGITransport, AsyncClient
from psycopg import sql
from psycopg_pool import AsyncConnectionPool
from pydantic import SecretStr

from tests.integration.test_product_publication import publication_database as publication_database  # noqa: PLC0414
from varta.api.app import create_app
from varta.api.dependencies import get_buyer_repository, get_stats_repository, get_tender_repository, require_session
from varta.api.pagination import HmacCursorCodec
from varta.api.settings import ApiSettings
from varta.core.exceptions import ApiError
from varta.db.read_plans import collect_query_plans
from varta.repository._read import read_dataset
from varta.repository.buyer_repo import PostgresBuyerRepository
from varta.repository.models import BuyerQuery, StatsQuery, TenderQuery
from varta.repository.protocols import BuyerRepository, StatsRepository, TenderRepository
from varta.repository.stats_repo import PostgresStatsRepository
from varta.repository.tender_repo import PostgresTenderRepository
from varta.repository.tender_repo import tender_statement as original_tender_statement

pytestmark = pytest.mark.integration
_CODEC = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")


@pytest.fixture
def read_database(publication_database: str) -> Iterator[SecretStr]:
    with psycopg.connect(publication_database) as connection:
        connection.execute(
            "INSERT INTO dataset_publication (dataset_id, manifest, model_artifact, category_vocabulary) "
            "VALUES ('synthetic-a', '{}', '{}', '{}'), ('synthetic-b', '{}', '{}', '{}')"
        )
        connection.execute("INSERT INTO active_dataset VALUES (true, 'synthetic-a')")
        connection.execute(
            "INSERT INTO fact_tender (dataset_id, tender_id, tender_code, year, regime_date, "
            "procurement_method_type, segment, buyer_id, buyer_name, region, tender_value, currency, "
            "enriched, score_final, score_unavailable_reason, top_1pct, disclosure) "
            "SELECT 'synthetic-a', lpad(i::text, 32, '0'), 'SYNTHETIC-' || i, 2025, "
            "DATE '2025-01-01' + (i % 4), 'reporting', 'A', "
            "CASE WHEN i % 17 = 0 THEN NULL ELSE lpad((i % 7)::text, 8, '0') END, "
            "'Synthetic buyer ' || (i % 7), CASE WHEN i % 2 = 0 THEN 'even' ELSE 'odd' END, "
            "1234567890123456.78, 'UAH', true, CASE WHEN i <= 200 THEN (i % 4)::numeric / 4 END, "
            "CASE WHEN i > 200 THEN 'not_scored' END, i % 4 = 3, 'mandatory' "
            "FROM generate_series(1, 203) i"
        )
        connection.execute(
            "INSERT INTO buyer_summary (dataset_id,buyer_id,n_catalog,n_scored,n_top_1pct,max_score,n_enriched) "
            "SELECT 'synthetic-a', lpad(i::text,8,'0'), 10, "
            "CASE WHEN i < 4 THEN 10 ELSE 0 END, 0, CASE WHEN i < 4 THEN 0.5 END, 0 "
            "FROM generate_series(1,6) i"
        )
        connection.execute(
            "INSERT INTO macro_summary (dataset_id,dimension,key,currency,disclosure,n_catalog,n_scored,"
            "n_top_1pct,n_enriched,n_amount,comparable) "
            "SELECT 'synthetic-a','monthly', '2025-01', currency,'mandatory',10,5,0,5,0,true "
            "FROM unnest(ARRAY['EUR','UAH','USD']) currency"
        )
        connection.execute("ANALYZE fact_tender")
        connection.execute("ANALYZE buyer_summary")
    yield SecretStr(publication_database)


@pytest.fixture
def run_read(read_database: SecretStr) -> Callable[[Callable[..., Coroutine[Any, Any, None]]], None]:
    def run(exercise):
        async def main():
            async with AsyncConnectionPool(
                read_database.get_secret_value(), kwargs={"autocommit": True}, min_size=0, max_size=2
            ) as pool:
                await exercise(pool)

        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(main())

    return run


def test_scored_when_ten_pages_with_ties_then_no_duplicates_or_missing(run_read):
    async def exercise(pool):
        ids = []
        cursor = None
        for i in range(10):
            async with read_dataset(pool) as context:
                repo = PostgresTenderRepository(*context, _CODEC)
                page = await repo.list(TenderQuery(diversify="none", limit=20, cursor=cursor))
                ids.extend(row["tender_id"] for row in page.items)
                assert all(row["score_final"] is not None for row in page.items)
                assert page.has_more == (i < 9)
                assert page.items[0]["tender_value"] == "1234567890123456.78"
                cursor = page.next_cursor
        expected = sorted(range(1, 201), key=lambda i: (i % 4, i), reverse=True)
        assert ids == [f"{i:032d}" for i in expected]

    run_read(exercise)


def test_catalog_when_unscored_then_reason_and_date_order_preserved(run_read):
    async def exercise(pool):
        ids = []
        cursor = None
        while True:
            async with read_dataset(pool) as context:
                repo = PostgresTenderRepository(*context, _CODEC)
                page = await repo.list(TenderQuery(population="catalog", limit=100, cursor=cursor))
                ids.extend(row["tender_id"] for row in page.items)
                assert all(
                    row["score_unavailable_reason"] == "not_scored" for row in page.items if row["score_final"] is None
                )
                if not page.has_more:
                    break
                cursor = page.next_cursor
        assert ids == [f"{i:032d}" for i in sorted(range(1, 204), key=lambda i: (i % 4, i), reverse=True)]

    run_read(exercise)


@pytest.mark.parametrize("sort", ["score", "percentile"])
def test_filtered_selection_when_rare_category_then_covering_index_and_complete_pages(run_read, read_database, sort):
    with psycopg.connect(read_database.get_secret_value(), autocommit=True) as connection:
        _publish_percentiles(connection)
        connection.execute(
            "UPDATE fact_tender SET category=CASE WHEN tender_id::numeric % 9=0 THEN 'works' ELSE 'goods' END"
        )
        connection.execute("VACUUM ANALYZE fact_tender")

    async def exercise(pool):
        query = TenderQuery(sort=sort, category="works", limit=3, per_buyer=1)
        async with read_dataset(pool) as (connection, snapshot):
            await connection.execute("SET LOCAL enable_seqscan = off")
            await connection.execute("SET LOCAL enable_bitmapscan = off")
            statement, params = original_tender_statement(query, snapshot, _CODEC)
            cursor = await connection.execute(sql.SQL("EXPLAIN (ANALYZE) ") + statement, params)
            plan = "\n".join(row[0] for row in await cursor.fetchall())
            assert f"Index Only Scan using ix_fact_tender_{sort}_selection" in plan, plan
        items = await _collect(pool, query)
        key = _percentile_key if sort == "percentile" else lambda i: (i % 4, i)
        expected, seen = [], set()
        for i in sorted((i for i in range(1, 201) if i % 9 == 0), key=key, reverse=True):
            buyer = None if i % 17 == 0 else i % 7
            if buyer is None or buyer not in seen:
                expected.append(f"{i:032d}")
            seen.add(buyer)
        assert [row["tender_id"] for row in items] == expected
        assert all(row["category"] == "works" and "prefix_size" not in row for row in items)

    run_read(exercise)


def _publish_percentiles(connection: psycopg.Connection) -> None:
    connection.execute(
        "UPDATE fact_tender SET stratum='A:50k_100k', stratum_n=200, priority_band='C', "
        "stratum_percentile=((tender_id::numeric % 10) / 10)::float8 WHERE score_final IS NOT NULL"
    )


def _rank_buyers(connection: psycopg.Connection) -> None:
    """Повторює buyer_rank вітрини: ранг у порядку percentile-видачі."""
    connection.execute(
        "UPDATE fact_tender t SET buyer_rank = r.rn FROM (SELECT tender_id, row_number() OVER "
        "(PARTITION BY buyer_id ORDER BY stratum_percentile DESC, score_final DESC, tender_id DESC) AS rn "
        "FROM fact_tender WHERE score_final IS NOT NULL AND buyer_id IS NOT NULL) r WHERE t.tender_id = r.tender_id"
    )


def _percentile_key(i: int) -> tuple[float, float, int]:
    return (i % 10) / 10, (i % 4) / 4, i


def _expected_ids(limit_per_buyer: int | None, *, even_only: bool = False, key=lambda i: (i % 4, i)) -> list[str]:
    """Оракул: спершу відбір, потім ранг замовника в порядку видачі."""
    ordered = sorted(range(1, 201), key=key, reverse=True)
    seen: dict[int, int] = {}
    ids = []
    for i in ordered:
        if even_only and i % 2:
            continue
        buyer = None if i % 17 == 0 else i % 7
        rank = 0
        if buyer is not None:
            rank = seen[buyer] = seen.get(buyer, 0) + 1
        if limit_per_buyer is None or buyer is None or rank <= limit_per_buyer:
            ids.append(f"{i:032d}")
    return ids


async def _collect(pool, query: TenderQuery) -> list[dict]:
    items, cursor = [], None
    while True:
        async with read_dataset(pool) as context:
            page = await PostgresTenderRepository(*context, _CODEC).list(query.model_copy(update={"cursor": cursor}))
        items.extend(page.items)
        if not page.has_more:
            return items
        cursor = page.next_cursor


@pytest.mark.parametrize("sort", ["score", "percentile"])
def test_diversify_when_rank_limit_then_at_most_n_per_buyer_with_stable_paging(run_read, read_database, sort):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        _publish_percentiles(connection)
        _rank_buyers(connection)

    async def exercise(pool):
        limited = await _collect(pool, TenderQuery(sort=sort, per_buyer=2, limit=7))
        key = _percentile_key if sort == "percentile" else (lambda i: (i % 4, i))
        assert [item["tender_id"] for item in limited] == _expected_ids(2, key=key)
        assert len({item["tender_id"] for item in limited}) == len(limited)
        per_buyer = [item["buyer_id"] for item in limited if item["buyer_id"] is not None]
        assert max(per_buyer.count(buyer) for buyer in set(per_buyer)) == 2
        assert len([item for item in limited if item["buyer_id"] is None]) > 2

    run_read(exercise)


def test_diversify_when_http_default_shape_then_precomputed_rank_gives_same_page_as_window(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        _publish_percentiles(connection)
        _rank_buyers(connection)

    async def exercise(pool):
        fast = await _collect(pool, TenderQuery(sort="percentile", currency="UAH", per_buyer=2, limit=9))
        # Усі рядки фікстури enriched, тож цей відбір нічого не звужує, але вмикає віконний шлях
        window = await _collect(pool, TenderQuery(sort="percentile", enriched=True, per_buyer=2, limit=9))
        expected = _expected_ids(2, key=_percentile_key)
        assert [i["tender_id"] for i in fast] == [i["tender_id"] for i in window] == expected
        assert await _collect(pool, TenderQuery(sort="percentile", currency="EUR")) == []

    run_read(exercise)


def test_diversify_when_explicit_none_then_all_scored_rows_even_if_ranked(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        _publish_percentiles(connection)
        _rank_buyers(connection)

    async def exercise(pool):
        everything = await _collect(pool, TenderQuery(diversify="none", limit=50))
        assert [item["tender_id"] for item in everything] == _expected_ids(None)

    run_read(exercise)


def test_diversify_when_filtered_then_rank_is_computed_within_the_filtered_set(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        _publish_percentiles(connection)
        _rank_buyers(connection)

    async def exercise(pool):
        filtered = await _collect(pool, TenderQuery(region="even", per_buyer=1, limit=3))
        assert [item["tender_id"] for item in filtered] == _expected_ids(1, even_only=True)

    run_read(exercise)


@pytest.mark.parametrize("sort", ["score", "percentile"])
def test_diversify_when_buyer_has_higher_scored_other_cpv_then_filtered_procedure_is_not_hidden(
    run_read, read_database, sort
):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute(
            "UPDATE fact_tender SET buyer_id='00009999', cpv5='11111', regime_date='2024-06-01' "
            "WHERE tender_id IN (lpad('1',32,'0'), lpad('2',32,'0'), lpad('3',32,'0'))"
        )
        connection.execute(
            "UPDATE fact_tender SET buyer_id='00009999', cpv5='22222', regime_date='2025-02-01' "
            "WHERE tender_id = lpad('4',32,'0')"
        )
        _publish_percentiles(connection)
        connection.execute(
            "UPDATE fact_tender SET stratum_percentile = CASE WHEN tender_id = lpad('4',32,'0') THEN 0.1 ELSE 0.9 END "
            "WHERE tender_id IN (lpad('1',32,'0'), lpad('2',32,'0'), lpad('3',32,'0'), lpad('4',32,'0'))"
        )
        _rank_buyers(connection)
        rank = connection.execute("SELECT buyer_rank FROM fact_tender WHERE tender_id = lpad('4',32,'0')").fetchone()
        assert rank == (4,)

    async def exercise(pool):
        by_cpv = await _collect(pool, TenderQuery(sort=sort, cpv5="22222", limit=1))
        by_period = await _collect(
            pool, TenderQuery(sort=sort, from_date=date(2025, 2, 1), to_date=date(2025, 2, 1), limit=1)
        )
        assert [item["tender_id"] for item in by_cpv] == [f"{4:032d}"]
        assert [item["tender_id"] for item in by_period] == [f"{4:032d}"]
        single_buyer = await _collect(pool, TenderQuery(sort=sort, buyer_id="00009999"))
        assert len(single_buyer) == 4

    run_read(exercise)


def test_percentile_sort_when_filtered_and_diversified_then_keyset_has_no_gaps_or_repeats(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute(
            "UPDATE fact_tender SET stratum='A:50k_100k', stratum_n=200, priority_band='C', "
            "stratum_percentile=((tender_id::numeric % 10) / 10)::float8 WHERE score_final IS NOT NULL"
        )

    async def exercise(pool):
        for limit in (1, 5, 40):
            items = await _collect(pool, TenderQuery(sort="percentile", region="even", per_buyer=2, limit=limit))
            expected = _expected_ids(2, even_only=True, key=lambda i: ((i % 10) / 10, (i % 4) / 4, i))
            assert [item["tender_id"] for item in items] == expected

    run_read(exercise)


def test_diversify_when_ranks_not_published_then_nothing_is_dropped(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        _publish_percentiles(connection)

    async def exercise(pool):
        items = await _collect(pool, TenderQuery(sort="percentile", limit=100))
        assert len(items) == 200

    run_read(exercise)


def test_percentile_sort_when_heavy_ties_then_three_part_keyset_has_no_gaps_or_repeats(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute(
            "UPDATE fact_tender SET stratum='A:50k_100k', stratum_n=200, priority_band='C', "
            "stratum_percentile=((tender_id::numeric % 10) / 10)::float8 WHERE score_final IS NOT NULL"
        )

    async def exercise(pool):
        items = await _collect(pool, TenderQuery(sort="percentile", diversify="none", limit=13))
        expected = sorted(range(1, 201), key=lambda i: ((i % 10) / 10, (i % 4) / 4, i), reverse=True)
        assert [item["tender_id"] for item in items] == [f"{i:032d}" for i in expected]
        assert items[0]["stratum"] == "A:50k_100k" and items[0]["stratum_n"] == 200

    run_read(exercise)


def test_percentile_sort_when_some_rows_lack_percentile_then_they_are_excluded(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute("UPDATE fact_tender SET stratum_percentile=0.5 WHERE tender_id <= lpad('30', 32, '0')")

    async def exercise(pool):
        items = await _collect(pool, TenderQuery(sort="percentile", diversify="none", limit=10))
        assert len(items) == 30

    run_read(exercise)


def test_priority_band_when_filtered_then_only_band_rows_in_score_order(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute(
            "UPDATE fact_tender SET priority_band='A' WHERE tender_id IN (lpad('7',32,'0'), lpad('8',32,'0'))"
        )
        connection.execute("UPDATE fact_tender SET priority_band='B' WHERE tender_id = lpad('3',32,'0')")

    async def exercise(pool):
        only_a = await _collect(pool, TenderQuery(priority_band="A", diversify="none"))
        assert [item["tender_id"] for item in only_a] == [f"{7:032d}", f"{8:032d}"]
        assert {item["priority_band"] for item in only_a} == {"A"}

    run_read(exercise)


def test_list_when_features_published_then_subject_signal_values_attached_only_for_known_names(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute(
            "INSERT INTO tender_features VALUES ('synthetic-a', lpad('199',32,'0'), "
            '\'{"indicator_values":{"buyer_hhi_window":0.5,"pair_first_time":null,"amount":9.0}}\')'
        )

    async def exercise(pool):
        async with read_dataset(pool) as context:
            page = await PostgresTenderRepository(*context, _CODEC).list(TenderQuery(diversify="none", limit=3))
        by_id = {row["tender_id"]: row["subject_signals"] for row in page.items}
        assert by_id[f"{199:032d}"] == {"buyer_hhi_window": 0.5, "pair_first_time": None}
        assert all(value == {} for key, value in by_id.items() if key != f"{199:032d}")

    run_read(exercise)


def test_cursor_when_filters_or_dataset_change_then_rejected_and_snapshot_consistent(run_read, read_database):
    async def exercise(pool):
        async with read_dataset(pool) as context:
            repo = PostgresTenderRepository(*context, _CODEC)
            page = await repo.list(TenderQuery(limit=1))
            with pytest.raises(ApiError, match="Курсор"):
                await repo.list(TenderQuery(limit=1, cursor=page.next_cursor, region="odd"))
            with psycopg.connect(read_database.get_secret_value()) as connection:
                connection.execute("UPDATE active_dataset SET dataset_id='synthetic-b'")
            assert (await repo.list(TenderQuery(limit=1))).dataset_id == "synthetic-a"
        async with read_dataset(pool) as context:
            repo = PostgresTenderRepository(*context, _CODEC)
            with pytest.raises(ApiError) as error:
                await repo.list(TenderQuery(cursor=page.next_cursor))
            assert error.value.code == "dataset_changed"
            assert (await repo.list(TenderQuery())).items == []
            assert await repo.get("00000000000000000000000000000001") is None

    run_read(exercise)


async def _collect_buyers(pool, query: BuyerQuery) -> list[dict]:
    items, cursor = [], None
    while True:
        async with read_dataset(pool) as context:
            page = await PostgresBuyerRepository(*context, _CODEC).list(query.model_copy(update={"cursor": cursor}))
        items.extend(page.items)
        if not page.has_more:
            return items
        cursor = page.next_cursor


def test_buyers_when_no_rates_then_keyset_traverses_by_buyer_id_without_skipping(run_read):
    async def exercise(pool):
        items = await _collect_buyers(pool, BuyerQuery(limit=1))
        assert [item["buyer_id"] for item in items] == [f"{i:08d}" for i in range(6, 0, -1)]
        assert "buyer_score" not in items[0]

    run_read(exercise)


def test_buyers_when_rates_tie_or_null_then_rate_desc_then_id_desc_with_nulls_last(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        for buyer, rate in (("00000001", 0.02), ("00000002", 0.02), ("00000003", 0.05), ("00000005", 0.001)):
            connection.execute("UPDATE buyer_summary SET priority_rate=%s WHERE buyer_id=%s", (rate, buyer))

    async def exercise(pool):
        for limit in (1, 2, 4):
            items = await _collect_buyers(pool, BuyerQuery(limit=limit))
            assert [item["buyer_id"] for item in items] == [
                "00000003",
                "00000002",
                "00000001",
                "00000005",
                "00000006",
                "00000004",
            ]

    run_read(exercise)


def test_buyers_when_small_buyer_has_all_top_but_no_rate_then_ranked_after_supported_buyers(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute("UPDATE buyer_summary SET n_top_1pct=2, n_scored=2 WHERE buyer_id='00000006'")
        connection.execute("UPDATE buyer_summary SET priority_rate=0.011 WHERE buyer_id='00000001'")

    async def exercise(pool):
        ids = [item["buyer_id"] for item in await _collect_buyers(pool, BuyerQuery(limit=2))]
        assert ids[0] == "00000001"
        assert ids.index("00000006") > 0

    run_read(exercise)


def test_stats_when_multiple_currency_partitions_then_keyset_keeps_all(run_read):
    async def exercise(pool):
        items = []
        cursor = None
        while True:
            async with read_dataset(pool) as context:
                page = await PostgresStatsRepository(*context, _CODEC).list(
                    StatsQuery(dimension="monthly", limit=1, cursor=cursor)
                )
                items.extend(page.items)
                if not page.has_more:
                    break
                cursor = page.next_cursor
        assert [item["currency"] for item in items] == ["EUR", "UAH", "USD"]
        assert all(item["n_catalog"] == 10 for item in items)

    run_read(exercise)


def test_get_when_present_or_absent_then_dataset_scope_and_decimal_strings(run_read):
    async def exercise(pool):
        async with read_dataset(pool) as context:
            tenders = PostgresTenderRepository(*context, _CODEC)
            buyers = PostgresBuyerRepository(*context, _CODEC)
            tender = await tenders.get("00000000000000000000000000000001")
            assert tender["tender_value"] == "1234567890123456.78"
            assert tender["buyer_id"] == "00000001"
            assert "search_tsv" not in tender
            assert await tenders.get("'; DROP TABLE fact_tender; --") is None
            assert (await buyers.get("00000001"))["max_score"] == "0.500000000"
            assert await buyers.get("missing") is None

    run_read(exercise)


def test_read_when_no_publication_or_pool_closed_then_safe_unavailable_error(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute("DELETE FROM active_dataset")

    async def exercise(pool):
        with pytest.raises(ApiError) as error:
            async with read_dataset(pool):
                pytest.fail("Публікація відсутня")
        assert error.value.code == "dataset_unavailable"
        await pool.close()
        with pytest.raises(ApiError) as error:
            async with read_dataset(pool):
                pytest.fail("Пул закрито")
        assert error.value.code == "database_unavailable"

    run_read(exercise)


@pytest.mark.parametrize("analyze", [False, True])
def test_query_plans_when_isolated_publication_then_real_queries_explained(run_read, read_database, analyze):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        _publish_percentiles(connection)
        _rank_buyers(connection)
        connection.execute(
            "INSERT INTO buyer_summary (dataset_id,buyer_id,n_catalog,n_scored,n_top_1pct,n_enriched) "
            "SELECT 'synthetic-a','synthetic-' || i,1,0,0,0 FROM generate_series(1,60) i"
        )

    async def exercise(pool):
        report = await collect_query_plans(read_database.get_secret_value(), _CODEC, analyze=analyze)
        names = {item["name"] for item in report["plans"]}
        assert {"scored_next", "catalog_next", "buyers_next", "scored_buyer"} <= names
        assert report["dataset_id"] == "synthetic-a"
        assert report["analyze"] is analyze

        def plan_nodes(node):
            yield node
            for child in node.get("Plans", []):
                yield from plan_nodes(child)

        for item in report["plans"]:
            assert "plan" in item and "Plan" in item["plan"][0], item
            statement = item["sql"].upper()
            assert "OFFSET" not in statement, item["name"]
            # The prefix counter may count only the limited candidate set, never the whole catalog.
            prefix_counter = "COUNT(*) OVER () AS PREFIX_SIZE"
            assert "COUNT(" not in statement.replace(prefix_counter, "", 1), item["name"]
            if prefix_counter in statement:
                windows = [node for node in plan_nodes(item["plan"][0]["Plan"]) if node["Node Type"] == "WindowAgg"]
                assert windows, item["name"]
                assert all(any(node["Node Type"] == "Limit" for node in plan_nodes(window)) for window in windows), (
                    item["name"]
                )
        if analyze:
            target = Path("reports/metrics/read_query_plans_synthetic.json")
            target.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(target.write_text, json.dumps(report, indent=2) + "\n", encoding="utf-8")

    run_read(exercise)


def test_query_plans_when_one_query_fails_then_savepoint_preserves_remaining_plans(
    run_read, read_database, monkeypatch
):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        _publish_percentiles(connection)
        _rank_buyers(connection)

    def statement(query, snapshot, codec):
        if query.diversify == "buyer" and query.per_buyer == 1:
            return sql.Composed([sql.SQL("SELECT 1 / 0")]), []
        return original_tender_statement(query, snapshot, codec)

    monkeypatch.setattr("varta.db.read_plans.tender_statement", statement)

    async def exercise(pool):
        report = await collect_query_plans(read_database.get_secret_value(), _CODEC, analyze=True)
        plans = {entry["name"]: entry for entry in report["plans"]}
        assert plans["scored_distinct_buyers"]["error"]["type"] == "DivisionByZero"
        assert "plan" in plans["scored_next"]
        assert "plan" in plans["catalog_next"]
        assert "plan" in plans["scored_buyer"]

    run_read(exercise)


@pytest.mark.parametrize(
    "state,expected", [("observed", [2, 1]), ("missing", [4, 3]), ("signal", [1]), ("no_signal", [2])]
)
def test_indicator_when_original_value_missing_then_never_treated_as_zero(run_read, read_database, state, expected):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute("UPDATE fact_tender SET buyer_id='00009999' WHERE tender_id <= lpad('4',32,'0')")
        connection.execute(
            "INSERT INTO tender_features VALUES "
            "('synthetic-a',lpad('1',32,'0'),'{\"indicator_values\":{\"in_salient_band_1pct\":1.0}}'), "
            "('synthetic-a',lpad('2',32,'0'),'{\"indicator_values\":{\"in_salient_band_1pct\":0.0}}'), "
            "('synthetic-a',lpad('3',32,'0'),'{\"indicator_values\":{\"in_salient_band_1pct\":null}}')"
        )

    async def exercise(pool):
        async with read_dataset(pool) as context:
            page = await PostgresTenderRepository(*context, _CODEC).list(
                TenderQuery(
                    population="catalog",
                    buyer_id="00009999",
                    from_date=None,
                    indicator="in_salient_band_1pct",
                    indicator_state=state,
                    amount_max=Decimal("1234567890123456.78"),
                    currency="UAH",
                    limit=100,
                )
            )
            selected = {row["tender_id"] for row in page.items}
            for i in range(1, 5):
                assert (f"{i:032d}" in selected) == (i in expected)

    run_read(exercise)


def test_unknown_when_buyer_or_region_missing_then_explicit_token_matches_nulls(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute("UPDATE fact_tender SET region=NULL WHERE tender_id=lpad('1',32,'0')")
        connection.execute("UPDATE fact_tender SET region='  ' WHERE tender_id=lpad('2',32,'0')")

    async def exercise(pool):
        async with read_dataset(pool) as context:
            repo = PostgresTenderRepository(*context, _CODEC)
            page = await repo.list(TenderQuery(buyer_id="unknown", limit=100))
            assert len(page.items) == 11 and all(item["buyer_id"] is None for item in page.items)
            page = await repo.list(TenderQuery(region="unknown"))
            assert {row["tender_id"] for row in page.items} == {f"{i:032d}" for i in (1, 2)}

    run_read(exercise)


def test_dependencies_when_request_reads_multiple_repositories_then_one_snapshot_and_connection(
    run_read, read_database
):
    async def exercise(pool):
        app = create_app(ApiSettings(_env_file=None, cursor_secret=SecretStr("synthetic-secret-for-cursors-32-bytes")))
        app.state.pool = pool

        async def verified_session():
            return None

        app.dependency_overrides[require_session] = verified_session

        @app.get("/repository-test")
        async def endpoint(
            tenders: Annotated[TenderRepository, Depends(get_tender_repository)],
            buyers: Annotated[BuyerRepository, Depends(get_buyer_repository)],
            stats: Annotated[StatsRepository, Depends(get_stats_repository)],
        ):
            tender_page = await tenders.list(TenderQuery(limit=1))
            with psycopg.connect(read_database.get_secret_value()) as connection:
                connection.execute("UPDATE active_dataset SET dataset_id='synthetic-b'")
            buyer_page = await buyers.list(BuyerQuery(limit=1))
            stats_page = await stats.list(StatsQuery(dimension="monthly", limit=1))
            return {"datasets": [tender_page.dataset_id, buyer_page.dataset_id, stats_page.dataset_id]}

        before = pool.get_stats().get("requests_num", 0)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/repository-test")
        assert response.status_code == 200, response.text
        assert response.json()["datasets"] == ["synthetic-a"] * 3
        assert pool.get_stats()["requests_num"] - before == 1
        assert pool.get_stats()["pool_available"] == 1

    run_read(exercise)


def test_statements_when_new_sorts_and_filters_then_partial_indexes_are_usable(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute(
            "UPDATE fact_tender SET stratum='A:50k_100k', stratum_n=200, stratum_percentile=0.5, "
            "priority_band=CASE WHEN tender_id::numeric % 20 = 0 THEN 'A' ELSE 'C' END WHERE score_final IS NOT NULL"
        )
        connection.execute("ANALYZE fact_tender")

    async def exercise(pool):
        cases = [
            ("ix_fact_tender_percentile_keyset", TenderQuery(sort="percentile", diversify="none")),
            ("ix_fact_tender_percentile_keyset", TenderQuery(sort="percentile", currency="UAH")),
            ("ix_fact_tender_band_keyset", TenderQuery(priority_band="A", diversify="none")),
            ("ix_fact_tender_score_keyset", TenderQuery(diversify="none")),
        ]
        async with read_dataset(pool) as (connection, snapshot):
            await connection.execute("SET LOCAL enable_seqscan = off")
            for index, query in cases:
                statement, params = original_tender_statement(query, snapshot, _CODEC)
                cursor = await connection.execute(sql.SQL("EXPLAIN ") + statement, params)
                plan = "\n".join(row[0] for row in await cursor.fetchall())
                assert index in plan, (index, plan)

    run_read(exercise)
