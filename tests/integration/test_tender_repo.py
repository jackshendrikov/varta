import asyncio
import json
from collections.abc import Callable, Coroutine, Iterator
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
                page = await repo.list(TenderQuery(limit=20, cursor=cursor))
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


def test_diversify_when_filtered_then_representative_chosen_before_paging(run_read):
    async def exercise(pool):
        items = []
        cursor = None
        while True:
            async with read_dataset(pool) as context:
                page = await PostgresTenderRepository(*context, _CODEC).list(
                    TenderQuery(region="even", diversify="buyer", limit=2, cursor=cursor)
                )
                items.extend(page.items)
                if not page.has_more:
                    break
                cursor = page.next_cursor
        candidates = sorted((i for i in range(2, 201, 2)), key=lambda i: (i % 4, i), reverse=True)
        buyers = set()
        expected = []
        for i in candidates:
            buyer = None if i % 17 == 0 else i % 7
            if buyer is None or buyer not in buyers:
                expected.append(f"{i:032d}")
                buyers.add(buyer)
        assert [item["tender_id"] for item in items] == expected
        assert len([item for item in items if item["buyer_id"] is None]) > 1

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


def test_buyers_when_scores_null_then_keyset_traverses_nulls_without_skipping(run_read):
    async def exercise(pool):
        items = []
        cursor = None
        while True:
            async with read_dataset(pool) as context:
                repo = PostgresBuyerRepository(*context, _CODEC)
                page = await repo.list(BuyerQuery(limit=1, cursor=cursor))
                items.extend(page.items)
                if not page.has_more:
                    break
                cursor = page.next_cursor
        assert [item["buyer_id"] for item in items] == [
            "00000003",
            "00000002",
            "00000001",
            "00000006",
            "00000005",
            "00000004",
        ]
        assert "buyer_score" not in items[0]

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


def test_buyers_when_counts_differ_and_first_score_null_then_lower_counts_kept(run_read, read_database):
    with psycopg.connect(read_database.get_secret_value()) as connection:
        connection.execute("UPDATE buyer_summary SET n_top_1pct=2,n_scored=2 WHERE buyer_id='00000006'")
        connection.execute("UPDATE buyer_summary SET n_top_1pct=1 WHERE buyer_id='00000003'")

    async def exercise(pool):
        items = []
        cursor = None
        while True:
            async with read_dataset(pool) as context:
                page = await PostgresBuyerRepository(*context, _CODEC).list(BuyerQuery(limit=1, cursor=cursor))
                items.extend(page.items)
                if not page.has_more:
                    break
                cursor = page.next_cursor
        assert [item["buyer_id"] for item in items] == [
            "00000006",
            "00000003",
            "00000002",
            "00000001",
            "00000005",
            "00000004",
        ]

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
        assert all("OFFSET" not in item["sql"] and "COUNT(" not in item["sql"].upper() for item in report["plans"])
        assert all("Plan" in item["plan"][0] for item in report["plans"])
        if analyze:
            target = Path("reports/metrics/read_query_plans_synthetic.json")
            target.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(target.write_text, json.dumps(report, indent=2) + "\n", encoding="utf-8")

    run_read(exercise)


def test_query_plans_when_one_query_fails_then_savepoint_preserves_remaining_plans(
    run_read, read_database, monkeypatch
):
    def statement(query, snapshot, codec):
        if query.diversify == "buyer":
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
