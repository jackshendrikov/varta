from decimal import Decimal

import polars as pl
import psycopg
import pytest

from tests.integration.test_data_api import data_database as data_database  # noqa: PLC0414
from tests.integration.test_data_api import run_api
from tests.integration.test_product_publication import product_bundle as product_bundle  # noqa: PLC0414
from tests.integration.test_product_publication import publication_database as publication_database  # noqa: PLC0414
from tests.product_fixtures import product_sources, replace_source
from varta.db.product_load import publish_product_views
from varta.services.etl._product_models import ProductOptions
from varta.services.etl.product_views import build_product_views

pytestmark = pytest.mark.integration
BUYER = "11111111"


def test_buyer_routes_when_published_then_match_product_projections(data_database, product_bundle):
    summary = pl.read_parquet(product_bundle / "buyer_summary.parquet").row(0, named=True)

    async def exercise(client):
        response = await client.get("/api/v1/buyers?limit=1")
        assert response.status_code == 200
        buyer = response.json()["items"][0]
        assert buyer["id"] == BUYER
        for query in (BUYER, "Синтетичний"):
            found = await client.get("/api/v1/buyers", params={"q": query})
            assert found.status_code == 200
            assert [item["id"] for item in found.json()["items"]] == [BUYER]
        for field in ("n_catalog", "n_scored", "n_top_1pct", "top_share"):
            assert buyer[field] == summary[field]
        detail = await client.get(f"/api/v1/buyers/{BUYER}")
        assert detail.status_code == 200
        assert detail.json()["data"] == buyer
        assert buyer["total_amounts"] == [{"amount": "1190000.00", "currency": "UAH"}]
        assert buyer["first_date"] == "2023-11-01"
        activity = await client.get(f"/api/v1/buyers/{BUYER}/activity")
        assert activity.status_code == 200
        assert [p["count"] for p in activity.json()["data"]["points"]] == [3, 1]
        concentration = await client.get(f"/api/v1/buyers/{BUYER}/concentration")
        assert concentration.status_code == 200
        rows = pl.read_parquet(product_bundle / "buyer_concentration_monthly.parquet").to_dicts()
        points = concentration.json()["data"]["points"]
        assert len(points) == len(rows)
        for point, row in zip(points, sorted(rows, key=lambda r: r["as_of"]), strict=True):
            assert point["hhi"] == row["hhi"]
            assert point["support"] == row["n_observed"]
            assert point["window_days"] == 365
        suppliers = await client.get(f"/api/v1/buyers/{BUYER}/suppliers?limit=1")
        assert suppliers.status_code == 200
        payload = suppliers.json()
        amounts = payload["summary"]
        assert Decimal(amounts["procedure_amount"]["amount"]) == (
            Decimal(amounts["attributed_amount"]["amount"]) + Decimal(amounts["unattributed_amount"]["amount"])
        )
        assert payload["has_more"]
        second = await client.get(f"/api/v1/buyers/{BUYER}/suppliers", params={"cursor": payload["next_cursor"]})
        assert second.status_code == 200
        assert second.json()["summary"] == amounts
        assert second.json()["items"][0]["id_hash"] != payload["items"][0]["id_hash"]
        series = await client.get(f"/api/v1/buyers/{BUYER}/series?limit=1")
        assert series.status_code == 200
        group = series.json()["items"][0]
        members = await client.get(f"/api/v1/series/{group['id']}/members?limit=1")
        assert members.status_code == 200
        member_data = members.json()
        ids = [member_data["items"][0]["id"]]
        total = Decimal(member_data["items"][0]["tender_value"]["amount"])
        while member_data["has_more"]:
            members = await client.get(
                f"/api/v1/series/{group['id']}/members", params={"cursor": member_data["next_cursor"], "limit": 1}
            )
            assert members.status_code == 200
            member_data = members.json()
            ids.append(member_data["items"][0]["id"])
            total += Decimal(member_data["items"][0]["tender_value"]["amount"])
        assert len(set(ids)) == group["n_members"]
        assert total == Decimal(group["amount"]["amount"])
        monitoring = await client.get(f"/api/v1/buyers/{BUYER}/monitorings?limit=1")
        assert monitoring.status_code == 200
        assert monitoring.json()["has_more"]
        next_monitoring = await client.get(
            f"/api/v1/buyers/{BUYER}/monitorings", params={"cursor": monitoring.json()["next_cursor"]}
        )
        assert next_monitoring.status_code == 200
        assert next_monitoring.json()["items"][0]["id"] != monitoring.json()["items"][0]["id"]

    run_api(data_database, exercise)


def test_profile_when_period_or_currency_filtered_then_denominator_changes(data_database):
    async def exercise(client):
        response = await client.get(f"/api/v1/buyers/{BUYER}?date_to=2023-11-10&currency=UAH&cpv=09130")
        assert response.status_code == 200
        profile = response.json()["data"]
        assert profile["scope"] == "filtered_catalog"
        assert profile["n_catalog"] == profile["n_scored"] == 2
        assert profile["total_amounts"] == [{"amount": "120000.00", "currency": "UAH"}]
        response = await client.get(f"/api/v1/buyers/{BUYER}?currency=USD")
        assert response.status_code == 200
        assert response.json()["data"]["n_catalog"] == 0
        assert response.json()["data"]["top_share"] is None
        assert response.json()["data"]["total_amounts"] == []
        assert (await client.get(f"/api/v1/buyers/{BUYER}?date_from=2000-01-01")).status_code == 422

    run_api(data_database, exercise)


@pytest.mark.parametrize("population", ["scored", "catalog"])
def test_buyers_when_counts_and_null_scores_tie_then_pages_are_stable(data_database, population):
    with psycopg.connect(data_database) as connection:
        connection.execute(
            "INSERT INTO buyer_summary (dataset_id,buyer_id,buyer_name,n_catalog,n_scored,n_top_1pct,top_share,"
            "max_score,first_date,last_date,n_enriched) SELECT dataset_id,id,NULL,4,0,0,NULL,NULL,NULL,NULL,0 "
            "FROM active_dataset CROSS JOIN (VALUES ('22222222'),('33333333')) AS v(id)"
        )
        connection.execute("UPDATE buyer_summary SET priority_rate = 0.01 WHERE buyer_id = %s", (BUYER,))

    async def exercise(client):
        identifiers = []
        params = {"limit": 1, "population": population}
        while True:
            response = await client.get("/api/v1/buyers", params=params)
            assert response.status_code == 200
            page = response.json()
            identifiers.extend(row["id"] for row in page["items"])
            if not page["has_more"]:
                break
            params["cursor"] = page["next_cursor"]
        expected = [BUYER, "33333333", "22222222"] if population == "scored" else ["33333333", "22222222", BUYER]
        assert identifiers == expected
        cursor = (await client.get("/api/v1/buyers?limit=1")).json()["next_cursor"]
        assert (await client.get("/api/v1/buyers", params={"cursor": cursor, "q": "11111111"})).status_code == 422
        assert (
            await client.get("/api/v1/buyers", params={"cursor": cursor, "population": "catalog"})
        ).status_code == 422

    run_api(data_database, exercise)


def test_monitorings_when_identifier_repeats_and_timestamp_null_then_no_rows_lost(data_database):
    with psycopg.connect(data_database) as connection:
        connection.execute(
            "INSERT INTO tender_monitorings (dataset_id,monitoring_id,tender_id,status,violation_occurred,"
            "violation_types,conclusion_published_at,api_date_modified,api_observed_at,available_before_tender) "
            "SELECT dataset_id,monitoring_id,%s,NULL,violation_occurred,violation_types,conclusion_published_at,"
            "api_date_modified,api_observed_at,available_before_tender FROM tender_monitorings",
            (f"{2:032x}",),
        )
        connection.execute(
            "UPDATE tender_monitorings SET api_observed_at='2024-01-01Z' WHERE monitoring_id='monitoring-before'"
        )

    async def exercise(client):
        keys = []
        params = {"limit": 1}
        while True:
            response = await client.get(f"/api/v1/buyers/{BUYER}/monitorings", params=params)
            assert response.status_code == 200
            page = response.json()
            keys.extend((row["id"], row["tender_id"]) for row in page["items"])
            assert all(row["focal_date"] in {"2023-11-01", "2023-11-10"} for row in page["items"])
            if not page["has_more"]:
                break
            params["cursor"] = page["next_cursor"]
        assert len(keys) == len(set(keys)) == 4

    run_api(data_database, exercise)


def test_suppliers_when_multiple_then_amounts_do_not_duplicate(publication_database, tmp_path):
    sources = product_sources(tmp_path / "source")
    silver = pl.read_parquet(sources.artifacts["silver"].path).with_columns(
        pl.when(pl.col("id") == f"{1:032x}")
        .then(pl.lit(["12345678", "87654321"]))
        .otherwise(pl.col("supplier_ids"))
        .alias("supplier_ids")
    )
    sources = replace_source(sources, "silver", silver)
    bundle = build_product_views(sources, tmp_path / "products", ProductOptions())
    publish_product_views(publication_database, bundle)

    async def exercise(client):
        response = await client.get(f"/api/v1/buyers/{BUYER}/suppliers?limit=1")
        assert response.status_code == 200
        summary = response.json()["summary"]
        assert summary["procedure_amount"]["amount"] == "1190000.00"
        assert summary["unattributed_amount"]["amount"] == "60000.00"
        assert summary["attributed_amount"]["amount"] == "1130000.00"
        assert summary["unattributed_n_procedures"] == 1
        assert summary["coverage"]["eligible"] == 4
        full_page = (await client.get(f"/api/v1/buyers/{BUYER}/suppliers")).json()
        assert sum(
            Decimal(row["amount"]["amount"]) for row in full_page["items"] if row["amount"] is not None
        ) == Decimal(summary["attributed_amount"]["amount"])
        response = await client.get(f"/api/v1/buyers/{BUYER}/suppliers?currency=USD")
        assert response.status_code == 200
        assert response.json()["summary"]["procedure_amount"] is None

    run_api(publication_database, exercise)


def test_buyers_when_two_unknown_identities_then_no_shared_profile_or_series(publication_database, tmp_path):
    sources = product_sources(tmp_path / "source")
    for artifact, key in (("mart", "tender_id"), ("silver", "id")):
        frame = pl.read_parquet(sources.artifacts[artifact].path).with_columns(
            pl.when(pl.col(key).is_in([f"{3:032x}", f"{4:032x}"]))
            .then(pl.lit(None))
            .otherwise(pl.col("buyer_id"))
            .alias("buyer_id")
        )
        sources = replace_source(sources, artifact, frame)
    bundle = build_product_views(sources, tmp_path / "products", ProductOptions())
    publish_product_views(publication_database, bundle)

    async def exercise(client):
        response = await client.get("/api/v1/buyers?population=catalog")
        assert response.status_code == 200
        assert len(response.json()["items"]) == 1
        assert response.json()["items"][0]["n_catalog"] == 2
        assert (await client.get("/api/v1/buyers/unknown")).status_code == 404
        response = await client.get("/api/v1/tenders?population=catalog&buyer_id=unknown")
        assert response.status_code == 200
        assert len(response.json()["items"]) == 2
        assert all(row["buyer"] is None for row in response.json()["items"])
        response = await client.get(f"/api/v1/buyers/{BUYER}/series")
        assert response.status_code == 200
        assert all(row["buyer_id"] == BUYER for row in response.json()["items"])

    run_api(publication_database, exercise)


def test_buyer_queries_when_invalid_then_rejected(data_database):
    async def exercise(client):
        for path in (
            "/buyers?population=catalog&sort=priority",
            "/buyers?region=unknown",
            f"/buyers/{BUYER}/activity?cpv=09130",
            f"/buyers/{BUYER}/concentration?currency=USD",
            f"/buyers/{BUYER}/concentration?cpv=09130",
            f"/buyers/{BUYER}/activity?date_from=2000-01-01",
            f"/buyers/{BUYER}/activity?date_from=2023-12-01&date_to=2023-11-01",
            f"/buyers/{BUYER}/suppliers?limit=101",
            f"/buyers/{BUYER}/series?view_days=31",
            f"/buyers/{BUYER}/series?as_of=2030-01-01",
            f"/buyers/{BUYER}/suppliers?cursor=unsigned",
            "/buyers?limit=1&limit=2",
        ):
            response = await client.get("/api/v1" + path)
            assert response.status_code == 422, (path, response.json())
        for path in ("/buyers/missing", "/buyers/missing/activity", "/series/missing/members"):
            assert (await client.get("/api/v1" + path)).status_code == 404
        assert (await client.get("/api/v1/buyers?dataset_id=old")).status_code == 409

    run_api(data_database, exercise)


def test_buyer_when_zero_scored_and_missing_month_then_nulls_remain_explicit(data_database):
    with psycopg.connect(data_database) as connection:
        connection.execute("UPDATE buyer_summary SET n_scored=0,n_top_1pct=0,top_share=NULL,max_score=NULL")
        connection.execute("DELETE FROM buyer_activity_monthly WHERE month='2023-12-01'")

    async def exercise(client):
        response = await client.get("/api/v1/buyers?population=catalog")
        assert response.status_code == 200
        assert response.json()["items"][0]["top_share"] is None
        response = await client.get(f"/api/v1/buyers/{BUYER}/activity")
        assert response.status_code == 200
        point = response.json()["data"]["points"][-1]
        assert point["state"] == "unobserved"
        assert point["count"] is None and point["amount"] is None

    run_api(data_database, exercise)
