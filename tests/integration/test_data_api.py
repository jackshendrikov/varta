import asyncio
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from httpx import ASGITransport, AsyncClient
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from tests.integration.test_product_publication import product_bundle as product_bundle  # noqa: PLC0414
from tests.integration.test_product_publication import publication_database as publication_database  # noqa: PLC0414
from varta.api.app import create_app
from varta.api.dependencies import require_session
from varta.api.settings import ApiSettings
from varta.core.exceptions import ApiError
from varta.db.product_load import publish_product_views
from varta.repository import detail_repo

pytestmark = pytest.mark.integration
_FIRST = f"{1:032x}"
_LAST = f"{4:032x}"


@pytest.fixture
def data_database(publication_database: str, product_bundle: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("PGCONNECT_TIMEOUT", "10")
    publish_product_views(publication_database, product_bundle, batch_size=2)
    yield publication_database


def test_region_summary_matches_catalog_currency_and_comparison(data_database):
    async def scenario(client):
        regions = await client.get("/api/v1/stats/regions", params={"currency": "UAH", "comparison": "all"})
        overview = await client.get("/api/v1/stats/overview", params={"currency": "UAH", "comparison": "all"})
        assert regions.status_code == 200
        rows = regions.json()["data"]
        for name in ("n_catalog", "n_scored", "n_top_1pct"):
            assert sum(row[name] for row in rows) == overview.json()["data"][name]
        comparable = await client.get("/api/v1/stats/regions", params={"comparison": "comparable"})
        totals = await client.get("/api/v1/stats/overview", params={"comparison": "comparable"})
        assert comparable.status_code == 200
        assert sum(row["n_catalog"] for row in comparable.json()["data"]) == totals.json()["data"]["n_catalog"]
        assert (
            await client.get("/api/v1/stats/regions", params={"comparison": "comparable", "disclosure": "deferred"})
        ).status_code == 422

    run_api(data_database, scenario)


def run_api(conninfo, exercise):
    async def main():
        app = create_app(ApiSettings(_env_file=None, cursor_secret="test" * 8))
        app.dependency_overrides[require_session] = lambda: None
        async with AsyncConnectionPool(conninfo, kwargs={"autocommit": True}, min_size=0, max_size=2) as pool:
            app.state.pool = pool
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                await exercise(client)

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(main())


def test_data_routes_when_published_then_frozen_explanation_and_denominators_match(data_database):
    async def exercise(client):
        meta = await client.get("/api/v1/meta/dataset")
        assert meta.status_code == 200
        dataset = meta.json()["meta"]["dataset_id"]
        assert meta.json()["meta"]["reference_n"] == 3
        assert meta.json()["meta"]["source_time"]["as_of"] is None
        model = await client.get("/api/v1/meta/model")
        assert model.json()["data"]["feature_names"] == ["amount"]
        feed = await client.get("/api/v1/tenders?limit=2")
        assert feed.status_code == 200
        assert len(feed.json()["items"]) == 2
        assert feed.json()["has_more"]
        next_page = await client.get("/api/v1/tenders", params={"cursor": feed.json()["next_cursor"]})
        assert len(next_page.json()["items"]) == 1
        assert next_page.json()["items"][0]["id"] not in {r["id"] for r in feed.json()["items"]}
        detail = await client.get(f"/api/v1/tenders/{_FIRST}", params={"dataset_id": dataset})
        assert detail.status_code == 200
        assert detail.json()["data"]["tender_value"] == {"amount": "60000.00", "currency": "UAH"}
        explanation = await client.get(f"/api/v1/tenders/{_FIRST}/explanation")
        assert explanation.status_code == 200
        frozen = explanation.json()["data"]["explanation"]
        assert frozen["base_value"] + sum(c["contribution"] for c in frozen["contributions"]) == frozen["raw_score"]
        assert frozen["score"] == "0.500000000"
        assert frozen["contributions"][0]["raw_value"] == 1.0
        catalog = await client.get(f"/api/v1/tenders/{_LAST}")
        assert catalog.json()["data"]["score"] is None
        assert catalog.json()["data"]["score_unavailable_reason"]
        unavailable = await client.get(f"/api/v1/tenders/{_LAST}/explanation")
        assert unavailable.json()["data"]["explanation"] is None
        overview = await client.get("/api/v1/stats/overview")
        assert overview.json()["data"]["n_catalog"] == 4
        assert overview.json()["data"]["n_scored"] == 3
        assert overview.json()["data"]["amounts"] == [{"amount": "1190000.00", "currency": "UAH"}]
        cpv = await client.get("/api/v1/stats/cpv")
        assert cpv.json()["data"]["groups"][0]["numerator"] == 4
        assert cpv.json()["data"]["groups"][0]["denominator"] == 4
        monthly = await client.get("/api/v1/stats/monthly?limit=1")
        assert monthly.json()["data"]["points"][0]["count"] == 3
        assert monthly.json()["data"]["has_more"]
        second_month = await client.get(
            "/api/v1/stats/monthly", params={"cursor": monthly.json()["data"]["next_cursor"]}
        )
        assert second_month.json()["data"]["points"][0]["count"] == 1
        search = await client.get("/api/v1/search?q=SYNTHETIC-1")
        assert search.status_code == 200
        assert search.json()["data"]["tenders"][0]["id"] == _FIRST
        buyer = await client.get("/api/v1/search?q=11111111")
        assert buyer.json()["data"]["buyers"][0]["id"] == "11111111"
        filters = await client.get("/api/v1/filters")
        assert filters.status_code == 200
        assert filters.json()["data"]["dimensions"][0]["values"][0]["label"] == "Нафта і дистиляти"
        related = await client.get(f"/api/v1/tenders/{_FIRST}/related?limit=1")
        assert related.status_code == 200
        assert related.json()["items"][0]["relation"] == "series_member"
        assert related.json()["items"][0]["tender"]["id"] != _FIRST
        pair = await client.get(f"/api/v1/tenders/{_LAST}/related?relation=prior_pair")
        assert pair.status_code == 200
        assert len(pair.json()["items"]) == 2
        monitoring = await client.get(f"/api/v1/tenders/{_FIRST}/monitorings?limit=1")
        assert monitoring.status_code == 200
        assert monitoring.json()["has_more"]
        next_monitoring = await client.get(
            f"/api/v1/tenders/{_FIRST}/monitorings", params={"cursor": monitoring.json()["next_cursor"]}
        )
        assert not next_monitoring.json()["has_more"]
        assert next_monitoring.json()["items"][0]["id"] != monitoring.json()["items"][0]["id"]

    run_api(data_database, exercise)


def test_queries_when_unsupported_or_incompatible_then_rejected_without_silent_fallback(data_database):
    async def exercise(client):
        for path in (
            "/tenders?population=catalog&score_min=0.1",
            "/tenders?population=catalog&sort=score_desc",
            "/tenders?date_from=2023-11-20&date_to=2023-11-01",
            "/tenders?date_from=2000-01-01",
            "/tenders?amount_min=2&amount_max=1",
            "/tenders?indicator=imaginary&indicator_state=signal",
            "/tenders?unsupported=true",
            "/tenders?dataset_id=",
            "/tenders?limit=1&limit=2",
            "/tenders?limit=101",
            "/stats/monthly?segment=A",
            "/stats/monthly?comparison=comparable&disclosure=deferred",
            "/stats/cpv?date_from=2023-11-01",
            "/search?q=x",
            "/meta/model?coefficients=true",
        ):
            response = await client.get(f"/api/v1{path}")
            assert response.status_code == 422, (path, response.json())
        response = await client.get("/api/v1/tenders?dataset_id=old")
        assert response.status_code == 409
        assert response.json()["code"] == "dataset_changed"
        response = await client.get("/api/v1/tenders/missing/explanation")
        assert response.status_code == 404
        response = await client.get(f"/api/v1/tenders/{_FIRST}/related?cursor=unsigned")
        assert response.status_code == 422

    run_api(data_database, exercise)


def test_statistics_when_disclosure_censored_then_comparable_excludes_and_currency_stays_separate(data_database):
    with psycopg.connect(data_database) as connection:
        dataset = connection.execute("SELECT dataset_id FROM active_dataset").fetchone()[0]
        for dimension, key in (("overview", "all"), ("monthly", "2022-03"), ("disclosure", "deferred")):
            connection.execute(
                "INSERT INTO macro_summary (dataset_id,dimension,key,currency,disclosure,n_catalog,n_scored,"
                "n_top_1pct,n_enriched,n_amount,total_value,first_date,last_date,comparable) "
                "VALUES (%s,%s,%s,'UAH','deferred',2,0,0,0,2,100,'2022-03-01','2022-03-02',false)",
                (dataset, dimension, key),
            )
        connection.execute(
            "INSERT INTO macro_summary (dataset_id,dimension,key,currency,disclosure,n_catalog,n_scored,"
            "n_top_1pct,n_enriched,n_amount,total_value,comparable) "
            "VALUES (%s,'overview','all','USD','mandatory',1,0,0,0,1,999,true)",
            (dataset,),
        )

    async def exercise(client):
        comparable = await client.get("/api/v1/stats/monthly")
        assert all(p["disclosure"] != "deferred" for p in comparable.json()["data"]["points"])
        assert comparable.json()["data"]["exclusions"][0]["count"] == 2
        all_data = await client.get("/api/v1/stats/monthly?comparison=all")
        deferred = all_data.json()["data"]["points"][0]
        assert deferred["state"] == "censored"
        assert deferred["count"] is None and deferred["amount"] is None
        overview = await client.get("/api/v1/stats/overview?comparison=comparable")
        assert overview.json()["data"]["n_catalog"] == 4
        assert overview.json()["data"]["amounts"][0]["amount"] == "1190000.00"
        dollars = await client.get("/api/v1/stats/overview?currency=USD")
        assert dollars.json()["data"]["amounts"] == [{"amount": "999.00", "currency": "USD"}]

    run_api(data_database, exercise)


def test_explanation_when_artifact_inconsistent_then_safe_failure(data_database):
    with psycopg.connect(data_database) as connection:
        payload = {
            "model_id": "synthetic_model",
            "explanation_space": "log_odds",
            "base_value": 2.0,
            "raw_score": 0.0,
            "output_link": "sigmoid",
            "contributions": {"amount": {"value": 1.0, "contribution": 0.0, "observed": True}},
        }
        connection.execute("UPDATE fact_tender SET indicators = %s WHERE tender_id = %s", (Jsonb(payload), _FIRST))

    async def exercise(client):
        response = await client.get(f"/api/v1/tenders/{_FIRST}/explanation")
        assert response.status_code == 503
        assert response.json()["code"] == "explanation_unavailable"
        assert "Traceback" not in response.text

    run_api(data_database, exercise)


@pytest.mark.parametrize("observed_at", [None, "2024-01-01T00:00:00+00:00"])
def test_monitoring_history_when_shared_id_and_timestamp_then_keyset_preserves_all_records(data_database, observed_at):
    focal = f"{3:032x}"
    with psycopg.connect(data_database) as connection:
        dataset = connection.execute("SELECT dataset_id FROM active_dataset").fetchone()[0]
        connection.execute("DELETE FROM tender_monitorings")
        for number, status in ((1, "unrecognized"), (2, None), (3, "active")):
            connection.execute(
                "INSERT INTO tender_monitorings (dataset_id,monitoring_id,tender_id,status,api_observed_at) "
                "VALUES (%s,'shared-monitoring',%s,%s,%s)",
                (dataset, f"{number:032x}", status, observed_at),
            )

    async def exercise(client):
        first = await client.get(f"/api/v1/tenders/{focal}/monitorings?scope=buyer_history&limit=1")
        assert first.status_code == 200
        assert first.json()["has_more"]
        second = await client.get(
            f"/api/v1/tenders/{focal}/monitorings",
            params={"scope": "buyer_history", "limit": 1, "cursor": first.json()["next_cursor"]},
        )
        assert second.status_code == 200
        assert not second.json()["has_more"]
        rows = first.json()["items"] + second.json()["items"]
        assert {row["tender_id"] for row in rows} == {f"{1:032x}", f"{2:032x}"}
        assert {row["raw_status"] for row in rows} == {None, "unrecognized"}
        assert all(row["status"] == "unknown" and row["conclusion"] is None for row in rows)
        replay = await client.get(
            f"/api/v1/tenders/{focal}/monitorings", params={"cursor": first.json()["next_cursor"]}
        )
        assert replay.status_code == 422

    run_api(data_database, exercise)


def test_search_when_exact_code_exists_then_full_text_failure_does_not_block_lookup(data_database, monkeypatch):
    original = detail_repo.fetch_records

    async def slow_full_text(connection, statement, params):
        if "fact_tender" in statement.as_string() and "websearch_to_tsquery" in statement.as_string():
            raise ApiError(503, "database_unavailable", "Сховище тимчасово недоступне")
        return await original(connection, statement, params)

    monkeypatch.setattr(detail_repo, "fetch_records", slow_full_text)

    async def exercise(client):
        response = await client.get("/api/v1/search?q=SYNTHETIC-1")
        assert response.status_code == 200
        assert response.json()["data"]["tenders"][0]["id"] == _FIRST

    run_api(data_database, exercise)


def test_tenders_when_stratified_dataset_then_api_returns_stratum_band_signals_and_per_buyer_limit(data_database):
    async def exercise(client):
        feed = await client.get("/api/v1/tenders?limit=10")
        assert feed.status_code == 200, feed.text
        first = feed.json()["items"][0]
        assert (first["stratum"], first["stratum_n"], first["priority_band"]) == ("A:50k_100k", 3, "C")
        assert first["stratum_percentile"] == 0.0 and first["top_1pct"] is False and first["tail_count"] == 3
        assert first["subject_signals"] == dict.fromkeys(
            (
                "threshold_band",
                "series_sum_crosses_threshold",
                "buyer_hhi_window",
                "top_supplier_share_window",
                "pair_first_time",
            )
        )
        assert [row["id"] for row in feed.json()["items"]] == [f"{3:032x}", f"{2:032x}", f"{1:032x}"]
        one = await client.get("/api/v1/tenders?per_buyer=1")
        assert [row["id"] for row in one.json()["items"]] == [f"{3:032x}"]
        everything = await client.get("/api/v1/tenders?per_buyer=1&diversify=none")
        assert len(everything.json()["items"]) == 3
        band = await client.get("/api/v1/tenders?priority_band=C")
        assert len(band.json()["items"]) == 3
        assert (await client.get("/api/v1/tenders?priority_band=A")).json()["items"] == []
        unscored = await client.get(f"/api/v1/tenders/{_LAST}")
        assert unscored.json()["data"]["score_unavailable_reason"] == "insufficient_inputs"
        assert unscored.json()["data"]["stratum"] is None

    run_api(data_database, exercise)


def test_tenders_when_percentile_sort_then_cursor_walks_every_row_once(data_database):
    async def exercise(client):
        ids = []
        params = {"sort": "percentile_desc", "limit": 1, "diversify": "none"}
        while True:
            page = (await client.get("/api/v1/tenders", params=params)).json()
            ids.extend(row["id"] for row in page["items"])
            if not page["has_more"]:
                break
            params["cursor"] = page["next_cursor"]
        assert ids == [f"{3:032x}", f"{2:032x}", f"{1:032x}"]
        score_cursor = (await client.get("/api/v1/tenders?limit=1&diversify=none")).json()["next_cursor"]
        crossed = await client.get("/api/v1/tenders", params={"sort": "percentile_desc", "cursor": score_cursor})
        assert crossed.status_code == 422

    run_api(data_database, exercise)


def test_meta_when_stratified_publication_then_ranking_block_and_applied_sort_reported(data_database):
    async def exercise(client):
        feed = (await client.get("/api/v1/tenders?limit=1")).json()
        ranking = feed["meta"]["ranking"]
        assert ranking == {"stratified": True, "score_revision": None, "scored_share": 0.75}
        assert feed["sort_applied"] == "score_desc"
        percentile = (await client.get("/api/v1/tenders?sort=percentile_desc")).json()
        assert percentile["sort_applied"] == "percentile_desc"
        catalog = (await client.get("/api/v1/tenders?population=catalog")).json()
        assert catalog["sort_applied"] == "date_desc"

    run_api(data_database, exercise)


def test_tenders_when_publication_predates_strata_then_scored_rows_stay_visible_by_score(data_database):
    with psycopg.connect(data_database) as connection:
        connection.execute("UPDATE dataset_publication SET manifest = manifest - 'stratification'")
        connection.execute(
            "UPDATE fact_tender SET stratum=NULL, stratum_n=NULL, stratum_percentile=NULL, priority_band=NULL, "
            "buyer_rank=NULL"
        )

    async def exercise(client):
        params = {"sort": "percentile_desc", "limit": 1, "diversify": "none"}
        ids = []
        while True:
            page = (await client.get("/api/v1/tenders", params=params)).json()
            assert page["meta"]["ranking"]["stratified"] is False
            assert page["sort_applied"] == "score_desc"
            ids.extend(row["id"] for row in page["items"])
            if not page["has_more"]:
                break
            params["cursor"] = page["next_cursor"]
        assert ids == [f"{3:032x}", f"{2:032x}", f"{1:032x}"]
        default = await client.get("/api/v1/tenders?sort=percentile_desc")
        assert len(default.json()["items"]) == 3
        band = await client.get("/api/v1/tenders?priority_band=A")
        assert band.status_code == 422
        assert band.json()["code"] == "unavailable_in_publication"

    run_api(data_database, exercise)


def test_cursor_when_scores_refreshed_in_place_then_old_cursor_rejected_as_dataset_changed(data_database):
    async def exercise(client):
        first = (await client.get("/api/v1/tenders?limit=1&diversify=none")).json()
        assert (
            await client.get("/api/v1/tenders", params={"cursor": first["next_cursor"], "diversify": "none"})
        ).status_code == 200
        with psycopg.connect(data_database) as connection:
            connection.execute(
                "UPDATE dataset_publication SET manifest = jsonb_set(manifest, '{score_refresh}', "
                '\'{"state": "done", "revision": "delta-1"}\')'
            )
        stale = await client.get("/api/v1/tenders", params={"cursor": first["next_cursor"], "diversify": "none"})
        assert stale.status_code == 409
        assert stale.json()["code"] == "dataset_changed"
        assert "delta-1" not in stale.text
        fresh = (await client.get("/api/v1/tenders?limit=1&diversify=none")).json()
        assert fresh["meta"]["ranking"]["score_revision"] == "delta-1"
        assert (
            await client.get("/api/v1/tenders", params={"cursor": fresh["next_cursor"], "diversify": "none"})
        ).status_code == 200

    run_api(data_database, exercise)
