import json
from datetime import date
from decimal import Decimal

import psycopg
import pytest
from psycopg import sql
from psycopg.types.json import Jsonb

from tests.integration.test_data_api import data_database as data_database  # noqa: PLC0414
from tests.integration.test_data_api import run_api
from tests.integration.test_product_publication import product_bundle as product_bundle  # noqa: PLC0414
from tests.integration.test_product_publication import publication_database as publication_database  # noqa: PLC0414
from tests.watchlist_api_fixtures import THRESHOLDS_SHA, publication
from varta.db.watchlist_schema import CONTEXT_TARGET_COLUMNS, LEGAL_RULE_INDEX_DDL, QUEUE_INDEX_DDL
from varta.repository.models import DatasetSnapshot
from varta.repository.watchlist_repo import legal_rule_statement

pytestmark = pytest.mark.integration
_FIRST, _SECOND, _THIRD, _LAST = (f"{number:032x}" for number in (1, 2, 3, 4))
_EXTRA = "extra-rank-four"
_WATCHLIST_ID = "ab" * 32
_LEGAL_SOURCE = "Постанова КМУ від 12.10.2022 № 1178"

_LEGAL_RULES = (
    (date(2022, 6, 29), date(2022, 10, 18), "all", "general", 0, "report", "deferred"),
    (date(2022, 6, 29), date(2022, 10, 18), "goods", "general", 50000, "simplified", "mandatory"),
    (date(2022, 10, 19), date(2026, 8, 31), "all", "general", 0, "report", "voluntary"),
    (date(2022, 10, 19), date(2026, 8, 31), "goods", "general", 50000, "report", "mandatory"),
    (date(2022, 10, 19), date(2026, 8, 31), "goods", "general", 100000, "open_tender", "mandatory"),
    (date(2022, 10, 19), date(2026, 8, 31), "goods", "utility", 50000, "open_tender", "mandatory"),
)


def _watchlist_row(tender_id: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "tender_id": tender_id,
        "buyer_id": "11111111",
        "regime_date": date(2024, 3, 1),
        "region": "Київ",
        "cpv2": "09",
        "amount_band": "50k_100k",
        "tender_value": "99500.00",
        "level": 2,
        "fired_count": 1,
        "i1_state": "not_fired",
        "i2_state": "fired",
        "i3_state": "unknown",
        "i4_state": "not_fired",
        "fired_rules": Jsonb(["I2"]),
        "threshold_amount": "100000.00",
        "threshold_basis": "band",
        "value_to_threshold_ratio": 0.995,
        "buyer_rank": 1,
        "queue_position": 1,
    }
    return {**row, **overrides}


def _rows() -> list[dict[str, object]]:
    return [
        _watchlist_row(
            _SECOND,
            level=1,
            fired_count=2,
            i1_state="fired",
            i2_state="not_fired",
            i3_state="fired",
            fired_rules=Jsonb(["I1", "I3"]),
            threshold_basis="series",
            value_to_threshold_ratio=1.2,
            series_id="S1",
            series_total="120000.00",
            series_n_members=2,
            series_member_ids=Jsonb([_FIRST, _SECOND]),
            buyer_hhi_window=0.4,
            top_supplier_share_window=0.8,
            buyer_procedures_365d=12,
            queue_position=1,
        ),
        _watchlist_row(_FIRST, queue_position=2),
        _watchlist_row(
            _THIRD,
            level=3,
            i2_state="not_fired",
            i4_state="fired",
            fired_rules=Jsonb(["I4"]),
            threshold_amount=None,
            threshold_basis=None,
            value_to_threshold_ratio=None,
            pair_prior_count_365d=3,
            pair_censored_365d=False,
            buyer_rank=None,
            queue_position=3,
        ),
        _watchlist_row(_EXTRA, regime_date=date(2024, 2, 1), buyer_rank=4, queue_position=4),
    ]


def _dataset_id(conninfo: str) -> str:
    with psycopg.connect(conninfo) as connection:
        row = connection.execute("SELECT dataset_id FROM active_dataset").fetchone()
    assert row is not None
    return str(row[0])


@pytest.fixture
def watchlist_database(data_database: str) -> str:
    dataset_id = _dataset_id(data_database)
    with psycopg.connect(data_database) as connection:
        connection.execute(
            "INSERT INTO indicator_watchlist_publication (dataset_id, watchlist_id, rules_version, manifest) "
            "VALUES (%s, %s, 'rules_v1', %s)",
            (dataset_id, _WATCHLIST_ID, Jsonb(publication()["manifest"])),
        )
        for number, (valid_from, valid_to, category, kind, threshold, obligation, disclosure) in enumerate(
            _LEGAL_RULES, start=1
        ):
            connection.execute(
                "INSERT INTO legal_rule (rule_version, row_no, valid_from, valid_to, category, buyer_kind, threshold, "
                "obligation, disclosure, legal_source, legal_article) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    THRESHOLDS_SHA,
                    number,
                    valid_from,
                    valid_to,
                    category,
                    kind,
                    threshold,
                    obligation,
                    disclosure,
                    _LEGAL_SOURCE,
                    "п. 11",
                ),
            )
        for row in _rows():
            columns = ", ".join(["dataset_id", *row])
            marks = ", ".join(["%s"] * (len(row) + 1))
            connection.execute(
                f"INSERT INTO indicator_watchlist ({columns}) VALUES ({marks})",  # noqa: S608
                [dataset_id, *row.values()],
            )
            context = {name: row.get(name) for name in CONTEXT_TARGET_COLUMNS}
            context.update(
                series_threshold=row.get("threshold_amount") if row.get("threshold_basis") == "series" else None,
                series_value_to_threshold_ratio=row.get("value_to_threshold_ratio")
                if row.get("threshold_basis") == "series"
                else None,
                category="goods",
                legal_threshold="50000.00",
                legal_value_to_threshold_ratio=1.99,
            )
            connection.execute(
                sql.SQL("INSERT INTO tender_indicator_context ({columns}) VALUES ({marks})").format(
                    columns=sql.SQL(", ").join(sql.Identifier(name) for name in ("dataset_id", *context)),
                    marks=sql.SQL(", ").join(sql.Placeholder() for _ in range(len(context) + 1)),
                ),
                [dataset_id, *context.values()],
            )
        connection.execute(QUEUE_INDEX_DDL)
        connection.execute(LEGAL_RULE_INDEX_DDL)
        connection.execute(
            "UPDATE fact_tender SET category = 'goods', currency = 'UAH', threshold_applied = 50000, "
            "regime_date = '2024-03-01' WHERE tender_id = %s",
            (_FIRST,),
        )
        connection.execute(
            "UPDATE fact_tender SET category = 'goods', currency = 'UAH', threshold_applied = 50000, "
            "regime_date = '2022-07-01' WHERE tender_id = %s",
            (_SECOND,),
        )
        connection.execute(
            "UPDATE fact_tender SET category = 'goods', currency = 'USD', threshold_applied = NULL "
            "WHERE tender_id = %s",
            (_LAST,),
        )
    return data_database


def test_list_when_default_then_typical_levels_in_fixed_order_with_buyer_limit(watchlist_database):
    async def exercise(client):
        response = await client.get("/api/v1/watchlist")
        body = response.json()
        assert response.status_code == 200
        assert [item["tender_id"] for item in body["items"]] == [_SECOND, _FIRST]
        first = body["items"][0]
        assert first["tender_code"] is not None
        assert [rule["code"] for rule in first["rules"]] == ["I1", "I3"]
        assert first["rules"][0]["series"]["member_ids"] == [_FIRST, _SECOND]
        assert first["amount"] == {"amount": "99500.00", "currency": "UAH"}
        assert body["watchlist"]["watchlist_id"] == _WATCHLIST_ID

    run_api(watchlist_database, exercise)


def test_list_when_level_three_then_pair_row_without_buyer_rank_and_typical_limit_stays_for_level_two(
    watchlist_database,
):
    async def exercise(client):
        third = (await client.get("/api/v1/watchlist?level=3")).json()
        assert [item["tender_id"] for item in third["items"]] == [_THIRD]
        assert third["items"][0]["rules"][0]["pair"] == {"prior_count_365d": 3, "censored": False}
        second = (await client.get("/api/v1/watchlist?level=2")).json()
        assert [item["tender_id"] for item in second["items"]] == [_FIRST]

    run_api(watchlist_database, exercise)


def test_list_when_paged_with_cursor_then_each_row_once_and_filter_change_rejected(watchlist_database):
    async def exercise(client):
        first = (await client.get("/api/v1/watchlist?limit=1")).json()
        assert first["has_more"] and len(first["items"]) == 1
        second = (await client.get("/api/v1/watchlist", params={"limit": 1, "cursor": first["next_cursor"]})).json()
        assert [first["items"][0]["tender_id"], second["items"][0]["tender_id"]] == [_SECOND, _FIRST]
        assert second["has_more"] is False
        changed = await client.get("/api/v1/watchlist", params={"rule": "i1", "cursor": first["next_cursor"]})
        assert changed.status_code == 422 and changed.json()["code"] == "invalid_cursor"

    run_api(watchlist_database, exercise)


def test_list_when_filters_then_rule_band_region_and_cpv_applied(watchlist_database):
    async def exercise(client):
        by_rule = (await client.get("/api/v1/watchlist?rule=i3")).json()
        assert [item["tender_id"] for item in by_rule["items"]] == [_SECOND]
        assert (await client.get("/api/v1/watchlist?amount_band=ge_1m")).json()["items"] == []
        assert (await client.get("/api/v1/watchlist?region=Київ&cpv2=09")).json()["items"] != []
        assert (await client.get("/api/v1/watchlist?cpv2=45")).json()["items"] == []

    run_api(watchlist_database, exercise)


def test_list_when_watchlist_republished_between_pages_then_dataset_changed(watchlist_database):
    async def exercise(client):
        first = (await client.get("/api/v1/watchlist?limit=1")).json()
        with psycopg.connect(watchlist_database) as connection:
            connection.execute("UPDATE indicator_watchlist_publication SET watchlist_id = %s", ("cd" * 32,))
        response = await client.get("/api/v1/watchlist", params={"limit": 1, "cursor": first["next_cursor"]})
        assert response.status_code == 409 and response.json()["code"] == "dataset_changed"

    run_api(watchlist_database, exercise)


def test_summary_when_published_then_counters_come_from_manifest(watchlist_database):
    async def exercise(client):
        response = await client.get("/api/v1/watchlist/summary")
        data = response.json()["data"]
        assert response.status_code == 200
        assert [(item["level_label"], item["count"]) for item in data["levels"]] == [
            ("I-1", 10),
            ("I-2", 30),
            ("I-3", 5),
        ]
        assert data["coverage"]["queue_rows"] == 45 and data["coverage"]["default_list_rows"] == 30

    run_api(watchlist_database, exercise)


def test_card_when_in_watchlist_then_level_rules_and_legal_context_from_reference(watchlist_database):
    async def exercise(client):
        response = await client.get(f"/api/v1/tenders/{_FIRST}")
        data = response.json()["data"]
        assert response.status_code == 200
        assert data["indicator_level"] == 2
        assert [rule["code"] for rule in data["watchlist_rules"]] == ["I2"]
        legal = data["legal_context"]
        assert legal["threshold"]["amount"] == "50000.00"
        assert legal["range"]["upper"]["amount"] == "100000.00"
        assert (legal["obligation"], legal["disclosure"]) == ("report", "mandatory")
        assert legal["valid_from"] == "2022-10-19" and legal["valid_to"] == "2026-08-31"
        assert legal["value_to_threshold_ratio"] == 1.99

    run_api(watchlist_database, exercise)


def test_card_when_date_in_earlier_regime_then_rule_of_that_period_is_chosen(watchlist_database):
    async def exercise(client):
        data = (await client.get(f"/api/v1/tenders/{_SECOND}")).json()["data"]
        legal = data["legal_context"]
        assert (legal["obligation"], legal["valid_from"]) == ("simplified", "2022-06-29")
        assert legal["range"]["upper"] is None

    run_api(watchlist_database, exercise)


def test_card_when_removed_from_queue_then_prepared_rules_and_legal_ratio_remain(watchlist_database):
    with psycopg.connect(watchlist_database) as connection:
        connection.execute("DELETE FROM indicator_watchlist WHERE tender_id = %s", (_FIRST,))

    async def exercise(client):
        response = await client.get(f"/api/v1/tenders/{_FIRST}")
        data = response.json()["data"]
        assert response.status_code == 200
        assert data["indicator_level"] == 2 and [rule["code"] for rule in data["watchlist_rules"]] == ["I2"]
        assert data["legal_context"]["value_to_threshold_ratio"] == 1.99

    run_api(watchlist_database, exercise)


def test_list_when_unknown_buyer_and_both_subject_rules_then_keeps_separate_thresholds(watchlist_database):
    with psycopg.connect(watchlist_database) as connection:
        connection.execute(
            "UPDATE indicator_watchlist SET buyer_id = NULL, buyer_rank = NULL WHERE tender_id = %s", (_FIRST,)
        )
        connection.execute(
            "UPDATE indicator_watchlist SET i2_state = 'fired', threshold_basis = 'band', "
            "value_to_threshold_ratio = 0.995 WHERE tender_id = %s",
            (_SECOND,),
        )

    async def exercise(client):
        response = await client.get("/api/v1/watchlist")
        items = response.json()["items"]
        assert response.status_code == 200 and [item["tender_id"] for item in items] == [_SECOND, _FIRST]
        rules = {rule["code"]: rule for rule in items[0]["rules"]}
        assert rules["I1"]["threshold"]["value_to_threshold_ratio"] == 1.2
        assert rules["I2"]["threshold"]["value_to_threshold_ratio"] == 0.995
        assert items[1]["buyer"] is None

    run_api(watchlist_database, exercise)


def test_publication_when_score_refreshed_then_stale_queue_rejected_and_card_remains(watchlist_database):
    with psycopg.connect(watchlist_database) as connection:
        connection.execute(
            "UPDATE dataset_publication SET manifest = manifest || %s",
            (Jsonb({"score_refresh": {"revision": "new-revision", "state": "applied"}}),),
        )

    async def exercise(client):
        listing = await client.get("/api/v1/watchlist")
        summary = await client.get("/api/v1/watchlist/summary")
        card = await client.get(f"/api/v1/tenders/{_FIRST}")
        assert listing.status_code == summary.status_code == 503
        assert card.status_code == 200 and card.json()["data"]["indicator_level"] is None

    run_api(watchlist_database, exercise)


def test_card_when_not_uah_and_not_in_watchlist_then_level_null_and_context_null_with_reason(watchlist_database):
    async def exercise(client):
        response = await client.get(f"/api/v1/tenders/{_LAST}")
        data = response.json()["data"]
        assert response.status_code == 200
        assert data["indicator_level"] is None and data["watchlist_rules"] == []
        assert data["legal_context"] is None and data["legal_context_unavailable_reason"]

    run_api(watchlist_database, exercise)


def test_legal_rule_lookup_when_seqscan_disabled_then_plan_uses_lookup_index(watchlist_database):
    # Arrange
    snapshot = DatasetSnapshot(_dataset_id(watchlist_database), {}, {}, {})
    statement, params = legal_rule_statement(snapshot, date(2024, 3, 1), "goods", Decimal(50000))

    # Act
    with psycopg.connect(watchlist_database) as connection, connection.transaction():
        connection.execute("SET LOCAL enable_seqscan = off")
        plan = connection.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + statement, params).fetchone()

    # Assert
    assert plan is not None and "ix_legal_rule_lookup" in json.dumps(plan[0])


def test_watchlist_when_not_published_then_503_for_queue_and_card_keeps_reason(watchlist_database):
    async def exercise(client):
        with psycopg.connect(watchlist_database) as connection:
            connection.execute("DELETE FROM indicator_watchlist_publication")
        listing = await client.get("/api/v1/watchlist")
        summary = await client.get("/api/v1/watchlist/summary")
        card = await client.get(f"/api/v1/tenders/{_FIRST}")
        assert listing.status_code == summary.status_code == 503
        assert listing.json()["code"] == "watchlist_unavailable"
        assert card.status_code == 200
        assert card.json()["data"]["indicator_level"] is None
        assert card.json()["data"]["legal_context"] is None

    run_api(watchlist_database, exercise)
