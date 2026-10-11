import re
from datetime import date
from functools import cache

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from tests.watchlist_api_fixtures import (
    DATASET_ID,
    TENDER_1,
    TENDER_2,
    WATCHLIST_ID,
    entry,
    legal_rule,
    publication,
    series_entry,
)

from varta.api.app import create_app
from varta.api.dependencies import (
    get_detail_repository,
    get_read_context,
    get_tender_repository,
    get_watchlist_repository,
    require_session,
)
from varta.api.pagination import HmacCursorCodec
from varta.api.settings import ApiSettings
from varta.core.exceptions import ApiError
from varta.models.api.indicators import WatchlistRule
from varta.models.api.watchlist import WatchlistItem
from varta.repository.models import DatasetSnapshot, ReadPage, Record, WatchlistQuery
from varta.repository.watchlist_repo import SORT, unavailable, watchlist_statement

_CODEC = HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")
_MANIFEST: Record = {
    "model_id": "synthetic-model",
    "model_sha256": "0" * 64,
    "coverage": {"scored": 3, "catalog": 4},
    "period_from": "2022-03-01",
    "period_to": "2025-06-30",
    "built_at": "2026-10-02T08:00:00Z",
    "source_sha256": {"features": "f", "thresholds": "t"},
    "builder_sha256": "b",
    "feature_names": ["amount"],
}
_SNAPSHOT = DatasetSnapshot(DATASET_ID, _MANIFEST, {}, {})
_CYRILLIC = re.compile("[А-Яа-яІіЇїЄєҐґ]")


def _row(number: int, **overrides: object) -> Record:
    base = {
        "tender_id": f"{number:032x}",
        "tender_code": f"SYNTHETIC-{number}",
        "queue_position": number,
        "buyer_rank": 1,
    }
    return entry(**{**base, **overrides})


class FakeWatchlist:
    """Подвійник репозиторію: перевіряє курсор справжнім кодеком і впорядковує рядки за ключем черги."""

    def __init__(
        self,
        rows: list[Record],
        published: Record | None = None,
        *,
        rule: Record | None = None,
        cards: list[Record] | None = None,
    ) -> None:
        self.rows, self.published, self.rule = rows, published, rule
        self.cards = rows if cards is None else cards
        self.legal_calls: list[tuple[date, str, object]] = []

    async def publication(self) -> Record | None:
        return self.published

    async def list(self, query: WatchlistQuery) -> ReadPage:
        if self.published is None:
            raise unavailable()
        watchlist_id = str(self.published["watchlist_id"])
        watchlist_statement(query, _SNAPSHOT, watchlist_id, _CODEC)
        rows = [row for row in self.rows if self._match(row, query)]
        rows.sort(
            key=lambda row: (
                row["level"],
                -int(str(row["fired_count"])),
                -row["regime_date"].toordinal(),
                row["tender_id"],
            )
        )
        if query.cursor is not None:
            key = _CODEC.decode(query.cursor, DATASET_ID, SORT, query.filters(), score_revision=watchlist_id)
            ids = [row["tender_id"] for row in rows]
            rows = rows[ids.index(key[3]) + 1 :]
        page = rows[: query.limit]
        token = None
        if len(rows) > query.limit:
            last = page[-1]
            key = (str(last["level"]), str(last["fired_count"]), str(last["regime_date"]), str(last["tender_id"]))
            token = _CODEC.encode(DATASET_ID, SORT, query.filters(), key, score_revision=watchlist_id)
        return ReadPage(page, token, DATASET_ID)

    @staticmethod
    def _match(row: Record, query: WatchlistQuery) -> bool:
        level = int(str(row["level"]))
        if query.level is None and level > 2:
            return False
        if query.level is not None and level != query.level:
            return False
        if (
            level != 3
            and row.get("buyer_id") is not None
            and not (row["buyer_rank"] is not None and int(str(row["buyer_rank"])) <= 3)
        ):
            return False
        if query.rule is not None and row[f"{query.rule}_state"] != "fired":
            return False
        return all(
            getattr(query, name) is None or row[name] == getattr(query, name)
            for name in ("amount_band", "region", "cpv2")
        )

    async def get(self, tender_id: str) -> Record | None:
        return next((row for row in self.cards if row["tender_id"] == tender_id), None)

    async def legal_rule(self, regime_date: date, category: str, threshold: object) -> Record | None:
        self.legal_calls.append((regime_date, category, threshold))
        return self.rule


class FakeTenders:
    def __init__(self, row: Record | None) -> None:
        self.row = row

    async def get(self, tender_id: str) -> Record | None:
        return self.row


class FakeDetails:
    async def features(self, tender_id: str) -> Record:
        return {}


def _tender_row(**overrides: object) -> Record:
    row: Record = {
        "tender_id": TENDER_1,
        "tender_code": "SYNTHETIC-1",
        "regime_date": date(2024, 3, 1),
        "segment": "A",
        "procurement_method_type": "reporting",
        "category": "goods",
        "currency": "UAH",
        "tender_value": "99500.00",
        "threshold_applied": "50000.00",
        "disclosure": "mandatory",
        "enriched": False,
        "score_final": None,
        "score_unavailable_reason": "outside_model_support",
        "buyer_id": "11111111",
    }
    return {**row, **overrides}


@cache
def _app() -> FastAPI:
    """Застосунок створюється один раз: підміни залежностей скидаються перед кожним тестом."""
    return create_app(ApiSettings(_env_file=None))


def _client(
    watchlist: FakeWatchlist | None = None, tenders: FakeTenders | None = None, *, authenticated: bool = True
) -> AsyncClient:
    app = _app()
    app.dependency_overrides.clear()
    if authenticated:
        app.dependency_overrides[require_session] = lambda: None
        app.dependency_overrides[get_read_context] = lambda: (None, _SNAPSHOT)
        app.dependency_overrides[get_watchlist_repository] = lambda: watchlist
        app.dependency_overrides[get_tender_repository] = lambda: tenders
        app.dependency_overrides[get_detail_repository] = FakeDetails
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def _queue() -> list[Record]:
    return [
        _row(1, level=2, fired_count=1, regime_date=date(2024, 3, 1)),
        series_entry(tender_id=f"{2:032x}", queue_position=2, buyer_rank=1, regime_date=date(2024, 3, 2)),
        _row(3, level=2, fired_count=1, regime_date=date(2024, 3, 5), region="Львів", amount_band="100k_200k"),
        _row(4, level=2, fired_count=1, regime_date=date(2024, 3, 4), buyer_rank=4),
        _row(
            5,
            level=3,
            fired_count=1,
            i2_state="not_fired",
            i4_state="fired",
            pair_prior_count_365d=3,
            pair_censored_365d=False,
            threshold_amount=None,
            threshold_basis=None,
            value_to_threshold_ratio=None,
            buyer_rank=None,
        ),
    ]


@pytest.mark.parametrize("path", ["/watchlist", "/watchlist/summary"])
async def test_watchlist_route_when_anonymous_then_session_required(path):
    async with _client(authenticated=False) as client:
        response = await client.get(f"/api/v1{path}")
    assert response.status_code == 401
    assert response.json()["code"] == "session_required"


@pytest.mark.parametrize(
    "query",
    [
        "sort=score_desc",
        "offset=10",
        "page=2",
        "level=4",
        "level=0",
        "rule=i5",
        "rule=I1",
        "cpv2=123",
        "cpv2=ab",
        "limit=0",
        "limit=101",
        "amount_band=huge",
        "unsupported=true",
        "cursor=",
    ],
)
async def test_watchlist_when_parameter_unsupported_then_422_before_repository_read(query):
    async with _client(None) as client:
        response = await client.get(f"/api/v1/watchlist?{query}")
    assert response.status_code == 422


async def test_watchlist_when_default_then_typical_levels_with_buyer_limit_and_publication_meta():
    # Arrange
    fake = FakeWatchlist(_queue(), publication())

    # Act
    async with _client(fake) as client:
        response = await client.get("/api/v1/watchlist")

    # Assert
    body = response.json()
    assert response.status_code == 200
    assert [item["tender_id"] for item in body["items"]] == [f"{2:032x}", f"{3:032x}", f"{1:032x}"]
    assert body["has_more"] is False and body["next_cursor"] is None
    assert body["dataset_id"] == DATASET_ID == body["meta"]["dataset_id"]
    assert body["watchlist"] == {"dataset_id": DATASET_ID, "watchlist_id": WATCHLIST_ID, "rules_version": "rules_v1"}


async def test_watchlist_when_item_returned_then_explanation_fields_and_money_as_strings():
    # Act
    async with _client(FakeWatchlist(_queue(), publication())) as client:
        body = (await client.get("/api/v1/watchlist")).json()

    # Assert
    first = body["items"][0]
    assert (first["level"], first["level_label"], first["fired_count"]) == (1, "I-1", 2)
    assert first["rule_states"] == {"i1": "fired", "i2": "not_fired", "i3": "fired", "i4": "not_fired"}
    codes = [rule["code"] for rule in first["rules"]]
    assert codes == ["I1", "I3"]
    series_rule = first["rules"][0]
    assert series_rule["threshold"] == {
        "threshold": {"amount": "100000.00", "currency": "UAH"},
        "basis": "series",
        "value_to_threshold_ratio": 1.2,
    }
    assert series_rule["series"]["total"] == {"amount": "120000.00", "currency": "UAH"}
    assert series_rule["series"]["member_ids"] == [TENDER_1, TENDER_2]
    assert first["rules"][1]["buyer"] == {"hhi": 0.4, "top_supplier_share": 0.8, "procedures_365d": 12}
    assert first["amount"] == {"amount": "99500.00", "currency": "UAH"}
    assert first["buyer"] == {"id": "11111111", "name": "Синтетичний замовник"}
    assert (first["region"], first["cpv2"], first["regime_date"]) == ("Київ", "09", "2024-03-02")
    assert all(_CYRILLIC.search(rule["name"]) and _CYRILLIC.search(rule["summary"]) for rule in first["rules"])


async def test_watchlist_when_level_three_requested_then_only_that_level_without_buyer_limit():
    # Act
    async with _client(FakeWatchlist(_queue(), publication())) as client:
        body = (await client.get("/api/v1/watchlist?level=3")).json()

    # Assert
    assert [item["tender_id"] for item in body["items"]] == [f"{5:032x}"]
    assert body["items"][0]["buyer_rank"] is None
    assert body["items"][0]["rules"][0]["pair"] == {"prior_count_365d": 3, "censored": False}


async def test_watchlist_when_typical_level_requested_then_buyer_limit_still_applies():
    # Act
    async with _client(FakeWatchlist(_queue(), publication())) as client:
        body = (await client.get("/api/v1/watchlist?level=2")).json()

    # Assert
    assert f"{4:032x}" not in [item["tender_id"] for item in body["items"]]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("rule=i1", [f"{2:032x}"]),
        ("rule=i2", [f"{3:032x}", f"{1:032x}"]),
        ("amount_band=100k_200k", [f"{3:032x}"]),
        ("region=Львів", [f"{3:032x}"]),
        ("cpv2=09&rule=i3", [f"{2:032x}"]),
        ("cpv2=45", []),
    ],
)
async def test_watchlist_when_filtered_then_only_matching_rows(query, expected):
    # Act
    async with _client(FakeWatchlist(_queue(), publication())) as client:
        body = (await client.get(f"/api/v1/watchlist?{query}")).json()

    # Assert
    assert [item["tender_id"] for item in body["items"]] == expected


async def test_watchlist_when_paged_then_cursor_walks_each_row_once_in_fixed_order():
    # Arrange
    fake = FakeWatchlist(_queue(), publication())
    seen: list[str] = []

    # Act
    async with _client(fake) as client:
        response = await client.get("/api/v1/watchlist?limit=2")
        while True:
            body = response.json()
            seen += [item["tender_id"] for item in body["items"]]
            if not body["has_more"]:
                break
            assert body["next_cursor"]
            response = await client.get("/api/v1/watchlist", params={"limit": 2, "cursor": body["next_cursor"]})

    # Assert
    assert seen == [f"{2:032x}", f"{3:032x}", f"{1:032x}"]


async def test_watchlist_when_cursor_used_with_other_filter_then_invalid_cursor():
    # Arrange
    fake = FakeWatchlist(_queue(), publication())

    # Act
    async with _client(fake) as client:
        first = (await client.get("/api/v1/watchlist?limit=1&rule=i2")).json()
        response = await client.get("/api/v1/watchlist", params={"rule": "i3", "cursor": first["next_cursor"]})

    # Assert
    assert response.status_code == 422 and response.json()["code"] == "invalid_cursor"


async def test_watchlist_when_cursor_forged_then_invalid_cursor():
    # Act
    async with _client(FakeWatchlist(_queue(), publication())) as client:
        response = await client.get("/api/v1/watchlist", params={"cursor": "forged.signature"})

    # Assert
    assert response.status_code == 422 and response.json()["code"] == "invalid_cursor"


async def test_watchlist_when_republished_between_pages_then_dataset_changed():
    # Arrange
    fake = FakeWatchlist(_queue(), publication())

    # Act
    async with _client(fake) as client:
        first = (await client.get("/api/v1/watchlist?limit=1")).json()
        fake.published = publication(watchlist_id="ef" * 32)
        response = await client.get("/api/v1/watchlist", params={"limit": 1, "cursor": first["next_cursor"]})

    # Assert
    assert response.status_code == 409 and response.json()["code"] == "dataset_changed"


async def test_watchlist_when_published_but_empty_then_empty_page():
    # Act
    async with _client(FakeWatchlist([], publication())) as client:
        response = await client.get("/api/v1/watchlist")

    # Assert
    body = response.json()
    assert response.status_code == 200
    assert (body["items"], body["has_more"], body["next_cursor"]) == ([], False, None)
    assert body["watchlist"]["watchlist_id"] == WATCHLIST_ID


@pytest.mark.parametrize("path", ["/watchlist", "/watchlist/summary"])
async def test_watchlist_when_not_published_then_typed_unavailable_without_internals(path):
    # Act
    async with _client(FakeWatchlist(_queue(), None)) as client:
        response = await client.get(f"/api/v1{path}")

    # Assert
    body = response.json()
    assert response.status_code == 503 and body["code"] == "watchlist_unavailable"
    assert "Traceback" not in response.text and "indicator_watchlist" not in response.text


async def test_summary_when_published_then_levels_rules_coverage_and_watchlist_ref():
    # Act
    async with _client(FakeWatchlist([], publication())) as client:
        response = await client.get("/api/v1/watchlist/summary")

    # Assert
    data = response.json()["data"]
    assert response.status_code == 200
    assert data["watchlist"]["watchlist_id"] == WATCHLIST_ID
    assert [(item["level_label"], item["count"]) for item in data["levels"]] == [("I-1", 10), ("I-2", 30), ("I-3", 5)]
    assert data["rules"][0] == {
        "code": "I1",
        "name": "Сума серії процедур перетинає поріг",
        "fired": 12,
        "not_fired": 80,
        "unknown": 8,
    }
    assert data["coverage"]["candidates"] == 100 and data["coverage"]["default_list_rows"] == 30
    assert response.json()["meta"]["dataset_id"] == DATASET_ID


async def test_summary_when_manifest_broken_then_typed_unavailable():
    # Arrange
    broken = publication()
    del broken["manifest"]["coverage"]["queue"]

    # Act
    async with _client(FakeWatchlist([], broken)) as client:
        response = await client.get("/api/v1/watchlist/summary")

    # Assert
    assert response.status_code == 503 and response.json()["code"] == "watchlist_unavailable"


async def test_summary_when_unknown_parameter_then_422():
    async with _client(FakeWatchlist([], publication())) as client:
        response = await client.get("/api/v1/watchlist/summary?level=1")
    assert response.status_code == 422


async def test_card_when_in_watchlist_then_level_rules_and_legal_context_present():
    # Arrange
    fake = FakeWatchlist([_row(1)], publication(), rule=legal_rule())

    # Act
    async with _client(fake, FakeTenders(_tender_row())) as client:
        response = await client.get(f"/api/v1/tenders/{TENDER_1}")

    # Assert
    data = response.json()["data"]
    assert response.status_code == 200
    assert data["indicator_level"] == 2
    assert [rule["code"] for rule in data["watchlist_rules"]] == ["I2"]
    legal = data["legal_context"]
    assert legal["threshold"] == {"amount": "50000.00", "currency": "UAH"}
    assert legal["range"] == {
        "lower": {"amount": "50000.00", "currency": "UAH"},
        "upper": {"amount": "100000.00", "currency": "UAH"},
    }
    assert (legal["obligation"], legal["obligation_label"]) == ("report", "Прямий договір зі звітом про договір")
    assert (legal["disclosure"], legal["valid_from"], legal["valid_to"]) == ("mandatory", "2022-10-19", "2026-08-31")
    assert legal["legal_source"].endswith("№ 1178") and legal["legal_article"] == "п. 11"
    assert legal["value_to_threshold_ratio"] == 1.99
    assert data["legal_context_unavailable_reason"] is None
    assert fake.legal_calls[0][:2] == (date(2024, 3, 1), "goods")


async def test_card_when_existing_fields_requested_then_backward_compatible_fields_remain():
    # Arrange
    fake = FakeWatchlist([_row(1)], publication(), rule=legal_rule())

    # Act
    async with _client(fake, FakeTenders(_tender_row())) as client:
        data = (await client.get(f"/api/v1/tenders/{TENDER_1}")).json()["data"]

    # Assert
    assert {"threshold", "signals", "subject_signals", "coverage", "prozorro_url", "award_value"} <= set(data)


async def test_card_when_not_in_watchlist_then_level_null_and_rules_empty_but_legal_context_kept():
    # Arrange
    fake = FakeWatchlist(
        [], publication(), rule=legal_rule(), cards=[entry(level=None, i2_state="not_fired", fired_count=0)]
    )

    # Act
    async with _client(fake, FakeTenders(_tender_row())) as client:
        data = (await client.get(f"/api/v1/tenders/{TENDER_1}")).json()["data"]

    # Assert
    assert data["indicator_level"] is None and data["watchlist_rules"] == []
    assert data["legal_context"] is not None
    assert data["legal_context"]["value_to_threshold_ratio"] == 1.99


async def test_card_when_scored_and_outside_queue_then_prepared_rules_and_legal_ratio_remain():
    fake = FakeWatchlist([], publication(), rule=legal_rule(), cards=[entry()])
    async with _client(
        fake,
        FakeTenders(
            _tender_row(score_final=0.7, score_unavailable_reason=None, tail_count=1, tail_share=1 / 3, top_1pct=False)
        ),
    ) as client:
        response = await client.get(f"/api/v1/tenders/{TENDER_1}")
    data = response.json()["data"]
    assert response.status_code == 200
    assert data["indicator_level"] == 2 and [rule["code"] for rule in data["watchlist_rules"]] == ["I2"]
    assert data["legal_context"]["value_to_threshold_ratio"] == 1.99


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"currency": "USD"}, "лише до процедур у гривні"),
        ({"threshold_applied": None}, "Застосований поріг у джерелі не визначено"),
        ({"category": None}, "Категорію процедури не визначено"),
    ],
)
async def test_card_when_legal_rule_not_applicable_then_context_null_with_reason_and_no_lookup(overrides, reason):
    # Arrange
    fake = FakeWatchlist([_row(1)], publication(), rule=legal_rule())

    # Act
    async with _client(fake, FakeTenders(_tender_row(**overrides))) as client:
        response = await client.get(f"/api/v1/tenders/{TENDER_1}")

    # Assert
    data = response.json()["data"]
    assert response.status_code == 200
    assert data["legal_context"] is None and reason in data["legal_context_unavailable_reason"]
    assert fake.legal_calls == []
    assert data["indicator_level"] == 2


async def test_card_when_rule_missing_in_reference_then_context_null_with_reason_not_error():
    # Arrange
    fake = FakeWatchlist([], publication(), rule=None)

    # Act
    async with _client(fake, FakeTenders(_tender_row())) as client:
        response = await client.get(f"/api/v1/tenders/{TENDER_1}")

    # Assert
    data = response.json()["data"]
    assert response.status_code == 200
    assert data["legal_context"] is None and "не знайдено" in data["legal_context_unavailable_reason"]


async def test_card_when_watchlist_not_published_then_card_still_served_without_indicators():
    # Arrange
    fake = FakeWatchlist([], None)

    # Act
    async with _client(fake, FakeTenders(_tender_row())) as client:
        response = await client.get(f"/api/v1/tenders/{TENDER_1}")

    # Assert
    data = response.json()["data"]
    assert response.status_code == 200
    assert data["indicator_level"] is None and data["watchlist_rules"] == []
    assert data["legal_context"] is None and "не опубліковано" in data["legal_context_unavailable_reason"]
    assert fake.legal_calls == []


async def test_card_when_tender_missing_then_404_before_watchlist_read():
    # Act
    async with _client(FakeWatchlist([], publication()), FakeTenders(None)) as client:
        response = await client.get(f"/api/v1/tenders/{TENDER_1}")

    # Assert
    assert response.status_code == 404


def test_openapi_when_generated_then_watchlist_paths_parameters_and_models_documented_in_ukrainian():
    # Act
    schema = create_app(ApiSettings(_env_file=None)).openapi()
    operation = schema["paths"]["/api/v1/watchlist"]["get"]
    parameters = {item["name"]: item for item in operation["parameters"]}

    # Assert
    assert set(parameters) == {"dataset_id", "limit", "cursor", "rule", "level", "amount_band", "region", "cpv2"}
    assert "offset" not in parameters and "sort" not in parameters
    assert all(_CYRILLIC.search(parameters[name].get("description", "")) for name in ("rule", "level", "cpv2"))
    assert _CYRILLIC.search(operation["description"])
    assert "/api/v1/watchlist/summary" in schema["paths"]
    detail = schema["components"]["schemas"]["TenderDetail"]["properties"]
    assert {"indicator_level", "watchlist_rules", "legal_context", "legal_context_unavailable_reason"} <= set(detail)
    assert "subject_signals" in detail
    assert {"WatchlistItem", "WatchlistPage", "LegalContext", "WatchlistSummary"} <= set(
        schema["components"]["schemas"]
    )


def test_openapi_example_when_declared_then_validates_against_item_model():
    for example in WatchlistItem.model_json_schema(mode="serialization")["examples"]:
        item = WatchlistItem.model_validate(example)
        assert all(isinstance(rule, WatchlistRule) for rule in item.rules)


def test_unavailable_when_raised_then_503_with_stable_code():
    error = unavailable()
    assert isinstance(error, ApiError) and (error.status_code, error.code) == (503, "watchlist_unavailable")
