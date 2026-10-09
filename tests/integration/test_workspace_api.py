import asyncio
from secrets import token_urlsafe
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from psycopg_pool import AsyncConnectionPool
from pydantic import SecretStr

from tests.integration.test_auth import MailSink, headers, login
from tests.integration.test_data_api import data_database as data_database  # noqa: PLC0414
from tests.integration.test_product_publication import product_bundle as product_bundle  # noqa: PLC0414
from tests.integration.test_product_publication import publication_database as publication_database  # noqa: PLC0414
from tests.integration.test_workspace_repository import LEGACY_PAYLOAD, seed_legacy_review
from varta.api.app import create_app
from varta.api.settings import ApiSettings
from varta.core.config import AuthSettings

pytestmark = pytest.mark.integration
ORIGIN = "https://varta.test"
TENDER = f"{1:032x}"


@pytest.fixture
def workspace_api(data_database):
    def run(scenario):
        async def main():
            settings = AuthSettings(
                _env_file=None,
                secret=SecretStr(token_urlsafe()),
                origin=ORIGIN,
                smtp_security="starttls",
                allowed_emails=["one@example.test", "two@example.test"],
            )
            app = create_app(
                ApiSettings(_env_file=None, cursor_secret=SecretStr(token_urlsafe())), auth_settings=settings
            )
            sink = MailSink()
            app.state.otp_mailer = sink
            async with AsyncConnectionPool(data_database, kwargs={"autocommit": True}, min_size=0, max_size=4) as pool:
                app.state.pool = pool
                async with (
                    AsyncClient(transport=ASGITransport(app=app), base_url=ORIGIN) as first,
                    AsyncClient(transport=ASGITransport(app=app), base_url=ORIGIN) as second,
                ):
                    await login(first, sink)
                    await login(second, sink, "two@example.test")
                    meta = await first.get("/api/v1/meta/dataset")
                    assert meta.status_code == 200
                    await scenario(first, second, pool, meta.json()["meta"]["dataset_id"])

        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(main())

    return run


async def create_case(client, dataset, key="synthetic-case-key", tender=TENDER):
    protection = await headers(client)
    response = await client.post(
        "/api/v1/cases",
        json={"tender_id": tender, "dataset_id": dataset},
        headers={**protection, "Idempotency-Key": key},
    )
    assert response.status_code == 201, response.json().get("code")
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def review_payload(**changes):
    return {
        "verdict": "risk_confirmed",
        "reason": "Синтетичне обґрунтування",
        "category": "competition",
        "evidence": [{"kind": "field", "reference": "/tender/tender_value/amount", "description": "Сума"}],
        "rubric_version": "varta-expert-review-v1",
        "supersedes_id": None,
        "expected_revision": 0,
        **changes,
    }


def test_case_deletion_removes_history_checks_owner_revision_and_csrf(workspace_api):
    async def scenario(first, second, pool, dataset):
        case = await create_case(first, dataset)
        path = f"/api/v1/cases/{case['id']}"
        protection = await headers(first)
        first_review = await first.post(
            path + "/reviews", json=review_payload(), headers={**protection, "Idempotency-Key": "delete-review-1"}
        )
        assert first_review.status_code == 201
        correction = await first.post(
            path + "/reviews",
            json=review_payload(supersedes_id=first_review.json()["id"], expected_revision=1),
            headers={**protection, "Idempotency-Key": "delete-review-2"},
        )
        assert correction.status_code == 201
        assert (await first.delete(path, headers={"If-Match": '"2"'})).status_code == 403
        assert (await first.delete(path, headers={**protection, "If-Match": '"0"'})).status_code == 409
        assert (await second.delete(path, headers={**await headers(second), "If-Match": '"2"'})).status_code == 404
        assert (await first.delete(path, headers={**protection, "If-Match": '"2"'})).status_code == 204
        assert (await first.get(path)).status_code == 404
        assert (await first.get(path + "/reviews")).status_code == 404
        async with pool.connection() as connection:
            cursor = await connection.execute("SELECT count(*) FROM review_revision WHERE case_id=%s", (case["id"],))
            assert await cursor.fetchone() == (0,)
        # Deleting the stored replay allows a fresh case for the same procedure.
        recreated = await create_case(first, dataset)
        assert recreated["id"] != case["id"]

    workspace_api(scenario)


def test_workspace_when_two_real_sessions_then_owner_isolation_and_csrf_enforced(workspace_api):
    async def scenario(first, second, pool, dataset):
        case = await create_case(first, dataset)
        other = await create_case(second, dataset)
        assert case["id"] != other["id"]
        protection = await headers(second)
        for path in (f"/cases/{case['id']}", f"/cases/{case['id']}/reviews"):
            assert (await second.get("/api/v1" + path)).status_code == 404
        assert (
            await second.patch(
                f"/api/v1/cases/{case['id']}", json={"note": "Чужий", "expected_revision": 0}, headers=protection
            )
        ).status_code == 404
        response = await second.post(
            f"/api/v1/cases/{case['id']}/reviews",
            json=review_payload(),
            headers={**protection, "Idempotency-Key": "foreign-review"},
        )
        assert response.status_code == 404
        own_review = await second.post(
            f"/api/v1/cases/{other['id']}/reviews",
            json=review_payload(),
            headers={**protection, "Idempotency-Key": "own-second-review"},
        )
        assert own_review.status_code == 201
        assert (await first.get(f"/api/v1/cases/{case['id']}/reviews")).json()["items"] == []
        assert (
            await first.patch(f"/api/v1/cases/{case['id']}", json={"note": "Текст", "expected_revision": 0})
        ).status_code == 403
        assert [c["id"] for c in (await second.get("/api/v1/cases")).json()["items"]] == [other["id"]]
        async with AsyncClient(transport=first._transport, base_url=ORIGIN) as anonymous:
            for path in ("/cases", "/saved-searches", f"/cases/{case['id']}/reviews"):
                assert (await anonymous.get("/api/v1" + path)).status_code == 401

    workspace_api(scenario)


def test_cases_when_replayed_and_edited_then_snapshot_and_revision_are_stable(workspace_api):
    async def scenario(first, second, pool, dataset):
        case = await create_case(first, dataset)
        assert case == await create_case(first, dataset)
        frozen = case["evidence_snapshot"]
        assert frozen["tender_code"] == frozen["artifact"]["tender"]["code"]
        assert frozen["score"] == frozen["artifact"]["explanation"]["explanation"]["score"]
        protection = await headers(first)
        response = await first.patch(
            f"/api/v1/cases/{case['id']}",
            json={"note": "<script>synthetic</script>", "status": "in_progress", "expected_revision": 0},
            headers=protection,
        )
        assert response.status_code == 200
        assert response.json()["note"] == "<script>synthetic</script>"
        assert response.json()["evidence_snapshot"] == frozen
        assert response.headers["content-type"].startswith("application/json")
        assert response.json()["revision"] == 1
        assert (
            await first.patch(
                f"/api/v1/cases/{case['id']}", json={"note": "Конфлікт", "expected_revision": 0}, headers=protection
            )
        ).status_code == 409
        changed = await first.post(
            "/api/v1/cases",
            json={"tender_id": f"{2:032x}", "dataset_id": dataset},
            headers={**protection, "Idempotency-Key": "synthetic-case-key"},
        )
        assert changed.status_code == 409 and changed.json()["code"] == "idempotency_conflict"
        async with pool.connection() as connection:
            await connection.execute("DELETE FROM active_dataset")
        assert await create_case(first, dataset) == case
        stored = await first.get(f"/api/v1/cases/{case['id']}")
        assert stored.status_code == 200 and stored.json()["evidence_snapshot"] == frozen
        assert (await first.get("/api/v1/cases")).status_code == 200
        reviewed = await first.post(
            f"/api/v1/cases/{case['id']}/reviews",
            json=review_payload(expected_revision=1),
            headers={**protection, "Idempotency-Key": "historical-review"},
        )
        assert reviewed.status_code == 201
        assert reviewed.json()["model_artifact_sha256"] == frozen["model_artifact_sha256"]

    workspace_api(scenario)


def test_reviews_when_replayed_corrected_or_concurrent_then_append_only_and_conflicts_explicit(workspace_api):
    async def scenario(first, second, pool, dataset):
        case = await create_case(first, dataset)
        path = f"/api/v1/cases/{case['id']}/reviews"
        protection = {**await headers(first), "Idempotency-Key": "first-review"}
        original = await first.post(path, json=review_payload(), headers=protection)
        assert original.status_code == 201
        assert (await first.post(path, json=review_payload(), headers=protection)).json() == original.json()
        assert original.json()["label_origin"] == "expert_review" and original.json()["score_visible"] is True
        changed = await first.post(path, json=review_payload(reason="Інший текст"), headers=protection)
        assert changed.status_code == 409 and changed.json()["code"] == "idempotency_conflict"
        revision = original.json()["id"]
        payload = review_payload(verdict="risk_not_confirmed", expected_revision=1, supersedes_id=revision)
        responses = await asyncio.gather(
            *[
                first.post(path, json=payload, headers={**protection, "Idempotency-Key": f"correction-{i}"})
                for i in range(2)
            ]
        )
        assert sorted(response.status_code for response in responses) == [201, 409]
        history = await first.get(path, params={"limit": 1})
        assert history.status_code == 200 and history.json()["has_more"]
        page = await first.get(path, params={"limit": 1, "cursor": history.json()["next_cursor"]})
        assert page.json()["items"] == [original.json()]
        assert (await first.delete(path + "/" + revision, headers=protection)).status_code in {404, 405}
        bad_field = review_payload(
            expected_revision=2,
            supersedes_id=history.json()["items"][0]["id"],
            evidence=[{"kind": "field", "reference": "/tender/nonexistent", "description": "Неіснуюче"}],
        )
        assert (
            await first.post(path, json=bad_field, headers={**protection, "Idempotency-Key": "bad-field"})
        ).status_code == 422

    workspace_api(scenario)


def test_saved_searches_when_crud_then_filter_validation_owner_and_if_match_enforced(workspace_api):
    async def scenario(first, second, pool, dataset):
        protection = await headers(first)
        saved = await first.post(
            "/api/v1/saved-searches", json={"name": "Пошук", "filters": {"population": "catalog"}}, headers=protection
        )
        assert saved.status_code == 201
        identifier = saved.json()["id"]
        assert (await second.get("/api/v1/saved-searches")).json()["items"] == []
        assert (
            await second.patch(
                f"/api/v1/saved-searches/{identifier}",
                json={"name": "Чужий", "expected_revision": 0},
                headers=await headers(second),
            )
        ).status_code == 404
        updated = await first.patch(
            f"/api/v1/saved-searches/{identifier}",
            json={"name": "Оновлений", "expected_revision": 0},
            headers=protection,
        )
        assert updated.status_code == 200 and updated.json()["revision"] == 1
        assert updated.json()["filters"] == saved.json()["filters"]
        oversized = await first.delete(
            f"/api/v1/saved-searches/{identifier}", headers={**protection, "If-Match": '"' + "9" * 5000 + '"'}
        )
        assert oversized.status_code == 422
        assert (await first.get("/api/v1/cases?limit=1&limit=2")).status_code == 422
        for filters in ({"cursor": "secret"}, {"note": "secret"}, {"score_min": "NaN"}, {"unknown": "x"}):
            assert (
                await first.post(
                    "/api/v1/saved-searches", json={"name": "Невалідний", "filters": filters}, headers=protection
                )
            ).status_code == 422
        assert (
            await first.delete(f"/api/v1/saved-searches/{identifier}", headers={**protection, "If-Match": '"0"'})
        ).status_code == 409
        assert (
            await first.delete(f"/api/v1/saved-searches/{identifier}", headers={**protection, "If-Match": '"1"'})
        ).status_code == 204
        assert (await first.get("/api/v1/saved-searches")).json()["items"] == []

    workspace_api(scenario)


def test_case_when_dataset_or_owner_input_invalid_then_no_resource_is_created(workspace_api):
    async def scenario(first, second, pool, dataset):
        protection = {**await headers(first), "Idempotency-Key": "validation-case"}
        for payload, status in [
            ({"tender_id": TENDER, "dataset_id": "other-dataset"}, 409),
            ({"tender_id": "missing", "dataset_id": dataset}, 404),
            ({"tender_id": TENDER, "dataset_id": dataset, "owner_id": str(uuid4())}, 422),
        ]:
            response = await first.post("/api/v1/cases", json=payload, headers=protection)
            assert response.status_code == status
        assert (await first.get("/api/v1/cases")).json()["items"] == []
        assert (await create_case(first, dataset, "validation-case"))["tender_id"] == TENDER

    workspace_api(scenario)


def test_cases_when_looked_up_by_tender_and_dataset_then_only_own_case_and_cursor_bound(workspace_api):
    async def scenario(first, second, pool, dataset):
        case = await create_case(first, dataset)
        await create_case(first, dataset, "second-case-key", f"{2:032x}")
        lookup = {"tender_id": TENDER, "dataset_id": dataset}

        found = await first.get("/api/v1/cases", params={**lookup, "limit": 1})
        foreign = await second.get("/api/v1/cases", params=lookup)
        partial = [await first.get("/api/v1/cases", params={key: value}) for key, value in lookup.items()]
        unfiltered = await first.get("/api/v1/cases", params={"limit": 1})
        replayed = await first.get(
            "/api/v1/cases", params={**lookup, "limit": 1, "cursor": unfiltered.json()["next_cursor"]}
        )

        assert found.status_code == 200 and found.headers["cache-control"] == "no-store"
        assert found.json() == {"items": [case], "next_cursor": None, "has_more": False}
        assert foreign.status_code == 200 and foreign.json() == {"items": [], "next_cursor": None, "has_more": False}
        assert [(response.status_code, response.json()["code"]) for response in partial] == [
            (422, "validation_error"),
            (422, "validation_error"),
        ]
        assert unfiltered.json()["has_more"] is True
        assert (replayed.status_code, replayed.json()["code"]) == (422, "invalid_cursor")

    workspace_api(scenario)


def test_rubric_when_session_then_vocabulary_returned_and_anonymous_rejected(workspace_api):
    async def scenario(first, second, pool, dataset):
        response = await first.get("/api/v1/reviews/rubric")
        async with AsyncClient(transport=first._transport, base_url=ORIGIN) as anonymous:
            rejected = await anonymous.get("/api/v1/reviews/rubric")

        body = response.json()
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert body["version"] == "varta-expert-review-v1"
        assert [item["code"] for item in body["categories"]] == [
            "competition",
            "procedure_splitting",
            "supplier_concentration",
            "other",
        ]
        assert [item["code"] for item in body["verdicts"]] == [
            "risk_confirmed",
            "risk_not_confirmed",
            "insufficient_info",
        ]
        assert (rejected.status_code, rejected.json()["code"]) == (401, "session_required")

    workspace_api(scenario)


def test_review_when_vocabulary_outside_rubric_then_rejected_without_revision_or_replay_record(workspace_api):
    async def scenario(first, second, pool, dataset):
        case = await create_case(first, dataset)
        path = f"/api/v1/cases/{case['id']}/reviews"
        protection = {**await headers(first), "Idempotency-Key": "outside-rubric"}

        rejected = [
            await first.post(path, json=review_payload(**change), headers=protection)
            for change in ({"category": "risk"}, {"rubric_version": "rubric-v0"})
        ]
        accepted = await first.post(path, json=review_payload(), headers=protection)

        assert [(response.status_code, response.json()["code"]) for response in rejected] == [
            (422, "validation_error"),
            (422, "validation_error"),
        ]
        assert accepted.status_code == 201
        assert [item["id"] for item in (await first.get(path)).json()["items"]] == [accepted.json()["id"]]
        assert (await first.get(f"/api/v1/cases/{case['id']}")).json()["revision"] == 1

    workspace_api(scenario)


def test_review_when_legacy_vocabulary_replayed_then_stored_response_returned(workspace_api):
    async def scenario(first, second, pool, dataset):
        case = await create_case(first, dataset)
        path = f"/api/v1/cases/{case['id']}/reviews"
        stored = await seed_legacy_review(pool, case, "legacy-review")
        protection = {**await headers(first), "Idempotency-Key": "legacy-review"}

        replay = await first.post(path, json=review_payload(**LEGACY_PAYLOAD), headers=protection)

        assert replay.status_code == 201
        assert (replay.json()["id"], replay.json()["category"], replay.json()["rubric_version"]) == (
            stored["id"],
            "procedure",
            "rubric-v0",
        )
        assert (await first.get(path)).json()["items"] == [replay.json()]
        assert (await first.get(f"/api/v1/cases/{case['id']}")).json()["revision"] == 1

    workspace_api(scenario)
