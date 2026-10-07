import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from tests.integration.test_product_publication import publication_database as publication_database  # noqa: PLC0414
from varta.api.pagination import HmacCursorCodec
from varta.api.settings import ApiSettings
from varta.core.exceptions import ApiError
from varta.repository.review_repo import PostgresWorkspaceRepository
from varta.repository.workspace_models import (
    CaseData,
    CasePatch,
    ReviewData,
    SavedSearchData,
    SearchPatch,
    WorkspaceQuery,
)

pytestmark = pytest.mark.integration
PLAN_FIXTURE_ROWS = 1000
SNAPSHOT = {
    "tender_code": "UA-SYNTHETIC",
    "score": "0.500000000",
    "model_id": "synthetic-model",
    "model_artifact_sha256": "a" * 64,
    "artifact": {"tender": {"value": {"amount": "100.00"}, "items": [{"cpv": "09130"}]}, "explanation": None},
}
LEGACY_PAYLOAD = {
    "verdict": "insufficient_info",
    "reason": "Бракує протоколу розгляду",
    "category": "procedure",
    "evidence": [],
    "rubric_version": "rubric-v0",
    "supersedes_id": None,
    "expected_revision": 0,
}
LEGACY_REVIEW = ReviewData("insufficient_info", "Бракує протоколу розгляду", "procedure", (), "rubric-v0", None, 0)
# Канонічне тіло запиту, відбиток якого зберігає таблиця повторів.
LEGACY_BODY = (
    '{"category":"procedure","evidence":[],"expected_revision":0,"reason":"Бракує протоколу розгляду",'
    '"rubric_version":"rubric-v0","supersedes_id":null,"verdict":"insufficient_info"}'
)


@pytest.fixture
def exercise(publication_database):
    def run(scenario):
        async def main():
            async with AsyncConnectionPool(
                publication_database, kwargs={"autocommit": True}, min_size=0, max_size=4
            ) as pool:
                first, second = uuid4(), uuid4()
                async with pool.connection() as connection:
                    await connection.execute(
                        "INSERT INTO app_user (id,email) VALUES (%s,%s),(%s,%s)",
                        (first, "first@example.test", second, "second@example.test"),
                    )
                repository = PostgresWorkspaceRepository(pool, HmacCursorCodec(b"synthetic-cursor-key-32-bytes-long"))
                await scenario(repository, first, second, pool)

        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(main())

    return run


async def snapshot(connection, data):
    return SNAPSHOT


async def seed_legacy_review(pool, case, key):
    """Відтворює редакцію та відповідь повтору, збережені за попереднього словника рубрики."""
    frozen = case["evidence_snapshot"]
    identifier, created_at = uuid4(), datetime(2026, 9, 1, 9, tzinfo=UTC)
    content = {
        **LEGACY_PAYLOAD,
        "dataset_id": case["dataset_id"],
        "model_id": frozen["model_id"],
        "model_artifact_sha256": frozen["model_artifact_sha256"],
        "label_origin": "expert_review",
        "score_visible": True,
    }
    async with pool.connection() as connection, connection.transaction():
        cursor = await connection.execute(
            "UPDATE review_case SET revision=revision+1 WHERE id=%s RETURNING owner_id", (case["id"],)
        )
        (owner,) = await cursor.fetchone()
        response = {**content, "id": str(identifier), "author_id": str(owner), "created_at": created_at.isoformat()}
        await connection.execute(
            "INSERT INTO review_revision (id,case_id,author_id,content,created_at) VALUES (%s,%s,%s,%s,%s)",
            (identifier, case["id"], owner, Jsonb(content), created_at),
        )
        await connection.execute(
            "INSERT INTO workspace_idempotency (owner_id,operation,key,payload_hash,response) VALUES (%s,%s,%s,%s,%s)",
            (owner, f"reviews:create:{case['id']}", key, sha256(LEGACY_BODY.encode()).hexdigest(), Jsonb(response)),
        )
    return response


def test_searches_when_edited_then_owner_revision_and_keyset_enforced(exercise):
    async def scenario(repo, first, second, pool):
        saved = await repo.create_search(first, SavedSearchData("Пошук", {"population": "catalog"}))
        identifier = UUID(saved["id"])
        assert (await repo.list_searches(second, WorkspaceQuery())).items == []
        with pytest.raises(ApiError) as missing:
            await repo.update_search(second, identifier, SearchPatch(name="Чужий"), 0)
        assert missing.value.status_code == 404
        updated = await repo.update_search(first, identifier, SearchPatch(name="Змінений"), 0)
        assert updated["revision"] == 1 and updated["filters"] == saved["filters"]
        with pytest.raises(ApiError) as conflict:
            await repo.delete_search(first, identifier, 0)
        assert conflict.value.status_code == 409
        await repo.create_search(first, SavedSearchData("Другий", {}))
        page = await repo.list_searches(first, WorkspaceQuery(limit=1))
        assert page.next_cursor is not None
        following = await repo.list_searches(first, WorkspaceQuery(limit=1, cursor=page.next_cursor))
        assert following.items[0]["id"] != page.items[0]["id"]
        with pytest.raises(ApiError) as cursor:
            await repo.list_searches(second, WorkspaceQuery(cursor=page.next_cursor))
        assert cursor.value.status_code == 422
        await repo.delete_search(first, identifier, 1)

    exercise(scenario)


def test_cases_when_concurrent_replayed_then_one_record_and_original_response(exercise):
    async def scenario(repo, first, second, pool):
        calls = []

        async def provider(connection, data):
            calls.append(data)
            return SNAPSHOT

        data = CaseData("synthetic-tender", "synthetic-dataset")
        left, right = await asyncio.gather(
            repo.create_case(first, "same-key", data, provider), repo.create_case(first, "same-key", data, provider)
        )
        assert left == right and len(calls) == 1
        identifier = UUID(left["id"])
        await repo.update_case(first, identifier, CasePatch(status="in_progress", note="Нотатка"), 0)

        async def unavailable(connection, data):
            raise AssertionError("replay must not access the active publication")

        assert await repo.create_case(first, "same-key", data, unavailable) == left
        with pytest.raises(ApiError) as conflict:
            await repo.create_case(first, "same-key", replace(data, note="Інше"), unavailable)
        assert conflict.value.code == "idempotency_conflict"
        with pytest.raises(ApiError) as duplicate:
            await repo.create_case(first, "different-key", data, unavailable)
        assert duplicate.value.code == "case_exists"
        with pytest.raises(ApiError) as missing:
            await repo.get_case(second, identifier)
        assert missing.value.status_code == 404
        another = await repo.create_case(second, "same-key", data, provider)
        assert another["id"] != left["id"]
        assert len((await repo.list_cases(first, WorkspaceQuery(status="in_progress"))).items) == 1
        lookup = WorkspaceQuery(limit=1, tender_id="synthetic-tender", dataset_id="synthetic-dataset")
        assert [case["id"] for case in (await repo.list_cases(first, lookup)).items] == [left["id"]]
        assert [case["id"] for case in (await repo.list_cases(second, lookup)).items] == [another["id"]]
        other_dataset = lookup.model_copy(update={"dataset_id": "other-dataset"})
        assert (await repo.list_cases(first, other_dataset)).items == []

    exercise(scenario)


def test_cases_when_concurrently_changed_then_only_one_revision_succeeds(exercise):
    async def scenario(repo, first, second, pool):
        case = await repo.create_case(first, "case", CaseData("tender", "dataset"), snapshot)
        identifier = UUID(case["id"])
        results = await asyncio.gather(
            repo.update_case(first, identifier, CasePatch(note="A"), 0),
            repo.update_case(first, identifier, CasePatch(note="B"), 0),
            return_exceptions=True,
        )
        assert sum(isinstance(result, dict) for result in results) == 1
        errors = [result for result in results if isinstance(result, ApiError)]
        assert len(errors) == 1 and errors[0].code == "revision_conflict"
        assert (await repo.get_case(first, identifier))["revision"] == 1

    exercise(scenario)


def test_reviews_when_corrected_then_append_only_snapshot_and_latest_parent_required(exercise):
    async def scenario(repo, first, second, pool):
        case = await repo.create_case(first, "case", CaseData("tender", "dataset"), snapshot)
        identifier = UUID(case["id"])
        data = ReviewData(
            "risk_confirmed",
            "Обґрунтування",
            "procedure_splitting",
            ({"kind": "field", "reference": "/tender/value/amount"},),
            "varta-expert-review-v1",
            None,
            0,
        )
        review = await repo.create_review(first, identifier, "review", data)
        assert review["label_origin"] == "expert_review" and review["model_id"] == SNAPSHOT["model_id"]
        assert await repo.create_review(first, identifier, "review", data) == review
        revised = await repo.create_review(
            first, identifier, "revised", replace(data, supersedes_id=UUID(review["id"]), expected_revision=1)
        )
        assert revised["supersedes_id"] == review["id"]
        with pytest.raises(ApiError) as fork:
            await repo.create_review(
                first, identifier, "fork", replace(data, supersedes_id=UUID(review["id"]), expected_revision=2)
            )
        assert fork.value.code == "revision_conflict"
        reviews = await repo.list_reviews(first, identifier, WorkspaceQuery(limit=1))
        assert reviews.items[0]["id"] == revised["id"] and reviews.next_cursor is not None
        remaining = await repo.list_reviews(first, identifier, WorkspaceQuery(cursor=reviews.next_cursor))
        assert remaining.items[0] == review
        with pytest.raises(ApiError) as missing:
            await repo.list_reviews(second, identifier, WorkspaceQuery())
        assert missing.value.status_code == 404
        assert (await repo.get_case(first, identifier))["evidence_snapshot"] == SNAPSHOT

    exercise(scenario)


@pytest.mark.parametrize("reference", ["/tender/absent", "/tender/items/01/cpv", "/tender/items/2/cpv", "tender/value"])
def test_reviews_when_field_is_not_frozen_then_validation_rolls_back(reference, exercise):
    async def scenario(repo, first, second, pool):
        case = await repo.create_case(first, "case", CaseData("tender", "dataset"), snapshot)
        identifier = UUID(case["id"])
        invalid = ReviewData(
            "risk_confirmed",
            "Причина",
            "procedure_splitting",
            ({"kind": "field", "reference": reference},),
            "varta-expert-review-v1",
            None,
            0,
        )
        with pytest.raises(ApiError) as error:
            await repo.create_review(first, identifier, "retry", invalid)
        assert error.value.status_code == 422
        assert (await repo.get_case(first, identifier))["revision"] == 0
        assert (await repo.list_reviews(first, identifier, WorkspaceQuery())).items == []
        valid = replace(invalid, evidence=({"kind": "field", "reference": "/tender/items/0/cpv"},))
        assert (await repo.create_review(first, identifier, "retry", valid))["id"]

    exercise(scenario)


def test_reviews_when_legacy_vocabulary_replayed_then_stored_response_without_new_revision(exercise):
    async def scenario(repo, first, second, pool):
        case = await repo.create_case(first, "case", CaseData("tender", "dataset"), snapshot)
        identifier = UUID(case["id"])
        stored = await seed_legacy_review(pool, case, "legacy-review")

        replay = await repo.create_review(first, identifier, "legacy-review", LEGACY_REVIEW)

        assert replay == stored
        history = await repo.list_reviews(first, identifier, WorkspaceQuery())
        assert [item["id"] for item in history.items] == [stored["id"]]
        assert (await repo.get_case(first, identifier))["revision"] == 1

    exercise(scenario)


@pytest.mark.parametrize("change", [{"category": "procedure"}, {"rubric_version": "rubric-v0"}])
def test_reviews_when_new_write_outside_current_rubric_then_rejected_without_revision_or_replay(change, exercise):
    async def scenario(repo, first, second, pool):
        case = await repo.create_case(first, "case", CaseData("tender", "dataset"), snapshot)
        identifier = UUID(case["id"])
        valid = ReviewData("risk_not_confirmed", "Причина", "competition", (), "varta-expert-review-v1", None, 0)

        with pytest.raises(ApiError) as error:
            await repo.create_review(first, identifier, "retry", replace(valid, **change))

        assert (error.value.status_code, error.value.code) == (422, "validation_error")
        assert (await repo.get_case(first, identifier))["revision"] == 0
        assert (await repo.list_reviews(first, identifier, WorkspaceQuery())).items == []
        assert (await repo.create_review(first, identifier, "retry", valid))["category"] == "competition"

    exercise(scenario)


def test_workspace_queries_when_bounded_then_use_owner_indexes_and_snapshot_primary_key(exercise):
    async def scenario(repo, first, second, pool):
        case = await repo.create_case(first, "plan-case", CaseData("tender", "dataset"), snapshot)
        identifier = UUID(case["id"])
        async with pool.connection() as connection:
            await connection.execute(
                "INSERT INTO saved_search (id,owner_id,content) SELECT gen_random_uuid(),%s,'{}'::jsonb "
                "FROM generate_series(1,%s)",
                (first, PLAN_FIXTURE_ROWS),
            )
            await connection.execute(
                "INSERT INTO review_case (id,owner_id,tender_id,dataset_id,evidence_snapshot,status) "
                "SELECT gen_random_uuid(),%s,'tender-'||n,'dataset','{}'::jsonb,'in_progress' "
                "FROM generate_series(1,%s) n",
                (first, PLAN_FIXTURE_ROWS),
            )
            await connection.execute(
                "INSERT INTO review_revision (id,case_id,author_id,content) "
                "SELECT gen_random_uuid(),%s,%s,'{}'::jsonb FROM generate_series(1,%s)",
                (identifier, first, PLAN_FIXTURE_ROWS),
            )
            await connection.execute(
                "INSERT INTO fact_tender (dataset_id,tender_id,tender_code,year,regime_date,"
                "procurement_method_type,segment,enriched) "
                "VALUES ('dataset','tender','UA-SYNTHETIC',2024,'2024-01-01','reporting','A',false)"
            )
            await connection.execute(
                "INSERT INTO fact_tender (dataset_id,tender_id,tender_code,year,regime_date,"
                "procurement_method_type,segment,enriched) "
                "SELECT 'dataset','tender-'||n,'UA-SYNTHETIC-'||n,2024,'2024-01-01'::date,'reporting','A',false "
                "FROM generate_series(1,%s) n",
                (PLAN_FIXTURE_ROWS,),
            )
            for table in ("saved_search", "review_case", "review_revision", "fact_tender"):
                await connection.execute(f"ANALYZE {table}")
            queries = [
                (
                    "searches",
                    "SELECT * FROM saved_search WHERE owner_id=%s ORDER BY updated_at DESC,id DESC LIMIT %s",
                    (first, 2),
                    "ix_saved_search_owner_keyset",
                ),
                (
                    "cases",
                    "SELECT * FROM review_case WHERE owner_id=%s ORDER BY updated_at DESC,id DESC LIMIT %s",
                    (first, 2),
                    "ix_review_case_owner_keyset",
                ),
                (
                    "cases_status",
                    "SELECT * FROM review_case WHERE owner_id=%s AND status=%s "
                    "ORDER BY updated_at DESC,id DESC LIMIT %s",
                    (first, "saved", 2),
                    "ix_review_case_owner_status_keyset",
                ),
                (
                    "cases_lookup",
                    "SELECT * FROM review_case WHERE owner_id=%s AND tender_id=%s AND dataset_id=%s "
                    "ORDER BY updated_at DESC,id DESC LIMIT %s",
                    (first, "tender-1", "dataset", 2),
                    "uq_review_case_owner_tender_dataset",
                ),
                (
                    "reviews",
                    "SELECT * FROM review_revision WHERE author_id=%s AND case_id=%s "
                    "ORDER BY created_at DESC,id DESC LIMIT %s",
                    (first, identifier, 2),
                    "ix_review_revision_case_author_keyset",
                ),
                (
                    "snapshot_tender",
                    "SELECT * FROM fact_tender WHERE dataset_id=%s AND tender_id=%s",
                    ("dataset", "tender"),
                    "pk_fact_tender",
                ),
            ]

            def summarize(plan):
                nodes = []

                def walk(node):
                    nodes.append(
                        {
                            "type": node["Node Type"],
                            "index": node.get("Index Name"),
                            "actual_rows": node["Actual Rows"],
                            "loops": node["Actual Loops"],
                            "shared_hit_blocks": node.get("Shared Hit Blocks", 0),
                        }
                    )
                    for child in node.get("Plans", []):
                        walk(child)

                walk(plan["Plan"])
                return {"execution_ms": plan["Execution Time"], "planning_ms": plan["Planning Time"], "nodes": nodes}

            measurements = []
            for name, statement, params, expected_index in queries:
                natural = await (
                    await connection.execute("EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) " + statement, params)
                ).fetchone()
                await connection.execute("SET enable_seqscan=off")
                eligible = await (
                    await connection.execute("EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) " + statement, params)
                ).fetchone()
                await connection.execute("RESET enable_seqscan")
                measured, indexed = summarize(natural[0][0]), summarize(eligible[0][0])
                assert any(node["index"] == expected_index for node in indexed["nodes"]), (name, indexed["nodes"])
                assert measured["execution_ms"] < ApiSettings(_env_file=None).statement_timeout_ms
                measurements.append(
                    {"name": name, "sql_template": statement, "natural": measured, "index_eligibility": indexed}
                )
            path = Path("reports/metrics/api7_workspace_plans.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(
                path.write_text,
                json.dumps(
                    {
                        "fixture_rows_per_workspace_table": PLAN_FIXTURE_ROWS,
                        "diagnostic_only_not_p95": True,
                        "measurements": measurements,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    exercise(scenario)
