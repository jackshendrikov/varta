import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from typing import Final, Protocol
from uuid import UUID, uuid4

from psycopg import Error, sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import PoolClosed, PoolTimeout, TooManyRequests

from varta.core.exceptions import ApiError
from varta.core.workspace_contract import REVIEW_CATEGORY_LABELS, RUBRIC_VERSION, WORKSPACE_CURSOR_NAMESPACE
from varta.repository._read import ReadConnection, cursor_error, fetch_records
from varta.repository.health import DatabasePool
from varta.repository.models import ReadPage, Record
from varta.repository.protocols import CursorCodec
from varta.repository.workspace_models import (
    CaseData,
    CasePatch,
    ReviewData,
    SavedSearchData,
    SearchPatch,
    SnapshotProvider,
    WorkspaceQuery,
)

_CURSOR_FIELDS: Final = 2


class WorkspaceRepository(Protocol):
    """Визначає атомарні операції над приватними ресурсами власника."""

    async def list_searches(self, owner: UUID, query: WorkspaceQuery) -> ReadPage: ...
    async def create_search(self, owner: UUID, data: SavedSearchData) -> Record: ...
    async def update_search(self, owner: UUID, identifier: UUID, data: SearchPatch, revision: int) -> Record: ...
    async def delete_search(self, owner: UUID, identifier: UUID, revision: int) -> None: ...
    async def list_cases(self, owner: UUID, query: WorkspaceQuery) -> ReadPage: ...
    async def get_case(self, owner: UUID, identifier: UUID) -> Record: ...
    async def create_case(self, owner: UUID, key: str, data: CaseData, provider: SnapshotProvider) -> Record: ...
    async def update_case(self, owner: UUID, identifier: UUID, data: CasePatch, revision: int) -> Record: ...
    async def delete_case(self, owner: UUID, identifier: UUID, revision: int) -> None: ...
    async def list_reviews(self, owner: UUID, identifier: UUID, query: WorkspaceQuery) -> ReadPage: ...
    async def create_review(self, owner: UUID, identifier: UUID, key: str, data: ReviewData) -> Record: ...


def _missing() -> ApiError:
    return ApiError(404, "resource_not_found", "Приватний ресурс не знайдено")


def _conflict() -> ApiError:
    return ApiError(409, "revision_conflict", "Запис уже змінено; оновіть його перед збереженням")


def _record(row: Record) -> Record:
    content = row.pop("content", {})
    assert isinstance(content, dict)
    return {
        **content,
        **{
            key: value.isoformat() if isinstance(value, datetime) else str(value) if isinstance(value, UUID) else value
            for key, value in row.items()
            if key not in {"owner_id", "case_id"}
        },
    }


def _validate_vocabulary(data: ReviewData) -> None:
    if data.rubric_version != RUBRIC_VERSION or data.category not in REVIEW_CATEGORY_LABELS:
        raise ApiError(422, "validation_error", "Категорія чи версія рубрики не відповідає чинному словнику висновку")


def _validate_field_references(data: ReviewData, snapshot: Record) -> None:
    for evidence in data.evidence:
        if evidence.get("kind") != "field":
            continue
        reference = evidence.get("reference")
        valid = isinstance(reference, str) and reference.startswith("/")
        value: object = snapshot.get("artifact")
        if valid:
            assert isinstance(reference, str)
            for raw in reference[1:].split("/"):
                segment = raw.replace("~1", "/").replace("~0", "~")
                if isinstance(value, dict) and segment in value:
                    value = value[segment]
                elif isinstance(value, list) and segment.isascii() and segment.isdigit():
                    index = int(segment)
                    if str(index) != segment or index >= len(value):
                        valid = False
                        break
                    value = value[index]
                else:
                    valid = False
                    break
        if not valid:
            raise ApiError(422, "validation_error", "Поле доказу відсутнє у збережених даних процедури")


class PostgresWorkspaceRepository:
    """Ізолює власників і координує конкурентні записи в спільному пулі."""

    def __init__(self, pool: DatabasePool, codec: CursorCodec) -> None:
        self._pool = pool
        self._codec = codec

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[ReadConnection]:
        try:
            async with self._pool.connection() as connection, connection.transaction():
                yield connection
        except (Error, PoolClosed, PoolTimeout, TooManyRequests) as exc:
            raise ApiError(503, "database_unavailable", "Сховище тимчасово недоступне") from exc

    async def _one(self, connection: ReadConnection, statement: str, params: tuple[object, ...]) -> Record | None:
        async with connection.cursor(row_factory=dict_row) as cursor:
            await cursor.execute(statement, params)
            row = await cursor.fetchone()
        return _record(row) if row is not None else None

    async def _owned(
        self, connection: ReadConnection, table: str, owner: UUID, identifier: UUID, *, lock: bool = False
    ) -> Record:
        statement = sql.SQL("SELECT * FROM {} WHERE owner_id=%s AND id=%s").format(sql.Identifier(table))
        if lock:
            statement += sql.SQL(" FOR UPDATE")
        rows = await fetch_records(connection, statement, (owner, identifier))
        if not rows:
            raise _missing()
        return _record(rows[0])

    async def _page(
        self, connection: ReadConnection, table: str, owner: UUID, query: WorkspaceQuery, case: UUID | None = None
    ) -> ReadPage:
        date_column = "created_at" if case is not None else "updated_at"
        filters = {**query.filters(), "owner_id": str(owner), "case_id": str(case) if case is not None else None}
        sort = f"{table}:recent"
        clauses: list[sql.SQL | sql.Composed] = [sql.SQL("author_id=%s" if case is not None else "owner_id=%s")]
        params: list[object] = [owner]
        if case is not None:
            clauses.append(sql.SQL("case_id=%s"))
            params.append(case)
        if table == "review_case" and query.status is not None:
            clauses.append(sql.SQL("status=%s"))
            params.append(query.status)
        if table == "review_case" and query.tender_id is not None and query.dataset_id is not None:
            clauses.append(sql.SQL("tender_id=%s AND dataset_id=%s"))
            params.extend((query.tender_id, query.dataset_id))
        if query.cursor is not None:
            key = self._codec.decode(query.cursor, WORKSPACE_CURSOR_NAMESPACE, sort, filters)
            try:
                if len(key) != _CURSOR_FIELDS or key[0] is None or key[1] is None:
                    raise ValueError
                timestamp, identifier = datetime.fromisoformat(key[0]), UUID(key[1])
                if timestamp.tzinfo is None:
                    raise ValueError
            except ValueError:
                raise cursor_error() from None
            clauses.append(sql.SQL("({},id)<(%s,%s)").format(sql.Identifier(date_column)))
            params.extend((timestamp, identifier))
        params.append(query.limit + 1)
        statement = sql.SQL("SELECT * FROM {} WHERE {} ORDER BY {} DESC,id DESC LIMIT %s").format(
            sql.Identifier(table), sql.SQL(" AND ").join(clauses), sql.Identifier(date_column)
        )
        rows = [_record(row) for row in await fetch_records(connection, statement, params)]
        items = rows[: query.limit]
        cursor = None
        if len(rows) > query.limit:
            last = items[-1]
            cursor = self._codec.encode(
                WORKSPACE_CURSOR_NAMESPACE, sort, filters, (str(last[date_column]), str(last["id"]))
            )
        return ReadPage(items, cursor, WORKSPACE_CURSOR_NAMESPACE)

    async def list_searches(self, owner: UUID, query: WorkspaceQuery) -> ReadPage:
        async with self._transaction() as connection:
            return await self._page(connection, "saved_search", owner, query)

    async def create_search(self, owner: UUID, data: SavedSearchData) -> Record:
        async with self._transaction() as connection:
            row = await self._one(
                connection,
                "INSERT INTO saved_search (id,owner_id,content) VALUES (%s,%s,%s) RETURNING *",
                (uuid4(), owner, Jsonb(asdict(data))),
            )
            assert row is not None
            return row

    async def update_search(self, owner: UUID, identifier: UUID, data: SearchPatch, revision: int) -> Record:
        async with self._transaction() as connection:
            current = await self._owned(connection, "saved_search", owner, identifier, lock=True)
            if current["revision"] != revision:
                raise _conflict()
            content = {
                "name": data.name if data.name is not None else current["name"],
                "filters": data.filters if data.filters is not None else current["filters"],
            }
            row = await self._one(
                connection,
                "UPDATE saved_search SET content=%s,revision=revision+1,updated_at=clock_timestamp() "
                "WHERE owner_id=%s AND id=%s RETURNING *",
                (Jsonb(content), owner, identifier),
            )
            assert row is not None
            return row

    async def delete_search(self, owner: UUID, identifier: UUID, revision: int) -> None:
        async with self._transaction() as connection:
            current = await self._owned(connection, "saved_search", owner, identifier, lock=True)
            if current["revision"] != revision:
                raise _conflict()
            await connection.execute("DELETE FROM saved_search WHERE owner_id=%s AND id=%s", (owner, identifier))

    async def list_cases(self, owner: UUID, query: WorkspaceQuery) -> ReadPage:
        async with self._transaction() as connection:
            return await self._page(connection, "review_case", owner, query)

    async def get_case(self, owner: UUID, identifier: UUID) -> Record:
        async with self._transaction() as connection:
            return await self._owned(connection, "review_case", owner, identifier)

    async def _replay(
        self, connection: ReadConnection, owner: UUID, operation: str, key: str, payload: Record
    ) -> Record | None:
        body = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str
        ).encode()
        digest = hashlib.sha256(body).hexdigest()
        await connection.execute(
            "INSERT INTO workspace_idempotency (owner_id,operation,key,payload_hash) VALUES (%s,%s,%s,%s) "
            "ON CONFLICT DO NOTHING",
            (owner, operation, key, digest),
        )
        row = await self._one(
            connection,
            "SELECT payload_hash,response FROM workspace_idempotency WHERE owner_id=%s AND operation=%s AND key=%s "
            "FOR UPDATE",
            (owner, operation, key),
        )
        assert row is not None
        if row["payload_hash"] != digest:
            raise ApiError(409, "idempotency_conflict", "Ключ повтору вже використано для іншого запиту")
        response = row["response"]
        assert response is None or isinstance(response, dict)
        return response

    async def _remember(
        self, connection: ReadConnection, owner: UUID, operation: str, key: str, response: Record
    ) -> None:
        await connection.execute(
            "UPDATE workspace_idempotency SET response=%s WHERE owner_id=%s AND operation=%s AND key=%s",
            (Jsonb(response), owner, operation, key),
        )

    async def create_case(self, owner: UUID, key: str, data: CaseData, provider: SnapshotProvider) -> Record:
        operation = "cases:create"
        async with self._transaction() as connection:
            replay = await self._replay(connection, owner, operation, key, asdict(data))
            if replay is not None:
                return replay
            existing = await self._one(
                connection,
                "SELECT * FROM review_case WHERE owner_id=%s AND tender_id=%s AND dataset_id=%s",
                (owner, data.tender_id, data.dataset_id),
            )
            if existing is not None:
                raise ApiError(409, "case_exists", "Цю процедуру вже додано до ваших перевірок")
            snapshot = await provider(connection, data)
            row = await self._one(
                connection,
                "INSERT INTO review_case (id,owner_id,tender_id,dataset_id,status,note,evidence_snapshot) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (owner_id,tender_id,dataset_id) DO NOTHING RETURNING *",
                (uuid4(), owner, data.tender_id, data.dataset_id, data.status, data.note, Jsonb(snapshot)),
            )
            if row is None:
                raise ApiError(409, "case_exists", "Цю процедуру вже додано до ваших перевірок")
            await self._remember(connection, owner, operation, key, row)
            return row

    async def update_case(self, owner: UUID, identifier: UUID, data: CasePatch, revision: int) -> Record:
        async with self._transaction() as connection:
            current = await self._owned(connection, "review_case", owner, identifier, lock=True)
            if current["revision"] != revision:
                raise _conflict()
            row = await self._one(
                connection,
                "UPDATE review_case SET status=COALESCE(%s,status),note=COALESCE(%s,note),"
                "revision=revision+1,updated_at=clock_timestamp() WHERE owner_id=%s AND id=%s RETURNING *",
                (data.status, data.note, owner, identifier),
            )
            assert row is not None
            return row

    async def delete_case(self, owner: UUID, identifier: UUID, revision: int) -> None:
        async with self._transaction() as connection:
            current = await self._owned(connection, "review_case", owner, identifier, lock=True)
            if current["revision"] != revision:
                raise _conflict()
            # Remove replayed private snapshots together with the case and its revision history.
            await connection.execute(
                "DELETE FROM workspace_idempotency WHERE owner_id=%s AND "
                "(operation=%s OR (operation='cases:create' AND response->>'id'=%s))",
                (owner, f"reviews:create:{identifier}", str(identifier)),
            )
            await connection.execute("DELETE FROM review_case WHERE owner_id=%s AND id=%s", (owner, identifier))

    async def list_reviews(self, owner: UUID, identifier: UUID, query: WorkspaceQuery) -> ReadPage:
        async with self._transaction() as connection:
            await self._owned(connection, "review_case", owner, identifier)
            return await self._page(connection, "review_revision", owner, query, identifier)

    async def create_review(self, owner: UUID, identifier: UUID, key: str, data: ReviewData) -> Record:
        operation = f"reviews:create:{identifier}"
        async with self._transaction() as connection:
            replay = await self._replay(connection, owner, operation, key, asdict(data))
            if replay is not None:
                return replay
            # Чинний словник обмежує лише нові редакції; збережена відповідь повтору лишається незмінною.
            _validate_vocabulary(data)
            case = await self._owned(connection, "review_case", owner, identifier, lock=True)
            if case["revision"] != data.expected_revision:
                raise _conflict()
            latest = await self._one(
                connection,
                "SELECT id FROM review_revision WHERE case_id=%s AND author_id=%s "
                "ORDER BY created_at DESC,id DESC LIMIT 1",
                (identifier, owner),
            )
            latest_id = UUID(str(latest["id"])) if latest is not None else None
            if data.supersedes_id != latest_id:
                raise ApiError(409, "revision_conflict", "Висновок уже має іншу актуальну редакцію")
            snapshot = case["evidence_snapshot"]
            assert isinstance(snapshot, dict)
            _validate_field_references(data, snapshot)
            content = {
                **asdict(data),
                "supersedes_id": str(data.supersedes_id) if data.supersedes_id is not None else None,
                "dataset_id": case["dataset_id"],
                "model_id": snapshot["model_id"],
                "model_artifact_sha256": snapshot["model_artifact_sha256"],
                "label_origin": "expert_review",
                "score_visible": True,
            }
            row = await self._one(
                connection,
                "INSERT INTO review_revision (id,case_id,author_id,supersedes_id,content) "
                "VALUES (%s,%s,%s,%s,%s) RETURNING *",
                (uuid4(), identifier, owner, data.supersedes_id, Jsonb(content)),
            )
            assert row is not None
            await connection.execute(
                "UPDATE review_case SET revision=revision+1,updated_at=clock_timestamp() WHERE owner_id=%s AND id=%s",
                (owner, identifier),
            )
            await self._remember(connection, owner, operation, key, row)
            return row
