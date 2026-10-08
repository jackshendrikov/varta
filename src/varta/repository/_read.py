from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from decimal import Decimal

from psycopg import AsyncConnection, Error, sql
from psycopg.rows import dict_row
from psycopg_pool import PoolClosed, PoolTimeout, TooManyRequests

from varta.core.exceptions import ApiError
from varta.core.read_contract import IDENTIFIER_MAX_LENGTH
from varta.repository.health import DatabasePool
from varta.repository.models import CursorKey, DatasetSnapshot, ReadPage, ReadQuery, Record
from varta.repository.protocols import CursorCodec

type ReadConnection = AsyncConnection[tuple[object, ...]]


@asynccontextmanager
async def read_dataset(pool: DatabasePool) -> AsyncIterator[tuple[ReadConnection, DatasetSnapshot]]:
    """Закріплює активну публікацію в короткій транзакції лише для читання."""
    try:
        async with pool.connection() as connection, connection.transaction():
            await connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            async with connection.cursor(row_factory=dict_row) as cursor:
                await cursor.execute(
                    "SELECT p.dataset_id, p.manifest, p.model_artifact, p.category_vocabulary "
                    "FROM active_dataset a JOIN dataset_publication p USING (dataset_id) WHERE a.singleton"
                )
                row = await cursor.fetchone()
            if row is None:
                raise ApiError(503, "dataset_unavailable", "Набір даних ще не опубліковано")
            snapshot = DatasetSnapshot(
                row["dataset_id"], row["manifest"], row["model_artifact"], row["category_vocabulary"]
            )
            yield connection, snapshot
    except (Error, PoolClosed, PoolTimeout, TooManyRequests) as exc:
        raise ApiError(503, "database_unavailable", "Сховище тимчасово недоступне") from exc


async def fetch_records(
    connection: ReadConnection, statement: sql.SQL | sql.Composed, params: Sequence[object]
) -> list[Record]:
    """Читає рядки без ORM та зберігає десяткові значення рядками."""
    async with connection.cursor(row_factory=dict_row) as cursor:
        await cursor.execute(statement, params)
        return [
            {name: str(value) if isinstance(value, Decimal) else value for name, value in row.items()}
            for row in await cursor.fetchall()
        ]


def cursor_key(
    query: ReadQuery, snapshot: DatasetSnapshot, codec: CursorCodec, sort: str, size: int
) -> CursorKey | None:
    """Звіряє контекст і кількість компонентів ключа перед SQL-запитом."""
    if query.cursor is None:
        return None
    key = codec.decode(query.cursor, snapshot.dataset_id, sort, query.filters(), score_revision=snapshot.score_revision)
    if len(key) != size or any(value is not None and len(value) > IDENTIFIER_MAX_LENGTH for value in key):
        raise cursor_error()
    return key


def cursor_error() -> ApiError:
    """Відхиляє невідповідну позицію без розкриття її значень."""
    return ApiError(422, "invalid_cursor", "Курсор недійсний; почніть вибірку з першої сторінки")


def make_page(
    rows: list[Record],
    query: ReadQuery,
    snapshot: DatasetSnapshot,
    codec: CursorCodec,
    sort: str,
    key: Callable[[Record], CursorKey],
) -> ReadPage:
    """Визначає наступну сторінку за одним додатковим рядком."""
    items = rows[: query.limit]
    token = (
        codec.encode(snapshot.dataset_id, sort, query.filters(), key(items[-1]), score_revision=snapshot.score_revision)
        if len(rows) > query.limit
        else None
    )
    return ReadPage(items, token, snapshot.dataset_id)
