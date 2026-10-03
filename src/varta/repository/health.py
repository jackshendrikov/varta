from enum import StrEnum
from typing import Protocol

from psycopg import AsyncConnection, Error
from psycopg.errors import UndefinedTable
from psycopg_pool import AsyncConnectionPool, PoolClosed, PoolTimeout, TooManyRequests

type DatabasePool = AsyncConnectionPool[AsyncConnection[tuple[object, ...]]]


class ReadinessStatus(StrEnum):
    """Розрізняє доступність БД, сумісність схеми та публікацію даних."""

    READY = "ready"
    DATABASE_UNAVAILABLE = "database_unavailable"
    MIGRATIONS_PENDING = "migrations_pending"
    DATASET_UNAVAILABLE = "dataset_unavailable"


class ReadinessRepository(Protocol):
    """Перевіряє готовність сховища без запуску підготовки даних."""

    async def check(self) -> ReadinessStatus: ...


class PostgresReadinessRepository:
    """Звіряє міграції та єдину активну публікацію через керований пул."""

    def __init__(self, pool: DatabasePool, expected_heads: frozenset[str]) -> None:
        self._pool = pool
        self._expected_heads = expected_heads

    async def check(self) -> ReadinessStatus:
        missing = ReadinessStatus.MIGRATIONS_PENDING
        try:
            async with self._pool.connection() as connection:
                cursor = await connection.execute("SELECT version_num FROM alembic_version")
                heads = frozenset(row[0] for row in await cursor.fetchall())
                if not self._expected_heads or heads != self._expected_heads:
                    return ReadinessStatus.MIGRATIONS_PENDING

                missing = ReadinessStatus.DATASET_UNAVAILABLE
                cursor = await connection.execute("SELECT dataset_id FROM api_active_dataset LIMIT 2")
                datasets = await cursor.fetchall()
                if len(datasets) != 1 or not isinstance(datasets[0][0], str) or not datasets[0][0].strip():
                    return ReadinessStatus.DATASET_UNAVAILABLE
        except UndefinedTable:
            return missing
        except (Error, PoolClosed, PoolTimeout, TooManyRequests):
            return ReadinessStatus.DATABASE_UNAVAILABLE
        return ReadinessStatus.READY
