import asyncio
from pathlib import Path

import pytest
from alembic.script import ScriptDirectory

from varta.api.database import create_pool
from varta.api.settings import ApiSettings
from varta.repository.health import PostgresReadinessRepository, ReadinessStatus

pytestmark = pytest.mark.integration


def test_readiness_when_real_postgres_changes_state_then_connections_reused_and_closed():
    scripts = Path(__file__).resolve().parents[2] / "alembic"
    heads = frozenset(ScriptDirectory(str(scripts)).get_heads())

    async def exercise():
        pool = create_pool(ApiSettings(_env_file=None, pool_min_size=0, pool_max_size=1))
        repository = PostgresReadinessRepository(pool, heads)
        await pool.open()
        try:
            async with pool.connection() as connection:
                await connection.execute("CREATE TEMP TABLE alembic_version (version_num text)")
            assert await repository.check() is ReadinessStatus.MIGRATIONS_PENDING

            async with pool.connection() as connection:
                for head in heads:
                    await connection.execute("INSERT INTO alembic_version VALUES (%s)", (head,))
                await connection.execute("CREATE TEMP VIEW api_active_dataset AS SELECT NULL::text AS dataset_id")
            assert await repository.check() is ReadinessStatus.DATASET_UNAVAILABLE

            async with pool.connection() as connection:
                await connection.execute(
                    "CREATE OR REPLACE TEMP VIEW api_active_dataset AS SELECT 'synthetic-test'::text AS dataset_id"
                )
            assert await repository.check() is ReadinessStatus.READY
            assert pool.get_stats()["pool_available"] == 1
        finally:
            await pool.close()
        assert pool.closed

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(exercise())
