from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import ValidationError

from varta.api.settings import ApiSettings
from varta.core.config import DbSettings
from varta.core.exceptions import ConfigError
from varta.repository.health import DatabasePool


def create_pool(settings: ApiSettings) -> DatabasePool:
    """Створює закритий пул з обмеженими очікуванням і тривалістю запитів."""
    try:
        db = DbSettings()
    except ValidationError:
        raise ConfigError("Некоректна конфігурація підключення до БД") from None
    return AsyncConnectionPool(
        conninfo=make_conninfo(
            host=db.host,
            port=db.port,
            dbname=db.db,
            user=db.user,
            password=db.password.get_secret_value(),
            connect_timeout=settings.connect_timeout_s,
            application_name="varta-api",
            options=f"-c statement_timeout={settings.statement_timeout_ms}",
        ),
        min_size=settings.pool_min_size,
        max_size=settings.pool_max_size,
        timeout=settings.pool_timeout_s,
        max_waiting=settings.pool_max_waiting,
        open=False,
        kwargs={"autocommit": True},
        check=AsyncConnectionPool.check_connection,
    )
