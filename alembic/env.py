import os
from logging.config import fileConfig
from typing import Any

from alembic import context
from sqlalchemy import create_engine, pool

from varta.core.config import DbSettings
from varta.db import orm_models  # noqa: F401 - реєструє моделі в Base.metadata перед автогенерацією
from varta.db.base import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata

# Тест міграцій ганяється у власній схемі, щоб downgrade base не чіпав робочі дані
_version_table_schema = os.environ.get("ALEMBIC_VERSION_TABLE_SCHEMA")


def _include_object(_obj: object, name: str | None, type_: str, _reflected: bool, _compare_to: object) -> bool:
    # Індекси вітрини індикаторів і довідника норм створює завантажувач після COPY, тому автогенерація їх не порівнює
    return not (
        type_ == "index" and name is not None and name.startswith(("ix_indicator_watchlist_", "ix_legal_rule_"))
    )


def _configure_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "target_metadata": target_metadata,
        "compare_type": True,
        "include_object": _include_object,
    }
    if _version_table_schema:
        kwargs["version_table_schema"] = _version_table_schema
        kwargs["include_schemas"] = True
    return kwargs


def run_migrations_offline() -> None:
    context.configure(
        url=DbSettings().dsn, literal_binds=True, dialect_opts={"paramstyle": "named"}, **_configure_kwargs()
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(DbSettings().dsn, poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, **_configure_kwargs())
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
