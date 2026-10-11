from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

import duckdb
import psycopg
import structlog
from psycopg import sql
from psycopg.types.json import Jsonb

from varta.core.exceptions import PipelineError, SchemaError
from varta.db.product_load import copy_parquet_rows
from varta.db.watchlist_schema import (
    CONTEXT_COPY,
    CONTEXT_SOURCE_EXPRESSIONS,
    CONTEXT_STAGE,
    CONTEXT_STAGE_DDL,
    CONTEXT_TABLE,
    CONTEXT_TARGET_COLUMNS,
    INDEX_NAMES,
    LEGAL_RULE_COLUMNS,
    LEGAL_RULE_INDEX_DDL,
    LEGAL_RULE_TABLE,
    LEGAL_RULE_TYPES,
    PUBLICATION_TABLE,
    QUEUE_INDEX_DDL,
    SOURCE_EXPRESSIONS,
    STAGE_DDL,
    STAGE_TABLE,
    TARGET_COLUMNS,
    WATCHLIST_COPY,
    WATCHLIST_TABLE,
)
from varta.domain.thresholds import ThresholdRow
from varta.services.etl._watchlist_models import WATCHLIST_TABLE_NAME, WatchlistManifest
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.external import load_threshold_rows
from varta.services.etl.watchlist import OUTPUT_FILE, verify_watchlist_bundle

type Connection = psycopg.Connection[tuple[object, ...]]

_LOCK_KEY = "varta.watchlist.publication"


def _replace_legal_rules(connection: Connection, rows: Sequence[ThresholdRow], rule_version: str) -> bool:
    """Замінює довідник норм, якщо версія змінилася; повертає, чи відбулася заміна."""
    current = connection.execute(f"SELECT DISTINCT rule_version FROM {LEGAL_RULE_TABLE}").fetchall()
    if (rule_version,) in current:
        return False
    connection.execute(
        f"DELETE FROM {LEGAL_RULE_TABLE} WHERE rule_version <> %s AND rule_version NOT IN "
        f"(SELECT COALESCE(manifest ->> 'thresholds_sha256', '') FROM {PUBLICATION_TABLE})",
        (rule_version,),
    )
    columns = sql.SQL(", ").join(map(sql.Identifier, LEGAL_RULE_COLUMNS))
    with (
        connection.cursor() as cursor,
        cursor.copy(
            sql.SQL("COPY {} ({}) FROM STDIN (FORMAT BINARY)").format(sql.Identifier(LEGAL_RULE_TABLE), columns)
        ) as copy,
    ):
        copy.set_types(LEGAL_RULE_TYPES)
        for number, row in enumerate(rows, start=1):
            copy.write_row(
                (
                    rule_version,
                    number,
                    row.valid_from,
                    row.valid_to,
                    row.category,
                    row.buyer_kind,
                    Decimal(row.threshold_uah),
                    row.obligation,
                    row.disclosure,
                    row.legal_source,
                    row.legal_article,
                )
            )
    return True


def _replace_watchlist(
    connection: Connection,
    reader: duckdb.DuckDBPyConnection,
    directory: Path,
    manifest: WatchlistManifest,
    batch_size: int,
) -> None:
    """Заміщає рядки вітрини набору: COPY у тимчасову таблицю, потім вставка, індекси й ANALYZE."""
    connection.execute(sql.SQL(STAGE_DDL))
    total = copy_parquet_rows(
        connection, reader, WATCHLIST_COPY, directory / OUTPUT_FILE, sql.Identifier(STAGE_TABLE), batch_size
    )
    if total != manifest.files[WATCHLIST_TABLE_NAME].rows:
        raise SchemaError("Кількість завантажених рядків вітрини не збігається з маніфестом")
    connection.execute(sql.SQL("ALTER TABLE {} ADD PRIMARY KEY (tender_id)").format(sql.Identifier(STAGE_TABLE)))
    # Вторинні індекси знімаються до масової вставки й будуються після неї
    for index in INDEX_NAMES:
        connection.execute(sql.SQL("DROP INDEX IF EXISTS {}").format(sql.Identifier(index)))
    connection.execute(
        sql.SQL("DELETE FROM {} WHERE dataset_id = %s").format(sql.Identifier(WATCHLIST_TABLE)),
        (manifest.base_dataset_id,),
    )
    connection.execute(
        "INSERT INTO indicator_watchlist_publication (dataset_id, watchlist_id, rules_version, manifest) "
        "VALUES (%s, %s, %s, %s) ON CONFLICT (dataset_id) DO UPDATE SET watchlist_id = EXCLUDED.watchlist_id, "
        "rules_version = EXCLUDED.rules_version, manifest = EXCLUDED.manifest, published_at = now()",
        (
            manifest.base_dataset_id,
            manifest.watchlist_id,
            manifest.rules.version,
            Jsonb(manifest.model_dump(mode="json")),
        ),
    )
    connection.execute(
        sql.SQL("INSERT INTO {} (dataset_id, {}) SELECT %s, {} FROM {}").format(
            sql.Identifier(WATCHLIST_TABLE),
            sql.SQL(", ").join(map(sql.Identifier, TARGET_COLUMNS)),
            sql.SQL(", ").join(sql.SQL(expression) for expression in SOURCE_EXPRESSIONS),
            sql.Identifier(STAGE_TABLE),
        ),
        (manifest.base_dataset_id,),
    )
    connection.execute(sql.SQL(QUEUE_INDEX_DDL))
    connection.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(WATCHLIST_TABLE)))
    _replace_card_context(connection, reader, directory, manifest, batch_size)


def _replace_card_context(
    connection: Connection,
    reader: duckdb.DuckDBPyConnection,
    directory: Path,
    manifest: WatchlistManifest,
    batch_size: int,
) -> None:
    """Заміщає підготовлені картки через бінарний COPY у межах тієї самої транзакції публікації."""
    connection.execute(sql.SQL(CONTEXT_STAGE_DDL))
    total = copy_parquet_rows(
        connection, reader, CONTEXT_COPY, directory / CONTEXT_COPY.file_name, sql.Identifier(CONTEXT_STAGE), batch_size
    )
    if total != manifest.files[CONTEXT_TABLE].rows:
        raise SchemaError("Кількість підготовлених карток не збігається з маніфестом")
    connection.execute(sql.SQL("ALTER TABLE {} ADD PRIMARY KEY (tender_id)").format(sql.Identifier(CONTEXT_STAGE)))
    connection.execute(
        sql.SQL("DELETE FROM {} WHERE dataset_id = %s").format(sql.Identifier(CONTEXT_TABLE)),
        (manifest.base_dataset_id,),
    )
    connection.execute(
        sql.SQL("INSERT INTO {} (dataset_id, {}) SELECT %s, {} FROM {}").format(
            sql.Identifier(CONTEXT_TABLE),
            sql.SQL(", ").join(map(sql.Identifier, CONTEXT_TARGET_COLUMNS)),
            sql.SQL(", ").join(sql.SQL(expression) for expression in CONTEXT_SOURCE_EXPRESSIONS),
            sql.Identifier(CONTEXT_STAGE),
        ),
        (manifest.base_dataset_id,),
    )
    connection.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(CONTEXT_TABLE)))


def publish_watchlist(
    conninfo: str, directory: Path, thresholds_path: Path, *, batch_size: int = 10_000
) -> WatchlistManifest:
    """Атомарно публікує вітрину індикаторів і довідник норм; повторне завантаження тієї ж вітрини нічого не змінює."""
    if batch_size < 1:
        raise SchemaError("Розмір пакета COPY повинен бути додатним")
    log = structlog.get_logger(__name__)
    manifest = verify_watchlist_bundle(directory)
    if file_sha256(thresholds_path) != manifest.thresholds_sha256:
        raise SchemaError("Довідник порогів відрізняється від використаного під час збірки вітрини")
    rows = load_threshold_rows(thresholds_path)
    try:
        with (
            psycopg.connect(conninfo) as connection,
            duckdb.connect(
                config={"memory_limit": "1024MB", "threads": 1, "preserve_insertion_order": False}
            ) as reader,
        ):
            # Серіалізація завантажувачів не блокує читання поточної вітрини
            connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (_LOCK_KEY,))
            base = connection.execute(
                "SELECT manifest FROM dataset_publication WHERE dataset_id = %s FOR SHARE", (manifest.base_dataset_id,)
            ).fetchone()
            if base is None:
                raise SchemaError("Базовий набір вітрини не опубліковано в базі")
            _check_source_revision(base[0], manifest)
            rules_replaced = _replace_legal_rules(connection, rows, manifest.thresholds_sha256)
            connection.execute(sql.SQL(LEGAL_RULE_INDEX_DDL))
            existing = connection.execute(
                f"SELECT watchlist_id FROM {PUBLICATION_TABLE} WHERE dataset_id = %s", (manifest.base_dataset_id,)
            ).fetchone()
            replaced = existing is None or existing[0] != manifest.watchlist_id
            if replaced:
                _replace_watchlist(connection, reader, directory, manifest, batch_size)
            log.info(
                "watchlist.published",
                watchlist_id=manifest.watchlist_id,
                watchlist_replaced=replaced,
                legal_rules_replaced=rules_replaced,
            )
    except (psycopg.Error, duckdb.Error, ValueError) as exc:
        raise PipelineError("Публікація вітрини індикаторів не завершена; попередній стан збережено") from exc
    return manifest


def _check_source_revision(stored: object, manifest: WatchlistManifest) -> None:
    """Відхиляє вітрину з іншою моделлю або незастосованою ревізією балів бази."""
    if not isinstance(stored, dict):
        raise SchemaError("Опублікована база не має метаданих ревізії балів")
    if stored.get("model_id") != manifest.source_model_id or stored.get("model_sha256") != manifest.source_model_sha256:
        raise SchemaError("Модель джерела вітрини не відповідає опублікованій базі")
    refresh = stored.get("score_refresh")
    if manifest.score_refresh_id is not None:
        if (
            not isinstance(refresh, dict)
            or refresh.get("state") != "applied"
            or refresh.get("revision", refresh.get("delta_id")) != manifest.score_refresh_id
        ):
            raise SchemaError("Ревізія балів вітрини не відповідає застосованій ревізії бази")
    elif isinstance(refresh, dict):
        raise SchemaError("Для оновленої бази вітрина має читати застосовану дельту балів")
