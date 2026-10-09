import json
from pathlib import Path

import duckdb
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from varta.core.exceptions import PipelineError, SchemaError
from varta.db._copy_schema import CopyTable
from varta.db.product_schema import PRODUCT_TABLES, ProductTable
from varta.db.region_summary import refresh_region_summary
from varta.services.etl._product_models import ProductManifest
from varta.services.etl.product_views import verify_product_bundle


def copy_parquet_rows(
    connection: psycopg.Connection[tuple[object, ...]],
    reader: duckdb.DuckDBPyConnection,
    spec: CopyTable,
    path: Path,
    target: sql.Identifier,
    batch_size: int,
) -> int:
    """Потоково копіює Parquet у таблицю бінарним COPY, звіряючи порядок колонок із контрактом."""
    columns = sql.SQL(", ").join(map(sql.Identifier, spec.columns))
    reader.execute("SELECT * FROM read_parquet(?)", [str(path)])
    actual = tuple(item[0] for item in reader.description)
    if actual != spec.columns:
        raise SchemaError(f"Схема COPY відрізняється від проєкції {spec.name}")
    total = 0
    with (
        connection.cursor() as cursor,
        cursor.copy(sql.SQL("COPY {} ({}) FROM STDIN (FORMAT BINARY)").format(target, columns)) as copy,
    ):
        copy.set_types(spec.pg_types)
        while rows := reader.fetchmany(batch_size):
            for row in rows:
                values = tuple(
                    Jsonb(json.loads(value)) if kind == "jsonb" and value is not None else value
                    for kind, value in zip(spec.pg_types, row, strict=True)
                )
                copy.write_row(values)
            total += len(rows)
    return total


def _copy_stage(
    connection: psycopg.Connection[tuple[object, ...]],
    reader: duckdb.DuckDBPyConnection,
    table: ProductTable,
    directory: Path,
    batch_size: int,
) -> int:
    """Потоково копіює проєкцію у тимчасову таблицю без вторинних індексів."""
    spec = table.copy
    stage = sql.Identifier(f"stage_{spec.name}")
    columns = sql.SQL(", ").join(map(sql.Identifier, spec.columns))
    connection.execute(
        sql.SQL("CREATE TEMP TABLE {} ON COMMIT DROP AS SELECT {} FROM {} WITH NO DATA").format(
            stage, columns, sql.Identifier(spec.name)
        )
    )
    total = copy_parquet_rows(connection, reader, spec, directory / spec.file_name, stage, batch_size)
    keys = sql.SQL(", ").join(map(sql.Identifier, table.key))
    connection.execute(sql.SQL("ALTER TABLE {} ADD PRIMARY KEY ({})").format(stage, keys))
    connection.execute(sql.SQL("ANALYZE {}").format(stage))
    return total


def _validate_stage(connection: psycopg.Connection[tuple[object, ...]]) -> None:
    """Звіряє склад серій та суми до відкриття набору читачам."""
    invalid = connection.execute("""
        SELECT COUNT(*) FROM stage_tender_series s LEFT JOIN (
            SELECT m.series_id, COUNT(*) AS n, SUM(t.tender_value) FILTER (WHERE t.currency IS NOT NULL) AS total
            FROM stage_series_members m JOIN stage_fact_tender t USING (tender_id) GROUP BY m.series_id
        ) m USING (series_id)
        WHERE m.n IS DISTINCT FROM s.n_members OR m.total IS DISTINCT FROM s.total_value
    """).fetchone()
    if invalid is None or invalid[0] != 0:
        raise SchemaError("Склад або сума серії відрізняється від каталогу")


def publish_product_views(conninfo: str, directory: Path, *, batch_size: int = 10_000) -> ProductManifest:
    """Атомарно публікує перевірений набір, зберігаючи попередні версії та приватні записи."""
    if batch_size < 1:
        raise SchemaError("Розмір пакета COPY повинен бути додатним")
    manifest = verify_product_bundle(directory)
    try:
        with (
            psycopg.connect(conninfo) as connection,
            duckdb.connect(
                config={"memory_limit": "4096MB", "threads": 1, "preserve_insertion_order": False}
            ) as reader,
        ):
            # Серіалізація loader-процесів не блокує читання попереднього dataset.
            connection.execute("SELECT pg_advisory_xact_lock(hashtext('varta.product.publication'))")
            existing = connection.execute(
                "SELECT manifest FROM dataset_publication WHERE dataset_id = %s", (manifest.dataset_id,)
            ).fetchone()
            if existing is not None:
                stored = ProductManifest.model_validate(existing[0])
                if stored.model_dump(exclude={"built_at"}) != manifest.model_dump(exclude={"built_at"}):
                    raise SchemaError("Наявний dataset має інший manifest")
                manifest = stored
            else:
                for table in PRODUCT_TABLES:
                    rows = _copy_stage(connection, reader, table, directory, batch_size)
                    if rows != manifest.files[table.copy.name].rows:
                        raise SchemaError(f"Кількість рядків не збігається: {table.copy.name}")
                _validate_stage(connection)
                # Повторна перевірка закриває зміну файлів між валідацією та COPY.
                if verify_product_bundle(directory) != manifest:
                    raise SchemaError("Manifest змінився під час завантаження")
                connection.execute(
                    "INSERT INTO dataset_publication (dataset_id, manifest, model_artifact, category_vocabulary) "
                    "VALUES (%s, %s, %s, %s)",
                    (
                        manifest.dataset_id,
                        Jsonb(manifest.model_dump(mode="json")),
                        Jsonb(json.loads((directory / "model.json").read_text(encoding="utf-8"))),
                        Jsonb(json.loads((directory / "vocabulary.json").read_text(encoding="utf-8"))),
                    ),
                )
                for table in PRODUCT_TABLES:
                    name = sql.Identifier(table.copy.name)
                    columns = sql.SQL(", ").join(map(sql.Identifier, table.copy.columns))
                    connection.execute(
                        sql.SQL("INSERT INTO {} (dataset_id, {}) SELECT %s, {} FROM {}").format(
                            name, columns, columns, sql.Identifier(f"stage_{table.copy.name}")
                        ),
                        (manifest.dataset_id,),
                    )
                    connection.execute(sql.SQL("ANALYZE {}").format(name))
                refresh_region_summary(connection, manifest.dataset_id)
            connection.execute(
                "INSERT INTO active_dataset (singleton, dataset_id) VALUES (true, %s) "
                "ON CONFLICT (singleton) DO UPDATE SET dataset_id = EXCLUDED.dataset_id",
                (manifest.dataset_id,),
            )
    except (psycopg.Error, duckdb.Error, ValueError) as exc:
        raise PipelineError("Публікація не завершена; попередній dataset збережено") from exc
    return manifest
