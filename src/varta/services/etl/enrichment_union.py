import json
from pathlib import Path
from typing import Any, Final

import duckdb
import polars as pl

from varta.core.exceptions import IngestError, SchemaError

POLICY: Final = "latest-modified-whole-row-plan-name-v1"
PROVENANCE_COLUMNS: Final[tuple[str, ...]] = ("api_source_plan", "api_source_sha256", "api_observed_at")
_OPTIONAL_COLUMNS: Final[dict[str, str]] = {"procuring_entity_name": "VARCHAR", "supplier_names": "VARCHAR[]"}
_CRAWL_REPORT_FIELDS: Final[tuple[str, ...]] = ("total", "fetched", "skipped", "failed", "not_found", "interrupted")


def build_enrichment_union(
    sources: dict[str, Path], source_hashes: dict[str, str], out_path: Path, bronze_path: Path
) -> dict[str, Any]:
    """Об'єднує та дедуплікує парсери планів API в єдиний Parquet-файл за політикою пріоритету."""
    if not sources:
        raise IngestError("Не знайдено розібраних планів збагачення")

    schemas = {name: pl.scan_parquet(path).collect_schema() for name, path in sources.items()}
    combined = {key: dtype for schema in schemas.values() for key, dtype in schema.items()}

    _validate_schemas(schemas, combined)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.parquet")
    connection = duckdb.connect()

    try:
        parts: list[str] = []
        counts: dict[str, int] = {}
        for name, path in sorted(sources.items()):
            rows, unique, nulls = connection.execute(
                "SELECT count(*), count(DISTINCT id), count(*) FILTER (WHERE id IS NULL OR id='') FROM read_parquet(?)",
                [str(path)],
            ).fetchone() or (0, 0, 0)

            if rows != unique or nulls:
                raise SchemaError(f"План збагачення {name}: дублікати або порожні ID")

            counts[name] = int(rows)
            columns = ", ".join(
                f'"{col}"' if col in schemas[name] else f'NULL::{_OPTIONAL_COLUMNS[col]} AS "{col}"'
                for col in sorted(combined)
            )
            parts.append(
                f"SELECT a.*, '{_literal(name)}' AS api_source_plan, "
                f"'{source_hashes[name]}' AS api_source_sha256, "
                "NULL::TIMESTAMPTZ AS api_observed_at, sha256(to_json(a)) AS _payload_hash "
                f"FROM (SELECT {columns} FROM read_parquet('{_literal(str(path))}')) a"
            )

        connection.execute("CREATE TEMP TABLE candidates AS " + " UNION ALL ".join(parts))

        duplicated, conflicts = connection.execute(
            "SELECT count(*), count(*) FILTER (WHERE versions > 1) FROM "
            "(SELECT id, count(DISTINCT _payload_hash) AS versions "
            "FROM candidates GROUP BY id HAVING count(*) > 1)"
        ).fetchone() or (0, 0)

        order = "date_modified DESC NULLS LAST, " if "date_modified" in combined else ""
        connection.execute(
            "CREATE TEMP TABLE accepted AS SELECT * EXCLUDE (_payload_hash) FROM candidates "
            f"QUALIFY row_number() OVER (PARTITION BY id ORDER BY {order}api_source_plan ASC) = 1"
        )

        accepted = int((connection.execute("SELECT count(*) FROM accepted").fetchone() or (0,))[0])
        matched = int(
            (
                connection.execute(
                    "SELECT count(*) FROM read_parquet(?) b SEMI JOIN accepted a ON b.id = a.id", [str(bronze_path)]
                ).fetchone()
                or (0,)
            )[0]
        )
        selected = dict(
            connection.execute(
                "SELECT api_source_plan, count(*) FROM accepted GROUP BY api_source_plan ORDER BY api_source_plan"
            ).fetchall()
        )

        connection.execute(
            f"COPY (SELECT * FROM accepted ORDER BY id) TO '{_literal(str(tmp))}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        tmp.replace(out_path)

        return {
            "policy": POLICY,
            "snapshot_mode": "retrospective",
            "observation_time": "unknown; date_modified is not fetched_at",
            "parsed_rows_by_plan": counts,
            "candidate_rows": sum(counts.values()),
            "accepted_unique_ids": accepted,
            "expected_enriched_rows": matched,
            "outside_frame_ids": accepted - matched,
            "duplicate_ids_across_plans": int(duplicated),
            "conflicting_payload_ids": int(conflicts),
            "selected_rows_by_plan": selected,
            "optional_columns_absent_by_plan": {
                name: sorted(set(combined) - set(schema)) for name, schema in schemas.items()
            },
        }
    except duckdb.Error as exc:
        raise SchemaError(f"Не вдалося побудувати enrichment union: {exc}") from exc
    finally:
        connection.close()
        tmp.unlink(missing_ok=True)


def plan_inventory(plan: str, data_dir: Path, reports_dir: Path, parsed_rows: int) -> dict[str, Any]:
    """Збирає інвентарні метрики плану, включаючи обсяг завантаження та заплановані тендери."""
    result: dict[str, Any] = {
        "parsed_rows": parsed_rows,
        "planned": None,
        "crawl_report": None,
        "fetched_semantics": (
            "кількість зі звіту прогону; skipped може бути відсутнім; parsed rows є повторно використовуваним кешем"
        ),
    }

    plan_path = data_dir / "raw" / "api" / plan / "plan.jsonl"
    if plan_path.exists():
        ids: set[str] = set()
        with plan_path.open(encoding="utf-8") as stream:
            for line in stream:
                line_str = line.strip()
                if line_str:
                    ids.add(str(json.loads(line_str)["tender_id"]))
        result["planned"] = len(ids)

    report_path = reports_dir / "metrics" / f"crawl_{plan}.json"
    if report_path.exists():
        payload: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
        result["crawl_report"] = {key: payload.get(key) for key in _CRAWL_REPORT_FIELDS}

    return result


def _validate_schemas(schemas: dict[str, pl.Schema], combined: dict[str, pl.DataType]) -> None:
    """Перевіряє сумісність схем планів збагачення та відсутність службових колонок provenance."""
    combined_keys = combined.keys()
    for schema in schemas.values():
        if "id" not in schema:
            raise SchemaError("Схеми збагачення відрізняються; перед об'єднанням повтори parse відповідних планів")

        schema_keys = set(schema)
        for key in combined_keys:
            if key not in schema_keys and key not in _OPTIONAL_COLUMNS:
                raise SchemaError("Схеми збагачення відрізняються; перед об'єднанням повтори parse відповідних планів")
            if key in schema_keys and schema[key] != combined[key]:
                raise SchemaError("Схеми збагачення відрізняються; перед об'єднанням повтори parse відповідних планів")

    if any(column in combined for column in PROVENANCE_COLUMNS):
        raise SchemaError("Accepted union не можна використовувати як джерело збагачення")


def _literal(value: str) -> str:
    """Екранує одинарні лапки для безпечної підстановки рядка в SQL-запит DuckDB."""
    return value.replace("'", "''")
