import json
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from varta.core.exceptions import IngestError, SchemaError

POLICY = "latest-modified-whole-row-plan-name-v1"
PROVENANCE_COLUMNS = ("api_source_plan", "api_source_sha256", "api_observed_at")


def build_enrichment_union(
    sources: dict[str, Path], source_hashes: dict[str, str], out_path: Path, bronze_path: Path
) -> dict[str, Any]:
    """Вибирає один цілісний API-запис на ID; час зміни не вважається часом спостереження."""
    if not sources:
        raise IngestError("Не знайдено розібраних планів збагачення")
    schemas = {name: pl.scan_parquet(path).collect_schema() for name, path in sources.items()}
    optional = {"procuring_entity_name": "VARCHAR", "supplier_names": "VARCHAR[]"}
    combined = {key: dtype for schema in schemas.values() for key, dtype in schema.items()}
    for schema in schemas.values():
        if "id" not in schema or any(
            (key not in schema and key not in optional) or (key in schema and schema[key] != dtype)
            for key, dtype in combined.items()
        ):
            raise SchemaError("Схеми збагачення відрізняються; перед об'єднанням повтори parse відповідних планів")
    if any(column in combined for column in PROVENANCE_COLUMNS):
        raise SchemaError("Accepted union не можна використовувати як джерело збагачення")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.parquet")
    connection = duckdb.connect()
    try:
        parts = []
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
                f'"{column}"' if column in schemas[name] else f'NULL::{optional[column]} AS "{column}"'
                for column in sorted(combined)
            )
            parts.append(
                f"SELECT a.*, '{_literal(name)}' AS api_source_plan, "
                f"'{source_hashes[name]}' AS api_source_sha256, "
                "NULL::TIMESTAMPTZ AS api_observed_at, sha256(to_json(a)) AS _payload_hash "
                f"FROM (SELECT {columns} FROM read_parquet('{_literal(str(path))}')) a"
            )
        connection.execute("CREATE TEMP TABLE candidates AS " + " UNION ALL ".join(parts))
        duplicated, conflicts = connection.execute(
            "SELECT count(*), count(*) FILTER (WHERE versions>1) FROM "
            "(SELECT id, count(DISTINCT _payload_hash) versions FROM candidates GROUP BY id HAVING count(*)>1)"
        ).fetchone() or (0, 0)
        order = "date_modified DESC NULLS LAST, " if "date_modified" in combined else ""
        connection.execute(
            "CREATE TEMP TABLE accepted AS SELECT * EXCLUDE (_payload_hash) FROM candidates "
            f"QUALIFY row_number() OVER (PARTITION BY id ORDER BY {order}api_source_plan ASC)=1"
        )
        accepted = int((connection.execute("SELECT count(*) FROM accepted").fetchone() or (0,))[0])
        matched = int(
            (
                connection.execute(
                    "SELECT count(*) FROM read_parquet(?) b SEMI JOIN accepted a ON b.id=a.id", [str(bronze_path)]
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
    """Розділяє звітні результати crawl і кількість кешованих розібраних рядків."""
    result: dict[str, Any] = {"parsed_rows": parsed_rows, "planned": None, "crawl_report": None}
    plan_path = data_dir / "raw" / "api" / plan / "plan.jsonl"
    if plan_path.exists():
        ids: set[str] = set()
        with plan_path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    ids.add(str(json.loads(line)["tender_id"]))
        result["planned"] = len(ids)
    report = reports_dir / "metrics" / f"crawl_{plan}.json"
    if report.exists():
        payload = json.loads(report.read_text(encoding="utf-8"))
        result["crawl_report"] = {
            key: payload.get(key) for key in ("total", "fetched", "skipped", "failed", "not_found", "interrupted")
        }
    result["fetched_semantics"] = (
        "кількість зі звіту прогону; skipped може бути відсутнім; parsed rows є повторно використовуваним кешем"
    )
    return result


def _literal(value: str) -> str:
    return value.replace("'", "''")
