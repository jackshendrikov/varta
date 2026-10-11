from dataclasses import dataclass
from pathlib import Path

import duckdb

from varta.core.exceptions import SchemaError
from varta.core.sql_utils import as_literal
from varta.services.etl._product_models import ProductFile
from varta.services.etl._score_refresh_models import RefreshManifest
from varta.services.etl.accepted_snapshot import file_sha256

_OVERLAY_FILES = ("score_refresh_fact_tender", "score_refresh_tender_features")


@dataclass(slots=True, frozen=True)
class WatchlistOverlay:
    """Зберігає перевірені джерела вже обчисленої дельти балів."""

    directory: Path
    delta_id: str
    hashes: dict[str, str]
    model_id: str | None
    model_sha256: str | None


def read_overlay(manifest_path: Path | None, base_id: str) -> WatchlistOverlay | None:
    """Перевіряє належність дельти базі та цілісність файлів, які читатиме збирач."""
    if manifest_path is None:
        return None
    try:
        payload = RefreshManifest.model_validate_json(manifest_path.read_text(encoding="utf-8")).model_dump(mode="json")
        if payload["base_dataset_id"] != base_id:
            raise SchemaError("Дельта балів належить іншому базовому набору")
        delta_id = str(payload["delta_id"])
        if len(delta_id) != 64 or any(c not in "0123456789abcdef" for c in delta_id):
            raise SchemaError("Дельта балів має невалідну ідентичність")
        declared = {name: ProductFile.model_validate(payload["files"][name]) for name in _OVERLAY_FILES}
        hashes = {name: file_sha256(manifest_path.parent / f"{name}.parquet") for name in _OVERLAY_FILES}
        for name, digest in hashes.items():
            if digest != declared[name].sha256:
                raise SchemaError(f"Файл дельти балів змінився: {name}")
        if file_sha256(manifest_path.parent / "model.json") != payload["model_sha256"]:
            raise SchemaError("Модель дельти балів не відповідає її маніфесту")
        if payload["source_sha256"].get("model") != payload["model_sha256"]:
            raise SchemaError("Модель джерела дельти балів не відповідає її маніфесту")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SchemaError("Дельта балів не має валідного manifest або файлів") from exc
    return WatchlistOverlay(
        manifest_path.parent, delta_id, hashes, payload.get("model_id"), payload.get("model_sha256")
    )


def stage_sources(connection: duckdb.DuckDBPyConnection, base: Path, overlay: WatchlistOverlay | None) -> None:
    """Накладає часткові дельти балів і ознак; явний NULL заміщає базове значення."""
    fact = as_literal(base / "fact_tender.parquet")
    features = as_literal(base / "tender_features.parquet")
    if overlay is None:
        connection.execute(f"CREATE VIEW fact_source AS SELECT * FROM read_parquet('{fact}')")
        connection.execute(f"CREATE VIEW feature_source AS SELECT tender_id, features FROM read_parquet('{features}')")
    else:
        delta = as_literal(overlay.directory / "score_refresh_fact_tender.parquet")
        delta_features = as_literal(overlay.directory / "score_refresh_tender_features.parquet")
        connection.execute(f"CREATE VIEW delta_fact AS SELECT * FROM read_parquet('{delta}')")
        duplicate = connection.execute(
            "SELECT tender_id FROM delta_fact GROUP BY tender_id HAVING count(*) > 1 LIMIT 1"
        ).fetchone()
        if duplicate is not None:
            raise SchemaError("Дельта балів містить повторний ідентифікатор процедури")
        connection.execute(
            "CREATE VIEW fact_source AS SELECT f.* EXCLUDE (score_final, score_unavailable_reason), "
            "CASE WHEN d.tender_id IS NOT NULL THEN d.score_final ELSE f.score_final END AS score_final, "
            "CASE WHEN d.tender_id IS NOT NULL THEN d.score_unavailable_reason "
            "ELSE f.score_unavailable_reason END AS score_unavailable_reason "
            f"FROM read_parquet('{fact}') f LEFT JOIN delta_fact d USING (tender_id)"
        )
        connection.execute(
            f"CREATE VIEW delta_features AS SELECT tender_id, features FROM read_parquet('{delta_features}')"
        )
        duplicate = connection.execute(
            "SELECT tender_id FROM delta_features GROUP BY tender_id HAVING count(*) > 1 LIMIT 1"
        ).fetchone()
        if duplicate is not None:
            raise SchemaError("Дельта ознак містить повторний ідентифікатор процедури")
        connection.execute(
            "CREATE VIEW feature_source AS SELECT tender_id, features FROM delta_features "
            "UNION ALL SELECT f.tender_id, f.features "
            f"FROM read_parquet('{features}') f ANTI JOIN delta_features d USING (tender_id)"
        )


def validate_feature_keys(connection: duckdb.DuckDBPyConnection, keys: tuple[str, ...]) -> None:
    """Перевіряє типи ключів за одним розбором JSON; явний NULL є коректним значенням."""
    paths = ["$.indicator_values", *(f"$.indicator_values.{key}" for key in keys)]
    connection.execute(
        "CREATE TEMP TABLE candidate_feature_types AS SELECT tender_id, "
        "json_type(features, ?) AS json_types FROM candidate_feature_source",
        [paths],
    )
    try:
        branches: list[str] = []
        for index, key in enumerate(keys, start=2):
            allowed = "('BIGINT', 'UBIGINT', 'DOUBLE', 'NULL'"
            if key in {"series_sum_crosses_threshold", "in_salient_band_1pct", "pair_window_censored_365d"}:
                allowed += ", 'BOOLEAN'"
            branches.append(f"WHEN json_types[{index}] IS NULL OR json_types[{index}] NOT IN {allowed}) THEN ?")
        missing = connection.execute(
            "SELECT tender_id, missing FROM (SELECT tender_id, CASE "
            "WHEN json_types[1] IS DISTINCT FROM 'OBJECT' THEN 'indicator_values' "
            + " ".join(branches)
            + " END AS missing FROM candidate_feature_types) WHERE missing IS NOT NULL LIMIT 1",
            list(keys),
        ).fetchone()
        if missing is not None:
            raise SchemaError(
                f"Відсутня або некоректна колонка індикатора indicator_values.{missing[1]}; процедура {missing[0]}"
            )
    finally:
        connection.execute("DROP TABLE candidate_feature_types")
