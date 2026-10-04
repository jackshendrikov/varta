import json
import re
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import polars as pl
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter

from varta.core.exceptions import SchemaError
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.contracts import GOLD_CONTRACT, validate_layer

DIMENSION_INPUTS = {
    "cpv_labels": "dk021_uk.json",
    "region_labels": "ua_regions.json",
    "categories": "cpv_category_map.csv",
    "dimension_license": "standards_LICENSE.txt",
    "dimension_sources": "dimension_sources.json",
}


class ReferenceSource(BaseModel):
    """Фіксує походження й контрольну суму локального довідника."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ReferenceManifest(BaseModel):
    """Описує зафіксовану редакцію довідників Prozorro й локальне правило категорій."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    retrieved_at: AwareDatetime
    license: Literal["Apache-2.0"]
    sources: dict[str, ReferenceSource]


def _region_key(value: str) -> str:
    """Нормалізує лише Unicode та пробіли для точного пошуку без зміни ключа каталогу."""
    return " ".join(unicodedata.normalize("NFC", value).split())


def load_dimension_references(paths: dict[str, Path]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Читає перевірені локальні джерела без мережевого доступу."""
    try:
        manifest = ReferenceManifest.model_validate_json(paths["dimension_sources"].read_text(encoding="utf-8"))
        if set(manifest.sources) != set(DIMENSION_INPUTS) - {"dimension_sources"}:
            raise SchemaError("Неповний інвентар довідників")
        for name, source in manifest.sources.items():
            if file_sha256(paths[name]) != source.sha256:
                raise SchemaError(f"Контрольна сума довідника змінилася: {name}")
        cpv = TypeAdapter(dict[str, str]).validate_json(paths["cpv_labels"].read_bytes(), strict=True)
        regions = TypeAdapter(list[str]).validate_json(paths["region_labels"].read_bytes(), strict=True)
        if not cpv or any(not re.fullmatch(r"[0-9]{8}-[0-9]", code) or not name.strip() for code, name in cpv.items()):
            raise SchemaError("Некоректні коди або назви ДК 021:2015")
        normalized = [_region_key(name) for name in regions]
        if not regions or any(not name for name in normalized) or len(set(normalized)) != len(regions):
            raise SchemaError("Некоректні або повторні назви регіонів")
        labels: dict[str, str | None] = dict.fromkeys(sorted({code[:5] for code in cpv}))
        for code, name in cpv.items():
            if code[5:8] == "000":
                if labels[code[:5]] is not None:
                    raise SchemaError("Неоднозначна назва групи CPV")
                labels[code[:5]] = name
        categories = pl.read_csv(paths["categories"], infer_schema=False).select(
            pl.col("cpv_division").alias("cpv2"), "category"
        )
        if (
            categories["cpv2"].n_unique() != categories.height
            or categories.filter(
                ~pl.col("cpv2").str.contains(r"^[0-9]{2}$")
                | ~pl.col("category").is_in(["goods", "works", "services"])
                | pl.any_horizontal(pl.all().is_null())
            ).height
        ):
            raise SchemaError("Некоректне правило категорій CPV")
        cpv_frame = (
            pl.DataFrame(
                {"cpv5": list(labels), "name_uk": list(labels.values())},
                schema={"cpv5": pl.String, "name_uk": pl.String},
            )
            .with_columns(pl.col("cpv5").str.slice(0, 4).alias("cpv4"), pl.col("cpv5").str.slice(0, 2).alias("cpv2"))
            .join(categories, on="cpv2", how="left", validate="m:1")
            .select("cpv5", "cpv4", "cpv2", "name_uk", "category")
        )
        return cpv_frame, pl.DataFrame({"region": regions, "name_uk": regions})
    except (OSError, ValueError, KeyError, pl.exceptions.PolarsError) as exc:
        raise SchemaError("Не вдалося прочитати перевірені довідники") from exc


def dimension_coverage(mart_path: Path, cpv: pl.DataFrame, regions: pl.DataFrame) -> dict[str, Any]:
    """Перевіряє покриття ключів каталогу та окремо рахує невідомі назви й відсутні значення."""
    report: dict[str, Any] = {}
    for name, key, dimension in (("cpv", "cpv5", cpv), ("region", "region", regions)):
        observed = pl.scan_parquet(mart_path).group_by(key).agg(pl.len().alias("_rows")).collect(engine="streaming")
        keys = observed.select(key).drop_nulls()
        uncovered = keys.join(dimension.select(key), on=key, how="anti")
        if uncovered.height:
            raise SchemaError(f"Довідник {name} не покриває ключі каталогу")
        joined = keys.join(dimension.select(key, "name_uk"), on=key, how="left", validate="1:1")
        missing = observed.filter(pl.col(key).is_null() | (pl.col(key).str.strip_chars() == ""))["_rows"].sum()
        report[name] = {
            "dimension_keys": dimension.height,
            "catalog_keys": keys.height,
            "uncovered_keys": uncovered.height,
            "unknown_names": joined.filter(pl.col("name_uk").is_null() & (pl.col(key).str.strip_chars() != "")).height,
            "missing_rows": missing,
        }
    return report


def build_dimensions(mart_path: Path, external_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Будує повні довідники з явними unknown, не змінюючи вхідний каталог."""
    if not mart_path.is_file():
        raise SchemaError("Відсутній каталог для побудови довідників")
    try:
        return _build_dimensions(mart_path, external_dir, out_dir)
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise SchemaError("Побудова довідників не завершена") from exc


def _build_dimensions(mart_path: Path, external_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Готує компактні таблиці з перевірених джерел та ключів каталогу."""
    paths = {name: external_dir / filename for name, filename in DIMENSION_INPUTS.items()}
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    cpv, regions = load_dimension_references(paths)
    keys = pl.scan_parquet(mart_path).select("cpv5", "region")
    cpv_keys = keys.select("cpv5").filter(pl.col("cpv5").is_not_null()).unique().collect(engine="streaming")
    unknown_cpv = cpv_keys.join(cpv.select("cpv5"), on="cpv5", how="anti").with_columns(
        pl.col("cpv5").str.slice(0, 4).alias("cpv4"),
        pl.col("cpv5").str.slice(0, 2).alias("cpv2"),
        pl.lit(None, dtype=pl.String).alias("name_uk"),
        pl.lit(None, dtype=pl.String).alias("category"),
    )
    cpv = pl.concat([cpv, unknown_cpv.select(cpv.columns)]).sort("cpv5")
    region_keys = keys.select("region").filter(pl.col("region").is_not_null()).unique().collect(engine="streaming")
    labels = {_region_key(row["region"]): row["name_uk"] for row in regions.iter_rows(named=True)}
    extra = region_keys.join(regions.select("region"), on="region", how="anti").with_columns(
        pl.col("region")
        .map_elements(lambda value: labels.get(_region_key(value)), return_dtype=pl.String)
        .alias("name_uk")
    )
    regions = pl.concat([regions, extra]).sort("region")
    contracts = {
        "dim_cpv.parquet": validate_layer(GOLD_CONTRACT["dim_cpv"], cpv).as_metrics(),
        "dim_region.parquet": validate_layer(GOLD_CONTRACT["dim_region"], regions).as_metrics(),
    }
    report = dimension_coverage(mart_path, cpv, regions)
    if hashes != {name: file_sha256(path) for name, path in paths.items()}:
        raise SchemaError("Джерела довідників змінилися під час побудови")
    report["source_sha256"] = hashes
    report["catalog_sha256"] = file_sha256(mart_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dimensions-", dir=out_dir) as temporary:
        stage = Path(temporary)
        cpv.write_parquet(stage / "dim_cpv.parquet", compression="zstd")
        regions.write_parquet(stage / "dim_region.parquet", compression="zstd")
        (stage / "dimension_coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (stage / "contracts_gold.json").write_text(
            json.dumps({"scope": "dimensions", **contracts, "dimension_coverage": report}, indent=2) + "\n",
            encoding="utf-8",
        )
        for filename in ("dim_cpv.parquet", "dim_region.parquet", "dimension_coverage.json", "contracts_gold.json"):
            (stage / filename).replace(out_dir / filename)
    return report
