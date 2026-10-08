import hashlib
import json
import platform
import shutil
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import structlog
from pydantic import ValidationError

from varta.core.exceptions import SchemaError
from varta.core.sql_utils import as_literal
from varta.db.product_schema import PRODUCT_TABLES, ProductTable
from varta.domain.scoring.explanation import FeatureContribution, ScoreExplanation, verify_explanation
from varta.services.etl._product_domain import register_domain_functions
from varta.services.etl._product_models import (
    ExplanationPayload,
    ProductFile,
    ProductManifest,
    ProductModel,
    ProductOptions,
    ProductSources,
    SourceArtifact,
)
from varta.services.etl._product_strata import Stratification, amount_bands
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.dimensions import DIMENSION_INPUTS, build_dimensions, load_dimension_references

_ROOT = Path(__file__).resolve().parents[4]
_SQL = _ROOT / "sql" / "product_views.sql"
_ACCEPTED_INPUTS = {
    "silver": "silver_tenders",
    "mart": "mart_tender_parquet",
    "features": "indicators_v3_parquet",
    "monitorings": "audit_history_details",
    "model": "scorer_artifact",
    "vocabulary": "category_vocabulary_v3",
}
_EXTERNAL_INPUTS = {
    **DIMENSION_INPUTS,
    "thresholds": "thresholds.csv",
    "validation": "edrpou_validation.csv",
    "placeholders": "edrpou_placeholders.csv",
}
_ASSETS = {"model.json": "model", "vocabulary.json": "vocabulary"}


@contextmanager
def _build_stage(name: str) -> Iterator[None]:
    """Фіксує етап збірки та зберігає повне повідомлення первинного винятку."""
    log = structlog.get_logger(__name__)
    started = time.perf_counter()
    log.info("product_views.stage_start", stage=name)
    try:
        yield
    except (duckdb.Error, OSError, ValueError, SchemaError) as exc:
        log.error("product_views.stage_failed", stage=name, duration_s=time.perf_counter() - started)
        raise SchemaError(
            f"Побудова продуктових вітрин не завершена на етапі {name}; готовий набір не опубліковано.\n"
            f"{type(exc).__name__}: {exc}"
        ) from exc
    log.info("product_views.stage_finish", stage=name, duration_s=time.perf_counter() - started)


def _create_parameters(connection: duckdb.DuckDBPyConnection, strata: Stratification) -> None:
    """Передає межі підтримки, смуги та пороги груп у SQL таблицями, а не підстановкою тексту."""
    connection.execute(
        "CREATE TABLE product_params (support_amount_min DECIMAL(18,2), support_amount_max DECIMAL(18,2), "
        "band_a_edge_bp BIGINT, band_b_edge_bp BIGINT, buyer_smoothing_a DOUBLE, buyer_smoothing_b DOUBLE, "
        "buyer_min_scored BIGINT)"
    )
    connection.execute(
        "INSERT INTO product_params VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            strata.support_amount_min,
            strata.support_amount_max,
            strata.band_a_edge_bp,
            strata.band_b_edge_bp,
            strata.buyer_smoothing_a,
            strata.buyer_smoothing_b,
            strata.buyer_min_scored,
        ],
    )
    connection.execute(
        "CREATE TABLE amount_bands (label VARCHAR, lower_bound DECIMAL(18,2), upper_bound DECIMAL(18,2))"
    )
    connection.executemany("INSERT INTO amount_bands VALUES (?, ?, ?)", amount_bands())


def _execute_product_sql(connection: duckdb.DuckDBPyConnection) -> None:
    """Виконує кожну SQL-проєкцію окремо з діагностикою її етапу."""
    with _build_stage("sql_validation"):
        statements = connection.extract_statements(_SQL.read_text(encoding="utf-8"))
    names = [statement.query.split()[2].split("(")[0] for statement in statements]
    for statement, name in zip(statements, names, strict=True):
        with _build_stage(f"sql:{name}"):
            connection.execute(statement.query)


def _materialize_concentration(connection: duckdb.DuckDBPyConnection) -> None:
    """Зберігає концентрацію помісячно без накопичення портфелів за весь період."""
    months = connection.execute("SELECT DISTINCT as_of FROM concentration_points ORDER BY as_of").fetchall()
    for (as_of,) in months:
        with _build_stage(f"concentration:{as_of}"):
            connection.execute("INSERT INTO buyer_concentration_monthly SELECT * FROM concentration_month(?)", [as_of])


@contextmanager
def product_workspace(
    sources: ProductSources, options: ProductOptions, directory: Path
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Відкриває робочу БД з параметрами страт, доменними функціями та перевіреними входами."""
    with duckdb.connect(
        str(directory / "work.duckdb"),
        config={
            "memory_limit": f"{options.memory_limit_mb}MB",
            "threads": options.threads,
            "temp_directory": str(directory / "spill"),
            "preserve_insertion_order": False,
        },
    ) as connection:
        connection.execute("SET TimeZone='Europe/Kyiv'")
        _create_parameters(connection, options.stratification)
        with _build_stage("source_preparation"):
            register_domain_functions(connection, {k: sources.artifacts[k].path for k in _EXTERNAL_INPUTS})
            _prepare(connection, sources)
        yield connection


def create_tender_features_view(connection: duckdb.DuckDBPyConnection) -> None:
    """Створює подання tender_features: значення ознак, вихідні поля та внески моделі одним JSON."""
    columns = connection.execute("DESCRIBE features").fetchall()
    numeric = {"DOUBLE", "FLOAT", "BIGINT", "INTEGER", "SMALLINT", "TINYINT", "BOOLEAN"}
    if any(kind not in numeric for name, kind, *_ in columns if name != "tender_id"):
        raise SchemaError("Ознаки містять непідтримувані або текстові персональні поля")
    fields = ", ".join(
        f'"{name.replace(chr(34), chr(34) * 2)}" := f."{name.replace(chr(34), chr(34) * 2)}"'
        for name, *_ in columns
        if name != "tender_id"
    )
    source_columns = {name for name, *_ in connection.execute("DESCRIBE silver").fetchall()}
    raw_fields = (
        "tender_value_kop",
        "award_value_kop",
        "regime_date",
        "category",
        "cpv2",
        "cpv4",
        "cpv5",
        "procurement_method_type",
        "procuring_entity_kind",
        "disclosure",
        "enriched",
        "procuring_entity_region",
        "threshold_applied_kop",
        "threshold_applicable",
        "value_source",
    )
    context = ", ".join(f"{name} := s.{name}" if name in source_columns else f"{name} := NULL" for name in raw_fields)
    connection.execute(
        "CREATE VIEW tender_features AS SELECT f.tender_id, "
        f"to_json(struct_pack(indicator_values := struct_pack({fields}), "
        f"source_fields := struct_pack({context}), "
        "model_values := json_extract(m.indicators, '$.contributions')))::VARCHAR AS features "
        "FROM features f JOIN silver s ON f.tender_id = s.id JOIN mart m USING (tender_id)"
    )


def inventory_product_sources(root: Path, accepted_manifest: Path) -> ProductSources:
    """Інвентаризує прийняті входи без читання або перебудови великих масивів."""
    try:
        payload = json.loads(accepted_manifest.read_text(encoding="utf-8"))
        nodes = payload["data_nodes"]
        artifacts: dict[str, SourceArtifact] = {}
        for name, node in _ACCEPTED_INPUTS.items():
            if node not in nodes:
                raise SchemaError(f"У прийнятому маніфесті немає {node}")
            item = nodes[node]
            path = Path(item["path"])
            if not path.is_absolute():
                path = root / path
            if not path.is_file():
                raise SchemaError(f"Відсутній прийнятий вхід {node}")
            artifacts[name] = SourceArtifact(path=path, sha256=item["sha256"])
        for name, filename in _EXTERNAL_INPUTS.items():
            path = root / "data" / "external" / filename
            artifacts[name] = SourceArtifact(path=path, sha256=file_sha256(path))
        artifacts["accepted_manifest"] = SourceArtifact(path=accepted_manifest, sha256=file_sha256(accepted_manifest))
        if payload.get("accepted") is not True or payload.get("offenders"):
            raise SchemaError("Науковий комплект не має успішного приймання")
        snapshot = root / "reports" / "metrics" / "data_snapshot_manifest.json"
        snapshot_payload = json.loads(snapshot.read_text(encoding="utf-8"))
        frozen_external = snapshot_payload["identity"]["inputs"]
        for name in ("thresholds", "validation"):
            if artifacts[name].sha256 != frozen_external[f"external/{_EXTERNAL_INPUTS[name]}"]:
                raise SchemaError(f"Прийнятий довідник змінився: {name}")
        artifacts["snapshot_manifest"] = SourceArtifact(path=snapshot, sha256=file_sha256(snapshot))
        return ProductSources(artifacts=artifacts)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SchemaError("Невалідний інвентар прийнятих продуктових входів") from exc


def _check_sources(sources: ProductSources) -> None:
    required = {*_ACCEPTED_INPUTS, *_EXTERNAL_INPUTS, "accepted_manifest", "snapshot_manifest"}
    if set(sources.artifacts) != required:
        raise SchemaError("Неповний або невідомий набір продуктових входів")
    try:
        for name, artifact in sources.artifacts.items():
            if not artifact.path.is_file() or file_sha256(artifact.path) != artifact.sha256:
                raise SchemaError(f"Контрольна сума прийнятого входу змінилася: {name}")
        _validate_source_references(sources)
        load_dimension_references({name: sources.artifacts[name].path for name in DIMENSION_INPUTS})
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SchemaError("Невалідні метадані прийнятих входів") from exc


def _validate_source_references(sources: ProductSources) -> None:
    """Звіряє зв'язки входів із прийманням та замороженою моделлю."""
    accepted = json.loads(sources.artifacts["accepted_manifest"].path.read_text(encoding="utf-8"))
    if accepted.get("accepted") is not True or accepted.get("offenders"):
        raise SchemaError("Науковий комплект не має успішного приймання")
    for name, node in _ACCEPTED_INPUTS.items():
        if accepted.get("data_nodes", {}).get(node, {}).get("sha256") != sources.artifacts[name].sha256:
            raise SchemaError(f"Вхід не належить прийнятому комплекту: {name}")
    snapshot = json.loads(sources.artifacts["snapshot_manifest"].path.read_text(encoding="utf-8"))
    for name in ("thresholds", "validation"):
        if snapshot["identity"]["inputs"][f"external/{_EXTERNAL_INPUTS[name]}"] != sources.artifacts[name].sha256:
            raise SchemaError(f"Прийнятий довідник змінився: {name}")
    model = ProductModel.model_validate_json(sources.artifacts["model"].path.read_text(encoding="utf-8"))
    for name, key in (("silver", "silver"), ("features", "indicators"), ("monitorings", "audit_history_details")):
        if model.input_sha256.get(key) != sources.artifacts[name].sha256:
            raise SchemaError(f"Вхід відрізняється від входу замороженої моделі: {name}")
    if model.category_vocabulary_sha256 != sources.artifacts["vocabulary"].sha256:
        raise SchemaError("Словник категорій відрізняється від словника замороженої моделі")


def _builder_digest() -> str:
    paths = [
        Path(__file__),
        Path(__file__).with_name("_product_domain.py"),
        Path(__file__).with_name("_product_models.py"),
        _SQL,
        _ROOT / "src/varta/db/product_schema.py",
        _ROOT / "src/varta/db/_copy_schema.py",
        Path(__file__).with_name("_product_strata.py"),
        Path(__file__).with_name("external.py"),
        Path(__file__).with_name("dimensions.py"),
        Path(__file__).with_name("contracts.py"),
        _ROOT / "uv.lock",
    ]
    paths.extend(sorted((_ROOT / "src/varta/domain").rglob("*.py")))
    payload = {
        "source_files": {p.relative_to(_ROOT).as_posix(): file_sha256(p) for p in paths},
        "runtime": {"python": platform.python_version(), "duckdb": duckdb.__version__},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _scalar(connection: duckdb.DuckDBPyConnection, query: str) -> int:
    result = connection.execute(query).fetchone()
    if result is None:
        raise SchemaError("Перевірка продуктової вітрини не повернула результат")
    return int(result[0])


def _require_zero(connection: duckdb.DuckDBPyConnection, query: str, message: str) -> None:
    if _scalar(connection, query):
        raise SchemaError(message)


def _prepare(connection: duckdb.DuckDBPyConnection, sources: ProductSources) -> None:
    for name in ("silver", "mart", "features", "monitorings"):
        path = as_literal(sources.artifacts[name].path)
        connection.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
    for name, key in (("silver", "id"), ("mart", "tender_id"), ("features", "tender_id")):
        _require_zero(
            connection,
            f"SELECT COUNT(*) - COUNT(DISTINCT {key}) FROM {name}",
            f"Повторюваний або порожній ключ у {name}",
        )
    _require_zero(
        connection,
        "SELECT COUNT(*) FROM mart m FULL JOIN silver s ON m.tender_id = s.id "
        "WHERE m.tender_id IS NULL OR s.id IS NULL",
        "Каталог і silver описують різні сукупності",
    )
    _require_zero(
        connection,
        "SELECT COUNT(*) FROM mart m JOIN silver s ON m.tender_id = s.id WHERE "
        "m.buyer_id IS DISTINCT FROM s.buyer_id OR m.supplier_id_hash IS DISTINCT FROM s.supplier_id "
        "OR m.regime_date IS DISTINCT FROM s.regime_date OR m.currency IS DISTINCT FROM s.currency "
        "OR m.cpv5 IS DISTINCT FROM s.cpv5 "
        "OR m.tender_value IS DISTINCT FROM (s.tender_value_kop * 0.01::DECIMAL(3,2))::DECIMAL(18,2) "
        "OR m.award_value IS DISTINCT FROM (s.award_value_kop * 0.01::DECIMAL(3,2))::DECIMAL(18,2)",
        "Каталог і silver містять неузгоджені реквізити або суми",
    )
    _require_zero(
        connection,
        "SELECT COUNT(*) FROM mart WHERE NOT safe_id(supplier_id_hash)",
        "Каталог містить незнеособлені ідентифікатори постачальників",
    )
    _require_zero(
        connection,
        "SELECT COUNT(*) FROM silver WHERE NOT safe_id(supplier_id)",
        "Silver містить незнеособлені ідентифікатори",
    )
    _require_zero(
        connection,
        "SELECT COUNT(*) FROM (SELECT UNNEST(supplier_ids) AS code FROM silver) WHERE NOT safe_id(code)",
        "Список постачальників містить незнеособлені ідентифікатори",
    )
    _require_zero(
        connection,
        "SELECT COUNT(*) FROM mart m LEFT JOIN features f USING (tender_id) "
        "WHERE m.score_final IS NOT NULL AND f.tender_id IS NULL",
        "Для скорованої процедури відсутнє походження ознак",
    )


def _verify_explanations(
    connection: duckdb.DuckDBPyConnection, model_id: str, feature_names: list[str], batch_size: int
) -> None:
    model = connection.execute("SELECT score_final, indicators FROM mart WHERE score_final IS NOT NULL")
    while rows := model.fetchmany(batch_size):
        for score, payload in rows:
            try:
                explanation = ExplanationPayload.model_validate_json(payload)
            except ValidationError as exc:
                raise SchemaError("Некоректна структура замороженого пояснення") from exc
            if explanation.model_id != model_id:
                raise SchemaError("Модель пояснення відрізняється від прийнятого артефакту")
            if set(explanation.contributions) != set(feature_names):
                raise SchemaError("Склад пояснення відрізняється від прийнятої моделі")
            contributions = {
                name: FeatureContribution(value=item.value, contribution=item.contribution, observed=item.observed)
                for name, item in explanation.contributions.items()
            }
            verify_explanation(
                ScoreExplanation(
                    model_id=model_id,
                    explanation_space=explanation.explanation_space,
                    base_value=explanation.base_value,
                    raw_score=explanation.raw_score,
                    output_link=explanation.output_link,
                    contributions=contributions,
                ),
                feature_names=tuple(contributions),
                score=score,
            )


def _export(connection: duckdb.DuckDBPyConnection, directory: Path) -> dict[str, ProductFile]:
    return export_tables(connection, directory, PRODUCT_TABLES)


def export_tables(
    connection: duckdb.DuckDBPyConnection, directory: Path, tables: Iterable[ProductTable]
) -> dict[str, ProductFile]:
    """Експортує проєкції в Parquet, відсортовані за ключем, після перевірки унікальності ключа."""
    files: dict[str, ProductFile] = {}
    for table in tables:
        spec = table.copy
        columns = ", ".join(spec.columns)
        keys = ", ".join(table.key)
        path = directory / spec.file_name
        with _build_stage(f"export:{spec.name}"):
            _require_zero(
                connection,
                f"SELECT COUNT(*) FROM (SELECT {keys} FROM {spec.name} GROUP BY {keys} HAVING COUNT(*) > 1)",
                f"Неунікальний ключ проєкції {spec.name}",
            )
            connection.execute(
                f"COPY (SELECT {columns} FROM {spec.name} ORDER BY {keys}) "
                f"TO '{as_literal(path)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            files[spec.name] = ProductFile(
                sha256=file_sha256(path), rows=_scalar(connection, f"SELECT COUNT(*) FROM {spec.name}")
            )
    return files


def verify_product_bundle(directory: Path) -> ProductManifest:
    """Перевіряє завершеність і незмінність усіх файлів публікації."""
    try:
        manifest = ProductManifest.model_validate_json((directory / "manifest.json").read_text(encoding="utf-8"))
        if set(manifest.source_sha256) != {
            *_ACCEPTED_INPUTS,
            *_EXTERNAL_INPUTS,
            "accepted_manifest",
            "snapshot_manifest",
        }:
            raise SchemaError("Manifest містить неповний або невідомий інвентар входів")
        if set(manifest.files) != {t.copy.name for t in PRODUCT_TABLES}:
            raise SchemaError("Неповний набір продуктових проєкцій")
        for table in PRODUCT_TABLES:
            path = directory / table.copy.file_name
            if file_sha256(path) != manifest.files[table.copy.name].sha256:
                raise SchemaError(f"Продуктовий файл змінився: {table.copy.name}")
        if manifest.assets != {filename: manifest.source_sha256[name] for filename, name in _ASSETS.items()}:
            raise SchemaError("Продуктові метадані не належать прийнятим джерелам")
        for filename, expected_hash in manifest.assets.items():
            if file_sha256(directory / filename) != expected_hash:
                raise SchemaError(f"Продуктові метадані змінилися: {filename}")
        if json.loads((directory / "coverage.json").read_text(encoding="utf-8")) != manifest.coverage:
            raise SchemaError("Coverage відрізняється від manifest")
        expected = _dataset_id(manifest.source_sha256, manifest.builder_sha256)
        if manifest.dataset_id != expected:
            raise SchemaError("Ідентичність продуктового набору не збігається")
        model = ProductModel.model_validate_json((directory / "model.json").read_text(encoding="utf-8"))
        if (
            model.model_id != manifest.model_id
            or manifest.model_sha256 != manifest.source_sha256["model"]
            or model.feature_names != manifest.feature_names
            or model.training_window.start != manifest.training_start
            or model.training_window.end != manifest.training_end
        ):
            raise SchemaError("Метадані manifest відрізняються від замороженої моделі")
        return manifest
    except (OSError, ValueError) as exc:
        raise SchemaError("Невалідний продуктовий manifest") from exc


def _dataset_id(sources: dict[str, str], builder: str) -> str:
    return hashlib.sha256(json.dumps({"sources": sources, "builder": builder}, sort_keys=True).encode()).hexdigest()


def _product_builder_id(stratification: Stratification) -> str:
    # Параметри страт входять у ідентичність набору: інші межі дають інші рядки при тих самих джерелах.
    return hashlib.sha256((_builder_digest() + stratification.model_dump_json()).encode()).hexdigest()


def build_product_views(sources: ProductSources, output_root: Path, options: ProductOptions) -> Path:
    """Будує незалежні продуктові проєкції без зміни прийнятих наукових артефактів."""
    with _build_stage("source_validation"):
        _check_sources(sources)
    hashes = {name: artifact.sha256 for name, artifact in sources.artifacts.items()}
    builder = _product_builder_id(options.stratification)
    destination = output_root / _dataset_id(hashes, builder)
    if any(destination.resolve().is_relative_to(sources.artifacts[k].path.resolve().parent) for k in _ACCEPTED_INPUTS):
        raise SchemaError("Продуктові файли повинні зберігатися окремо від прийнятих входів")
    if destination.exists():
        verify_product_bundle(destination)
        return destination
    model = ProductModel.model_validate_json(sources.artifacts["model"].path.read_text(encoding="utf-8"))
    model_id = model.model_id
    output_root.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix=".building-", dir=output_root) as temporary:
            stage = Path(temporary)
            bundle = stage / "bundle"
            bundle.mkdir()
            with product_workspace(sources, options, stage) as connection:
                dimension_dir = stage / "dimensions"
                with _build_stage("dimensions"):
                    build_dimensions(
                        sources.artifacts["mart"].path,
                        sources.artifacts["dimension_sources"].path.parent,
                        dimension_dir,
                    )
                for name in ("cpv", "region"):
                    connection.execute(
                        f"CREATE VIEW dimension_{name} AS SELECT * FROM "
                        f"read_parquet('{as_literal(dimension_dir / f'dim_{name}.parquet')}')"
                    )
                with _build_stage("explanation_validation"):
                    _verify_explanations(connection, model_id, model.feature_names, options.batch_size)
                _execute_product_sql(connection)
                _materialize_concentration(connection)
                with _build_stage("tender_features"):
                    create_tender_features_view(connection)
                with _build_stage("export"):
                    files = _export(connection, bundle)
                with _build_stage("coverage"):
                    coverage = _coverage(connection)
                period = connection.execute("SELECT MIN(regime_date), MAX(regime_date) FROM catalog").fetchone()
                if period is None:
                    raise SchemaError("Не визначено часові межі каталогу")
            with _build_stage("source_revalidation"):
                _check_sources(sources)
            for filename, name in _ASSETS.items():
                shutil.copyfile(sources.artifacts[name].path, bundle / filename)
            manifest = ProductManifest(
                dataset_id=destination.name,
                built_at=datetime.now(UTC),
                model_id=model_id,
                model_sha256=hashes["model"],
                source_sha256=hashes,
                builder_sha256=builder,
                files=files,
                coverage=coverage,
                assets={filename: hashes[name] for filename, name in _ASSETS.items()},
                feature_names=model.feature_names,
                training_start=model.training_window.start,
                training_end=model.training_window.end,
                period_from=period[0],
                period_to=period[1],
                stratification=options.stratification,
            )
            (bundle / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
            (bundle / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
            with _build_stage("bundle_validation"):
                verify_product_bundle(bundle)
            with _build_stage("publication"):
                bundle.rename(destination)
    except (duckdb.Error, OSError, ValueError) as exc:
        raise SchemaError(
            "Побудова продуктових вітрин не завершена під час підготовки або завершення набору.\n"
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return destination


def _coverage(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    queries = {
        "suppressed_buyer_identifiers": (
            "SELECT COUNT(*) FROM mart WHERE buyer_id IS NOT NULL AND NOT legal_id(buyer_id)"
        ),
        "suppressed_procuring_entity_identifiers": (
            "SELECT COUNT(*) FROM mart WHERE procuring_entity_id IS NOT NULL AND NOT legal_id(procuring_entity_id)"
        ),
        "catalog": "SELECT COUNT(*) FROM fact_tender",
        "scored": "SELECT COUNT(*) FROM fact_tender WHERE score_final IS NOT NULL",
        "unknown_buyer": "SELECT COUNT(*) FROM fact_tender WHERE buyer_id IS NULL",
        "unknown_cpv_names": "SELECT COUNT(*) FROM product_cpv WHERE NOT known",
        "unknown_region_names": "SELECT COUNT(*) FROM product_region WHERE NOT known",
        "ambiguous_supplier_attribution": "SELECT COUNT(*) FROM events WHERE NOT attribution_known",
        "unlinked_monitorings": "SELECT COUNT(*) FROM monitorings m ANTI JOIN catalog c ON m.tender_id = c.tender_id",
        "cpv_uncovered": "SELECT COUNT(*) FROM catalog c ANTI JOIN product_cpv d USING (cpv5) WHERE c.cpv5 IS NOT NULL",
        "region_uncovered": (
            "SELECT COUNT(*) FROM catalog c ANTI JOIN product_region d USING (region) WHERE c.region IS NOT NULL"
        ),
    }
    coverage = {name: _scalar(connection, query) for name, query in queries.items()}
    if coverage["cpv_uncovered"] or coverage["region_uncovered"] or not coverage["catalog"]:
        raise SchemaError("Порожній каталог або непокриті ключі довідників")
    return coverage
