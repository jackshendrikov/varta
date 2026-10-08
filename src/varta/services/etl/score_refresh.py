import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from varta.core.exceptions import SchemaError
from varta.core.sql_utils import as_literal
from varta.db.product_schema import ProductTable
from varta.db.score_refresh_schema import FACT_REFRESHED, REFRESH_TABLES, RefreshTable
from varta.repository.models import DEFAULT_PER_BUYER
from varta.services.etl._product_models import ProductManifest, ProductOptions
from varta.services.etl._score_refresh_models import RefreshManifest
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.product_views import _ASSETS, _build_stage, _require_zero, export_tables, verify_product_bundle

MANIFEST_NAME = "score_refresh_manifest.json"
_COMPARED = tuple(column for column in FACT_REFRESHED if column != "indicators")
# Входи, від яких залежить бал; решта (silver, моніторинги, довідники) мусить збігатися з попередньою публікацією
_STATIC_DRIFT = "Статичні колонки fact_tender відрізняються від попередньої публікації; потрібна повна публікація"
_SCORE_DEPENDENT_INPUTS = frozenset({"accepted_manifest", "features", "mart", "model"})
# Жорстка межа розливу на диск: поганий план падає з помилкою, а не заповнює том
_MAX_TEMP_DIRECTORY_SIZE = "40GB"


def _delta_id(base_dataset_id: str, sources: dict[str, str], builder: str) -> str:
    payload = {"base": base_dataset_id, "sources": sources, "builder": builder}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _builder_id(target: ProductManifest) -> str:
    """Збірка дельти залежить від збірки цільового набору (код вітрин і страти), власного коду та контракту таблиць."""
    own = (
        Path(__file__),
        Path(__file__).with_name("product_views.py"),
        Path(__file__).with_name("_score_refresh_models.py"),
        Path(__file__).parents[2] / "db" / "score_refresh_schema.py",
    )
    return hashlib.sha256((target.builder_sha256 + "".join(file_sha256(path) for path in own)).encode()).hexdigest()


def _require_equal_inputs(goal: ProductManifest, base: ProductManifest) -> None:
    """Входи, незалежні від бала, мусять збігатися, інакше нерефрешені дані дельти не тотожні попереднім."""
    names = set(goal.source_sha256) | set(base.source_sha256)
    differing = sorted(
        name for name in names - _SCORE_DEPENDENT_INPUTS if goal.source_sha256.get(name) != base.source_sha256.get(name)
    )
    if differing:
        raise SchemaError(
            f"Входи, незалежні від бала, відрізняються від попередньої публікації: {', '.join(differing)}; "
            "потрібна повна публікація"
        )


def _parquet_columns(connection: duckdb.DuckDBPyConnection, path: Path) -> set[str]:
    cursor = connection.execute("SELECT * FROM read_parquet(?) LIMIT 0", [str(path)])
    return {item[0] for item in cursor.description}


def _open_diff_connection(options: ProductOptions, spill: Path) -> duckdb.DuckDBPyConnection:
    """Відкриває in-memory з'єднання з обмеженими пам'яттю, потоками та розливом на диск."""
    connection = duckdb.connect(
        ":memory:",
        config={
            "memory_limit": f"{options.memory_limit_mb}MB",
            "threads": options.threads,
            "temp_directory": str(spill),
            "preserve_insertion_order": False,
        },
    )
    connection.execute(f"SET max_temp_directory_size = '{_MAX_TEMP_DIRECTORY_SIZE}'")
    return connection


def _register_target(connection: duckdb.DuckDBPyConnection, target: Path) -> None:
    """Відкриває файли цільової публікації як подання; Parquet читається лише проєкцією потрібних колонок."""
    for table in REFRESH_TABLES:
        path = as_literal(target / f"{table.target}.parquet")
        connection.execute(f"CREATE VIEW {table.target} AS SELECT * FROM read_parquet('{path}')")


def _require_static_fact_equal(connection: duckdb.DuckDBPyConnection, previous: Path, available: set[str]) -> None:
    """Колонки fact_tender, що не оновлюються, мусять збігатися з попередньою публікацією рядок у рядок."""
    names = [row[0] for row in connection.execute("DESCRIBE fact_tender").fetchall()]
    static = [name for name in names if name not in FACT_REFRESHED and name != "tender_id"]
    if set(static) != available - set(FACT_REFRESHED) - {"tender_id"}:
        raise SchemaError(_STATIC_DRIFT)
    # Потокова агрегація без з'єднання: сума 64-бітних хешів рядків (разом із ключем) не залежить від порядку
    row = ", ".join(["tender_id", *static])
    digest = f"SELECT COUNT(*), COALESCE(SUM(hash({row})::HUGEINT), 0) FROM "
    new = connection.execute(f"{digest}fact_tender").fetchone()
    old = connection.execute(f"{digest}read_parquet(?)", [str(previous)]).fetchone()
    if new != old:
        raise SchemaError(_STATIC_DRIFT)


def _prepare_fact_diff(connection: duckdb.DuckDBPyConnection, table: RefreshTable, previous: Path) -> None:
    """Порівнює нові бали й страти з попередньою публікацією; різниця містить і рядки, що втратили бал."""
    path = previous / "fact_tender.parquet"
    available = _parquet_columns(connection, path)
    if not {"tender_id", "indicators"} <= available:
        raise SchemaError("Попередній fact_tender не містить tender_id або indicators")
    types = {name: kind for name, kind, *_ in connection.execute("DESCRIBE fact_tender").fetchall()}
    # Колонка, якої не було в старій публікації, вважається порожньою, тож рядок із її значенням потрапляє в дельту
    projection = ", ".join(c if c in available else f"NULL::{types[c]} AS {c}" for c in _COMPARED)
    # Широкий JSON індикаторів у з'єднання не потрапляє: порівнюються лише його md5 і вузькі скалярні колонки
    connection.execute(
        "CREATE TABLE new_fact_hash AS SELECT tender_id, md5(indicators::VARCHAR) AS indicators_md5, "
        f"{', '.join(_COMPARED)} FROM fact_tender"
    )
    connection.execute(
        "CREATE TABLE previous_fact_hash AS SELECT tender_id, md5(indicators::VARCHAR) AS indicators_md5, "
        f"{projection} FROM read_parquet(?)",
        [str(path)],
    )
    _require_zero(
        connection,
        "SELECT COUNT(*) FROM new_fact_hash n FULL JOIN previous_fact_hash o ON o.tender_id = n.tender_id "
        "WHERE n.tender_id IS NULL OR o.tender_id IS NULL",
        "Сукупність процедур відрізняється від попередньої публікації; потрібна повна публікація",
    )
    _require_static_fact_equal(connection, path, available)
    changed = " OR ".join(f"n.{c} IS DISTINCT FROM o.{c}" for c in (*_COMPARED, "indicators_md5"))
    connection.execute(
        "CREATE TABLE changed_fact_ids AS SELECT n.tender_id FROM new_fact_hash n "
        f"JOIN previous_fact_hash o ON o.tender_id = n.tender_id WHERE {changed}"
    )
    connection.execute("DROP TABLE new_fact_hash")
    connection.execute("DROP TABLE previous_fact_hash")
    columns = ", ".join(f"n.{c}" for c in table.copy.columns)
    # Широкі рядки лишаються поданням над Parquet і читаються потоково лише під час експорту
    connection.execute(
        f"CREATE VIEW {table.copy.name} AS SELECT {columns} FROM fact_tender n "
        "SEMI JOIN changed_fact_ids c ON c.tender_id = n.tender_id"
    )


def _prepare_features_diff(connection: duckdb.DuckDBPyConnection, table: RefreshTable, previous: Path) -> None:
    """Залишає лише ті JSON ознак, що відрізняються від збережених у попередній публікації."""
    # Через з'єднання проходять лише tender_id і md5 JSON; сам JSON читається тільки для змінених рядків
    connection.execute(
        "CREATE TABLE new_features_hash AS SELECT tender_id, md5(features::VARCHAR) AS features_md5 "
        "FROM tender_features"
    )
    connection.execute(
        "CREATE TABLE previous_features_hash AS SELECT tender_id, md5(features::VARCHAR) AS features_md5 "
        "FROM read_parquet(?)",
        [str(previous / "tender_features.parquet")],
    )
    _require_zero(
        connection,
        "SELECT COUNT(*) FROM new_features_hash n FULL JOIN previous_features_hash o ON o.tender_id = n.tender_id "
        "WHERE n.tender_id IS NULL OR o.tender_id IS NULL",
        "Склад ознак відрізняється від попередньої публікації; потрібна повна публікація",
    )
    connection.execute(
        "CREATE TABLE changed_features_ids AS SELECT n.tender_id FROM new_features_hash n "
        "JOIN previous_features_hash o ON o.tender_id = n.tender_id "
        "WHERE n.features_md5 IS DISTINCT FROM o.features_md5"
    )
    connection.execute("DROP TABLE new_features_hash")
    connection.execute("DROP TABLE previous_features_hash")
    connection.execute(
        f"CREATE VIEW {table.copy.name} AS SELECT n.tender_id, n.features FROM tender_features n "
        "SEMI JOIN changed_features_ids c ON c.tender_id = n.tender_id"
    )


def _prepare_aggregate(connection: duckdb.DuckDBPyConnection, table: RefreshTable, previous: Path) -> None:
    """Копіює малий агрегат цілі; ключі та колонки, незалежні від бала, мусять збігатися з попередніми."""
    path = as_literal(previous / f"{table.target}.parquet")
    same_key = " AND ".join(f"n.{key} = o.{key}" for key in table.key)
    static = " OR ".join(f"n.{column} IS DISTINCT FROM o.{column}" for column in table.static)
    _require_zero(
        connection,
        f"SELECT COUNT(*) FROM {table.target} n FULL JOIN read_parquet('{path}') o ON {same_key} "
        f"WHERE n.{table.key[0]} IS NULL OR o.{table.key[0]} IS NULL OR {static}",
        f"Агрегат {table.target} відрізняється від попередньої публікації в колонках, незалежних від бала",
    )
    columns = ", ".join(table.copy.columns)
    connection.execute(f"CREATE TABLE {table.copy.name} AS SELECT {columns} FROM {table.target}")


def build_score_refresh(target: Path, previous: Path, output_root: Path, options: ProductOptions) -> Path:
    """Будує дельту балів між двома повними публікаціями: змінені рядки та малі агрегати."""
    with _build_stage("bundle_verification"):
        goal = verify_product_bundle(target)
        base = verify_product_bundle(previous)
        if goal.stratification is None:
            raise SchemaError("Цільова публікація не містить параметрів страт")
        if goal.coverage["catalog"] != base.coverage["catalog"]:
            raise SchemaError("Кількість процедур відрізняється від попередньої публікації")
    _require_equal_inputs(goal, base)
    builder = _builder_id(goal)
    delta_id = _delta_id(base.dataset_id, goal.source_sha256, builder)
    destination = output_root / f"score_refresh_{delta_id}"
    if destination.exists():
        verify_refresh_bundle(destination)
        return destination
    output_root.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix=".building-", dir=output_root) as temporary:
            stage = Path(temporary)
            bundle = stage / "bundle"
            bundle.mkdir()
            with _open_diff_connection(options, stage / "spill") as connection:
                _register_target(connection, target)
                for table in REFRESH_TABLES:
                    with _build_stage(f"diff:{table.target}"):
                        if table.target == "fact_tender":
                            _prepare_fact_diff(connection, table, previous)
                        elif table.target == "tender_features":
                            _prepare_features_diff(connection, table, previous)
                        else:
                            _prepare_aggregate(connection, table, previous)
                with _build_stage("export"):
                    files = export_tables(connection, bundle, [ProductTable(t.copy, t.key) for t in REFRESH_TABLES])
            for filename in _ASSETS:
                shutil.copyfile(target / filename, bundle / filename)
            manifest = RefreshManifest(
                delta_id=delta_id,
                base_dataset_id=base.dataset_id,
                target_dataset_id=goal.dataset_id,
                base_model_id=base.model_id,
                base_model_sha256=base.model_sha256,
                base_scored=base.coverage["scored"],
                built_at=datetime.now(UTC),
                model_id=goal.model_id,
                model_sha256=goal.model_sha256,
                source_sha256=goal.source_sha256,
                builder_sha256=builder,
                files=files,
                coverage={"catalog": goal.coverage["catalog"], "scored": goal.coverage["scored"]},
                assets=goal.assets,
                feature_names=goal.feature_names,
                training_start=goal.training_start,
                training_end=goal.training_end,
                stratification=goal.stratification,
                per_buyer=DEFAULT_PER_BUYER,
            )
            (bundle / MANIFEST_NAME).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
            with _build_stage("bundle_validation"):
                verify_refresh_bundle(bundle)
            with _build_stage("publication"):
                bundle.rename(destination)
    except (duckdb.Error, OSError, ValueError) as exc:
        raise SchemaError(
            f"Побудова дельти балів не завершена; готовий набір не опубліковано.\n{type(exc).__name__}: {exc}"
        ) from exc
    return destination


def read_refresh_manifest(directory: Path) -> RefreshManifest:
    """Читає manifest дельти без хешування її файлів; повна перевірка лишається за verify_refresh_bundle."""
    try:
        return RefreshManifest.model_validate_json((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SchemaError("Невалідний manifest дельти балів") from exc


def verify_refresh_bundle(directory: Path) -> RefreshManifest:
    """Перевіряє повноту й незмінність файлів дельти та ідентичність її походження."""
    try:
        manifest = read_refresh_manifest(directory)
        if set(manifest.files) != {table.copy.name for table in REFRESH_TABLES}:
            raise SchemaError("Неповний набір файлів дельти")
        for table in REFRESH_TABLES:
            if file_sha256(directory / table.copy.file_name) != manifest.files[table.copy.name].sha256:
                raise SchemaError(f"Файл дельти змінився: {table.copy.name}")
        if manifest.assets != {filename: manifest.source_sha256[name] for filename, name in _ASSETS.items()}:
            raise SchemaError("Метадані дельти не належать її джерелам")
        for filename, expected in manifest.assets.items():
            if file_sha256(directory / filename) != expected:
                raise SchemaError(f"Метадані дельти змінилися: {filename}")
        if manifest.model_sha256 != manifest.source_sha256["model"]:
            raise SchemaError("Хеш моделі не збігається з джерелами дельти")
        if manifest.delta_id != _delta_id(manifest.base_dataset_id, manifest.source_sha256, manifest.builder_sha256):
            raise SchemaError("Ідентичність дельти не збігається")
        return manifest
    except (OSError, ValueError, KeyError) as exc:
        raise SchemaError("Невалідний manifest дельти балів") from exc


__all__ = ["MANIFEST_NAME", "build_score_refresh", "read_refresh_manifest", "verify_refresh_bundle"]
