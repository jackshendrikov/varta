import hashlib
import hmac
import json
import platform
import shutil
import subprocess
import uuid
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import polars as pl

from varta.core.config import Settings
from varta.core.exceptions import IngestError, SchemaError
from varta.core.pipeline import pipeline_step
from varta.services.analysis.enrichment_coverage import write_enrichment_coverage
from varta.services.etl.contracts import SILVER_CONTRACT, validate_layer
from varta.services.etl.enrichment_union import POLICY, build_enrichment_union, plan_inventory
from varta.services.etl.silver import build_silver

_ROOT = Path(__file__).resolve().parents[4]
_HEX_DIGITS = frozenset("0123456789abcdef")
_FORBIDDEN_PLAN_NAMES = frozenset({".", "..", "accepted"})
_STATIC_EXTERNAL_FILES = ("thresholds.csv", "procurement_segments.csv", "cpv_category_map.csv", "edrpou_validation.csv")
_STATIC_METRIC_REPORTS = ("silver", "contracts_silver", "enrichment_coverage")


def file_sha256(path: Path) -> str:
    """Обчислює дайджест вмісту файлу за алгоритмом SHA-256."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, payload: object) -> None:
    """Зберігає серіалізований об'єкт у JSON-файл за вказаним шляхом."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    path.write_text(f"{serialized}\n", encoding="utf-8")


def _copy_checked(source: Path, target: Path, expected_hash: str) -> None:
    """Копіює файл та верифікує цілісність копії за очікуваним SHA-256."""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if file_sha256(target) != expected_hash:
        raise SchemaError(f"Вхідний файл змінився під час побудови snapshot: {source.name}")


def _source_files() -> dict[str, Path]:
    """Збирає відносні шляхи та посилання на всі вихідні файли репозиторію."""
    files = {path.relative_to(_ROOT).as_posix(): path for path in (_ROOT / "src" / "varta").rglob("*.py")}
    for directory, pattern in (("sql", "*.sql"), ("config", "*")):
        files.update({p.relative_to(_ROOT).as_posix(): p for p in (_ROOT / directory).glob(pattern) if p.is_file()})
    for name in ("pyproject.toml", "uv.lock", "Justfile"):
        path = _ROOT / name
        if path.exists():
            files[name] = path
    return dict(sorted(files.items()))


def _git_evidence() -> dict[str, Any]:
    """Отримує актуальний хеш коміту та статус робочого дерева Git."""
    try:
        command = ["git", "-c", f"safe.directory={_ROOT.as_posix()}"]
        head = subprocess.run([*command, "rev-parse", "HEAD"], cwd=_ROOT, capture_output=True, check=False, timeout=5)
        status = subprocess.run(
            [*command, "status", "--porcelain"], cwd=_ROOT, capture_output=True, check=False, timeout=5
        )
        return {
            "sha": head.stdout.decode().strip() if head.returncode == 0 else None,
            "dirty": bool(status.stdout) if status.returncode == 0 else None,
        }
    except (OSError, subprocess.TimeoutExpired):
        return {"sha": None, "dirty": None}


def _comparison_baseline(settings: Settings, fallback: Path) -> tuple[Path, str | None]:
    """Визначає базовий файл silver до першого accepted snapshot у ланцюжку маніфестів."""
    manifest_path = settings.paths.reports_dir / "metrics" / "data_snapshot_manifest.json"
    if not manifest_path.exists():
        return fallback, None
    seen: set[str] = set()
    while manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        snapshot_id = manifest.get("snapshot_id")
        if not isinstance(snapshot_id, str) or snapshot_id in seen:
            raise SchemaError("Ланцюжок accepted snapshots містить некоректний або циклічний manifest")
        seen.add(snapshot_id)
        snapshot = settings.paths.data_dir / "snapshots" / snapshot_id
        previous_manifest = snapshot / "previous" / "metrics" / "data_snapshot_manifest.json"
        if not previous_manifest.exists():
            baseline = snapshot / "previous" / "tenders.parquet"
            if not baseline.exists():
                raise SchemaError("У першому accepted snapshot немає початкового silver baseline")
            return baseline, snapshot_id
        manifest_path = previous_manifest
    return fallback, None


def _resolve_plans(settings: Settings, plans: list[str] | None) -> list[str]:
    """Валідує та повертає впорядкований список назв планів збагачення."""
    if plans:
        chosen = sorted(set(plans))
    else:
        bronze_api = settings.paths.bronze_dir / "api"
        chosen = sorted(p.parent.name for p in bronze_api.glob("*/tenders.parquet") if p.parent.name != "accepted")
    if not chosen or any(not p or p in _FORBIDDEN_PLAN_NAMES or "/" in p or "\\" in p for p in chosen):
        raise IngestError("Укажи розібрані source-плани; accepted зарезервовано, шляхи заборонені")
    return chosen


def _collect_inputs(settings: Settings, chosen: list[str]) -> dict[str, Path]:
    """Збирає словник очікуваних вхідних артефактів для фіксації у snapshot."""
    data = settings.paths.data_dir
    bronze = settings.paths.bronze_dir
    reports = settings.paths.reports_dir

    inputs: dict[str, Path] = {
        "bronze/tenders.parquet": bronze / "tenders.parquet",
        "bronze/census/feed_census.parquet": bronze / "census" / "feed_census.parquet",
        **{f"bronze/api/{p}/tenders.parquet": bronze / "api" / p / "tenders.parquet" for p in chosen},
    }
    for name in _STATIC_EXTERNAL_FILES:
        inputs[f"external/{name}"] = data / "external" / name

    monitoring = bronze / "audit" / "monitoring_index.parquet"
    if monitoring.exists():
        inputs["bronze/audit/monitoring_index.parquet"] = monitoring

    for plan in chosen:
        raw_plan = settings.paths.raw_api_dir / plan / "plan.jsonl"
        if raw_plan.exists():
            inputs[f"raw/api/{plan}/plan.jsonl"] = raw_plan
        for kind in ("crawl", "parse"):
            report_path = reports / "metrics" / f"{kind}_{plan}.json"
            if report_path.exists():
                inputs[f"reports/metrics/{kind}_{plan}.json"] = report_path

    missing = [key for key, path in inputs.items() if not path.is_file()]
    if missing:
        raise IngestError(f"Відсутні входи snapshot: {', '.join(missing)}")
    return inputs


def _build_parameters(settings: Settings) -> dict[str, Any]:
    """Формує метадані середовища виконання та параметри пайплайну для хешування."""
    pipeline = settings.pipeline
    key_fingerprint = hmac.new(
        pipeline.pii_hash_pepper.get_secret_value().encode(), b"varta-snapshot-key-v1", hashlib.sha256
    ).hexdigest()
    return {
        "runtime": {"python": platform.python_version(), "polars": version("polars"), "duckdb": version("duckdb")},
        "train_start": str(pipeline.pipeline_train_start),
        "train_end": str(pipeline.pipeline_train_end),
        "test_year": pipeline.pipeline_test_year,
        "seed": pipeline.pipeline_seed,
        "scaler_version": pipeline.scaler_version,
        "label_policy": "addressed-active-declined-v1",
        "resolver_version": "source-and-external-sha256",
        "policy": POLICY,
        "pii_key_fingerprint": key_fingerprint,
    }


def _copy_historical_files(settings: Settings, staging: Path) -> dict[str, str]:
    """Копіює попередні артефакти silver та метрик у транзитну теку збереження."""
    historical: dict[str, str] = {}
    previous = settings.paths.data_dir / "silver" / "tenders.parquet"
    if previous.exists():
        h_hash = file_sha256(previous)
        historical["previous/tenders.parquet"] = h_hash
        _copy_checked(previous, staging / "previous" / "tenders.parquet", h_hash)
    for path in sorted((settings.paths.reports_dir / "metrics").glob("*.json")):
        key = f"previous/metrics/{path.name}"
        m_hash = file_sha256(path)
        historical[key] = m_hash
        _copy_checked(path, staging / key, m_hash)
    return historical


@pipeline_step("accepted-enrichment")
def accept_enrichment(settings: Settings, *, plans: list[str] | None = None) -> dict[str, Any]:
    """Створює незмінний ретроспективний snapshot збагачення та публікує валідований шар silver."""
    _recover_promotion(settings)
    chosen = _resolve_plans(settings, plans)
    inputs = _collect_inputs(settings, chosen)
    hashes = {key: file_sha256(path) for key, path in sorted(inputs.items())}
    code = _source_files()
    code_hashes = {key: file_sha256(path) for key, path in code.items()}

    identity = {"inputs": hashes, "parameters": _build_parameters(settings), "source_files": code_hashes}
    snapshot_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    snapshot = settings.paths.data_dir / "snapshots" / snapshot_id
    manifest_path = snapshot / "manifest.json"
    if manifest_path.exists():
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        _publish(snapshot, manifest, settings)
        return manifest

    staging = settings.paths.data_dir / "snapshots" / f".building-{uuid.uuid4().hex}"
    staging.mkdir(parents=True)
    # Зберігає невдалі побудови для ізольованої діагностики без перетирання accepted manifest.
    for key, path in inputs.items():
        _copy_checked(path, staging / "inputs" / key, hashes[key])
    for key, path in code.items():
        _copy_checked(path, staging / "source" / key, code_hashes[key])

    previous_silver = settings.paths.data_dir / "silver" / "tenders.parquet"
    baseline_path, baseline_snapshot_id = _comparison_baseline(settings, previous_silver)
    historical = _copy_historical_files(settings, staging)

    inp = staging / "inputs"
    source_paths = {p: inp / "bronze" / "api" / p / "tenders.parquet" for p in chosen}
    union = build_enrichment_union(
        source_paths,
        {p: hashes[f"bronze/api/{p}/tenders.parquet"] for p in chosen},
        staging / "api" / "tenders.parquet",
        inp / "bronze" / "tenders.parquet",
    )
    silver = staging / "silver" / "tenders.parquet"
    report = build_silver(
        inp / "bronze" / "tenders.parquet",
        inp / "bronze" / "census" / "feed_census.parquet",
        staging / "api" / "tenders.parquet",
        inp / "external",
        silver,
        staging / "source" / "sql" / "silver_tenders.sql",
        expected_enriched=union["expected_enriched_rows"],
        pii_hash_pepper=settings.pipeline.pii_hash_pepper,
    )
    if report.enriched_rows != union["expected_enriched_rows"]:
        raise SchemaError("Кількість enriched у accepted silver відрізняється від перетину union із каркасом")

    columns = {rule.column for rule in SILVER_CONTRACT.rules}
    columns.update(rule.not_null_when for rule in SILVER_CONTRACT.rules if rule.not_null_when is not None)
    contract = validate_layer(SILVER_CONTRACT, pl.read_parquet(silver, columns=sorted(columns)))

    output_reports = staging / "reports"
    _write_json(output_reports / "silver.json", report.as_metrics())
    _write_json(output_reports / "contracts_silver.json", contract.as_metrics())

    labels = inp / "bronze" / "audit" / "monitoring_index.parquet"
    write_enrichment_coverage(
        silver,
        labels if labels.exists() else None,
        baseline_path if baseline_path.exists() else None,
        output_reports,
        train_start=settings.pipeline.pipeline_train_start,
        train_end=settings.pipeline.pipeline_train_end,
        test_year=settings.pipeline.pipeline_test_year,
    )

    outputs = {
        path.relative_to(staging).as_posix(): file_sha256(path)
        for folder in ("api", "silver", "reports")
        for path in sorted((staging / folder).rglob("*"))
        if path.is_file()
    }
    manifest = {
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "created_at": datetime.now(UTC).isoformat(),
        "snapshot_mode": "retrospective",
        "prospective_eligible": False,
        "observation_time": None,
        "observation_time_reason": "історичний fetched_at не записувався",
        "identity": identity,
        "git": _git_evidence(),
        "plans": {p: plan_inventory(p, inp, inp / "reports", union["parsed_rows_by_plan"][p]) for p in chosen},
        "union": union,
        "historical_files": historical,
        "comparison_baseline": {
            "origin_snapshot_id": baseline_snapshot_id,
            "sha256": file_sha256(baseline_path) if baseline_path.exists() else None,
            "meaning": "silver до першого accepted union у локальному ланцюжку",
        },
        "outputs": outputs,
        "command": "uv run varta etl silver --plan accepted " + " ".join(f"--source-plan {p}" for p in chosen),
        "downstream_status": "indicators, scores, gold і аналітичні звіти потребують нового прогону",
    }
    _write_json(staging / "manifest.json", manifest)
    staging.rename(snapshot)
    _publish(snapshot, manifest, settings)
    return manifest


def restore_enrichment(settings: Settings, snapshot_id: str) -> dict[str, Any]:
    """Відновлює та повторно публікує артефакти зазначеного snapshot за його ID."""
    if len(snapshot_id) != 64 or set(snapshot_id) - _HEX_DIGITS:
        raise IngestError("Snapshot ID має бути 64-символьним SHA256 у нижньому регістрі")
    snapshot = settings.paths.data_dir / "snapshots" / snapshot_id
    manifest_file = snapshot / "manifest.json"
    if not manifest_file.is_file():
        raise IngestError("Маніфест snapshot не знайдено")
    manifest: dict[str, Any] = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest["snapshot_id"] != snapshot_id:
        raise SchemaError("Ідентичність маніфесту snapshot не збігається")
    _publish(snapshot, manifest, settings)
    return manifest


def _targets(settings: Settings) -> dict[str, Path]:
    """Повертає словник зіставлення артефактів snapshot із цільовими шляхами публікації."""
    return {
        "silver/tenders.parquet": settings.paths.data_dir / "silver" / "tenders.parquet",
        "api/tenders.parquet": settings.paths.bronze_dir / "api" / "accepted" / "tenders.parquet",
        **{
            f"reports/{name}.json": settings.paths.reports_dir / "metrics" / f"{name}.json"
            for name in _STATIC_METRIC_REPORTS
        },
        "reports/cohort_attrition.md": settings.paths.reports_dir / "tables" / "cohort_attrition.md",
        "manifest.json": settings.paths.reports_dir / "metrics" / "data_snapshot_manifest.json",
    }


def _recover_promotion(settings: Settings) -> None:
    """Відновлює цілісність цільових директорій після перерваної або аварійної транзакції."""
    transaction = settings.paths.data_dir / "snapshots" / ".promotion"
    journal = transaction / "journal.json"
    if journal.exists():
        entries = json.loads(journal.read_text(encoding="utf-8"))
        targets = _targets(settings)
        for entry in entries:
            target = targets[entry["source"]]
            if entry["existed"]:
                shutil.copyfile(transaction / entry["backup"], target)
            else:
                target.unlink(missing_ok=True)
        journal.unlink()
    if transaction.exists():
        for path in transaction.iterdir():
            path.unlink()
        transaction.rmdir()


def _publish(snapshot: Path, manifest: dict[str, Any], settings: Settings) -> None:
    """Атомарно переносить готові артефакти зі snapshot у цільові системні директорії."""
    _recover_promotion(settings)
    identity_hash = hashlib.sha256(json.dumps(manifest["identity"], sort_keys=True).encode()).hexdigest()
    if identity_hash != manifest["snapshot_id"]:
        raise SchemaError("Контрольна сума ідентичності маніфесту snapshot не збігається")
    for name, expected in manifest["outputs"].items():
        if file_sha256(snapshot / name) != expected:
            raise SchemaError(f"Артефакт accepted snapshot змінився: {name}")

    targets = _targets(settings)
    transaction = settings.paths.data_dir / "snapshots" / ".promotion"
    transaction.mkdir(parents=True)
    entries: list[dict[str, Any]] = []
    try:
        for index, (source, target) in enumerate(targets.items()):
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = manifest["outputs"].get(source) or file_sha256(snapshot / source)
            _copy_checked(snapshot / source, transaction / f"new-{index}", expected)
            existed = target.exists()
            if existed:
                shutil.copyfile(target, transaction / f"old-{index}")
            entries.append({"source": source, "existed": existed, "backup": f"old-{index}"})

        _write_json(transaction / "journal.tmp", entries)
        (transaction / "journal.tmp").replace(transaction / "journal.json")

        for index, target in enumerate(targets.values()):
            # Копіювання у тій самій файловій системі гарантує атомарність replace.
            temporary = target.with_name(f"{target.name}.promotion.tmp")
            try:
                shutil.copyfile(transaction / f"new-{index}", temporary)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        (transaction / "journal.json").unlink()
    finally:
        _recover_promotion(settings)
