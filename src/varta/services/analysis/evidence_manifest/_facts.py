import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from varta.core.exceptions import SchemaError
from varta.services.analysis.evidence_manifest._config import EvidenceEntry, EvidenceRoots, resolve_path

_TIMESTAMP_FIELDS: Final[tuple[str, ...]] = ("generated_at", "fitted_at", "created_at")


@dataclass(slots=True, frozen=True)
class ArtifactFact:
    """Зберігає стан та метадані перевірки артефакту на диску."""

    path: str
    exists: bool
    sha256: str | None
    size_bytes: int | None
    timestamp: str | None
    timestamp_source: str
    source_sha256: str | None
    payload: dict[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        """Конвертує атрибути артефакту у словник для серіалізації звіту."""
        return {
            "path": self.path,
            "exists": self.exists,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "timestamp": self.timestamp,
            "timestamp_source": self.timestamp_source,
            "source_sha256": self.source_sha256,
        }


def _file_sha256(path: Path) -> str:
    """Обчислює хеш SHA-256 файлу шляхом потокового читання байтів."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _extract_json_metadata(path: Path) -> tuple[str | None, str, str | None, dict[str, Any] | None]:
    """Витягує мітку часу, джерело мітки, хеш коду та payload із JSON-файлу."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaError(f"thesis_evidence: {path} не є валідним JSON") from exc

    if not isinstance(parsed, dict):
        return None, "none", None, None

    timestamp: str | None = None
    timestamp_source = "none"
    for field_name in _TIMESTAMP_FIELDS:
        value = parsed.get(field_name)
        if isinstance(value, str):
            timestamp, timestamp_source = value, f"field:{field_name}"
            break

    raw_source = parsed.get("source_sha256")
    source_sha256 = raw_source if isinstance(raw_source, str) else None
    return timestamp, timestamp_source, source_sha256, parsed


def artifact_fact(path: Path) -> ArtifactFact:
    """Збирає контрольні факти файлу артефакту без використання файлового mtime."""
    rel = path.as_posix()
    if not path.exists():
        return ArtifactFact(rel, False, None, None, None, "missing", None, None)

    sha = _file_sha256(path)
    size = path.stat().st_size

    if path.suffix == ".json":
        timestamp, timestamp_source, source_sha256, payload = _extract_json_metadata(path)
    else:
        timestamp, timestamp_source, source_sha256, payload = None, "none", None, None

    return ArtifactFact(rel, True, sha, size, timestamp, timestamp_source, source_sha256, payload)


@dataclass(slots=True, frozen=True)
class PipelineRunRecord:
    """Зберігає параметри успішного завершення кроку пайплайну."""

    step: str
    finished_at: str
    source_sha256: str


def _load_latest_pipeline_runs(path: Path) -> dict[str, PipelineRunRecord]:
    """Завантажує останні успішні записи виконання кроків із логу запусків."""
    if not path.exists():
        return {}

    latest: dict[str, PipelineRunRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") != "ok":
            continue

        step = record.get("step")
        finished_at = record.get("finished_at")
        source_sha256 = record.get("source_sha256")
        if isinstance(step, str) and isinstance(finished_at, str) and isinstance(source_sha256, str):
            latest[step] = PipelineRunRecord(step=step, finished_at=finished_at, source_sha256=source_sha256)

    return latest


def _metadata_fact(artifacts: tuple[ArtifactFact, ...]) -> ArtifactFact | None:
    """Знаходить перший наявний JSON-артефакт із визначеною міткою часу."""
    for fact in artifacts:
        if fact.exists and fact.path.endswith(".json") and fact.timestamp is not None:
            return fact
    return None


def _resolve_provenance(
    artifacts: tuple[ArtifactFact, ...], step: str | None, pipeline_runs: dict[str, PipelineRunRecord]
) -> tuple[ArtifactFact, ...]:
    """Доповнює відсутні мітки часу та хеші коду через парний JSON або журнал виконання."""
    paired = _metadata_fact(artifacts)
    run_record = pipeline_runs.get(step) if step is not None else None
    resolved: list[ArtifactFact] = []

    for fact in artifacts:
        if not fact.exists or fact.timestamp is not None:
            resolved.append(fact)
            continue

        if paired is not None:
            resolved.append(
                replace(
                    fact,
                    timestamp=paired.timestamp,
                    source_sha256=paired.source_sha256,
                    timestamp_source=f"paired_json:{paired.path}",
                )
            )
        elif run_record is not None:
            resolved.append(
                replace(
                    fact,
                    timestamp=run_record.finished_at,
                    source_sha256=run_record.source_sha256,
                    timestamp_source=f"pipeline_runs:{run_record.step}",
                )
            )
        else:
            resolved.append(fact)

    return tuple(resolved)


def _own_timestamp(artifacts: tuple[ArtifactFact, ...]) -> str | None:
    """Визначає найбільш ранню мітку часу серед наявних артефактів запису."""
    timestamps = [fact.timestamp for fact in artifacts if fact.timestamp is not None]
    return min(timestamps) if timestamps else None


def _display_hash(artifacts: tuple[ArtifactFact, ...]) -> str | None:
    """Повертає скорочений хеш SHA-256 ключового артефакту для відображення."""
    metadata = _metadata_fact(artifacts)
    candidate = metadata.sha256 if metadata is not None else next((a.sha256 for a in artifacts if a.exists), None)
    return candidate[:12] if candidate is not None else None


def _lookup_key_path(payload: dict[str, Any] | None, key_path: tuple[str, ...]) -> str | None:
    """Отримує рядкове значення за вкладеним шляхом ключів у JSON-структурі."""
    current: Any = payload
    for key in key_path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current if isinstance(current, str) else None


def _resolve_hash_target(target: str, node_facts: dict[str, ArtifactFact], roots: EvidenceRoots) -> ArtifactFact:
    """Повертає факт цільового артефакту за ідентифікатором вузла або відносним шляхом."""
    if target in node_facts:
        return node_facts[target]
    return artifact_fact(resolve_path(roots, target))


def _hash_check_reasons(
    entry: EvidenceEntry, node_facts: dict[str, ArtifactFact], roots: EvidenceRoots
) -> tuple[str, ...]:
    """Звіряє контрольні суми артефактів із зафіксованими значеннями у довідкових файлах."""
    reasons: list[str] = []
    for check in entry.hash_checks:
        reference = artifact_fact(resolve_path(roots, check.reference_artifact))
        if not reference.exists:
            reasons.append(f"довідковий файл відсутній: {check.reference_artifact}")
            continue

        declared = _lookup_key_path(reference.payload, check.key_path)
        if declared is None:
            reasons.append(f"ключ {'.'.join(check.key_path)} відсутній у {check.reference_artifact}")
            continue

        target = _resolve_hash_target(check.target, node_facts, roots)
        if not target.exists:
            reasons.append(f"цільовий файл відсутній: {check.target}")
            continue

        if target.sha256 != declared:
            target_sha = (target.sha256 or "")[:12]
            key_repr = ".".join(check.key_path)
            reasons.append(
                f"{check.target}: sha256 диска ({target_sha}) != "
                f"{key_repr} у {check.reference_artifact} ({declared[:12]})"
            )

    return tuple(reasons)
