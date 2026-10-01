import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from varta.core.pipeline import compatibility_source_sha256, git_state
from varta.services.analysis.evidence_manifest._config import (
    CHECKS,
    EvidenceConfig,
    EvidenceEntry,
    EvidenceRoots,
    Status,
    resolve_path,
)
from varta.services.analysis.evidence_manifest._facts import (
    ArtifactFact,
    _display_hash,
    _hash_check_reasons,
    _load_latest_pipeline_runs,
    _own_timestamp,
    _resolve_provenance,
    artifact_fact,
)

_ATTRITION_FOLD: Final[str] = "reused_2025"
_PIPELINE_RUNS_PATH: Final[str] = "data/meta/pipeline_runs.jsonl"
_OFFENDING_STATUSES: Final[frozenset[Status]] = frozenset(
    {"missing", "stale", "source_mismatch", "missing_provenance", "frozen_changed"}
)


@dataclass(slots=True, frozen=True)
class EntryResult:
    """Зберігає результати верифікації окремого запису карти доказів."""

    entry: EvidenceEntry
    status: Status
    reasons: tuple[str, ...]
    artifacts: tuple[ArtifactFact, ...]

    def as_dict(self) -> dict[str, Any]:
        """Конвертує результат верифікації запису у словник метрик."""
        return {
            "id": self.entry.id,
            "chapter": self.entry.chapter,
            "kind": self.entry.kind,
            "artifact": list(self.entry.artifact),
            "command": self.entry.command,
            "upstream": list(self.entry.upstream),
            "population": self.entry.population,
            "window": self.entry.window,
            "label_policy": self.entry.label_policy,
            "model": self.entry.model,
            "historical": self.entry.historical,
            "compatible_source_sha256": list(self.entry.compatible_source_sha256),
            "compatible_current_sha256": self.entry.compatible_current_sha256,
            "compatible_artifact_sha256": self.entry.compatible_artifact_sha256,
            "source_compatibility_reason": self.entry.source_compatibility_reason,
            "status": self.status,
            "reasons": list(self.reasons),
            "artifacts": [fact.as_dict() for fact in self.artifacts],
            "input_hash": _display_hash(self.artifacts),
        }


def _verify_source_compatibility(
    entry: EvidenceEntry,
    mismatched: list[ArtifactFact],
    current_source_sha256: str,
    node_facts: dict[str, ArtifactFact],
    roots: EvidenceRoots,
) -> tuple[Status, tuple[str, ...]]:
    """Перевіряє умови сумісності для артефактів із розбіжністю хешу вихідного коду."""
    if entry.compatible_current_sha256 != compatibility_source_sha256():
        return "source_mismatch", ("поточний код не відповідає стану, для якого перевірено сумісність",)

    locked = entry.compatible_artifact_sha256 or {}
    changed = [fact.path for fact in mismatched if locked.get(fact.path) != fact.sha256]
    if changed:
        return "source_mismatch", (f"сумісні артефакти змінилися або не зафіксовані: {changed}",)

    compatible = frozenset(entry.compatible_source_sha256)
    incompatible = [fact for fact in mismatched if fact.source_sha256 not in compatible]
    if incompatible:
        return "source_mismatch", tuple(
            f"{fact.path}: source_sha256 {(fact.source_sha256 or '')[:12]} != поточний "
            f"{current_source_sha256[:12]} і не зареєстрований як сумісний"
            for fact in incompatible
        )

    hash_reasons = _hash_check_reasons(entry, node_facts, roots)
    if hash_reasons:
        return "stale", hash_reasons

    observed = ", ".join(sorted({(fact.source_sha256 or "")[:12] for fact in mismatched}))
    return "source_compatible", (f"source_sha256 {observed} прийнято явно: {entry.source_compatibility_reason}",)


def _computed_status(
    entry: EvidenceEntry,
    artifacts: tuple[ArtifactFact, ...],
    upstream_timestamps: dict[str, str | None],
    current_source_sha256: str,
    node_facts: dict[str, ArtifactFact],
    roots: EvidenceRoots,
) -> tuple[Status, tuple[str, ...]]:
    """Визначає статус обчислюваного запису на основі свіжості та валідації джерел."""
    missing_paths = [fact.path for fact in artifacts if not fact.exists]
    if missing_paths:
        return "missing", tuple(f"відсутній артефакт: {path}" for path in missing_paths)

    if entry.historical:
        return "historical", ()

    unresolved = [fact.path for fact in artifacts if fact.timestamp is None]
    if unresolved:
        return "missing_provenance", tuple(
            f"немає мітки часу: ні власного JSON-поля, ні пари-JSON запису, ні кроку в pipeline_runs.jsonl - {path}"
            for path in unresolved
        )

    own_ts = _own_timestamp(artifacts)
    stale_reasons = [
        f"апстрім {upstream_id} новіший за запис ({upstream_ts} > {own_ts})"
        for upstream_id in entry.upstream
        if own_ts is not None
        and (upstream_ts := upstream_timestamps.get(upstream_id)) is not None
        and upstream_ts > own_ts
    ]
    if stale_reasons:
        return "stale", tuple(stale_reasons)

    if not current_source_sha256:
        return "source_mismatch", ("поточний source_sha256 порожній: Git або робоче дерево недоступні",)

    without_source = [fact.path for fact in artifacts if fact.source_sha256 is None]
    if without_source:
        return "source_mismatch", ("немає source_sha256 для звірки (записаний до появи поля)",)

    mismatched = [
        fact for fact in artifacts if fact.source_sha256 is not None and fact.source_sha256 != current_source_sha256
    ]
    if mismatched:
        return _verify_source_compatibility(entry, mismatched, current_source_sha256, node_facts, roots)

    hash_reasons = _hash_check_reasons(entry, node_facts, roots)
    if hash_reasons:
        return "stale", hash_reasons

    return "ok", ()


def _frozen_status(
    entry: EvidenceEntry, artifacts: tuple[ArtifactFact, ...], node_facts: dict[str, ArtifactFact], roots: EvidenceRoots
) -> tuple[Status, tuple[str, ...]]:
    """Визначає статус замороженого запису шляхом контрольної звірки хешів."""
    missing_paths = [fact.path for fact in artifacts if not fact.exists]
    if missing_paths:
        return "missing", tuple(f"відсутній артефакт: {path}" for path in missing_paths)

    if not entry.hash_checks:
        return "frozen_changed", ("frozen_input не має жодної hash_check: існування файлу не доводить незмінність",)

    reasons = tuple(_hash_check_reasons(entry, node_facts, roots))
    if reasons:
        return "frozen_changed", reasons

    return "frozen_verified", ()


def _attrition(roots: EvidenceRoots) -> dict[str, Any]:
    """Розраховує різницю розмірів когорти між попереднім та фінальним маніфестами спліту."""
    previous_path = resolve_path(roots, "reports/tables/split_cohort_manifest_v3.json")
    final_path = resolve_path(roots, "reports/tables/split_cohort_manifest_v3_final.json")
    previous_block = _attrition_block(previous_path)
    final_block = _attrition_block(final_path)

    result: dict[str, Any] = {
        "fold": _ATTRITION_FOLD,
        "note": "лише порахована атриція когорти: split_cohort_manifest_v3 не зберігає ідентифікатори тендерів "
        "фолду, тому overlap можливий тільки на рівні кількостей, не на рівні id",
        "previous": previous_block,
        "final": final_block,
    }

    if previous_block is not None and final_block is not None:
        result["eval_rows_delta"] = final_block["n_evaluation_rows"] - previous_block["n_evaluation_rows"]
        result["labeled_intersection_delta"] = (
            final_block["n_labeled_intersection"] - previous_block["n_labeled_intersection"]
        )

    return result


def _attrition_block(path: Path) -> dict[str, Any] | None:
    """Витягує метрики когорти із вказаного JSON-маніфесту спліту."""
    if not path.exists():
        return None

    payload = json.loads(path.read_text(encoding="utf-8"))
    for block in payload.get("blocks", []):
        if block.get("block_id") == _ATTRITION_FOLD:
            return {
                "source": path.as_posix(),
                "n_evaluation_rows": block.get("n_evaluation_rows"),
                "n_labeled_intersection": block.get("n_labeled_intersection"),
                "n_train_rows": block.get("n_train_rows"),
                "n_train_labeled": block.get("n_train_labeled"),
            }
    return None


@dataclass(slots=True, frozen=True)
class ManifestReport:
    """Зберігає підсумковий звіт аудиту карти доказів та стан цілісності репозиторію."""

    generated_at: str
    git_sha: str
    git_dirty: bool
    source_sha256: str
    entries: tuple[EntryResult, ...]
    data_nodes: dict[str, ArtifactFact]
    checks: tuple[str, ...]
    attrition: dict[str, Any]
    accepted: bool
    offenders: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Конвертує структуру маніфесту у формат підсумкового JSON-звіту."""
        return {
            "generated_at": self.generated_at,
            "git_sha": self.git_sha,
            "git_dirty": self.git_dirty,
            "source_sha256": self.source_sha256,
            "checks": list(self.checks),
            "attrition": self.attrition,
            "data_nodes": {node_id: fact.as_dict() for node_id, fact in self.data_nodes.items()},
            "entries": [result.as_dict() for result in self.entries],
            "accepted": self.accepted,
            "offenders": list(self.offenders),
        }


def evaluate(config: EvidenceConfig, roots: EvidenceRoots) -> ManifestReport:
    """Виконує повний аудит цілісності, свіжості та походження карти доказів."""
    git_sha, git_dirty, source_sha256 = git_state()

    nodes = config.data_nodes.values()
    node_facts = {node.id: artifact_fact(resolve_path(roots, node.path)) for node in nodes}
    producer_facts = {node.id: artifact_fact(resolve_path(roots, node.producer)) for node in nodes}
    node_timestamps = {node_id: fact.timestamp for node_id, fact in producer_facts.items()}

    pipeline_runs = _load_latest_pipeline_runs(resolve_path(roots, _PIPELINE_RUNS_PATH))

    raw_entry_artifacts = {
        entry.id: tuple(artifact_fact(resolve_path(roots, rel)) for rel in entry.artifact) for entry in config.entries
    }
    entry_artifacts = {
        entry.id: _resolve_provenance(raw_entry_artifacts[entry.id], entry.step, pipeline_runs)
        for entry in config.entries
    }
    entry_timestamps = {entry_id: _own_timestamp(artifacts) for entry_id, artifacts in entry_artifacts.items()}
    upstream_timestamps = node_timestamps | entry_timestamps

    results: dict[str, EntryResult] = {}
    for entry in config.entries:
        artifacts = entry_artifacts[entry.id]
        if entry.kind == "frozen_input":
            status, reasons = _frozen_status(entry, artifacts, node_facts, roots)
        else:
            status, reasons = _computed_status(entry, artifacts, upstream_timestamps, source_sha256, node_facts, roots)
        results[entry.id] = EntryResult(entry=entry, status=status, reasons=reasons, artifacts=artifacts)

    offenders = tuple(entry_id for entry_id, result in results.items() if result.status in _OFFENDING_STATUSES)

    return ManifestReport(
        generated_at=datetime.now(UTC).isoformat(),
        git_sha=git_sha,
        git_dirty=git_dirty,
        source_sha256=source_sha256,
        entries=tuple(results[entry.id] for entry in config.entries),
        data_nodes=node_facts,
        checks=CHECKS,
        attrition=_attrition(roots),
        accepted=not offenders,
        offenders=offenders,
    )
