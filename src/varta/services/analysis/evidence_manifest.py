"""Зведений маніфест доказів дисертації: узгодженість, повнота й походження артефактів перед фіксацією чисел."""

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from varta.core.exceptions import SchemaError
from varta.core.pipeline import compatibility_source_sha256, git_state

_REPO_ROOT: Final = Path(__file__).resolve().parents[4]
# Старі writers (silver/gold/indicators/scoring_models до провенансу, freeze-scorer) не мають єдиної
# назви мітки часу - перевіряються по черзі, першою знайденою перемагає.
_TIMESTAMP_FIELDS: Final[tuple[str, ...]] = ("generated_at", "fitted_at", "created_at")
_ATTRITION_FOLD: Final = "reused_2025"
_PIPELINE_RUNS_PATH: Final = "data/meta/pipeline_runs.jsonl"

Status = Literal[
    "ok",
    "source_compatible",
    "missing",
    "stale",
    "source_mismatch",
    "historical",
    "missing_provenance",
    "frozen_verified",
    "frozen_changed",
]
EntryKind = Literal["computed", "frozen_input"]

CHECKS: Final[tuple[str, ...]] = (
    "a: кожен артефакт запису існує на диску",
    "b: мітка часу кожного upstream-продюсера не пізніша за мітку самого запису (лише kind=computed)",
    "c: source_sha256 неісторичного computed-запису дорівнює поточному git_state(); виняток - лише явно "
    "зареєстрований compatible_source_sha256 для конкретного запису з непорожнім обґрунтуванням, після всіх "
    "перевірок свіжості й hash_checks",
    "provenance: артефакт без власного JSON бере мітку й source_sha256 з пари-JSON у тому самому записі, "
    "інакше - з останнього ok-запису відповідного кроку в data/meta/pipeline_runs.jsonl; немає жодного - "
    "missing_provenance. mtime диска як джерело мітки не використовується (OneDrive переписує його при синхронізації)",
    "frozen_input: замість (b)/(c) - sha256 цілі кожної hash_check дорівнює значенню за key_path у "
    "reference_artifact; будь-яка розбіжність - frozen_changed",
    "attrition: атриція когорти reused_2025 між split_cohort_manifest_v3.json і split_cohort_manifest_v3_final.json "
    "(лише кількості - split_cohort_manifest_v3.json не зберігає id тендерів фолду)",
)


@dataclass(slots=True, frozen=True)
class DataNode:
    """Похідний файл даних поза reports/: parquet-шар чи модельний артефакт із власним продюсером метрик."""

    id: str
    path: str
    producer: str


@dataclass(slots=True, frozen=True)
class HashCheck:
    """Hash-звірка: sha256 цілі має дорівнювати значенню key_path у довідковому JSON."""

    reference_artifact: str
    key_path: tuple[str, ...]
    target: str


@dataclass(slots=True, frozen=True)
class EvidenceEntry:
    """Один рядок карти доказів дисертації: артефакт(и), похідна команда й контекст вибірки."""

    id: str
    chapter: str
    artifact: tuple[str, ...]
    command: str
    upstream: tuple[str, ...]
    population: str
    window: str
    label_policy: str
    model: str
    historical: bool = False
    kind: EntryKind = "computed"
    hash_checks: tuple[HashCheck, ...] = ()
    compatible_source_sha256: tuple[str, ...] = ()
    source_compatibility_reason: str | None = None
    compatible_current_sha256: str | None = None
    compatible_artifact_sha256: dict[str, str] | None = None
    # Крок pipeline_runs.jsonl, з якого береться provenance артефактів без власного JSON (рисунки/таблиці)
    step: str | None = None


@dataclass(slots=True, frozen=True)
class EvidenceConfig:
    """Розібраний config/thesis_evidence_v1.json: довідники вузлів даних і записів карти доказів."""

    data_nodes: dict[str, DataNode]
    entries: tuple[EvidenceEntry, ...]


@dataclass(slots=True, frozen=True)
class EvidenceRoots:
    """Три корені для резолву відносних шляхів конфігу; CLI будує їх із Settings, сервіс Settings не знає."""

    data_dir: Path
    reports_dir: Path
    repo_root: Path = _REPO_ROOT


def _parse_hash_check(payload: dict[str, Any]) -> HashCheck:
    """Розбирає один об'єкт hash_checks конфігу."""
    return HashCheck(
        reference_artifact=str(payload["reference_artifact"]),
        key_path=tuple(str(p) for p in payload["key_path"]),
        target=str(payload["target"]),
    )


def load_config(path: Path) -> EvidenceConfig:
    """Читає й валідує config/thesis_evidence_v1.json; посилання на невідомий id - помилка конфігурації."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_nodes = payload["data_nodes"]
    node_ids = [str(node["id"]) for node in raw_nodes]
    duplicate_node_ids = sorted({node_id for node_id in node_ids if node_ids.count(node_id) > 1})
    if duplicate_node_ids:
        raise SchemaError(f"thesis_evidence: повторні id вузлів даних - {duplicate_node_ids}")
    data_nodes = {
        str(node["id"]): DataNode(id=str(node["id"]), path=str(node["path"]), producer=str(node["producer"]))
        for node in raw_nodes
    }
    entries = tuple(
        EvidenceEntry(
            id=str(item["id"]),
            chapter=str(item["chapter"]),
            artifact=tuple(str(p) for p in item["artifact"]),
            command=str(item["command"]),
            upstream=tuple(str(u) for u in item.get("upstream", ())),
            population=str(item["population"]),
            window=str(item["window"]),
            label_policy=str(item["label_policy"]),
            model=str(item["model"]),
            historical=bool(item.get("historical", False)),
            kind=item.get("kind", "computed"),
            hash_checks=tuple(_parse_hash_check(check) for check in item.get("hash_checks", ())),
            compatible_source_sha256=tuple(str(value) for value in item.get("compatible_source_sha256", ())),
            source_compatibility_reason=item.get("source_compatibility_reason"),
            compatible_current_sha256=item.get("compatible_current_sha256"),
            compatible_artifact_sha256=item.get("compatible_artifact_sha256"),
            step=item.get("step"),
        )
        for item in payload["entries"]
    )
    entry_ids = [entry.id for entry in entries]
    duplicate_entry_ids = sorted({entry_id for entry_id in entry_ids if entry_ids.count(entry_id) > 1})
    if duplicate_entry_ids:
        raise SchemaError(f"thesis_evidence: повторні id записів - {duplicate_entry_ids}")
    known_ids = set(data_nodes) | {entry.id for entry in entries}
    for entry in entries:
        unknown = [ref for ref in entry.upstream if ref not in known_ids]
        if unknown:
            raise SchemaError(f"thesis_evidence: запис {entry.id} посилається на невідомий upstream {unknown}")
        if entry.kind not in ("computed", "frozen_input"):
            raise SchemaError(f"thesis_evidence: запис {entry.id} має невідомий kind {entry.kind!r}")
        if entry.compatible_source_sha256 and entry.kind != "computed":
            raise SchemaError(f"thesis_evidence: запис {entry.id} задає сумісність source для kind={entry.kind}")
        if entry.compatible_source_sha256 and not entry.source_compatibility_reason:
            raise SchemaError(f"thesis_evidence: запис {entry.id} задає compatible_source_sha256 без обґрунтування")
        if entry.compatible_source_sha256 and (
            not entry.compatible_current_sha256 or not entry.compatible_artifact_sha256
        ):
            raise SchemaError(f"thesis_evidence: запис {entry.id} не фіксує поточний код і всі сумісні артефакти")
        invalid_sources = [
            value
            for value in entry.compatible_source_sha256
            if len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
        ]
        if invalid_sources:
            raise SchemaError(f"thesis_evidence: запис {entry.id} має невалідний compatible_source_sha256")
    duplicate_ids = {entry.id for entry in entries if entry.id in data_nodes}
    if duplicate_ids:
        raise SchemaError(f"thesis_evidence: id перетинаються між data_nodes і entries - {sorted(duplicate_ids)}")
    return EvidenceConfig(data_nodes=data_nodes, entries=entries)


@dataclass(slots=True, frozen=True)
class ArtifactFact:
    """Стан одного файлу артефакту на диску: хеш, розмір і власна мітка часу (лише з полів JSON, без mtime)."""

    path: str
    exists: bool
    sha256: str | None
    size_bytes: int | None
    timestamp: str | None
    timestamp_source: str
    source_sha256: str | None
    payload: dict[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        """Факти артефакту у форматі метрик; payload не входить - він уже розкладений полями вище й у entry."""
        return {
            "path": self.path,
            "exists": self.exists,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "timestamp": self.timestamp,
            "timestamp_source": self.timestamp_source,
            "source_sha256": self.source_sha256,
        }


def resolve_path(roots: EvidenceRoots, relative: str) -> Path:
    """Шлях конфігу (posix-рядок від кореня репозиторію) через корені Settings, а не хардкодом data-каталогів."""
    parts = Path(relative).parts
    if not parts:
        raise SchemaError("thesis_evidence: порожній шлях артефакту")
    if parts[0] == "data":
        return roots.data_dir.joinpath(*parts[1:])
    if parts[0] == "reports":
        return roots.reports_dir.joinpath(*parts[1:])
    return roots.repo_root.joinpath(*parts)


def _file_sha256(path: Path) -> str:
    """sha256 вмісту файлу; читається блоками - gold-parquet може бути завеликим для памʼяті."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def artifact_fact(path: Path) -> ArtifactFact:
    """Факти одного артефакту: тільки JSON несе власну мітку часу й source_sha256.

    mtime диска як резервне джерело мітки не використовується: синхронізація OneDrive переписує mtime
    файлів, що не змінювалися, і тихо підмінила б свіжість. Артефакт без власного JSON лишається без
    timestamp/source_sha256 тут - їх резолвить `_resolve_provenance` з контексту запису чи pipeline_runs.jsonl.
    """
    rel = path.as_posix()
    if not path.exists():
        return ArtifactFact(rel, False, None, None, None, "missing", None, None)
    sha = _file_sha256(path)
    size = path.stat().st_size
    timestamp: str | None = None
    timestamp_source = "none"
    source_sha256: str | None = None
    payload: dict[str, Any] | None = None
    if path.suffix == ".json":
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SchemaError(f"thesis_evidence: {path} не є валідним JSON") from exc
        if isinstance(parsed, dict):
            payload = parsed
            for field_name in _TIMESTAMP_FIELDS:
                value = payload.get(field_name)
                if isinstance(value, str):
                    timestamp, timestamp_source = value, f"field:{field_name}"
                    break
            raw_source = payload.get("source_sha256")
            source_sha256 = raw_source if isinstance(raw_source, str) else None
    return ArtifactFact(rel, True, sha, size, timestamp, timestamp_source, source_sha256, payload)


@dataclass(slots=True, frozen=True)
class PipelineRunRecord:
    """Останній ok-запис одного кроку з data/meta/pipeline_runs.jsonl - джерело provenance без власного JSON."""

    step: str
    finished_at: str
    source_sha256: str


def _load_latest_pipeline_runs(path: Path) -> dict[str, PipelineRunRecord]:
    """Останній `status == "ok"` запис кожного кроку; файл append-only, тому останній у порядку - найновіший."""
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
    """JSON-артефакт запису з власною міткою часу; md/csv/png-артефакти власної не мають."""
    for fact in artifacts:
        if fact.exists and fact.path.endswith(".json") and fact.timestamp is not None:
            return fact
    return None


def _resolve_provenance(
    artifacts: tuple[ArtifactFact, ...], step: str | None, pipeline_runs: dict[str, PipelineRunRecord]
) -> tuple[ArtifactFact, ...]:
    """Доповнює факти без власної мітки часу: спершу пара-JSON того самого запису, інакше pipeline_runs.jsonl."""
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
    """Найраніша мітка серед артефактів запису - песимістична оцінка «коли запис справді готовий»."""
    timestamps = [fact.timestamp for fact in artifacts if fact.timestamp is not None]
    return min(timestamps) if timestamps else None


def _display_hash(artifacts: tuple[ArtifactFact, ...]) -> str | None:
    """sha256 метаданого артефакту (12 символів) для колонки «input hash»; інакше перший наявний файл."""
    metadata = _metadata_fact(artifacts)
    candidate = metadata.sha256 if metadata is not None else next((a.sha256 for a in artifacts if a.exists), None)
    return candidate[:12] if candidate is not None else None


@dataclass(slots=True, frozen=True)
class EntryResult:
    """Перевірений запис карти доказів: статус, причини й факти по кожному його артефакту."""

    entry: EvidenceEntry
    status: Status
    reasons: tuple[str, ...]
    artifacts: tuple[ArtifactFact, ...]

    def as_dict(self) -> dict[str, Any]:
        """Результат запису у форматі метрик."""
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


def _computed_status(
    entry: EvidenceEntry,
    artifacts: tuple[ArtifactFact, ...],
    upstream_timestamps: dict[str, str | None],
    current_source_sha256: str,
    node_facts: dict[str, ArtifactFact],
    roots: EvidenceRoots,
) -> tuple[Status, tuple[str, ...]]:
    """Перевірки (a)-(c) плюс provenance-резолюція для запису kind=computed."""
    missing_paths = [fact.path for fact in artifacts if not fact.exists]
    if missing_paths:
        return "missing", tuple(f"відсутній артефакт: {p}" for p in missing_paths)
    if entry.historical:
        # Історичний запис не тримається стандарту свіжості: він навмисно описує стару фіксовану вибірку.
        return "historical", ()

    unresolved = [fact.path for fact in artifacts if fact.timestamp is None]
    if unresolved:
        return "missing_provenance", tuple(
            f"немає мітки часу: ні власного JSON-поля, ні пари-JSON запису, ні кроку в pipeline_runs.jsonl - {p}"
            for p in unresolved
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
        if entry.compatible_current_sha256 != compatibility_source_sha256():
            return "source_mismatch", ("поточний код не відповідає стану, для якого перевірено сумісність",)
        locked = entry.compatible_artifact_sha256 or {}
        changed = [fact.path for fact in artifacts if locked.get(fact.path) != fact.sha256]
        if changed:
            return "source_mismatch", (f"сумісні артефакти змінилися або не зафіксовані: {changed}",)
        compatible = set(entry.compatible_source_sha256)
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
    hash_reasons = _hash_check_reasons(entry, node_facts, roots)
    if hash_reasons:
        return "stale", hash_reasons
    return "ok", ()


def _lookup_key_path(payload: dict[str, Any] | None, key_path: tuple[str, ...]) -> str | None:
    """Значення за вкладеним шляхом ключів у JSON-payload; None, якщо шлях не існує чи не рядок."""
    current: Any = payload
    for key in key_path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current if isinstance(current, str) else None


def _resolve_hash_target(target: str, node_facts: dict[str, ArtifactFact], roots: EvidenceRoots) -> ArtifactFact:
    """Ціль hash_check: спершу вузол даних за id, інакше відносний шлях артефакту."""
    if target in node_facts:
        return node_facts[target]
    return artifact_fact(resolve_path(roots, target))


def _frozen_status(
    entry: EvidenceEntry, artifacts: tuple[ArtifactFact, ...], node_facts: dict[str, ArtifactFact], roots: EvidenceRoots
) -> tuple[Status, tuple[str, ...]]:
    """kind=frozen_input: замість свіжості й source_sha256 - рівність sha256 з зафіксованим у заморозці значенням."""
    missing_paths = [fact.path for fact in artifacts if not fact.exists]
    if missing_paths:
        return "missing", tuple(f"відсутній артефакт: {p}" for p in missing_paths)
    if not entry.hash_checks:
        return "frozen_changed", ("frozen_input не має жодної hash_check: існування файлу не доводить незмінність",)

    reasons = list(_hash_check_reasons(entry, node_facts, roots))
    if reasons:
        return "frozen_changed", tuple(reasons)
    return "frozen_verified", ()


def _hash_check_reasons(
    entry: EvidenceEntry, node_facts: dict[str, ArtifactFact], roots: EvidenceRoots
) -> tuple[str, ...]:
    """Звіряє всі декларативні хеші запису; використовується і frozen, і похідними артефактами."""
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
            reasons.append(
                f"{check.target}: sha256 диска ({target_sha}) != "
                f"{'.'.join(check.key_path)} у {check.reference_artifact} ({declared[:12]})"
            )
    return tuple(reasons)


def _attrition(roots: EvidenceRoots) -> dict[str, Any]:
    """Атриція когорти reused_2025 між попереднім і фінальним split_cohort_manifest_v3."""
    previous_path = resolve_path(roots, "reports/tables/split_cohort_manifest_v3.json")
    final_path = resolve_path(roots, "reports/tables/split_cohort_manifest_v3_final.json")
    result: dict[str, Any] = {
        "fold": _ATTRITION_FOLD,
        "note": "лише порахована атриція когорти: split_cohort_manifest_v3 не зберігає ідентифікатори тендерів "
        "фолду, тому overlap можливий тільки на рівні кількостей, не на рівні id",
        "previous": _attrition_block(previous_path),
        "final": _attrition_block(final_path),
    }
    previous_block, final_block = result["previous"], result["final"]
    if previous_block is not None and final_block is not None:
        result["eval_rows_delta"] = final_block["n_evaluation_rows"] - previous_block["n_evaluation_rows"]
        result["labeled_intersection_delta"] = (
            final_block["n_labeled_intersection"] - previous_block["n_labeled_intersection"]
        )
    return result


def _attrition_block(path: Path) -> dict[str, Any] | None:
    """Блок reused_2025 з одного split_cohort_manifest_v3*.json; None, якщо файл ще не з'явився."""
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    blocks = payload.get("blocks", [])
    for block in blocks:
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
    """Повний прогін перевірки: усі записи, вузли даних і глобальний вердикт."""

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
        """Маніфест у форматі reports/metrics/final_run_manifest.json."""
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


_OFFENDING_STATUSES: Final = ("missing", "stale", "source_mismatch", "missing_provenance", "frozen_changed")


def evaluate(config: EvidenceConfig, roots: EvidenceRoots) -> ManifestReport:
    """Перевіряє всю карту доказів: існування, свіжість/провенанс для computed, hash-звірку для frozen_input."""
    git_sha, git_dirty, source_sha256 = git_state()

    node_facts = {node.id: artifact_fact(resolve_path(roots, node.path)) for node in config.data_nodes.values()}
    producer_facts = {node.id: artifact_fact(resolve_path(roots, node.producer)) for node in config.data_nodes.values()}
    # Мітка вузла даних - час його продюсера метрик: сам parquet/модельний файл не несе власної мітки.
    node_timestamps: dict[str, str | None] = {node_id: fact.timestamp for node_id, fact in producer_facts.items()}

    pipeline_runs = _load_latest_pipeline_runs(resolve_path(roots, _PIPELINE_RUNS_PATH))

    raw_entry_artifacts = {
        entry.id: tuple(artifact_fact(resolve_path(roots, rel)) for rel in entry.artifact) for entry in config.entries
    }
    entry_artifacts = {
        entry.id: _resolve_provenance(raw_entry_artifacts[entry.id], entry.step, pipeline_runs)
        for entry in config.entries
    }
    entry_timestamps: dict[str, str | None] = {
        entry_id: _own_timestamp(artifacts) for entry_id, artifacts in entry_artifacts.items()
    }
    upstream_timestamps: dict[str, str | None] = {**node_timestamps, **entry_timestamps}

    results: dict[str, EntryResult] = {}
    for entry in config.entries:
        artifacts = entry_artifacts[entry.id]
        if entry.kind == "frozen_input":
            status, reasons = _frozen_status(entry, artifacts, node_facts, roots)
        else:
            status, reasons = _computed_status(entry, artifacts, upstream_timestamps, source_sha256, node_facts, roots)
        results[entry.id] = EntryResult(entry=entry, status=status, reasons=reasons, artifacts=artifacts)

    offenders = tuple(entry_id for entry_id, result in results.items() if result.status in _OFFENDING_STATUSES)
    accepted = not offenders

    return ManifestReport(
        generated_at=datetime.now(UTC).isoformat(),
        git_sha=git_sha,
        git_dirty=git_dirty,
        source_sha256=source_sha256,
        entries=tuple(results[entry.id] for entry in config.entries),
        data_nodes=node_facts,
        checks=CHECKS,
        attrition=_attrition(roots),
        accepted=accepted,
        offenders=offenders,
    )


def render_markdown(report: ManifestReport) -> str:
    """reports/tables/thesis_evidence_manifest.md: один рядок на запис плюс атриція й перелік перевірок."""
    dirty_suffix = " (dirty)" if report.git_dirty else ""
    source_prefix = report.source_sha256[:12] if report.source_sha256 else "—"
    lines = [
        "# Карта доказів дисертації",
        "",
        f"Згенеровано: {report.generated_at} · git {report.git_sha or '—'}{dirty_suffix} · "
        f"source_sha256 {source_prefix}",
        f"Вердикт: {'accepted' if report.accepted else 'НЕ ПРИЙНЯТО'}",
        "",
        "| id | розділ | артефакт | популяція | вікно | label policy | модель | input hash | команда | статус |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in report.entries:
        entry = result.entry
        artifact_cell = "<br>".join(entry.artifact)
        input_hash = _display_hash(result.artifacts) or "—"
        lines.append(
            f"| {entry.id} | {entry.chapter} | {artifact_cell} | {entry.population} | {entry.window} | "
            f"{entry.label_policy} | {entry.model} | `{input_hash}` | `{entry.command}` | {result.status} |"
        )
    lines += ["", "## Атриція когорти reused_2025", ""]
    previous, final = report.attrition.get("previous"), report.attrition.get("final")
    if previous is None or final is None:
        lines.append(
            "Порівняння недоступне: "
            + ("немає попереднього прогону" if previous is None else "немає фінального прогону")
        )
    else:
        lines.append(
            f"eval rows {previous['n_evaluation_rows']} -> {final['n_evaluation_rows']} "
            f"(Δ {report.attrition.get('eval_rows_delta')}); labeled intersection "
            f"{previous['n_labeled_intersection']} -> {final['n_labeled_intersection']} "
            f"(Δ {report.attrition.get('labeled_intersection_delta')})"
        )
    lines.append(str(report.attrition.get("note", "")))
    if report.offenders:
        lines += ["", "## Порушники", ""]
        for entry_id in report.offenders:
            result = next(r for r in report.entries if r.entry.id == entry_id)
            for reason in result.reasons:
                lines.append(f"- {entry_id}: {reason}")
    lines += ["", "## Виконані перевірки", ""]
    lines += [f"- {check}" for check in report.checks]
    return "\n".join(lines) + "\n"
