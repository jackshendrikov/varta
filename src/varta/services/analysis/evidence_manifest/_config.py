import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from varta.core.exceptions import SchemaError

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[5]
_HEX_DIGITS: Final[frozenset[str]] = frozenset("0123456789abcdef")
_VALID_KINDS: Final[frozenset[str]] = frozenset({"computed", "frozen_input"})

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
    """Зберігає опис похідного файлу даних та ідентифікатор його продюсера."""

    id: str
    path: str
    producer: str


@dataclass(slots=True, frozen=True)
class HashCheck:
    """Визначає параметри звірки контрольної суми цільового файлу з еталонним значенням."""

    reference_artifact: str
    key_path: tuple[str, ...]
    target: str


@dataclass(slots=True, frozen=True)
class EvidenceEntry:
    """Містить метадані артефакту карти доказів, контекст вибірки та вимоги верифікації."""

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
    step: str | None = None


@dataclass(slots=True, frozen=True)
class EvidenceConfig:
    """Зберігає валідовані вузли даних та реєстр записів карти доказів."""

    data_nodes: dict[str, DataNode]
    entries: tuple[EvidenceEntry, ...]


@dataclass(slots=True, frozen=True)
class EvidenceRoots:
    """Визначає кореневі каталоги для резолву відносних шляхів артефактів."""

    data_dir: Path
    reports_dir: Path
    repo_root: Path = _REPO_ROOT


def _parse_hash_check(payload: dict[str, Any]) -> HashCheck:
    """Парсить словник конфігурації у валідний екземпляр `HashCheck`."""
    return HashCheck(
        reference_artifact=str(payload["reference_artifact"]),
        key_path=tuple(str(p) for p in payload["key_path"]),
        target=str(payload["target"]),
    )


def _find_duplicates(identifiers: list[str]) -> list[str]:
    """Знаходить повторювані ідентифікатори у списку за один прохід."""
    return sorted(item for item, count in Counter(identifiers).items() if count > 1)


def _validate_entry_rules(entry: EvidenceEntry, known_ids: set[str]) -> None:
    """Перевіряє коректність параметрів сумісності та зв'язків окремого запису."""
    unknown = [ref for ref in entry.upstream if ref not in known_ids]
    if unknown:
        raise SchemaError(f"thesis_evidence: запис {entry.id} посилається на невідомий upstream {unknown}")

    if entry.kind not in _VALID_KINDS:
        raise SchemaError(f"thesis_evidence: запис {entry.id} має невідомий kind {entry.kind!r}")

    if not entry.compatible_source_sha256:
        return

    if entry.kind != "computed":
        raise SchemaError(f"thesis_evidence: запис {entry.id} задає сумісність source для kind={entry.kind}")

    if not entry.source_compatibility_reason:
        raise SchemaError(f"thesis_evidence: запис {entry.id} задає compatible_source_sha256 без обґрунтування")

    if not entry.compatible_current_sha256 or not entry.compatible_artifact_sha256:
        raise SchemaError(f"thesis_evidence: запис {entry.id} не фіксує поточний код і всі сумісні артефакти")

    is_invalid_sha = any(len(val) != 64 or not set(val).issubset(_HEX_DIGITS) for val in entry.compatible_source_sha256)
    if is_invalid_sha:
        raise SchemaError(f"thesis_evidence: запис {entry.id} має невалідний compatible_source_sha256")


def load_config(path: Path) -> EvidenceConfig:
    """Завантажує та проводить повну валідацію конфігураційного файлу карти доказів."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_nodes = payload["data_nodes"]

    node_ids = [str(node["id"]) for node in raw_nodes]
    duplicate_node_ids = _find_duplicates(node_ids)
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
            compatible_source_sha256=tuple(str(val) for val in item.get("compatible_source_sha256", ())),
            source_compatibility_reason=item.get("source_compatibility_reason"),
            compatible_current_sha256=item.get("compatible_current_sha256"),
            compatible_artifact_sha256=item.get("compatible_artifact_sha256"),
            step=item.get("step"),
        )
        for item in payload["entries"]
    )

    entry_ids = [entry.id for entry in entries]
    duplicate_entry_ids = _find_duplicates(entry_ids)
    if duplicate_entry_ids:
        raise SchemaError(f"thesis_evidence: повторні id записів - {duplicate_entry_ids}")

    intersecting_ids = set(data_nodes).intersection(entry_ids)
    if intersecting_ids:
        raise SchemaError(f"thesis_evidence: id перетинаються між data_nodes і entries - {sorted(intersecting_ids)}")

    known_ids = set(data_nodes) | set(entry_ids)
    for entry in entries:
        _validate_entry_rules(entry, known_ids)

    return EvidenceConfig(data_nodes=data_nodes, entries=entries)


def resolve_path(roots: EvidenceRoots, relative: str) -> Path:
    """Транслює відносний шлях артефакту у відповідний абсолютний шлях файлової системи."""
    parts = Path(relative).parts
    if not parts:
        raise SchemaError("thesis_evidence: порожній шлях артефакту")

    match parts[0]:
        case "data":
            return roots.data_dir.joinpath(*parts[1:])
        case "reports":
            return roots.reports_dir.joinpath(*parts[1:])
        case _:
            return roots.repo_root.joinpath(*parts)
