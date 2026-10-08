import json
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

from varta.core.exceptions import ScoringError
from varta.domain.scoring.support import ModelSupport
from varta.domain.scoring.support_artifact import SupportArtifact
from varta.services.analysis.model_development.support import file_sha256

__all__ = ["build_run_manifest", "freeze_is_current", "is_current", "kopiyky_to_uah", "support_bounds_uah"]

_KOPIYKY_PER_UAH: Final[int] = 100
_NODES: Final[tuple[tuple[str, str], ...]] = (
    ("silver", "silver_tenders"),
    ("mart", "mart_tender_parquet"),
    # Ключі вузлів повторюють перелік продуктової збірки; вузол ознак і словника там названо за версією v3,
    # але береться за шляхом, тож тут стоять файли v4
    ("indicators", "indicators_v3_parquet"),
    ("audit_history_details", "audit_history_details"),
    ("artifact", "scorer_artifact"),
    ("vocabulary", "category_vocabulary_v3"),
)


def kopiyky_to_uah(value_kop: int) -> Decimal:
    """Перераховує копійки в гривні точно, без float."""
    return Decimal(value_kop).scaleb(-2)


def support_bounds_uah(support: ModelSupport) -> tuple[Decimal, Decimal]:
    """Межі підтримки в гривнях для параметрів продуктової збірки."""
    return kopiyky_to_uah(support.min_value_kop), kopiyky_to_uah(support.max_value_kop)


def _require_matches(artifact: SupportArtifact, files: Mapping[str, Path]) -> dict[str, bool]:
    """Звіряє входи з тими, на яких заморожено модель: продуктова збірка перевіряє те саме й відмовить пізніше."""
    scorer = artifact.scorer
    checks = {
        "silver_matches_artifact": file_sha256(files["silver"]) == scorer.input_sha256.get("silver"),
        "indicators_match_artifact": file_sha256(files["indicators"]) == scorer.input_sha256.get("indicators"),
        "audit_history_matches_artifact": file_sha256(files["audit_history_details"])
        == scorer.input_sha256.get("audit_history_details"),
        "vocabulary_matches_artifact": file_sha256(files["vocabulary"]) == scorer.category_vocabulary_sha256,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ScoringError(f"support run: входи не збігаються з артефактом моделі ({', '.join(failed)})")
    return checks


def build_run_manifest(
    artifact: SupportArtifact,
    files: Mapping[str, Path],
    *,
    git_sha: str,
    git_dirty: bool,
    generated_at: datetime,
    scoring: Mapping[str, Any],
) -> dict[str, Any]:
    """Маніфест у формі, яку читає збірка продуктових вітрин: вузли даних із хешами та позначка приймання.

    Позначка accepted означає, що крок сам звірив входи з артефактом; це не процедура приймання наукового комплекту.
    """
    checks = _require_matches(artifact, files)
    nodes = {node: {"path": str(files[name]), "sha256": file_sha256(files[name])} for name, node in _NODES}
    return {
        "kind": "support_run",
        "generated_at": generated_at.isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "model_id": artifact.scorer.model_id,
        "checks": checks,
        "scoring": dict(scoring),
        "data_nodes": nodes,
        "accepted": True,
        "offenders": [],
    }


def is_current(metrics_path: Path, inputs: Mapping[str, str], outputs: Mapping[str, Path]) -> bool:
    """Чи збігаються записані вхідні й вихідні хеші з наявними: тоді повторний запуск нічого б не змінив."""
    if not metrics_path.exists() or not all(path.exists() for path in outputs.values()):
        return False
    recorded = json.loads(metrics_path.read_text(encoding="utf-8"))
    if recorded.get("input_sha256") != dict(inputs):
        return False
    return all(recorded.get("output_sha256", {}).get(name) == file_sha256(path) for name, path in outputs.items())


def freeze_is_current(artifact: Path, manifest: Path, inputs: Mapping[str, str], *, bootstrap: Path) -> bool:
    """Чи заморожено артефакт і його бутстреп-репліки саме на цих входах; інший стан не перезаписується мовчки.

    Артефакт без маніфесту - перерваний запуск; маніфест без реплік - заморожування до їх появи, і повтор на тих
    самих входах детермінований; зі збіжними хешами артефакту й реплік - готовий.
    """
    if not artifact.exists() or not manifest.exists():
        return False
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    if recorded.get("freeze_inputs_sha256") != dict(inputs) or recorded.get("artifact_sha256") != file_sha256(artifact):
        raise ScoringError(
            f"support scorer: артефакт {artifact.name} уже заморожено на інших входах або змінено після "
            "заморожування; видаліть артефакт і маніфест вручну, якщо перенавчання навмисне"
        )
    expected = recorded.get("bootstrap_sha256")
    if expected is None:
        return False
    if bootstrap.exists() and file_sha256(bootstrap) == expected:
        return True
    raise ScoringError(
        f"support scorer: бутстреп-коефіцієнти {bootstrap.name} відсутні або змінені після заморожування; "
        "видаліть артефакт і маніфест вручну, якщо перенавчання навмисне"
    )
