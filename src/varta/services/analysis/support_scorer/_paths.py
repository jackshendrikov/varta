from dataclasses import dataclass
from pathlib import Path
from typing import Final

from varta.core.exceptions import ScoringError
from varta.domain.scoring.support import SUPPORT_MODEL_ID

__all__ = [
    "ARTIFACT_NAME",
    "BOOTSTRAP_NAME",
    "DIAGNOSTICS_NAME",
    "GOLD_DIRNAME",
    "REPLICAS_NAME",
    "RUN_MANIFEST_NAME",
    "SCORER_MANIFEST_NAME",
    "SCORES_NAME",
    "SCORING_METRICS_NAME",
    "SupportScorerPaths",
    "support_scorer_paths",
]

ARTIFACT_NAME: Final[str] = f"scorer_{SUPPORT_MODEL_ID}.json"
BOOTSTRAP_NAME: Final[str] = f"scorer_{SUPPORT_MODEL_ID}_bootstrap.json"
SCORER_MANIFEST_NAME: Final[str] = "support_scorer_manifest.json"
SCORING_METRICS_NAME: Final[str] = "support_scoring.json"
RUN_MANIFEST_NAME: Final[str] = "support_run_manifest.json"
SCORES_NAME: Final[str] = "support_scores.parquet"
DIAGNOSTICS_NAME: Final[str] = "support_diagnostics.parquet"
REPLICAS_NAME: Final[str] = "support_replicas.parquet"
GOLD_DIRNAME: Final[str] = SUPPORT_MODEL_ID.removeprefix("additive_context_")
# Імена артефактів замороженого комплекту: жоден крок цього модуля не має права їх створити чи замінити
_FROZEN_NAMES: Final[frozenset[str]] = frozenset(
    {
        "scorer_additive_context_audit_history_v1.json",
        "scorer_additive_context_v1.json",
        "accepted_scorer_manifest.json",
        "final_run_manifest.json",
        "scoring_models.json",
        "gold.json",
        "scores.parquet",
        "fact_tender.parquet",
        "mart_tender.parquet",
    }
)


@dataclass(slots=True, frozen=True)
class SupportScorerPaths:
    """Вихідні файли заморожування й скорування; жоден не збігається з артефактами замороженого комплекту."""

    artifact: Path
    bootstrap: Path
    scorer_manifest: Path
    gold_dir: Path
    scores: Path
    diagnostics: Path
    replicas: Path
    scoring_metrics: Path
    run_manifest: Path

    def __post_init__(self) -> None:
        """Відхиляє шляхи, що збігаються з іменами замороженого комплекту або виходять за окремий каталог gold."""
        named = (
            self.artifact,
            self.bootstrap,
            self.scorer_manifest,
            self.scores,
            self.diagnostics,
            self.replicas,
            self.scoring_metrics,
            self.run_manifest,
        )
        clashes = [str(path) for path in named if path.name in _FROZEN_NAMES]
        if clashes:
            raise ScoringError(f"support outputs: шлях збігається з артефактом замороженого комплекту: {clashes}")
        gold = (self.scores, self.diagnostics, self.replicas)
        if self.gold_dir.name != GOLD_DIRNAME or any(path.parent != self.gold_dir for path in gold):
            raise ScoringError(
                f"support outputs: gold-набір має лежати в окремому каталозі {GOLD_DIRNAME}, отримано {self.gold_dir}"
            )

    def freeze_outputs(self) -> tuple[Path, ...]:
        """Файли кроку заморожування."""
        return (self.artifact, self.bootstrap, self.scorer_manifest)

    def scoring_outputs(self) -> tuple[Path, ...]:
        """Файли кроку скорування без вмісту каталогу gold, яким володіє побудова вітрини."""
        return (self.scores, self.diagnostics, self.replicas, self.scoring_metrics, self.run_manifest)


def support_scorer_paths(models_dir: Path, reports_dir: Path, gold_root: Path) -> SupportScorerPaths:
    """Розкладає вихідні файли: модель у models, звіти в reports/metrics, дані в окремому підкаталозі gold."""
    metrics = reports_dir / "metrics"
    gold_dir = gold_root / GOLD_DIRNAME
    return SupportScorerPaths(
        artifact=models_dir / ARTIFACT_NAME,
        bootstrap=models_dir / BOOTSTRAP_NAME,
        scorer_manifest=metrics / SCORER_MANIFEST_NAME,
        gold_dir=gold_dir,
        scores=gold_dir / SCORES_NAME,
        diagnostics=gold_dir / DIAGNOSTICS_NAME,
        replicas=gold_dir / REPLICAS_NAME,
        scoring_metrics=metrics / SCORING_METRICS_NAME,
        run_manifest=metrics / RUN_MANIFEST_NAME,
    )
