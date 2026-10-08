import json
from pathlib import Path

from varta.core.exceptions import IngestError, ScoringError
from varta.domain.scoring.support_artifact import (
    SupportArtifact,
    deserialize_support_artifact,
    serialize_support_artifact,
)
from varta.services.analysis.model_development.support import SupportPreprocessor

__all__ = ["load_support_artifact", "persist_support_artifact", "support_preprocessor_from_artifact"]


def persist_support_artifact(artifact: SupportArtifact, path: Path) -> None:
    """Зберігає артефакт у детермінованому JSON (відсортовані ключі, LF), як і заморожений скорер."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(serialize_support_artifact(artifact), handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def load_support_artifact(path: Path) -> SupportArtifact:
    """Читає артефакт; відсутній файл - помилка входів, а не порожня модель."""
    if not path.exists():
        raise IngestError(f"Support scorer: не знайдено артефакт скорера - {path}")
    return deserialize_support_artifact(json.loads(path.read_text(encoding="utf-8")))


def support_preprocessor_from_artifact(artifact: SupportArtifact) -> SupportPreprocessor:
    """Відтворює препроцесор з артефакту й перевіряє, що його колонки збігаються з колонками коефіцієнтів."""
    scorer = artifact.scorer
    preprocessor = SupportPreprocessor(
        feature_names=scorer.feature_names,
        numeric_feature_names=scorer.numeric_feature_names,
        categorical_feature_names=scorer.categorical_feature_names,
        category_levels=dict(scorer.category_levels),
        scaler=scorer.scaler,
        support=artifact.support,
    )
    if preprocessor.output_feature_names != scorer.output_feature_names:
        raise ScoringError("support scorer: колонки артефакту не відтворюються його словником категорій")
    return preprocessor
