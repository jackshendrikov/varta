from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from varta.core.exceptions import SchemaError, ScoringError
from varta.domain.features import RobustScalerParams, robust_scaler_from_dict, robust_scaler_to_dict
from varta.domain.scoring.explanation import AdditiveExplainer, FeatureLayout, ScoreExplanation

_MATRIX_NDIM: Final = 2
_ARTIFACT_KEYS: Final[tuple[str, ...]] = (
    "model_id",
    "version",
    "feature_names",
    "feature_set_version",
    "feature_scope",
    "numeric_feature_names",
    "categorical_feature_names",
    "category_levels",
    "output_feature_names",
    "scaler",
    "coefficients",
    "intercept",
    "c",
    "training_window",
    "registry_fingerprint",
    "feature_fingerprint",
    "input_sha256",
    "category_vocabulary_sha256",
    "git_sha",
    "fitted_at",
)


def category_column_name(feature_name: str, code: int) -> str:
    """Формує ім'я one-hot колонки для вказаного рівня категоріальної ознаки."""
    return f"{feature_name}=={code}"


def presence_column_name(feature_name: str) -> str:
    """Формує ім'я бінарної колонки наявності значення ознаки."""
    return f"{feature_name}__missing"


@dataclass(slots=True, frozen=True)
class ScorerArtifact:
    """Містить параметри та метадані моделі, необхідні для детермінованого розрахунку балу."""

    model_id: str
    version: str
    feature_names: tuple[str, ...]
    feature_set_version: str
    feature_scope: str
    numeric_feature_names: tuple[str, ...]
    categorical_feature_names: tuple[str, ...]
    category_levels: Mapping[str, tuple[int, ...]]
    output_feature_names: tuple[str, ...]
    scaler: RobustScalerParams
    coefficients: Mapping[str, float]
    intercept: float
    c: float
    train_start: date
    train_end: date
    registry_fingerprint: str
    feature_fingerprint: str
    input_sha256: Mapping[str, str]
    category_vocabulary_sha256: str
    git_sha: str
    fitted_at: datetime

    @property
    def coefficient_vector(self) -> npt.NDArray[np.float64]:
        """Повертає вектор коефіцієнтів у порядку вихідних колонок матриці."""
        return np.array([self.coefficients[name] for name in self.output_feature_names], dtype=np.float64)


def artifact_explainer(artifact: ScorerArtifact) -> AdditiveExplainer:
    """Створює інтерпретатор моделі на основі структури ознак та коефіцієнтів артефакту."""
    numeric_names = frozenset(artifact.numeric_feature_names)
    layout = tuple(
        FeatureLayout(
            name=name,
            value_column=name if name in numeric_names else None,
            category_columns=tuple(
                (code, category_column_name(name, code)) for code in artifact.category_levels.get(name, ())
            ),
            presence_column=presence_column_name(name),
        )
        for name in artifact.feature_names
    )
    return AdditiveExplainer(
        model_id=artifact.model_id, intercept=artifact.intercept, coefficients=artifact.coefficients, layout=layout
    )


def replay_score(artifact: ScorerArtifact, row: Mapping[str, float]) -> ScoreExplanation:
    """Обчислює розкладку фінального балу за ознаками для одного підготовленого рядка."""
    return artifact_explainer(artifact).explain(row)


def replay_raw_scores(artifact: ScorerArtifact, matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Обчислює лінійну комбінацію ознак з вектором коефіцієнтів та вільним членом."""
    _check_matrix(artifact, matrix)
    return np.asarray(matrix @ artifact.coefficient_vector + artifact.intercept, dtype=np.float64)


def replay_scores(artifact: ScorerArtifact, matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Перетворює сирий лінійний бал матриці у ймовірність за допомогою числово стійкої сигмоїди."""
    raw = replay_raw_scores(artifact, matrix)
    positive = raw >= 0.0
    scores = np.empty_like(raw)
    # Розбиття за знаком z запобігає переповненню exp(-z) на від'ємних значеннях
    scores[positive] = 1.0 / (1.0 + np.exp(-raw[positive]))
    exponent = np.exp(raw[~positive])
    scores[~positive] = exponent / (1.0 + exponent)
    return scores


def serialize_artifact(artifact: ScorerArtifact) -> dict[str, Any]:
    """Серіалізує екземпляр ScorerArtifact у детерміновану JSON-сумісну структуру."""
    return {
        "model_id": artifact.model_id,
        "version": artifact.version,
        "feature_names": list(artifact.feature_names),
        "feature_set_version": artifact.feature_set_version,
        "feature_scope": artifact.feature_scope,
        "numeric_feature_names": list(artifact.numeric_feature_names),
        "categorical_feature_names": list(artifact.categorical_feature_names),
        "category_levels": {name: list(artifact.category_levels[name]) for name in sorted(artifact.category_levels)},
        "output_feature_names": list(artifact.output_feature_names),
        "scaler": robust_scaler_to_dict(artifact.scaler),
        "coefficients": {name: artifact.coefficients[name] for name in sorted(artifact.coefficients)},
        "intercept": artifact.intercept,
        "c": artifact.c,
        "training_window": {"start": artifact.train_start.isoformat(), "end": artifact.train_end.isoformat()},
        "registry_fingerprint": artifact.registry_fingerprint,
        "feature_fingerprint": artifact.feature_fingerprint,
        "input_sha256": {name: artifact.input_sha256[name] for name in sorted(artifact.input_sha256)},
        "category_vocabulary_sha256": artifact.category_vocabulary_sha256,
        "git_sha": artifact.git_sha,
        "fitted_at": artifact.fitted_at.isoformat(),
    }


def deserialize_artifact(data: Mapping[str, Any]) -> ScorerArtifact:
    """Відновлює екземпляр ScorerArtifact із валідацією повноти ключів та наявності часової зони."""
    missing = [key for key in _ARTIFACT_KEYS if key not in data]
    if missing:
        raise SchemaError(f"scoring: в артефакті скорера бракує ключів {', '.join(missing)}")
    output_names = tuple(str(name) for name in data["output_feature_names"])
    coefficients = {str(name): float(value) for name, value in data["coefficients"].items()}
    absent = [name for name in output_names if name not in coefficients]
    if absent:
        raise SchemaError(f"scoring: в артефакті скорера немає коефіцієнтів для колонок {', '.join(absent)}")
    window = data["training_window"]
    fitted_at = datetime.fromisoformat(str(data["fitted_at"]))
    # Перевірка timezone-aware інваріанту для коректного порівняння з доступністю міток
    if fitted_at.tzinfo is None:
        raise SchemaError("scoring: момент навчання в артефакті скорера без часової зони")
    return ScorerArtifact(
        model_id=str(data["model_id"]),
        version=str(data["version"]),
        feature_names=tuple(str(name) for name in data["feature_names"]),
        feature_set_version=str(data["feature_set_version"]),
        feature_scope=str(data["feature_scope"]),
        numeric_feature_names=tuple(str(name) for name in data["numeric_feature_names"]),
        categorical_feature_names=tuple(str(name) for name in data["categorical_feature_names"]),
        category_levels={
            str(name): tuple(int(code) for code in codes) for name, codes in data["category_levels"].items()
        },
        output_feature_names=output_names,
        scaler=robust_scaler_from_dict(data["scaler"]),
        coefficients=coefficients,
        intercept=float(data["intercept"]),
        c=float(data["c"]),
        train_start=date.fromisoformat(str(window["start"])),
        train_end=date.fromisoformat(str(window["end"])),
        registry_fingerprint=str(data["registry_fingerprint"]),
        feature_fingerprint=str(data["feature_fingerprint"]),
        input_sha256={str(name): str(value) for name, value in data["input_sha256"].items()},
        category_vocabulary_sha256=str(data["category_vocabulary_sha256"]),
        git_sha=str(data["git_sha"]),
        fitted_at=fitted_at,
    )


def _check_matrix(artifact: ScorerArtifact, matrix: npt.NDArray[np.float64]) -> None:
    """Перевіряє розмірність, кількість колонок та відсутність пропусків у матриці ознак."""
    width = len(artifact.output_feature_names)
    if matrix.ndim != _MATRIX_NDIM or matrix.shape[1] != width:
        raise ScoringError(f"scoring: артефакт очікує матрицю з {width} колонок, отримано форму {matrix.shape}")
    if not bool(np.isfinite(matrix).all()):
        raise ScoringError("scoring: матриця відтворення містить пропуск - імпутація належить препроцесору")
