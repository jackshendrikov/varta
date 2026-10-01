import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import FEATURES, FeatureSetVersion, LabelProvenance, feature_space
from varta.domain.scoring.artifact import (
    ScorerArtifact,
    deserialize_artifact,
    replay_raw_scores,
    replay_scores,
    serialize_artifact,
)
from varta.domain.scoring.gbm import ClassWeight
from varta.domain.scoring.logistic import LearnedAdditiveIndexScorer
from varta.services.analysis.audit_history_features import (
    AUDIT_HISTORY_FEATURES,
    build_audit_history_features,
    read_audit_history_conclusions,
)
from varta.services.analysis.model_development import (
    CandidateFamily,
    CandidateRegistry,
    CandidateSpec,
    FeatureScope,
    _read_labeled_population,
    candidate_feature_names,
    load_candidate_registry,
)
from varta.services.analysis.scoring import (
    FoldSpec,
    _planned_folds,
    _read_protocol_labels,
    feature_set_fingerprint,
    fit_logistic_preprocessor,
    preprocessor_from_artifact,
    training_labels_for_fold,
)

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[4]
FROZEN_SCORER_SPEC_PATH: Final[Path] = _REPO_ROOT / "config" / "frozen_scorer_v1.json"

_SPEC_KEYS: Final[frozenset[str]] = frozenset(
    {"version", "candidate", "logistic_c", "feature_set_version", "training_fold_id"}
)
_AUDIT_HISTORY_FEATURES_SET: Final[frozenset[str]] = frozenset(AUDIT_HISTORY_FEATURES)
_FINGERPRINT_CHARS: Final[int] = 16
# Допуск на похибку чисельного розрахунку між замкненою формою та expit.
_SCORE_REPLAY_TOLERANCE: Final[float] = 1e-12


@dataclass(slots=True, frozen=True)
class FrozenScorerSpec:
    """Зберігає параметри специфікації фіксованого скорера та навчального вікна."""

    version: str
    candidate: str
    c: float
    feature_set_version: FeatureSetVersion
    training_fold_id: str
    source: str

    @property
    def fingerprint(self) -> str:
        """Повертає скорочений SHA-256 хеш початкового тексту специфікації."""
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()[:_FINGERPRINT_CHARS]


@dataclass(slots=True, frozen=True)
class FrozenScorerReport:
    """Зберігає навчений артефакт скорера та параметри проходження валідації."""

    artifact: ScorerArtifact
    spec_version: str
    spec_fingerprint: str
    candidate: str
    training_fold_id: str
    class_weight: str
    n_train_rows: int
    n_train_positive: int
    n_model_columns: int
    n_iter: int
    converged: bool
    replay_raw_max_abs_diff: float
    replay_score_max_abs_diff: float

    def as_manifest(self) -> dict[str, Any]:
        """Генерує словник метаданих маніфесту артефакту скорера."""
        artifact = self.artifact
        return {
            "model_id": artifact.model_id,
            "artifact_version": artifact.version,
            "spec_version": self.spec_version,
            "spec_fingerprint": self.spec_fingerprint,
            "candidate": self.candidate,
            "registry_fingerprint": artifact.registry_fingerprint,
            "feature_set_version": artifact.feature_set_version,
            "feature_scope": artifact.feature_scope,
            "feature_names": list(artifact.feature_names),
            "feature_fingerprint": artifact.feature_fingerprint,
            "training_fold_id": self.training_fold_id,
            "training_window": {"start": artifact.train_start.isoformat(), "end": artifact.train_end.isoformat()},
            "n_train_rows": self.n_train_rows,
            "n_train_positive": self.n_train_positive,
            "n_model_columns": self.n_model_columns,
            "logistic_c": artifact.c,
            "class_weight": self.class_weight,
            "n_iter": self.n_iter,
            "converged": self.converged,
            "replay_raw_max_abs_diff": self.replay_raw_max_abs_diff,
            "replay_score_max_abs_diff": self.replay_score_max_abs_diff,
            "input_sha256": dict(artifact.input_sha256),
            "category_vocabulary_sha256": artifact.category_vocabulary_sha256,
            "git_sha": artifact.git_sha,
            "fitted_at": artifact.fitted_at.isoformat(),
        }


def load_frozen_scorer_spec(path: Path, registry: CandidateRegistry) -> FrozenScorerSpec:
    """Завантажує конфігурацію фіксованого скорера та перевіряє її валідність у реєстрі."""
    if not path.exists():
        raise ScoringError(f"frozen scorer: довідник не знайдено - {path}")

    source = path.read_text(encoding="utf-8")
    payload = json.loads(source)
    missing = sorted(_SPEC_KEYS - payload.keys())
    if missing:
        raise SchemaError(f"frozen scorer: у {path.name} бракує ключів {', '.join(missing)}")

    candidate = str(payload["candidate"])
    spec = next((item for item in registry.candidates if item.name == candidate), None)
    if spec is None:
        raise ScoringError(f"frozen scorer: {path.name} називає кандидата поза реєстром: '{candidate}'")
    if spec.family is not CandidateFamily.LOGISTIC:
        raise ScoringError(
            f"frozen scorer: кандидат '{candidate}' має сімейство {spec.family.value}, а заморожується "
            f"лише {CandidateFamily.LOGISTIC.value} - розкладка в log-odds визначена тільки для нього"
        )

    strength = float(payload["logistic_c"])
    if strength not in registry.logistic_c_grid:
        grid_str = ", ".join(str(value) for value in registry.logistic_c_grid)
        raise ScoringError(
            f"frozen scorer: сила регуляризації {strength} не належить сітці підбору реєстру ({grid_str})"
        )

    fold_id = str(payload["training_fold_id"])
    planned_fold_ids = {fold.fold_id for fold in _planned_folds()}
    if fold_id not in planned_fold_ids:
        raise ScoringError(f"frozen scorer: {path.name} називає фолд поза маніфестом протоколу: '{fold_id}'")

    return FrozenScorerSpec(
        version=str(payload["version"]),
        candidate=candidate,
        c=strength,
        feature_set_version=FeatureSetVersion(str(payload["feature_set_version"])),
        training_fold_id=fold_id,
        source=source,
    )


def _prepare_training_dataset(
    population: pl.DataFrame, labels: pl.DataFrame, fold: FoldSpec, names: tuple[str, ...], label_column: str
) -> tuple[pl.DataFrame, npt.NDArray[np.int8]]:
    """Фільтрує тестову популяцію за вікном навчання фолду та формує мічений датасет."""
    present = set(population.columns)
    absent = sorted({"tender_id", "regime_date", *names} - present)
    if absent:
        raise SchemaError(f"frozen scorer: у сукупності бракує колонок {', '.join(absent)}")

    mature = training_labels_for_fold(labels, fold, label_column=label_column)
    window = population.filter(pl.col("regime_date").is_between(fold.train_start, fold.train_end))
    train = (
        window.with_columns(
            pl.col("tender_id").replace_strict(mature, default=None, return_dtype=pl.Int8).alias("label")
        )
        .filter(pl.col("label").is_not_null())
        .sort(["regime_date", "tender_id"])
    )

    y_train = train.get_column("label").to_numpy().astype(np.int8)
    if len(np.unique(y_train)) < 2:
        raise ScoringError(
            f"frozen scorer: вікно навчання {fold.train_start.isoformat()}…{fold.train_end.isoformat()} "
            f"дає {train.height} зрілих мічених рядків без обох класів"
        )

    return train, y_train


def fit_frozen_scorer(
    population: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    spec: FrozenScorerSpec,
    registry: CandidateRegistry,
    fitted_at: datetime,
    git_sha: str = "",
    category_vocabulary_sha256: str,
    label_column: str = "primary_label",
    input_sha256: Mapping[str, str] | None = None,
) -> FrozenScorerReport:
    """Навчає фіксовану лінійну модель скорингу на визначеному навчальному вікні та верифікує її точність."""
    if fitted_at.tzinfo is None:
        raise ScoringError("frozen scorer: момент фіту має містити часову зону")
    if not category_vocabulary_sha256:
        raise ScoringError("frozen scorer: не названо словник категорій, яким закодовано номінальні ознаки")

    candidate = _candidate_spec(spec, registry)
    fold = _training_fold(spec)
    names = _frozen_feature_names(candidate, spec.feature_set_version)

    train, y_train = _prepare_training_dataset(population, labels, fold, names, label_column)

    preprocessor = fit_logistic_preprocessor(train, names, block_id=f"frozen_{spec.candidate}_{fold.fold_id}")
    matrix = preprocessor.transform(train)
    scorer = LearnedAdditiveIndexScorer(
        preprocessor.output_feature_names, c=spec.c, balanced=candidate.class_weight is ClassWeight.BALANCED
    ).fit(matrix, y_train)

    if not scorer.converged_:
        raise ScoringError(
            f"frozen scorer: оптимізатор не збігся за {scorer.n_iter_} ітерацій - недонавчена модель не заморожується"
        )

    artifact = ScorerArtifact(
        model_id=spec.candidate,
        version=spec.version,
        feature_names=names,
        feature_set_version=spec.feature_set_version.value,
        feature_scope=candidate.scope.value,
        numeric_feature_names=preprocessor.numeric_feature_names,
        categorical_feature_names=preprocessor.categorical_feature_names,
        category_levels=dict(preprocessor.category_levels),
        output_feature_names=preprocessor.output_feature_names,
        scaler=preprocessor.scaler,
        coefficients=dict(scorer.coefficients_),
        intercept=scorer.intercept_,
        c=scorer.c_,
        train_start=fold.train_start,
        train_end=fold.train_end,
        registry_fingerprint=registry.fingerprint,
        feature_fingerprint=feature_set_fingerprint(names, spec.feature_set_version),
        input_sha256=dict(input_sha256 or {}),
        category_vocabulary_sha256=category_vocabulary_sha256,
        git_sha=git_sha,
        fitted_at=fitted_at,
    )
    raw_diff, score_diff = _verify_replay(artifact, train, matrix, scorer)

    return FrozenScorerReport(
        artifact=artifact,
        spec_version=spec.version,
        spec_fingerprint=spec.fingerprint,
        candidate=spec.candidate,
        training_fold_id=fold.fold_id,
        class_weight=candidate.class_weight.value,
        n_train_rows=train.height,
        n_train_positive=int(np.count_nonzero(y_train == 1)),
        n_model_columns=len(preprocessor.output_feature_names),
        n_iter=scorer.n_iter_,
        converged=scorer.converged_,
        replay_raw_max_abs_diff=raw_diff,
        replay_score_max_abs_diff=score_diff,
    )


def _enrich_with_audit_history(
    population: pl.DataFrame,
    silver_path: Path,
    audit_details_path: Path | None,
    violation_mapping_path: Path | None,
    inputs: dict[str, Path],
) -> pl.DataFrame:
    """Обчислює та приєднує ознаки ретроспективної історії моніторингів до популяції."""
    if audit_details_path is None or violation_mapping_path is None:
        raise IngestError("Frozen scorer: для audit-history кандидата не задано details і mapping")

    audit_inputs = {"audit_history_details": audit_details_path, "audit_violation_mapping": violation_mapping_path}
    absent_audit = [f"{name}={path}" for name, path in audit_inputs.items() if not path.exists()]
    if absent_audit:
        raise IngestError(f"Frozen scorer: не знайдено audit-history входів: {', '.join(absent_audit)}")

    inputs.update(audit_inputs)
    conclusions = read_audit_history_conclusions(audit_details_path, silver_path, violation_mapping_path)
    features = build_audit_history_features(population.select("tender_id", "buyer_id", "regime_date"), conclusions)
    return population.join(features, on="tender_id", how="left")


def build_frozen_scorer_report(
    indicators_path: Path,
    silver_path: Path,
    labels_path: Path,
    registry_path: Path,
    spec_path: Path,
    category_vocabulary_path: Path,
    *,
    fitted_at: datetime,
    audit_details_path: Path | None = None,
    violation_mapping_path: Path | None = None,
    git_sha: str = "",
    label_column: str = "primary_label",
) -> FrozenScorerReport:
    """Завантажує та валідує вхідні артефакти, тренує скорер та формує фінальний звіт."""
    inputs = {
        "indicators": indicators_path,
        "silver": silver_path,
        "labels": labels_path,
        "candidate_registry": registry_path,
        "scorer_spec": spec_path,
        "category_vocabulary": category_vocabulary_path,
    }
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"Frozen scorer: не знайдено вхідних файлів: {', '.join(missing)}")

    registry = load_candidate_registry(registry_path)
    spec = load_frozen_scorer_spec(spec_path, registry)
    candidate = _candidate_spec(spec, registry)
    names = _frozen_feature_names(candidate, spec.feature_set_version)
    labels = _read_protocol_labels(labels_path, label_column)

    source_names = tuple(name for name in names if name not in _AUDIT_HISTORY_FEATURES_SET)
    population = _read_labeled_population(
        indicators_path, silver_path, feature_names=source_names, tender_ids=labels.get_column("tender_id").to_list()
    )

    if any(name in _AUDIT_HISTORY_FEATURES_SET for name in names):
        population = _enrich_with_audit_history(
            population, silver_path, audit_details_path, violation_mapping_path, inputs
        )

    digests = {name: _file_sha256(path) for name, path in inputs.items()}
    return fit_frozen_scorer(
        population,
        labels,
        spec=spec,
        registry=registry,
        fitted_at=fitted_at,
        git_sha=git_sha,
        category_vocabulary_sha256=digests["category_vocabulary"],
        label_column=label_column,
        input_sha256=digests,
    )


def _frozen_feature_names(candidate: CandidateSpec, version: FeatureSetVersion) -> tuple[str, ...]:
    """Визначає повний перелік назв ознак для навчаного кандидата з урахуванням конфігурації простору."""
    available = feature_space(LabelProvenance.EXTERNAL, version=version, registry=FEATURES)
    if candidate.scope is FeatureScope.CONTEXT_AUDIT_HISTORY:
        available = (*available, *AUDIT_HISTORY_FEATURES)
    return candidate_feature_names(candidate, available)


def _candidate_spec(spec: FrozenScorerSpec, registry: CandidateRegistry) -> CandidateSpec:
    """Повертає специфікацію кандидата з реєстру за його назвою."""
    candidate = next((item for item in registry.candidates if item.name == spec.candidate), None)
    if candidate is None:
        raise ScoringError(f"frozen scorer: кандидата '{spec.candidate}' немає в реєстрі {registry.version}")
    if candidate.scope is FeatureScope.NONE:
        raise ScoringError(f"frozen scorer: кандидат '{spec.candidate}' не має жодної ознаки")
    return candidate


def _training_fold(spec: FrozenScorerSpec) -> FoldSpec:
    """Знаходить специфікацію навчального фолду в маніфесті запланованих фолдів."""
    fold = next((item for item in _planned_folds() if item.fold_id == spec.training_fold_id), None)
    if fold is None:
        raise ScoringError(f"frozen scorer: фолду '{spec.training_fold_id}' немає в маніфесті протоколу")
    return fold


def _verify_replay(
    artifact: ScorerArtifact, train: pl.DataFrame, matrix: npt.NDArray[np.float64], scorer: LearnedAdditiveIndexScorer
) -> tuple[float, float]:
    """Звіряє ідентичність серіалізації артефакту та чисельних прогнозів скорера."""
    serialized = serialize_artifact(artifact)
    reloaded = deserialize_artifact(json.loads(json.dumps(serialized, ensure_ascii=False)))
    if reloaded != artifact:
        raise ScoringError("frozen scorer: артефакт не дорівнює собі після серіалізації")

    replayed = preprocessor_from_artifact(reloaded).transform(train)
    if replayed.shape != matrix.shape or not np.array_equal(replayed, matrix):
        raise ScoringError("frozen scorer: перетворення рядків з артефакту розійшлося з навчальною матрицею")

    raw_diff = _max_abs_diff(replay_raw_scores(reloaded, replayed), scorer.raw_score(matrix))
    if raw_diff > 0.0:
        raise ScoringError(f"frozen scorer: бал до посилання з артефакту розійшовся з моделлю на {raw_diff}")

    score_diff = _max_abs_diff(replay_scores(reloaded, replayed), scorer.score(matrix))
    if score_diff > _SCORE_REPLAY_TOLERANCE:
        raise ScoringError(f"frozen scorer: бал з артефакту розійшовся з моделлю на {score_diff}")

    return raw_diff, score_diff


def _max_abs_diff(left: npt.NDArray[np.float64], right: npt.NDArray[np.float64]) -> float:
    """Обчислює максимальну абсолютну різницю між двома числовими масивами."""
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def _file_sha256(path: Path) -> str:
    """Обчислює SHA-256 хеш вмісту файлу."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
