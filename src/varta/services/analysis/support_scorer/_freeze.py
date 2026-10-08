import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.diagnostics import MemorySampler
from varta.core.exceptions import IngestError, ScoringError
from varta.domain.scoring.artifact import ScorerArtifact, replay_raw_scores, replay_scores
from varta.domain.scoring.support import (
    SUPPORT_FEATURE_SET_VERSION,
    SUPPORT_MODEL_FEATURES,
    THRESHOLD_RATIO_BAND_EDGES,
    ModelSupport,
)
from varta.domain.scoring.support_artifact import (
    SupportArtifact,
    deserialize_support_artifact,
    serialize_support_artifact,
)
from varta.services.analysis.model_development import _labeled_frame
from varta.services.analysis.model_development.support import (
    PopulationSource,
    SupportCandidateConfig,
    SupportInputPaths,
    bounds_values,
    build_population_source,
    file_sha256,
    fit_support_model,
    fit_support_preprocessor,
    in_support_mask,
    require_selected_candidate,
    support_bounds,
)
from varta.services.analysis.scoring import (
    _LABEL_AVAILABILITY_COLUMN,
    FoldSpec,
    _planned_folds,
    _read_protocol_labels,
    feature_set_fingerprint,
    training_labels_for_fold,
)

from ._artifact import support_preprocessor_from_artifact
from ._bootstrap import SupportBootstrap, fit_support_bootstrap

__all__ = ["SupportFreezeInputs", "SupportScorerReport", "build_support_scorer_report", "freeze_input_digests"]

_PRIMARY_LABEL: Final[str] = "primary_label"
# Навчальне вікно скорера збігається з вікном фолду 2025 (2022-10-19..2024-12-31); сам 2025 рік не читається
_TRAINING_FOLD_ID: Final[str] = "reused_2025"
_FROZEN_BLOCK_ID: Final[str] = "frozen"
_REPLAY_TOLERANCE: Final[float] = 1e-12
_FINGERPRINT_CHARS: Final[int] = 16
# Ключі запису вибору, які не порівнюються з поточним станом: ознаки референса в dev-прогоні були v3, у скорера - v4
_DEVELOPMENT_ONLY_INPUTS: Final[frozenset[str]] = frozenset({"indicators"})


@dataclass(slots=True, frozen=True)
class SupportFreezeInputs:
    """Входи заморожування: ті самі файли, що й у dev-прогоні, але ознаки v4 і словники обох версій."""

    paths: SupportInputPaths
    vocabulary: Path
    reference_vocabulary: Path
    development_metrics: Path

    def files(self) -> dict[str, Path]:
        """Перелічує входи за іменами, під якими їхні хеші потрапляють у маніфест."""
        return {
            **self.paths.as_dict(),
            "category_vocabulary": self.vocabulary,
            "reference_category_vocabulary": self.reference_vocabulary,
            "development_metrics": self.development_metrics,
        }


def freeze_input_digests(inputs: SupportFreezeInputs) -> dict[str, str]:
    """Хешує всі входи; відсутній файл зупиняє крок до читання великих масивів."""
    files = inputs.files()
    absent = [f"{name}={path}" for name, path in files.items() if not path.exists()]
    if absent:
        raise IngestError(f"Support scorer: не знайдено вхідних файлів: {', '.join(absent)}")
    return {name: file_sha256(path) for name, path in files.items()}


@dataclass(slots=True, frozen=True)
class SupportScorerReport:
    """Навчений артефакт області підтримки та показники його відтворюваності."""

    artifact: SupportArtifact
    bootstrap: SupportBootstrap
    candidate: str
    config_version: str
    config_fingerprint: str
    development_metrics_sha256: str
    selection_status: str
    training_fold_id: str
    class_weight: str
    n_labeled_rows: int
    n_labeled_positive: int
    n_train_rows: int
    n_train_positive: int
    n_model_columns: int
    n_iter: int
    converged: bool
    replay_raw_max_abs_diff: float
    replay_score_max_abs_diff: float
    vocabulary_matches_reference: bool
    duration_s: float
    peak_memory_bytes: int

    def as_manifest(self) -> dict[str, Any]:
        """Словник маніфесту заморожування; git-стан і хеш файлу артефакту додає крок CLI."""
        scorer = self.artifact.scorer
        support = self.artifact.support
        return {
            "model_id": scorer.model_id,
            "artifact_version": scorer.version,
            "candidate": self.candidate,
            "spec_version": self.config_version,
            "spec_fingerprint": specification_fingerprint(),
            "registry_fingerprint": scorer.registry_fingerprint,
            "feature_set_version": scorer.feature_set_version,
            "feature_scope": scorer.feature_scope,
            "feature_names": list(scorer.feature_names),
            "feature_fingerprint": scorer.feature_fingerprint,
            "selection": {
                "status": self.selection_status,
                "development_metrics_sha256": self.development_metrics_sha256,
            },
            "training_fold_id": self.training_fold_id,
            "training_window": {"start": scorer.train_start.isoformat(), "end": scorer.train_end.isoformat()},
            "support": {"min_value_kop": support.min_value_kop, "max_value_kop": support.max_value_kop},
            "n_labeled_rows": self.n_labeled_rows,
            "n_labeled_positive": self.n_labeled_positive,
            "n_train_rows": self.n_train_rows,
            "n_train_positive": self.n_train_positive,
            "n_model_columns": self.n_model_columns,
            "logistic_c": scorer.c,
            "class_weight": self.class_weight,
            "n_iter": self.n_iter,
            "converged": self.converged,
            "replay_raw_max_abs_diff": self.replay_raw_max_abs_diff,
            "replay_score_max_abs_diff": self.replay_score_max_abs_diff,
            "bootstrap": {
                "seed": self.bootstrap.seed,
                "n_requested": self.bootstrap.n_requested,
                "n_replicas": len(self.bootstrap.replicas),
                "skipped_draws": list(self.bootstrap.skipped_draws),
            },
            "input_sha256": dict(scorer.input_sha256),
            "category_vocabulary_sha256": scorer.category_vocabulary_sha256,
            "vocabulary_matches_reference": self.vocabulary_matches_reference,
            "git_sha": scorer.git_sha,
            "fitted_at": scorer.fitted_at.isoformat(),
            "duration_s": self.duration_s,
            "peak_memory_bytes": self.peak_memory_bytes,
        }


def specification_fingerprint() -> str:
    """Відбиток доменної специфікації: склад ознак моделі й межі смуг відношення до порога."""
    payload = {
        "features": list(SUPPORT_MODEL_FEATURES),
        "band_edges": [f"{edge.numerator}/{edge.denominator}" for edge in THRESHOLD_RATIO_BAND_EDGES],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:_FINGERPRINT_CHARS]


def _training_fold() -> FoldSpec:
    """Знаходить вікно навчання в маніфесті протоколу."""
    fold = next((item for item in _planned_folds() if item.fold_id == _TRAINING_FOLD_ID), None)
    if fold is None:
        raise ScoringError(f"support scorer: фолду '{_TRAINING_FOLD_ID}' немає в маніфесті протоколу")
    return fold


def _check_development_inputs(digests: dict[str, str], development_metrics: Path) -> None:
    """Зупиняє заморожування, якщо входи змінилися після вибору кандидата в записаному dev-звіті."""
    recorded = json.loads(development_metrics.read_text(encoding="utf-8")).get("input_sha256", {})
    changed = sorted(
        name
        for name, value in recorded.items()
        if name not in _DEVELOPMENT_ONLY_INPUTS and name in digests and digests[name] != value
    )
    if changed:
        raise ScoringError(f"support scorer: входи {', '.join(changed)} змінилися після вибору кандидата")


def _check_vocabulary(digests: dict[str, str]) -> None:
    """Коди категорій v4 мають збігатися з v3: однаковий словник дає однакове кодування тих самих silver."""
    if digests["category_vocabulary"] != digests["reference_category_vocabulary"]:
        raise ScoringError(
            "support scorer: словник категорій v4 відрізняється від словника v3 - коди номінальних ознак "
            "могли зсунутися, а відібраний кандидат оцінено на кодах v3"
        )


def _train_frame(source: PopulationSource, labels: pl.DataFrame, fold: FoldSpec) -> pl.DataFrame:
    """Мічені рядки навчального вікна з мітками, зрілими на момент його завершення."""
    labeled = source.labeled(labels.get_column("tender_id").to_list(), start=fold.train_start, end=fold.train_end)
    availability = {
        str(row["tender_id"]): row[_LABEL_AVAILABILITY_COLUMN]
        for row in labels.select("tender_id", _LABEL_AVAILABILITY_COLUMN).iter_rows(named=True)
    }
    return _labeled_frame(labeled, training_labels_for_fold(labels, fold, label_column=_PRIMARY_LABEL), availability)


def _positives(frame: pl.DataFrame) -> int:
    """Кількість позитивних міток."""
    return int(frame.filter(pl.col("label") == 1).height)


def _verify_replay(
    artifact: SupportArtifact,
    train: pl.DataFrame,
    matrix: npt.NDArray[np.float64],
    raw: npt.NDArray[np.float64],
    scores: npt.NDArray[np.float64],
) -> tuple[float, float]:
    """Звіряє серіалізацію артефакту, матрицю з препроцесора артефакту й бал із навчальною моделлю."""
    reloaded = deserialize_support_artifact(
        json.loads(json.dumps(serialize_support_artifact(artifact), ensure_ascii=False))
    )
    if reloaded != artifact:
        raise ScoringError("support scorer: артефакт не дорівнює собі після серіалізації")
    replayed = support_preprocessor_from_artifact(reloaded).transform(train)
    if replayed.shape != matrix.shape or not np.array_equal(replayed, matrix):
        raise ScoringError("support scorer: перетворення рядків з артефакту розійшлося з навчальною матрицею")
    raw_diff = _max_abs_diff(replay_raw_scores(reloaded.scorer, replayed), raw)
    score_diff = _max_abs_diff(replay_scores(reloaded.scorer, replayed), scores)
    if raw_diff > _REPLAY_TOLERANCE or score_diff > _REPLAY_TOLERANCE:
        raise ScoringError(f"support scorer: відтворення розійшлося з моделлю (raw {raw_diff}, бал {score_diff})")
    return raw_diff, score_diff


def _max_abs_diff(left: npt.NDArray[np.float64], right: npt.NDArray[np.float64]) -> float:
    """Найбільша абсолютна різниця двох масивів."""
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def fit_support_scorer(
    source: PopulationSource,
    labels: pl.DataFrame,
    *,
    config: SupportCandidateConfig,
    selected: str,
    digests: dict[str, str],
    development_metrics_sha256: str,
    fitted_at: datetime,
    git_sha: str,
) -> SupportScorerReport:
    """Донавчає обраного кандидата на всіх мічених рядках вікна в межах підтримки, що рахуються з них самих."""
    if fitted_at.tzinfo is None:
        raise ScoringError("support scorer: момент навчання має містити часову зону")
    started = time.perf_counter()
    sampler = MemorySampler("support-freeze-mem-sampler")
    sampler.start()
    try:
        candidate = config.candidate(selected)
        fold = _training_fold()
        labeled = _train_frame(source, labels, fold)
        support: ModelSupport = support_bounds(
            bounds_values(labeled), lower=config.lower_quantile, upper=config.upper_quantile
        )
        train = labeled.filter(in_support_mask(labeled, support)).sort(["regime_date", "tender_id"])
        y_train = train.get_column("label").to_numpy()
        if len(np.unique(y_train)) < 2:
            raise ScoringError(
                f"support scorer: у вікні {fold.train_start}..{fold.train_end} в області підтримки "
                f"{train.height} мічених рядків без обох класів"
            )

        model = fit_support_model(
            candidate.name,
            labeled,
            candidate.feature_names,
            support=support,
            lower_quantile=config.lower_quantile,
            upper_quantile=config.upper_quantile,
            c_grid=config.c_grid,
            balanced=config.balanced,
            n_splits=config.inner_splits,
            block_id=_FROZEN_BLOCK_ID,
        )
        if not model.scorer.converged_:
            raise ScoringError(
                f"support scorer: оптимізатор не збігся за {model.scorer.n_iter_} ітерацій - недонавчена модель "
                "не заморожується"
            )
        # Той самий виклик, що й у навчанні моделі, дає той самий препроцесор; рівність матриць це підтверджує
        preprocessor = fit_support_preprocessor(
            train, model.feature_names, support=support, block_id=f"{_FROZEN_BLOCK_ID}_{candidate.name}"
        )
        scorer = ScorerArtifact(
            model_id=config.model_id,
            version=config.version,
            feature_names=preprocessor.feature_names,
            feature_set_version=SUPPORT_FEATURE_SET_VERSION.value,
            feature_scope=config.feature_scope.value,
            numeric_feature_names=preprocessor.numeric_feature_names,
            categorical_feature_names=preprocessor.categorical_feature_names,
            category_levels=dict(preprocessor.category_levels),
            output_feature_names=preprocessor.output_feature_names,
            scaler=preprocessor.scaler,
            coefficients=dict(model.scorer.coefficients_),
            intercept=model.scorer.intercept_,
            c=model.scorer.c_,
            train_start=fold.train_start,
            train_end=fold.train_end,
            registry_fingerprint=config.fingerprint,
            feature_fingerprint=feature_set_fingerprint(preprocessor.feature_names, SUPPORT_FEATURE_SET_VERSION),
            input_sha256={
                "silver": digests["silver"],
                "indicators": digests["indicators"],
                "labels": digests["labels"],
                "audit_history_details": digests["audit_history_details"],
                "audit_violation_mapping": digests["audit_violation_mapping"],
                "candidates_config": digests["candidates_config"],
                "development_metrics": development_metrics_sha256,
            },
            category_vocabulary_sha256=digests["category_vocabulary"],
            git_sha=git_sha,
            fitted_at=fitted_at,
        )
        artifact = SupportArtifact(scorer=scorer, support=support)
        raw_diff, score_diff = _verify_replay(
            artifact,
            train,
            model.train_matrix,
            model.scorer.raw_score(model.train_matrix),
            model.scorer.score(model.train_matrix),
        )
        return SupportScorerReport(
            artifact=artifact,
            # Репліки для стійкості топу: той самий генератор і кількість перенавчань, що зареєстровано для розробки
            bootstrap=fit_support_bootstrap(
                model, model_id=config.model_id, seed=config.random_state, n_replicas=config.topk_refits
            ),
            candidate=candidate.name,
            config_version=config.version,
            config_fingerprint=config.fingerprint,
            development_metrics_sha256=development_metrics_sha256,
            selection_status="selected",
            training_fold_id=fold.fold_id,
            class_weight="balanced" if config.balanced else "none",
            n_labeled_rows=labeled.height,
            n_labeled_positive=_positives(labeled),
            n_train_rows=train.height,
            n_train_positive=_positives(train),
            n_model_columns=len(preprocessor.output_feature_names),
            n_iter=model.scorer.n_iter_,
            converged=model.scorer.converged_,
            replay_raw_max_abs_diff=raw_diff,
            replay_score_max_abs_diff=score_diff,
            vocabulary_matches_reference=digests["category_vocabulary"] == digests["reference_category_vocabulary"],
            duration_s=time.perf_counter() - started,
            peak_memory_bytes=sampler.peak,
        )
    finally:
        sampler.stop()


def build_support_scorer_report(
    inputs: SupportFreezeInputs, config: SupportCandidateConfig, *, fitted_at: datetime, git_sha: str
) -> SupportScorerReport:
    """Перевіряє вибір і входи, читає сукупність і донавчає обраного кандидата."""
    selected = require_selected_candidate(inputs.development_metrics, config)
    digests = freeze_input_digests(inputs)
    _check_vocabulary(digests)
    _check_development_inputs(digests, inputs.development_metrics)
    return fit_support_scorer(
        build_population_source(inputs.paths, config),
        _read_protocol_labels(inputs.paths.labels, _PRIMARY_LABEL),
        config=config,
        selected=selected,
        digests=digests,
        development_metrics_sha256=digests["development_metrics"],
        fitted_at=fitted_at,
        git_sha=git_sha,
    )
