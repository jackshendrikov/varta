from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from itertools import combinations
from typing import Final

import numpy as np
import polars as pl

from varta.core.exceptions import ScoringError
from varta.services.analysis.audit_labels import binary_labels_from_audit
from varta.services.analysis.model_development import _labeled_frame, _paired_delta, _require_two_classes
from varta.services.analysis.scoring import (
    _CUTOFF_EPSILON,
    _DEVELOPMENT_END,
    _GROUP_BLOCK_ID,
    _LABEL_AVAILABILITY_COLUMN,
    _TRAIN_WINDOW_FLOOR,
    BlockKind,
    CohortStatus,
    FoldSpec,
    _bootstrap_auc_ci_by_buyer,
    _buyer_disjoint_split,
    _checked_folds,
    _fit_cutoff,
    _planned_folds,
    _unified_metrics,
    development_folds,
    training_labels_for_fold,
)

from ._config import SelectionInterval, SupportCandidate, SupportCandidateConfig
from ._fitting import FittedModel, bootstrap_coefficients, fit_reference_model, fit_support_model
from ._metrics import (
    CompetitionSensitivity,
    StratumAuc,
    SupportCoverage,
    TopKStability,
    auc_with_ci,
    jaccard,
    mean_pairwise_jaccard,
    top_k_ids,
)
from ._preprocessor import VALUE_COLUMN, bounds_values, in_support_mask, support_bounds
from ._report import (
    CandidateBlockResult,
    LabeledCounts,
    SupportBlock,
    SupportDevelopmentReport,
    SupportReusedReport,
    empty_predictions,
)
from ._selection import CandidateEvidence, select_support_candidate
from ._source import PopulationSource

__all__ = ["run_reused_evaluation", "run_support_development"]

_LABEL: Final[str] = "label"
_REUSED_FOLD: Final[str] = "reused_2025"
_PRIMARY_LABEL: Final[str] = "primary_label"


@dataclass(slots=True, frozen=True)
class _BlockSpec:
    """Опис блоку: ідентичність, вікна для сукупності ранжування й покриття та індекс для детермінованого RNG."""

    block_id: str
    block_kind: BlockKind
    cohort_status: CohortStatus
    train_label_cutoff: datetime
    index: int
    train_window: tuple[date, date] | None
    evaluation_window: tuple[date, date] | None


def _positives(frame: pl.DataFrame) -> int:
    """Кількість позитивних міток кадру."""
    return int(frame.filter(pl.col(_LABEL) == 1).height)


def _competition_maps(competition: pl.DataFrame, targets: Sequence[str]) -> dict[str, dict[str, int]]:
    """Перетворює мітки конкуренції на словники лише з визначеними значеннями."""
    missing = [name for name in ("tender_id", *targets) if name not in competition.columns]
    if missing:
        raise ScoringError(f"support: у мітках конкуренції бракує колонок {', '.join(missing)}")
    return {
        target: {
            str(row["tender_id"]): int(bool(row[target]))
            for row in competition.select("tender_id", target).drop_nulls().iter_rows(named=True)
        }
        for target in targets
    }


def _topk(
    models: Mapping[str, FittedModel], ranking: pl.DataFrame, *, config: SupportCandidateConfig, seed: Sequence[int]
) -> dict[str, tuple[TopKStability, ...]]:
    """Вимірює бутстреп-стійкість топ-K на сукупності ранжування з однаковими вибірками рядків для всіх моделей."""
    n_train = next(iter(models.values())).y_train.size
    rng = np.random.default_rng(list(seed))
    draws = [rng.integers(0, n_train, n_train) for _ in range(config.topk_refits)]
    ids = ranking.get_column("tender_id").to_list()

    main_sets: dict[str, dict[int, frozenset[str]]] = {}
    refit_sets: dict[str, dict[int, list[frozenset[str]]]] = {}
    n_refits: dict[str, int] = {}
    for name, model in models.items():
        fitted = [item for item in (bootstrap_coefficients(model, draw) for draw in draws) if item is not None]
        n_refits[name] = len(fitted)
        weights = (
            np.column_stack([item[0] for item in fitted]) if fitted else np.zeros((len(model.columns), 0), np.float64)
        )
        intercepts = np.array([item[1] for item in fitted], dtype=np.float64)
        main, refits = model.raw_scores_in_batches(ranking, weights, intercepts)
        main_sets[name] = {k: top_k_ids(main, ids, k) for k in config.topk_ks if k <= ranking.height}
        refit_sets[name] = {
            k: [top_k_ids(refits[:, column], ids, k) for column in range(refits.shape[1])]
            for k in config.topk_ks
            if k <= ranking.height
        }

    reference = config.reference.name
    result: dict[str, tuple[TopKStability, ...]] = {}
    for name in models:
        items: list[TopKStability] = []
        for k in config.topk_ks:
            sets = refit_sets[name].get(k, [])
            pairs = [jaccard(left, right) for left, right in combinations(sets, 2)]
            items.append(
                TopKStability(
                    k=k,
                    n_population=ranking.height,
                    n_refits=n_refits[name],
                    mean_jaccard=mean_pairwise_jaccard(sets),
                    min_jaccard=min(pairs) if pairs else None,
                    jaccard_vs_reference=(
                        jaccard(main_sets[name][k], main_sets[reference][k]) if k in main_sets[name] else None
                    ),
                )
            )
        result[name] = tuple(items)
    return result


def _evaluate_block(
    train_all: pl.DataFrame,
    eval_all: pl.DataFrame,
    *,
    spec: _BlockSpec,
    candidates: Sequence[SupportCandidate],
    config: SupportCandidateConfig,
    competition: Mapping[str, Mapping[str, int]],
    source: PopulationSource,
) -> tuple[SupportBlock, pl.DataFrame]:
    """Навчає й оцінює всіх кандидатів і референс на тих самих рядках області підтримки блоку.

    Відома межа: inner CV референса йде на рядках у межах блоку, а не inner-фолду; це оптимістично для
    референса, тож порівняння неменшовартісності кандидатів з ним консервативне.
    """
    support = support_bounds(bounds_values(train_all), lower=config.lower_quantile, upper=config.upper_quantile)
    train = train_all.filter(in_support_mask(train_all, support))
    evaluation = eval_all.filter(in_support_mask(eval_all, support))
    _require_two_classes(train, block_id=spec.block_id, part="навчальна частина в області підтримки")
    y_eval = _require_two_classes(evaluation, block_id=spec.block_id, part="вікно оцінювання в області підтримки")

    models: dict[str, FittedModel] = {
        candidate.name: fit_support_model(
            candidate.name,
            train_all,
            candidate.feature_names,
            support=support,
            lower_quantile=config.lower_quantile,
            upper_quantile=config.upper_quantile,
            c_grid=config.c_grid,
            balanced=config.balanced,
            n_splits=config.inner_splits,
            block_id=spec.block_id,
        )
        for candidate in candidates
    }
    reference = config.reference
    models[reference.name] = fit_reference_model(
        reference.name,
        train,
        reference.feature_names,
        c_grid=config.c_grid,
        balanced=reference.balanced,
        block_id=spec.block_id,
    )

    ids = evaluation.get_column("tender_id").to_list()
    buyers = evaluation.get_column("buyer_id").to_list()
    values = evaluation.get_column(VALUE_COLUMN).to_numpy()
    scores = {name: model.score(evaluation) for name, model in models.items()}
    in_stratum = values >= config.value_stratum_min_kop
    repeats = config.bootstrap_repeats
    seed = config.random_state

    ranking: pl.DataFrame | None = None
    coverage: dict[str, SupportCoverage] = {}
    if spec.evaluation_window is not None and spec.train_window is not None:
        ranking = source.ranking(*spec.evaluation_window, support)
        coverage = {
            "train_window": source.coverage(*spec.train_window, support),
            "evaluation_window": source.coverage(*spec.evaluation_window, support),
        }
    stability = (
        _topk(models, ranking, config=config, seed=(seed, spec.index))
        if ranking is not None and ranking.height
        else dict.fromkeys(models, ())
    )

    results: dict[str, CandidateBlockResult] = {}
    for name, model in models.items():
        competition_items: list[CompetitionSensitivity] = []
        for target, mapping in competition.items():
            positions = [index for index, tender in enumerate(ids) if tender in mapping]
            y_target = np.array([mapping[ids[index]] for index in positions], dtype=np.int8)
            competition_items.append(
                CompetitionSensitivity(
                    target=target,
                    value=auc_with_ci(y_target, scores[name][positions], random_state=seed, repeats=repeats),
                )
            )
        results[name] = CandidateBlockResult(
            name=name,
            role="reference" if name == reference.name else "support",
            feature_names=model.feature_names,
            n_design_columns=len(model.columns),
            metrics=_unified_metrics(y_eval, scores[name], ids, random_state=seed, bootstrap_repeats=repeats),
            buyer_cluster_auc_ci=_bootstrap_auc_ci_by_buyer(
                y_eval, scores[name], buyers, random_state=seed, repeats=repeats
            ),
            stratum=StratumAuc(
                min_value_kop=config.value_stratum_min_kop,
                value=auc_with_ci(y_eval[in_stratum], scores[name][in_stratum], random_state=seed, repeats=repeats),
            ),
            competition=tuple(competition_items),
            topk=stability[name],
            tuning=model.tuning,
        )

    deltas = tuple(
        _paired_delta(
            y_eval,
            scores[candidate.name],
            scores[reference.name],
            ids,
            buyers,
            candidate=candidate.name,
            reference=reference.name,
            random_state=seed,
            bootstrap_repeats=repeats,
        )
        for candidate in candidates
    )
    block = SupportBlock(
        block_id=spec.block_id,
        block_kind=spec.block_kind,
        cohort_status=spec.cohort_status,
        train_label_cutoff=spec.train_label_cutoff,
        train_max_date=max(train.get_column("regime_date").to_list()),
        evaluation_min_date=min(evaluation.get_column("regime_date").to_list()),
        support=support,
        counts=LabeledCounts(
            train_labeled=train_all.height,
            train_positive=_positives(train_all),
            train_in_support=train.height,
            train_positive_in_support=_positives(train),
            evaluation_labeled=eval_all.height,
            evaluation_positive=_positives(eval_all),
            evaluation_in_support=evaluation.height,
            evaluation_positive_in_support=_positives(evaluation),
        ),
        coverage=coverage,
        candidates=results,
        deltas=deltas,
        n_ranking=None if ranking is None else ranking.height,
    )
    predictions = pl.concat(
        [
            pl.DataFrame(
                {
                    "tender_id": ids,
                    "block": [spec.block_id] * len(ids),
                    "candidate": [name] * len(ids),
                    "score": scores[name].astype(np.float64),
                    "label": y_eval,
                },
                schema=empty_predictions().schema,
            )
            for name in models
        ]
    )
    return block, predictions


def _availability(labels: pl.DataFrame) -> dict[str, datetime]:
    """Момент публічності кожної мітки."""
    return {
        str(row["tender_id"]): row[_LABEL_AVAILABILITY_COLUMN]
        for row in labels.select("tender_id", _LABEL_AVAILABILITY_COLUMN).iter_rows(named=True)
    }


def _chronological(
    labeled: pl.DataFrame, labels: pl.DataFrame, fold: FoldSpec, availability: Mapping[str, datetime]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Розрізає мічену сукупність на навчальну частину зі зрілими мітками й вікно оцінювання."""
    train = _labeled_frame(
        labeled.filter(pl.col("regime_date").is_between(fold.train_start, fold.train_end)),
        training_labels_for_fold(labels, fold, label_column=_PRIMARY_LABEL),
        availability,
    )
    evaluation = _labeled_frame(
        labeled.filter(pl.col("regime_date").is_between(fold.eval_start, fold.eval_end)),
        binary_labels_from_audit(labels, label_column=_PRIMARY_LABEL),
        availability,
    )
    return train, evaluation


def _fold_spec(fold: FoldSpec, index: int) -> _BlockSpec:
    """Опис хронологічного блоку з вікнами для ранжування й покриття."""
    return _BlockSpec(
        block_id=fold.fold_id,
        block_kind="chronological_fold",
        cohort_status=fold.cohort_status,
        train_label_cutoff=_fit_cutoff(fold.train_end) - _CUTOFF_EPSILON,
        index=index,
        train_window=(fold.train_start, fold.train_end),
        evaluation_window=(fold.eval_start, fold.eval_end),
    )


def _evidence(blocks: Sequence[SupportBlock], config: SupportCandidateConfig) -> tuple[CandidateEvidence, ...]:
    """Збирає докази правила вибору лише з фолдів вибору."""
    by_id = {block.block_id: block for block in blocks}
    interval_key = "delta_auc_ci" if config.selection.interval is SelectionInterval.ROW else "delta_auc_ci_by_buyer"
    evidence: list[CandidateEvidence] = []
    for candidate in config.candidates:
        aucs: dict[str, float | None] = {}
        lows: dict[str, float | None] = {}
        for fold in config.selection.folds:
            block = by_id.get(fold)
            delta = None if block is None else next(item for item in block.deltas if item.candidate == candidate.name)
            interval = None if delta is None else getattr(delta, interval_key)
            aucs[fold] = None if block is None else block.candidates[candidate.name].metrics.auc_roc
            lows[fold] = None if interval is None else float(interval["low"])
        evidence.append(
            CandidateEvidence(
                name=candidate.name, n_features=len(candidate.feature_names), auc_by_fold=aucs, delta_lower_by_fold=lows
            )
        )
    return tuple(evidence)


def run_support_development(
    source: PopulationSource,
    labels: pl.DataFrame,
    competition: pl.DataFrame,
    *,
    config: SupportCandidateConfig,
    input_sha256: Mapping[str, str] | None = None,
) -> SupportDevelopmentReport:
    """Навчає й порівнює кандидатів на dev-фолдах; рядки reused_2025 не читаються взагалі."""
    labeled = source.labeled(labels.get_column("tender_id").to_list(), start=_TRAIN_WINDOW_FLOOR, end=_DEVELOPMENT_END)
    manifest = development_folds(labeled, labels, label_column=_PRIMARY_LABEL)
    availability = _availability(labels)
    targets = _competition_maps(competition, config.competition_targets)

    blocks: list[SupportBlock] = []
    predictions: list[pl.DataFrame] = []
    for index, fold in enumerate(manifest):
        train, evaluation = _chronological(labeled, labels, fold, availability)
        block, frame = _evaluate_block(
            train,
            evaluation,
            spec=_fold_spec(fold, index),
            candidates=config.candidates,
            config=config,
            competition=targets,
            source=source,
        )
        blocks.append(block)
        predictions.append(frame)

    cutoff = _fit_cutoff(_DEVELOPMENT_END) - _CUTOFF_EPSILON
    development = _labeled_frame(
        labeled, binary_labels_from_audit(labels, label_column=_PRIMARY_LABEL, available_by=cutoff), availability
    )
    _, eval_index = _buyer_disjoint_split(
        development.get_column("buyer_id").to_list(), random_state=config.random_state
    )
    in_evaluation = np.zeros(development.height, dtype=bool)
    in_evaluation[eval_index] = True
    block, frame = _evaluate_block(
        development.filter(pl.Series(~in_evaluation)),
        development.filter(pl.Series(in_evaluation)),
        spec=_BlockSpec(
            block_id=_GROUP_BLOCK_ID,
            block_kind="buyer_disjoint",
            cohort_status="development",
            train_label_cutoff=cutoff,
            index=len(manifest),
            train_window=None,
            evaluation_window=None,
        ),
        candidates=config.candidates,
        config=config,
        competition=targets,
        source=source,
    )
    blocks.append(block)
    predictions.append(frame)

    evidence = _evidence(blocks, config)
    return SupportDevelopmentReport(
        config=config,
        manifest=manifest,
        blocks=tuple(blocks),
        evidence=evidence,
        selection=select_support_candidate(evidence, config.selection),
        predictions=pl.concat(predictions),
        random_state=config.random_state,
        bootstrap_repeats=config.bootstrap_repeats,
        topk_refits=config.topk_refits,
        n_labeled_rows=labeled.height,
        input_sha256=dict(input_sha256 or {}),
    )


def run_reused_evaluation(
    source: PopulationSource,
    labels: pl.DataFrame,
    competition: pl.DataFrame,
    *,
    config: SupportCandidateConfig,
    selected: str,
    development_metrics_sha256: str | None = None,
    input_sha256: Mapping[str, str] | None = None,
) -> SupportReusedReport:
    """Один раз оцінює вже обраного кандидата й референс на reused_2025 без жодного вибору чи тюнінгу на ньому."""
    candidate = config.candidate(selected)
    fold = next(item for item in _planned_folds() if item.fold_id == _REUSED_FOLD)
    labeled = source.labeled(labels.get_column("tender_id").to_list(), start=_TRAIN_WINDOW_FLOOR, end=fold.eval_end)
    _checked_folds(labeled, labels, (fold,), label_column=_PRIMARY_LABEL)
    train, evaluation = _chronological(labeled, labels, fold, _availability(labels))
    block, predictions = _evaluate_block(
        train,
        evaluation,
        spec=_fold_spec(fold, 0),
        candidates=(candidate,),
        config=config,
        competition=_competition_maps(competition, config.competition_targets),
        source=source,
    )
    return SupportReusedReport(
        config=config,
        selected=candidate.name,
        fold=fold,
        blocks=(block,),
        predictions=predictions if predictions.height else empty_predictions(),
        random_state=config.random_state,
        bootstrap_repeats=config.bootstrap_repeats,
        topk_refits=config.topk_refits,
        n_labeled_rows=labeled.height,
        development_metrics_sha256=development_metrics_sha256,
        input_sha256=dict(input_sha256 or {}),
    )
