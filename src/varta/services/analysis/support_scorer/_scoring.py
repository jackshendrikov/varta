import json
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.diagnostics import MemorySampler
from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.enums import DisclosureRegime
from varta.domain.scoring.artifact import ScorerArtifact, replay_scores
from varta.domain.scoring.explanation import ScoreExplanation, explanation_to_dict, verify_explanation
from varta.domain.scoring.support import THRESHOLD_BAND_FEATURES, ModelSupport, ScoreUnavailableReason
from varta.domain.scoring.support_artifact import SupportArtifact, support_explainer
from varta.domain.segments import Segment
from varta.services.analysis.model_development.support import PopulationSource, in_support_expr
from varta.services.analysis.model_development.support._preprocessor import (
    AMOUNT_FEATURE,
    CURRENCY_COLUMN,
    DISCLOSURE_COLUMN,
    VALUE_COLUMN,
)
from varta.services.analysis.scoring import _SCORE_BATCH_ROWS

from ._artifact import support_preprocessor_from_artifact
from ._bootstrap import SupportBootstrap

__all__ = ["DIAGNOSTIC_FLAGS", "SupportScoringReport", "score_support_population", "unavailable_reason_expr"]

_UAH: Final[str] = "UAH"
_SCHEMA: Final[dict[str, Any]] = {
    "tender_id": pl.String,
    "score_final": pl.Float64,
    "indicators": pl.String,
    "score_unavailable_reason": pl.String,
}
# Прапорці історії аудитів для приймання топу: діагностика складу, а не ознаки моделі
DIAGNOSTIC_FLAGS: Final[tuple[str, ...]] = ("audit_no_prior_audit", "audit_history_365d_censored")
_DIAGNOSTICS_SCHEMA: Final[dict[str, Any]] = {"tender_id": pl.String, **dict.fromkeys(DIAGNOSTIC_FLAGS, pl.Int8)}
_REPLICAS_SCHEMA: Final[dict[str, Any]] = {"replicate_id": pl.Int32, "tender_id": pl.String, "score": pl.Float64}
_OUTSIDE: Final[str] = ScoreUnavailableReason.OUTSIDE_MODEL_SUPPORT.value
_INSUFFICIENT: Final[str] = ScoreUnavailableReason.INSUFFICIENT_INPUTS.value


def unavailable_reason_expr(support: ModelSupport) -> pl.Expr:
    """Векторна причина відсутності балу в порядку перевірок продуктової вітрини.

    Рядок, який перевірки не відхилили, але якого немає серед оцінених, не має ознак, тож це нестача вхідних.
    """
    disclosure = pl.col(DISCLOSURE_COLUMN)
    value = pl.col(VALUE_COLUMN)
    currency = pl.col(CURRENCY_COLUMN)
    return (
        pl.when(disclosure.is_not_null() & (disclosure != DisclosureRegime.MANDATORY.value))
        .then(pl.lit(_OUTSIDE))
        .when(disclosure.is_null() | value.is_null() | currency.is_null())
        .then(pl.lit(_INSUFFICIENT))
        .when(currency != _UAH)
        .then(pl.lit(_OUTSIDE))
        .when((value < support.min_value_kop) | (value > support.max_value_kop))
        .then(pl.lit(_OUTSIDE))
        .otherwise(pl.lit(_INSUFFICIENT))
        .alias("score_unavailable_reason")
    )


@dataclass(slots=True, frozen=True)
class SupportScoringReport:
    """Підсумок скорування сукупності: покриття бала за кількістю й сумою та причини відсутності."""

    model_id: str
    n_population: int
    n_scored: int
    n_by_reason: dict[str, int]
    population_value_kop: int
    scored_value_kop: int
    score_min: float | None
    score_median: float | None
    score_max: float | None
    n_distinct_scores: int
    n_replicas: int
    n_no_prior_and_censored: int
    duration_s: float
    peak_memory_bytes: int

    def as_metrics(self) -> dict[str, Any]:
        """Словник метрик кроку; частки рахуються від сукупності сегмента A, а не від усього silver.

        Частка без попередніх перевірок і з цензурованою історією рахується від оцінених процедур, бо лише для
        них записано діагностику.
        """
        return {
            "model_id": self.model_id,
            "n_population": self.n_population,
            "n_scored": self.n_scored,
            "scored_share": self.n_scored / self.n_population if self.n_population else 0.0,
            "n_replicas": self.n_replicas,
            "n_no_prior_and_censored": self.n_no_prior_and_censored,
            "no_prior_and_censored_share_of_scored": self.n_no_prior_and_censored / self.n_scored
            if self.n_scored
            else None,
            "n_by_reason": dict(self.n_by_reason),
            "population_value_kop": self.population_value_kop,
            "scored_value_kop": self.scored_value_kop,
            "scored_value_share": self.scored_value_kop / self.population_value_kop
            if self.population_value_kop
            else 0.0,
            "score_min": self.score_min,
            "score_median": self.score_median,
            "score_max": self.score_max,
            "n_distinct_scores": self.n_distinct_scores,
            "duration_s": self.duration_s,
            "peak_memory_bytes": self.peak_memory_bytes,
        }


def _population(silver_path: Path) -> pl.LazyFrame:
    """Сукупність сегмента A з датою режиму: та сама, на якій модель навчали й порівнювали."""
    scan = pl.scan_parquet(silver_path)
    absent = [name for name in ("id", "segment", "regime_date") if name not in scan.collect_schema().names()]
    if absent:
        raise SchemaError(f"support scoring: у {silver_path.name} бракує колонок {', '.join(absent)}")
    return scan.filter(pl.col("segment") == str(Segment.A), pl.col("regime_date").is_not_null()).select(
        pl.col("id").alias("tender_id"), "regime_date", VALUE_COLUMN, CURRENCY_COLUMN, DISCLOSURE_COLUMN
    )


def _month_windows(first: date, last: date) -> Iterator[tuple[date, date]]:
    """Календарні місяці, що покривають відрізок дат, обрізані його межами."""
    cursor = first.replace(day=1)
    while cursor <= last:
        following = (cursor + timedelta(days=31)).replace(day=1)
        yield max(cursor, first), min(following - timedelta(days=1), last)
        cursor = following


def _observed_exprs(scorer: ScorerArtifact) -> list[pl.Expr]:
    """Чи є значення ознаки спостереженим: непорожнє, відоме моделі, з відомим порогом для смуг."""
    bands = frozenset(THRESHOLD_BAND_FEATURES)
    threshold_known = pl.sum_horizontal(*(pl.col(name).fill_null(0) for name in THRESHOLD_BAND_FEATURES)) > 0
    categorical = frozenset(scorer.categorical_feature_names)
    exprs: list[pl.Expr] = []
    for name in scorer.feature_names:
        if name == AMOUNT_FEATURE:
            expr = pl.col(VALUE_COLUMN).is_not_null() & (pl.col(CURRENCY_COLUMN) == _UAH)
        elif name in bands:
            expr = threshold_known
        elif name in categorical:
            expr = pl.col(name).cast(pl.Int64).is_in(list(scorer.category_levels[name]))
        else:
            expr = pl.col(name).is_not_null()
        exprs.append(expr.fill_null(value=False).alias(name))
    return exprs


def _render_explanation(
    explanation: ScoreExplanation, observed: dict[str, bool], feature_names: tuple[str, ...], score: float
) -> str:
    """Додає ознаку спостереженості до внесків, звіряє адитивність і подає розкладку в форматі замороженого скорера."""
    contributions = {name: replace(item, observed=observed[name]) for name, item in explanation.contributions.items()}
    checked = replace(explanation, contributions=contributions)
    verify_explanation(checked, feature_names=feature_names, score=score)
    return json.dumps(explanation_to_dict(checked), sort_keys=True, ensure_ascii=False)


@dataclass(slots=True, frozen=True)
class _Chunk:
    """Результат місяця: рядки балів, самі бали, діагностика історії аудитів і бали реплік для тих самих рядків."""

    scored: pl.DataFrame
    scores: npt.NDArray[np.float64]
    diagnostics: pl.DataFrame
    replicas: pl.DataFrame


def _empty_chunk() -> _Chunk:
    """Місяць без жодної процедури в підтримці."""
    return _Chunk(
        pl.DataFrame(schema=_SCHEMA),
        np.empty(0, dtype=np.float64),
        pl.DataFrame(schema=_DIAGNOSTICS_SCHEMA),
        pl.DataFrame(schema=_REPLICAS_SCHEMA),
    )


def _scored_chunk(
    features: pl.DataFrame,
    artifact: SupportArtifact,
    replica_scorers: tuple[tuple[int, ScorerArtifact], ...],
    batch_rows: int,
) -> _Chunk:
    """Бали й розкладки для рядків у межах підтримки, пакетами, щоб щільна матриця не росла разом із місяцем."""
    scorer = artifact.scorer
    preprocessor = support_preprocessor_from_artifact(artifact)
    explainer = support_explainer(scorer)
    observed_exprs = _observed_exprs(scorer)
    columns = scorer.output_feature_names
    parts: list[pl.DataFrame] = []
    replica_parts: list[pl.DataFrame] = []
    all_scores: list[npt.NDArray[np.float64]] = []
    for offset in range(0, features.height, batch_rows):
        batch = features.slice(offset, batch_rows)
        matrix = preprocessor.transform(batch)
        scores = replay_scores(scorer, matrix)
        observed_rows = batch.select(observed_exprs).to_dicts()
        indicators = [
            _render_explanation(
                explainer.explain(dict(zip(columns, row, strict=True))), observed, scorer.feature_names, score
            )
            for row, observed, score in zip(matrix.tolist(), observed_rows, scores.tolist(), strict=True)
        ]
        parts.append(
            pl.DataFrame(
                {
                    "tender_id": batch.get_column("tender_id"),
                    "score_final": pl.Series(scores, dtype=pl.Float64),
                    "indicators": pl.Series(indicators, dtype=pl.String),
                    "score_unavailable_reason": pl.Series([None] * batch.height, dtype=pl.String),
                },
                schema=_SCHEMA,
            )
        )
        # Репліка рахується на тій самій матриці: відрізняються лише коефіцієнти, препроцесор і межі спільні
        replica_parts.extend(
            pl.DataFrame(
                {
                    "replicate_id": [replicate_id] * batch.height,
                    "tender_id": batch.get_column("tender_id"),
                    "score": replay_scores(replica, matrix),
                },
                schema=_REPLICAS_SCHEMA,
            )
            for replicate_id, replica in replica_scorers
        )
        all_scores.append(scores)
    if not parts:
        return _empty_chunk()
    diagnostics = features.select("tender_id", *(pl.col(name).cast(pl.Int8) for name in DIAGNOSTIC_FLAGS))
    replicas = (
        pl.concat(replica_parts).sort("replicate_id", maintain_order=True)
        if replica_parts
        else pl.DataFrame(schema=_REPLICAS_SCHEMA)
    )
    return _Chunk(pl.concat(parts), np.concatenate(all_scores), diagnostics, replicas)


def _stage(chunks: list[Path], staged: Path) -> pl.DataFrame:
    """Зводить місячні частини в один файл у порядку місяців і повертає кількість рядків та процедур."""
    pl.concat([pl.scan_parquet(path) for path in chunks]).sink_parquet(staged, compression="zstd", maintain_order=True)
    return pl.scan_parquet(staged).select(pl.len().alias("n"), pl.col("tender_id").n_unique().alias("u")).collect()


def _require_counts(counts: pl.DataFrame, *, rows: int, unique: int, what: str) -> None:
    """Зупиняє крок, якщо зведений файл має інше число рядків чи процедур, ніж оцінено."""
    if counts.item(0, "n") != rows or counts.item(0, "u") != unique:
        raise ScoringError(
            f"support scoring: у {what} {counts.item(0, 'n')} рядків і {counts.item(0, 'u')} унікальних процедур "
            f"проти очікуваних {rows} і {unique}"
        )


def score_support_population(
    source: PopulationSource,
    silver_path: Path,
    artifact: SupportArtifact,
    output: Path,
    *,
    diagnostics: Path,
    replicas: Path,
    bootstrap: SupportBootstrap,
    batch_rows: int = _SCORE_BATCH_ROWS,
) -> SupportScoringReport:
    """Скорує сукупність: у підтримці - бал і розкладка, поза нею - NULL і причина; кожна процедура рівно раз.

    Для оцінених процедур поруч пишуться входи приймання топу: прапорці історії аудитів на дату процедури
    (з того самого коду історії, що й у навчанні) і бали бутстреп-реплік моделі в довгому форматі.
    """
    started = time.perf_counter()
    sampler = MemorySampler("support-scoring-mem-sampler")
    sampler.start()
    try:
        population = _population(silver_path)
        bounds = population.select(
            pl.len().alias("n"), pl.col("regime_date").min().alias("first"), pl.col("regime_date").max().alias("last")
        ).collect()
        n_population = int(bounds.item(0, "n"))
        if n_population == 0:
            raise IngestError("support scoring: у silver немає процедур сегмента A з датою режиму")

        replica_scorers = bootstrap.scorers(artifact.scorer)
        targets = {"scores": output, "diagnostics": diagnostics, "replicas": replicas}
        for target in targets.values():
            target.parent.mkdir(parents=True, exist_ok=True)
        reason_expr = unavailable_reason_expr(artifact.support)
        n_by_reason: dict[str, int] = {}
        value_total = 0
        value_scored = 0
        n_missing_history = 0
        score_chunks: list[npt.NDArray[np.float64]] = []
        with tempfile.TemporaryDirectory(prefix=".support-scores-", dir=output.parent) as temporary:
            chunks: dict[str, list[Path]] = {name: [] for name in targets}
            for number, (start, end) in enumerate(_month_windows(bounds.item(0, "first"), bounds.item(0, "last"))):
                window = population.filter(pl.col("regime_date").is_between(start, end)).collect()
                # Місяць без жодного рядка в підтримці не має чого обчислювати, а порожній кадр історії не будується
                has_support = bool(window.select(in_support_expr(artifact.support)).get_column("in_support").any())
                chunk = (
                    _scored_chunk(source.ranking(start, end, artifact.support), artifact, replica_scorers, batch_rows)
                    if has_support
                    else _empty_chunk()
                )
                scored_ids = chunk.scored.get_column("tender_id").implode()
                unscored = window.filter(~pl.col("tender_id").is_in(scored_ids)).select(
                    "tender_id",
                    pl.lit(None, dtype=pl.Float64).alias("score_final"),
                    pl.lit(None, dtype=pl.String).alias("indicators"),
                    reason_expr,
                )
                for reason, count in unscored.group_by("score_unavailable_reason").len().iter_rows():
                    n_by_reason[reason] = n_by_reason.get(reason, 0) + int(count)
                uah = window.filter((pl.col(CURRENCY_COLUMN) == _UAH) & (pl.col(VALUE_COLUMN) >= 0))
                value_total += int(uah.get_column(VALUE_COLUMN).sum())
                value_scored += int(uah.filter(pl.col("tender_id").is_in(scored_ids)).get_column(VALUE_COLUMN).sum())
                n_missing_history += chunk.diagnostics.filter(
                    pl.all_horizontal(pl.col(name) == 1 for name in DIAGNOSTIC_FLAGS)
                ).height
                score_chunks.append(chunk.scores)
                frames = {
                    "scores": pl.concat([chunk.scored, unscored.select(list(_SCHEMA))]),
                    "diagnostics": chunk.diagnostics,
                    "replicas": chunk.replicas,
                }
                for name, frame in frames.items():
                    path = Path(temporary) / f"{name}_{number:06d}.parquet"
                    frame.write_parquet(path, compression="zstd")
                    chunks[name].append(path)

            n_scored = sum(part.size for part in score_chunks)
            expected = {
                "scores": (n_population, n_population),
                "diagnostics": (n_scored, n_scored),
                "replicas": (n_scored * len(replica_scorers), n_scored if replica_scorers else 0),
            }
            staged = {name: Path(temporary) / f"staged_{name}.parquet" for name in targets}
            for name, target in targets.items():
                rows, unique = expected[name]
                _require_counts(_stage(chunks[name], staged[name]), rows=rows, unique=unique, what=target.name)
            for name, target in targets.items():
                staged[name].replace(target)

        scores_all = np.concatenate(score_chunks) if score_chunks else np.empty(0, dtype=np.float64)
        return SupportScoringReport(
            model_id=artifact.scorer.model_id,
            n_population=n_population,
            n_scored=int(scores_all.size),
            n_by_reason=dict(sorted(n_by_reason.items())),
            population_value_kop=value_total,
            scored_value_kop=value_scored,
            score_min=float(scores_all.min()) if scores_all.size else None,
            score_median=float(np.median(scores_all)) if scores_all.size else None,
            score_max=float(scores_all.max()) if scores_all.size else None,
            n_distinct_scores=int(np.unique(scores_all).size),
            n_replicas=len(replica_scorers),
            n_no_prior_and_censored=n_missing_history,
            duration_s=time.perf_counter() - started,
            peak_memory_bytes=sampler.peak,
        )
    finally:
        sampler.stop()
