from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import duckdb
import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.scoring.support import ScoreUnavailableReason
from varta.domain.scoring.support_artifact import SupportArtifact
from varta.services.analysis.scoring._folds_and_data import _SCALED_BOUND, _SCALED_KNEE

__all__ = [
    "MODEL_SUFFIX",
    "OBSERVED_SUFFIX",
    "ORIGINAL_SUFFIX",
    "RESTORED_COLUMN",
    "UNRESTORABLE_COLUMN",
    "PreparedSupportInputs",
    "inverse_soft_knee",
    "prepare_support_inputs",
    "read_scored_inputs",
    "restoration_report",
]

ORIGINAL_SUFFIX: Final = "__original"
MODEL_SUFFIX: Final = "__model"
OBSERVED_SUFFIX: Final = "__observed"
RESTORED_COLUMN: Final = "restored_inputs"
UNRESTORABLE_COLUMN: Final = "unrestorable_inputs"
_INSUFFICIENT: Final = ScoreUnavailableReason.INSUFFICIENT_INPUTS.value
_BASE_COLUMNS: Final = (
    "tender_id",
    "buyer_id",
    "regime_date",
    "segment",
    "category",
    "currency",
    "disclosure",
    "score_unavailable_reason",
)
# Лічильники історії аудитів цілі, а частка Лапласа виводиться з них: це перевірка відновлення поза самою моделлю.
_AUDIT_INTEGER: Final = (
    "audit_known_outcomes_365d",
    "audit_positive_outcomes_365d",
    "audit_published_conclusions_365d",
    "audit_days_since_last_conclusion",
)
_AUDIT_RATE: Final = "audit_laplace_rate_365d"
_INTEGRALITY_TOLERANCE: Final = 1e-6


@dataclass(slots=True, frozen=True)
class PreparedSupportInputs:
    """Вузькі файли оцінених процедур і процедур без бала через нестачу входів."""

    scored: Path
    insufficient: Path
    n_input_rows: int
    n_scored_facts: int


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _paths(paths: list[str]) -> str:
    return "[" + ", ".join(_literal(path) for path in paths) + "]"


def _scored_query(facts: str, features: str, target: str, artifact: SupportArtifact) -> str:
    """Розбір JSON до з'єднання: у хеш-таблицю потрапляють вузькі типізовані колонки, а не рядки ознак."""
    scorer = artifact.scorer
    names = list(scorer.feature_names)
    categorical = frozenset(scorer.categorical_feature_names)
    model_paths = ["$.model_id"]
    for name in names:
        model_paths.extend((f"$.contributions.{name}.value", f"$.contributions.{name}.observed"))
    original_names = ["buyer_history_support_365d", *names]
    original_paths = ["$.source_fields.tender_value_kop", *(f"$.indicator_values.{name}" for name in original_names)]
    model_columns = ", ".join(
        f'TRY_CAST(m[{2 * index + 2}] AS DOUBLE) AS "{name}{MODEL_SUFFIX}", '
        f'TRY_CAST(m[{2 * index + 3}] AS BOOLEAN) AS "{name}{OBSERVED_SUFFIX}"'
        for index, name in enumerate(names)
    )
    original_columns = ", ".join(
        f"TRY_CAST(o[{index + 2}] AS {'BIGINT' if name in categorical or index == 0 else 'DOUBLE'}) "
        f'AS "{name}{ORIGINAL_SUFFIX}"'
        for index, name in enumerate(original_names)
    )
    base = ", ".join(_BASE_COLUMNS)
    scored = (
        f"SELECT {base}, CAST(score_final AS DOUBLE) AS score_final, CAST(tender_value * 100 AS BIGINT) "
        f"AS fact_value_kop, m[1] ->> '$' AS model_id, {model_columns} FROM (SELECT *, json_extract(indicators, "
        f"{_paths(model_paths)}) AS m FROM read_parquet({facts}) WHERE score_final IS NOT NULL)"
    )
    originals = (
        f"SELECT tender_id, TRY_CAST(o[1] AS BIGINT) AS source_value_kop, {original_columns} FROM (SELECT tender_id, "
        f"json_extract(features, {_paths(original_paths)}) AS o FROM read_parquet({features}) SEMI JOIN ids "
        "USING (tender_id))"
    )
    joined = (
        f"SELECT {', '.join(f's.{name}' for name in _BASE_COLUMNS)}, s.score_final, s.model_id, "
        "v.tender_id IS NOT NULL AS feature_row_present, "
        "COALESCE(v.source_value_kop, s.fact_value_kop) AS tender_value_kop, "
        "v.source_value_kop IS NOT NULL AND v.source_value_kop IS DISTINCT FROM s.fact_value_kop "
        f"AS value_differs_from_fact, s.* EXCLUDE ({base}, score_final, model_id, fact_value_kop), "
        "v.* EXCLUDE (tender_id, source_value_kop) FROM s LEFT JOIN v USING (tender_id)"
    )
    return (
        f"COPY (WITH ids AS (SELECT tender_id FROM read_parquet({facts}) WHERE score_final IS NOT NULL), "
        f"s AS ({scored}), v AS ({originals}) {joined}) TO {target} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def _insufficient_query(facts: str, features: str, target: str) -> str:
    """Процедури без бала через нестачу входів і наявність у них запису ознак."""
    selected = (
        "SELECT tender_id, segment, score_final IS NOT NULL AS has_score, score_unavailable_reason, currency, "
        f"disclosure, CAST(tender_value * 100 AS BIGINT) AS tender_value_kop FROM read_parquet({facts}) "
        f"WHERE segment = 'A' AND score_unavailable_reason = {_literal(_INSUFFICIENT)}"
    )
    return (
        f"COPY (WITH i AS ({selected}), p AS (SELECT DISTINCT tender_id FROM read_parquet({features}) SEMI JOIN i "
        "USING (tender_id)) SELECT i.*, p.tender_id IS NOT NULL AS feature_row_present FROM i LEFT JOIN p "
        f"USING (tender_id)) TO {target} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def prepare_support_inputs(
    fact_path: Path, features_path: Path, directory: Path, artifact: SupportArtifact, *, memory_limit_mb: int
) -> PreparedSupportInputs:
    """Витягує з продуктових JSON вхідні значення оцінених процедур і факти процедур без бала."""
    facts, features = _literal(fact_path.as_posix()), _literal(features_path.as_posix())
    scored, insufficient = directory / "scored_inputs.parquet", directory / "insufficient_inputs.parquet"
    directory.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as connection:
        for statement in (
            f"SET memory_limit='{memory_limit_mb}MB'",
            "SET threads=1",
            "SET preserve_insertion_order=false",
            "SET enable_progress_bar=false",
        ):
            connection.execute(statement)
        counts = connection.execute(f"SELECT count(*), count(score_final) FROM read_parquet({facts})").fetchone()
        n_input, n_scored = (0, 0) if counts is None else (int(counts[0]), int(counts[1]))
        connection.execute(_scored_query(facts, features, _literal(scored.as_posix()), artifact))
        connection.execute(_insufficient_query(facts, features, _literal(insufficient.as_posix())))
    return PreparedSupportInputs(scored, insufficient, n_input, n_scored)


def inverse_soft_knee(transformed: pl.Expr) -> pl.Expr:
    """Обертає soft-knee стиснення; значення на межі насичення не мають скінченного прообразу й дають NULL."""
    span = _SCALED_BOUND - _SCALED_KNEE
    magnitude = transformed.abs()
    return (
        pl.when(magnitude <= _SCALED_KNEE)
        .then(transformed)
        .when(magnitude < _SCALED_BOUND)
        .then(transformed.sign() * (_SCALED_KNEE + span * (span / (_SCALED_BOUND - magnitude) - 1.0)))
        .otherwise(None)
    )


def _restored(name: str, artifact: SupportArtifact) -> pl.Expr:
    """Прообраз значення з розкладки бала в одиницях сирої ознаки."""
    scaler = artifact.scorer.scaler
    value = pl.col(f"{name}{MODEL_SUFFIX}")
    if name in scaler.centers:
        return inverse_soft_knee(value) * scaler.scales[name] + scaler.centers[name]
    return value


def read_scored_inputs(prepared: PreparedSupportInputs, artifact: SupportArtifact) -> pl.DataFrame:
    """Читає оцінені процедури: оригінал ознаки має пріоритет, розкладка заповнює лише відсутні в продукті входи."""
    scorer = artifact.scorer
    frame = pl.read_parquet(prepared.scored)
    if frame.height != prepared.n_scored_facts or frame["tender_id"].n_unique() != frame.height:
        raise SchemaError("support validation: повторні tender_id серед оцінених процедур або у файлі ознак")
    if frame.filter(pl.col("model_id").ne_missing(scorer.model_id)).height:
        raise SchemaError("support validation: продуктові бали належать іншій моделі або не мають розкладки")
    absent = [name for name in scorer.feature_names if frame[f"{name}{OBSERVED_SUFFIX}"].null_count()]
    if absent:
        raise SchemaError(f"support validation: розкладка бала без ознак {', '.join(absent)}")
    restored: list[pl.Expr] = []
    unrestorable: list[pl.Expr] = []
    finals: list[pl.Expr] = []
    for name in scorer.feature_names:
        original = pl.col(f"{name}{ORIGINAL_SUFFIX}")
        candidate = pl.when(pl.col(f"{name}{OBSERVED_SUFFIX}")).then(_restored(name, artifact))
        needed = original.is_null() & pl.col(f"{name}{OBSERVED_SUFFIX}")
        restored.append((needed & candidate.is_not_null()).cast(pl.Int32))
        unrestorable.append((needed & candidate.is_null()).cast(pl.Int32))
        dtype = pl.Int64 if name in scorer.categorical_feature_names else pl.Float64
        finals.append(pl.coalesce(original.cast(pl.Float64), candidate).cast(dtype).alias(name))
    return frame.with_columns(
        *finals,
        pl.col(f"buyer_history_support_365d{ORIGINAL_SUFFIX}").alias("buyer_history_support_365d"),
        pl.sum_horizontal(restored).alias(RESTORED_COLUMN),
        pl.sum_horizontal(unrestorable).alias(UNRESTORABLE_COLUMN),
    )


def _feature_restoration(frame: pl.DataFrame, name: str, artifact: SupportArtifact) -> dict[str, Any]:
    """Лічильники відновлення однієї ознаки й похибка оберненого перетворення там, де оригінал відомий."""
    original = pl.col(f"{name}{ORIGINAL_SUFFIX}").cast(pl.Float64)
    observed = pl.col(f"{name}{OBSERVED_SUFFIX}")
    candidate = _restored(name, artifact)
    scaled = name in artifact.scorer.scaler.centers
    beyond = pl.col(f"{name}{MODEL_SUFFIX}").abs() > _SCALED_KNEE if scaled else pl.lit(value=False)
    needed = original.is_null() & observed
    both = original.is_not_null() & observed & pl.col(f"{name}{MODEL_SUFFIX}").is_not_null()
    error = ((candidate - original).abs() / pl.max_horizontal(original.abs(), pl.lit(1.0))).filter(both)
    row = frame.select(
        original.is_not_null().sum().alias("n_original"),
        (needed & candidate.is_not_null()).sum().alias("n_restored"),
        (needed & candidate.is_not_null() & beyond).sum().alias("n_restored_beyond_knee"),
        (needed & candidate.is_null()).sum().alias("n_unrestorable"),
        both.sum().alias("n_cross_checked"),
        (both & beyond).sum().alias("n_cross_checked_beyond_knee"),
        error.max().alias("max_cross_check_rel_error"),
    ).row(0, named=True)
    return {
        key: (None if value is None else (float(value) if key.startswith("max") else int(value)))
        for key, value in row.items()
    }


def _audit_consistency(frame: pl.DataFrame) -> dict[str, Any] | None:
    """Цілочисельність лічильників і тотожність частки Лапласа на відновлених значеннях історії аудитів."""
    if not all(name in frame.columns for name in (*_AUDIT_INTEGER, _AUDIT_RATE)):
        return None
    restored = frame.filter(pl.col(f"{_AUDIT_RATE}{ORIGINAL_SUFFIX}").is_null(), pl.col(_AUDIT_RATE).is_not_null())
    deviations = {
        name: restored.select((pl.col(name) - pl.col(name).round()).abs().max()).item() for name in _AUDIT_INTEGER
    }
    expected = (pl.col("audit_positive_outcomes_365d").round() + 1) / (pl.col("audit_known_outcomes_365d").round() + 2)
    rate = restored.select((pl.col(_AUDIT_RATE) - expected).abs().max()).item()
    ordering = restored.filter(
        (pl.col("audit_positive_outcomes_365d") > pl.col("audit_known_outcomes_365d") + _INTEGRALITY_TOLERANCE)
        | (pl.col("audit_known_outcomes_365d") > pl.col("audit_published_conclusions_365d") + _INTEGRALITY_TOLERANCE)
        | (pl.col("audit_days_since_last_conclusion") < -_INTEGRALITY_TOLERANCE)
    ).height
    worst = max([value for value in (*deviations.values(), rate) if value is not None], default=None)
    return {
        "n_rows": restored.height,
        "max_integer_deviation": {name: None if value is None else float(value) for name, value in deviations.items()},
        "max_laplace_rate_deviation": None if rate is None else float(rate),
        "n_ordering_violations": ordering,
        "tolerance": _INTEGRALITY_TOLERANCE,
        "passed": ordering == 0 and (worst is None or worst <= _INTEGRALITY_TOLERANCE),
    }


def restoration_report(frame: pl.DataFrame, artifact: SupportArtifact) -> dict[str, Any]:
    """Підсумок відновлення входів: що взято з продукту, що з розкладки, що не має прообразу."""
    features = {name: _feature_restoration(frame, name, artifact) for name in artifact.scorer.feature_names}
    errors = [
        item["max_cross_check_rel_error"] for item in features.values() if item["max_cross_check_rel_error"] is not None
    ]
    return {
        "n_rows": frame.height,
        "n_rows_with_restored_inputs": frame.filter(pl.col(RESTORED_COLUMN) > 0).height,
        "n_rows_unrestorable": frame.filter(pl.col(UNRESTORABLE_COLUMN) > 0).height,
        "n_value_differs_from_fact": frame.filter(pl.col("value_differs_from_fact")).height,
        "n_without_feature_record": frame.filter(~pl.col("feature_row_present")).height,
        "max_cross_check_rel_error": max(errors, default=None),
        "features": features,
        "audit_consistency": _audit_consistency(frame),
        "knee": _SCALED_KNEE,
        "bound": _SCALED_BOUND,
        "note": "Оригінал ознаки з продукту має пріоритет; значення з розкладки бала обертається через зафіксований "
        "скейлер і soft-knee лише там, де продукт його не містить. Значення на межі насичення не мають скінченного "
        "прообразу: такі рядки не відтворюються й виключаються з ін'єкцій, а не заповнюються нулем. Похибка "
        "оберненого перетворення виміряна там, де відомі і оригінал, і розкладка.",
    }
