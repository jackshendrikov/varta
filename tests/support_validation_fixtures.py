import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from varta.domain.features import FEATURES, FIRST_FITTED_CATEGORY_CODE, FeatureDtype, RobustScalerParams
from varta.domain.indicators.context import log_amount
from varta.domain.scoring.artifact import ScorerArtifact, replay_scores
from varta.domain.scoring.support import SUPPORT_MODEL_FEATURES, SUPPORT_MODEL_ID, ModelSupport
from varta.domain.scoring.support_artifact import SupportArtifact, support_explainer
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.model_development.support import SupportPreprocessor
from varta.services.analysis.support_scorer._artifact import support_preprocessor_from_artifact
from varta.services.analysis.support_scorer._scoring import _observed_exprs, _render_explanation
from varta.services.analysis.support_sensitivity import update_amount_features
from varta.services.etl.external import load_threshold_rows

THRESHOLDS = Path("data/external/thresholds.csv")
MAPPING = Path("config/audit_violation_types_v2.csv")
AUDIT = (
    "audit_known_outcomes_365d",
    "audit_positive_outcomes_365d",
    "audit_laplace_rate_365d",
    "audit_published_conclusions_365d",
    "audit_days_since_last_conclusion",
)
_CENTERS_SCALES = {
    "log_amount": (14.3, 1.6),
    "audit_known_outcomes_365d": (1.0, 3.0),
    "audit_positive_outcomes_365d": (0.0, 2.0),
    "audit_laplace_rate_365d": (0.5, 0.15),
    "audit_published_conclusions_365d": (1.0, 3.0),
    "audit_days_since_last_conclusion": (75.0, 164.25),
    "distance_to_salient_threshold": (0.29, 0.47),
    "series_length": (1.0, 1.0),
    "buyer_hhi_window": (0.127, 0.143),
    "top_supplier_share_window": (0.26, 0.22),
    "pair_prior_count_365d": (1.0, 4.0),
}


def resolver() -> ThresholdResolver:
    """Резолвер над довідником порогів репозиторію."""
    return ThresholdResolver(load_threshold_rows(THRESHOLDS))


def support_artifact() -> SupportArtifact:
    """Синтетичний артефакт області підтримки з ненульовими коефіцієнтами всіх колонок."""
    categorical = tuple(name for name in SUPPORT_MODEL_FEATURES if FEATURES[name].dtype is FeatureDtype.CATEGORICAL)
    numeric = tuple(name for name in SUPPORT_MODEL_FEATURES if name not in categorical)
    levels = dict.fromkeys(categorical, (FIRST_FITTED_CATEGORY_CODE, FIRST_FITTED_CATEGORY_CODE + 1))
    scaler = RobustScalerParams(
        version="synthetic",
        feature_names=tuple(_CENTERS_SCALES),
        centers={name: value[0] for name, value in _CENTERS_SCALES.items()},
        scales={name: value[1] for name, value in _CENTERS_SCALES.items()},
        n_observed=dict.fromkeys(_CENTERS_SCALES, 100),
        n_fit_rows=100,
    )
    support = ModelSupport(9_955_000, 10_490_400_000)
    outputs = SupportPreprocessor(
        SUPPORT_MODEL_FEATURES, numeric, categorical, levels, scaler, support
    ).output_feature_names
    scorer = ScorerArtifact(
        model_id=SUPPORT_MODEL_ID,
        version="synthetic",
        feature_names=SUPPORT_MODEL_FEATURES,
        feature_set_version="v4",
        feature_scope="support",
        numeric_feature_names=numeric,
        categorical_feature_names=categorical,
        category_levels=levels,
        output_feature_names=outputs,
        scaler=scaler,
        coefficients={name: 0.05 * ((index % 7) - 3) + 0.01 for index, name in enumerate(outputs)},
        intercept=-0.2,
        c=1.0,
        train_start=date(2022, 10, 19),
        train_end=date(2024, 12, 31),
        registry_fingerprint="synthetic",
        feature_fingerprint="synthetic",
        input_sha256={},
        category_vocabulary_sha256="synthetic",
        git_sha="synthetic",
        fitted_at=datetime(2025, 1, 1, tzinfo=UTC),
    )
    return SupportArtifact(scorer=scorer, support=support)


def procedure(tender_id: str, **overrides: Any) -> dict[str, Any]:
    """Процедура з узгодженими ознаками суми й контекстом замовника, пари та аудитів."""
    base: dict[str, Any] = {
        "tender_id": tender_id,
        "buyer_id": "00000001",
        "regime_date": date(2025, 3, 3),
        "segment": "A",
        "category": "services",
        "currency": "UAH",
        "disclosure": "mandatory",
        "series_length": 1.0,
        "series_sum_crosses_threshold": 0.0,
        "buyer_hhi_window": 0.3,
        "top_supplier_share_window": 0.4,
        "pair_first_time": 0.0,
        "pair_prior_count_365d": 4.0,
        "buyer_history_support_365d": 10,
        "audit_known_outcomes_365d": 2.0,
        "audit_positive_outcomes_365d": 1.0,
        "audit_laplace_rate_365d": 0.5,
        "audit_published_conclusions_365d": 3.0,
        "audit_days_since_last_conclusion": 40.0,
        **{
            name: FIRST_FITTED_CATEGORY_CODE
            for name in SUPPORT_MODEL_FEATURES
            if FEATURES[name].dtype is FeatureDtype.CATEGORICAL
        },
    }
    amount = overrides.pop("tender_value_kop", 12_000_000)
    base.update(overrides)
    row = update_amount_features(base, amount, resolver())
    row["disclosure"] = overrides.get("disclosure", row["disclosure"])
    row["log_amount"] = log_amount(amount, row["currency"])
    return row


def publish(rows: Sequence[Mapping[str, Any]], artifact: SupportArtifact) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Факти з балом і розкладкою, як їх пише скорер, та ознаки з NULL аудитів, як у продукті."""
    scorer = artifact.scorer
    frame = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col(name).cast(pl.Int64) for name in scorer.categorical_feature_names
    )
    matrix = support_preprocessor_from_artifact(artifact).transform(frame)
    scores = replay_scores(scorer, matrix)
    observed = frame.select(_observed_exprs(scorer)).to_dicts()
    explainer = support_explainer(scorer)
    explanations = [
        _render_explanation(
            explainer.explain(dict(zip(scorer.output_feature_names, values, strict=True))),
            flags,
            scorer.feature_names,
            score,
        )
        for values, flags, score in zip(matrix.tolist(), observed, scores.tolist(), strict=True)
    ]
    facts = frame.select(
        "tender_id",
        "buyer_id",
        "regime_date",
        "category",
        "currency",
        "segment",
        "disclosure",
        (pl.col("tender_value_kop") / 100).cast(pl.Decimal(18, 2)).alias("tender_value"),
    ).with_columns(
        pl.Series("score_final", [round(score, 9) for score in scores], dtype=pl.Float64).cast(pl.Decimal(10, 9)),
        pl.Series("indicators", explanations, dtype=pl.String),
        pl.lit(None, dtype=pl.String).alias("score_unavailable_reason"),
    )
    features = pl.DataFrame(
        {
            "tender_id": frame["tender_id"],
            "features": [
                json.dumps(
                    {
                        "indicator_values": {
                            **{name: (None if name in AUDIT else row.get(name)) for name in scorer.feature_names},
                            "buyer_history_support_365d": row.get("buyer_history_support_365d"),
                        },
                        "source_fields": {"tender_value_kop": row["tender_value_kop"]},
                    },
                    default=str,
                )
                for row in frame.to_dicts()
            ],
        }
    )
    return facts, features


def unscored(
    tender_id: str, *, reason: str, value_kop: int | None, currency: str | None, disclosure: str | None
) -> dict[str, Any]:
    """Факт процедури сегмента A без бала з причиною відсутності."""
    return {
        "tender_id": tender_id,
        "buyer_id": "00000002",
        "regime_date": date(2025, 4, 1),
        "category": "goods",
        "currency": currency,
        "segment": "A",
        "disclosure": disclosure,
        "tender_value": None if value_kop is None else value_kop / 100,
        "score_final": None,
        "indicators": None,
        "score_unavailable_reason": reason,
    }


def write_facts(path: Path, facts: pl.DataFrame, extra: Sequence[Mapping[str, Any]] = ()) -> Path:
    """Записує fact_tender у схемі продукту з додатковими процедурами без бала."""
    frame = facts
    if extra:
        added = pl.DataFrame(
            extra,
            schema={
                "tender_id": pl.String,
                "buyer_id": pl.String,
                "regime_date": pl.Date,
                "category": pl.String,
                "currency": pl.String,
                "segment": pl.String,
                "disclosure": pl.String,
                "tender_value": pl.Float64,
                "score_final": pl.Float64,
                "indicators": pl.String,
                "score_unavailable_reason": pl.String,
            },
        ).with_columns(pl.col("tender_value").cast(pl.Decimal(18, 2)), pl.col("score_final").cast(pl.Decimal(10, 9)))
        frame = pl.concat([facts, added.select(facts.columns)], how="vertical")
    frame.write_parquet(path)
    return path


def write_monitorings(path: Path, tender_ids: list[str], violations: list[bool]) -> Path:
    """Моніторинги продукту з опублікованими висновками для перетину з оціненими процедурами."""
    published = datetime(2025, 9, 1, tzinfo=UTC)
    pl.DataFrame(
        {
            "monitoring_id": [f"m{index}" for index in range(len(tender_ids))],
            "tender_id": tender_ids,
            "status": ["addressed" if flag else "closed" for flag in violations],
            "violation_occurred": violations,
            "violation_types": ['["contractsWithoutProcurement"]' if flag else "[]" for flag in violations],
            "conclusion_published_at": [published] * len(tender_ids),
            "api_date_modified": [published] * len(tender_ids),
            "api_observed_at": [published] * len(tender_ids),
            "available_before_tender": [False] * len(tender_ids),
            "exclusion_reason": [None] * len(tender_ids),
        },
        schema_overrides={"exclusion_reason": pl.String},
    ).write_parquet(path)
    return path
