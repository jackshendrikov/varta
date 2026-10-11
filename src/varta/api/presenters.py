import math
from decimal import Decimal
from typing import Final, cast, get_args

from pydantic import ValidationError

from varta.core.exceptions import ApiError, ScoringError
from varta.domain.features import FEATURES
from varta.domain.scoring.explanation import FeatureContribution, ScoreExplanation, verify_explanation
from varta.models.api.common import Coverage, Meta, Money
from varta.models.api.data import (
    Contribution,
    Explanation,
    ExplanationData,
    PublishedExplanation,
    ScoreReason,
    Signal,
    SubjectSignals,
    TenderDetail,
    TenderSummary,
)
from varta.models.api.indicators import CardIndicators
from varta.repository.models import DatasetSnapshot, Record

_CATEGORY_SOURCES: Final = {
    "category_code": "category",
    "cpv2_code": "cpv2",
    "cpv4_code": "cpv4",
    "method_code": "procurement_method_type",
    "entity_kind_code": "procuring_entity_kind",
    "disclosure_code": "disclosure",
    "buyer_region_code": "procuring_entity_region",
}

_SCORE_REASONS: Final = frozenset(get_args(ScoreReason.__value__))
_RATIO_TOLERANCE: Final = 1e-9


def mapping(value: object) -> Record:
    if not isinstance(value, dict):
        raise ApiError(503, "dataset_unavailable", "Метадані опублікованого набору недоступні")
    return cast("Record", value)


def coverage(observed: int, eligible: int, *, unit: str = "procedures") -> Coverage:
    return Coverage(
        observed=observed,
        eligible=eligible,
        unit=unit,
        status="complete" if observed == eligible else "partial",
        reason=None if observed == eligible else "Дані доступні лише для частини опублікованої сукупності",
    )


def metadata(snapshot: DatasetSnapshot) -> Meta:
    """Будує походження відповіді з публікації, не використовуючи mtime як дату джерела."""
    manifest = snapshot.manifest
    counts = mapping(manifest["coverage"])
    return Meta.model_validate(
        {
            "dataset_id": snapshot.dataset_id,
            "model_id": manifest["model_id"],
            "model_artifact_sha256": manifest["model_sha256"],
            "reference_id": f"{snapshot.dataset_id}:published_scored",
            "reference_n": counts["scored"],
            "period": {"from": manifest["period_from"], "to": manifest["period_to"]},
            "built_at": manifest["built_at"],
            "source_time": {
                "observed_at": manifest.get("observed_at"),
                "as_of": None,
                "source": manifest.get("observation_time_source", "unavailable"),
                "unknown_reason": "Час отримання всього набору джерел не встановлено",
            },
            "coverage": coverage(int(str(counts["scored"])), int(str(counts["catalog"]))),
            "ranking": {
                "stratified": snapshot.stratified,
                "score_revision": snapshot.score_revision,
                # Частка невідома, якщо в маніфесті немає знаменника, а не нульова
                "scored_share": int(str(counts["scored"])) / int(str(counts["catalog"]))
                if int(str(counts["catalog"])) > 0
                else None,
            },
            "demo": False,
        }
    )


def money(value: object, currency: object) -> Money | None:
    if value is None or currency is None:
        return None
    return Money.model_validate({"amount": str(value), "currency": currency})


def _flag(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    return None


def _ratio(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or not -_RATIO_TOLERANCE <= number <= 1 + _RATIO_TOLERANCE:
        return None
    return min(max(number, 0.0), 1.0)


def subject_signals(values: Record) -> SubjectSignals:
    """Переносить збережені значення ознак як є; відсутнє або неправдоподібне значення стає null."""
    return SubjectSignals(
        threshold_band=_flag(values.get("in_salient_band_1pct")),
        series_sum_crosses_threshold=_flag(values.get("series_sum_crosses_threshold")),
        buyer_hhi_window=_ratio(values.get("buyer_hhi_window")),
        top_supplier_share_window=_ratio(values.get("top_supplier_share_window")),
        pair_first_time=_flag(values.get("pair_first_time")),
    )


def tender_summary(row: Record, meta: Meta) -> TenderSummary:
    """Передає опублікований рейтинг без зміни знаменника після фільтрації."""
    score = row.get("score_final")
    reason = row.get("score_unavailable_reason")
    return TenderSummary.model_validate(
        {
            "id": row["tender_id"],
            "code": row["tender_code"],
            "title": None,
            "buyer": {"id": row["buyer_id"], "name": row.get("buyer_name")} if row.get("buyer_id") else None,
            "regime_date": row["regime_date"],
            "cpv": row.get("cpv5"),
            "region": row.get("region"),
            "category": row.get("category"),
            "segment": row["segment"],
            "procurement_method_type": row["procurement_method_type"],
            "tender_value": money(row.get("tender_value"), row.get("currency")),
            "disclosure": row.get("disclosure") or "unknown",
            "enriched": row["enriched"],
            "score": format(Decimal(str(score)), ".9f") if score is not None else None,
            "score_unavailable_reason": (reason if reason in _SCORE_REASONS else "unknown") if score is None else None,
            "tail_count": row.get("tail_count") if score is not None else None,
            "reference_n": meta.reference_n,
            "tail_share": row.get("tail_share") if score is not None else None,
            "top_1pct": row.get("top_1pct") if score is not None else None,
            "stratum": row.get("stratum") if score is not None else None,
            "stratum_n": row.get("stratum_n") if score is not None else None,
            "stratum_percentile": row.get("stratum_percentile") if score is not None else None,
            "priority_band": row.get("priority_band") if score is not None else None,
            "subject_signals": subject_signals(mapping(row["subject_signals"])) if "subject_signals" in row else None,
        }
    )


def tender_detail(
    row: Record, features: Record, meta: Meta, snapshot: DatasetSnapshot, indicators: CardIndicators | None = None
) -> TenderDetail:
    """Розкриває тільки підготовлені сигнали та зберігає невідомі значення явними."""
    card = indicators or CardIndicators()
    summary = tender_summary(row, meta)
    values = mapping(features.get("indicator_values", {}))
    signals = [
        Signal(
            key=name,
            label=FEATURES[name].description if name in FEATURES else name,
            value=(float(value) if isinstance(value, (int, float)) else float(str(value)))
            if value is not None
            else None,
            unit="indicator",
            state="observed" if value is not None else "missing",
            reason=None if value is not None else "Значення не спостережено; причину у джерелі не збережено",
            window_days=None,
            as_of=summary.regime_date,
            support=None,
            source_artifact=str(mapping(snapshot.manifest["source_sha256"])["features"]),
            rule_version=str(snapshot.manifest["builder_sha256"]),
        )
        for name, value in values.items()
        if name not in cast("list[str]", snapshot.manifest["feature_names"])
    ]
    threshold = money(row.get("threshold_applied"), row.get("currency"))
    return TenderDetail.model_validate(
        {
            **summary.model_dump(),
            "subject_signals": subject_signals(values) if values else None,
            "award_value": money(row.get("award_value"), row.get("currency")),
            "published_at": row.get("published_date"),
            "source_time": meta.source_time,
            "threshold": {
                "value": threshold,
                "rule_version": str(mapping(snapshot.manifest["source_sha256"])["thresholds"]),
                "unavailable_reason": None if threshold else "Застосований поріг у джерелі не визначено",
            },
            "signals": signals,
            "coverage": coverage(sum(v is not None for v in values.values()), len(values), unit="indicators")
            if values
            else Coverage(
                observed=0,
                eligible=0,
                unit="indicators",
                status="unknown",
                reason="Сирі індикатори не опубліковано для цієї процедури",
            ),
            "prozorro_url": f"https://prozorro.gov.ua/uk/tender/{summary.code}"
            if summary.code.startswith("UA-")
            else None,
            "indicator_level": card.indicator_level,
            "watchlist_rules": card.watchlist_rules,
            "legal_context": card.legal_context,
            "legal_context_unavailable_reason": card.legal_context_unavailable_reason,
        }
    )


def explanation_data(row: Record, features: Record, meta: Meta, feature_names: list[str]) -> ExplanationData:
    """Перевіряє заморожені внески та відділяє сирі спостереження від модельних значень."""
    if row.get("score_final") is None:
        return ExplanationData(
            explanation=None, unavailable_reason=str(row.get("score_unavailable_reason") or "unknown")
        )
    payload = mapping(row.get("indicators"))
    if not payload:
        return ExplanationData(explanation=None, unavailable_reason="explanation_not_published")
    try:
        published = PublishedExplanation.model_validate(payload)
    except ValidationError as exc:
        raise ApiError(503, "explanation_unavailable", "Збережене пояснення недоступне") from exc
    if published.model_id != meta.model_id or set(published.contributions) != set(feature_names):
        raise ApiError(503, "explanation_unavailable", "Пояснення не узгоджене з опублікованою моделлю")
    original = {
        name: FeatureContribution(
            value=published.contributions[name].value,
            contribution=published.contributions[name].contribution,
            observed=published.contributions[name].observed,
        )
        for name in feature_names
    }
    frozen = ScoreExplanation(
        model_id=published.model_id,
        explanation_space=published.explanation_space,
        base_value=published.base_value,
        raw_score=published.raw_score,
        output_link=published.output_link,
        contributions=original,
    )
    try:
        verify_explanation(frozen, feature_names=feature_names, score=float(str(row["score_final"])))
    except ScoringError as exc:
        raise ApiError(503, "explanation_unavailable", "Пояснення не узгоджене з опублікованим балом") from exc
    raw = mapping(features.get("indicator_values", {}))
    source = mapping(features.get("source_fields", {}))
    raw_values = {
        name: source[_CATEGORY_SOURCES[name]]
        if name in _CATEGORY_SOURCES and _CATEGORY_SOURCES[name] in source
        else raw.get(name, source.get(name))
        for name in feature_names
    }
    return ExplanationData(
        explanation=Explanation(
            model_id=meta.model_id,
            model_artifact_sha256=meta.model_artifact_sha256,
            explanation_space="log_odds",
            base_value=frozen.base_value,
            raw_score=frozen.raw_score,
            output_link="sigmoid",
            score=format(Decimal(str(row["score_final"])), ".9f"),
            contributions=[
                Contribution(
                    feature=name,
                    label=FEATURES[name].description if name in FEATURES else name,
                    model_value=item.value,
                    raw_value=cast("float | str | None", raw_values[name]),
                    contribution=item.contribution,
                    observed=item.observed,
                    raw_unavailable_reason=None if raw_values[name] is not None else "Сире значення не збережено",
                )
                for name, item in original.items()
            ],
        ),
        unavailable_reason=None,
    )
