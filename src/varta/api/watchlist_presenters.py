import math
from datetime import date
from decimal import Decimal
from typing import Final, cast

from varta.api.presenters import mapping, money
from varta.core.exceptions import ApiError
from varta.models.api.common import Money
from varta.models.api.data import BuyerRef
from varta.models.api.indicators import (
    AmountRange,
    BuyerEvidence,
    CardIndicators,
    LegalContext,
    PairEvidence,
    SeriesEvidence,
    ThresholdBasis,
    ThresholdEvidence,
    WatchlistRule,
    WatchlistRuleStates,
)
from varta.models.api.watchlist import (
    WatchlistCoverage,
    WatchlistItem,
    WatchlistLevelCount,
    WatchlistRef,
    WatchlistRuleCount,
    WatchlistSummary,
)
from varta.repository.models import Record

_CURRENCY: Final = "UAH"
RULE_NAMES: Final = {
    "I1": "Сума серії процедур перетинає поріг",
    "I2": "Очікувана вартість у смузі 1 % під порогом",
    "I3": "Висока концентрація витрат замовника",
    "I4": "Повторна взаємодія пари замовник-постачальник",
}
_RULE_COLUMNS: Final = (("I1", "i1_state"), ("I2", "i2_state"), ("I3", "i3_state"), ("I4", "i4_state"))
_LEVEL_LABELS: Final = {1: "I-1", 2: "I-2", 3: "I-3"}
# Формулювання беруться з довідника порогів і docs/EXTERNAL_DATA.md; невідомий код повертається дослівно
OBLIGATION_LABELS: Final = {
    "report": "Прямий договір зі звітом про договір",
    "simplified": "Спрощена закупівля",
    "open_tender": "Відкриті торги",
    "law_applies": "Закон застосовується в повному обсязі",
}
DISCLOSURE_LABELS: Final = {
    "mandatory": "Оприлюднення обов'язкове",
    "voluntary": "Оприлюднення на розсуд замовника",
    "deferred": "Звіт відкладено до завершення воєнного стану",
}
NO_PUBLICATION_REASON: Final = "Довідник норм для цього набору не опубліковано"
NOT_UAH_REASON: Final = "Норми довідника застосовуються лише до процедур у гривні"
NO_THRESHOLD_REASON: Final = "Застосований поріг у джерелі не визначено"
NO_CATEGORY_REASON: Final = "Категорію процедури не визначено"
NO_RULE_REASON: Final = "Норму для застосованого порога в довіднику не знайдено"


def obligation_label(code: str) -> str:
    """Перекладає код вимоги з довідника; невідомий код лишається дослівно."""
    return OBLIGATION_LABELS.get(code, code)


def disclosure_label(code: str) -> str:
    """Перекладає режим оприлюднення; невідомий код лишається дослівно."""
    return DISCLOSURE_LABELS.get(code, code)


def _count(value: object) -> int | None:
    return None if value is None else int(str(value))


def _share(value: object) -> float | None:
    """Частка поза межами [0, 1] або нескінченна вважається відсутньою, а не нулем."""
    if value is None or isinstance(value, bool):
        return None
    number = float(str(value))
    return number if math.isfinite(number) and 0.0 <= number <= 1.0 else None


def _finite(value: object) -> float | None:
    if value is None:
        return None
    number = float(str(value))
    return number if math.isfinite(number) else None


def _required_money(value: object) -> Money:
    return Money.model_validate({"amount": str(value), "currency": _CURRENCY})


def _uah(value: object) -> str:
    """Сума гривнями з пропуском між розрядами для коротких пояснень."""
    return f"{Decimal(str(value)):,.2f}".replace(",", " ") + " грн"


def watchlist_ref(publication: Record) -> WatchlistRef:
    return WatchlistRef(
        dataset_id=str(publication["dataset_id"]),
        watchlist_id=str(publication["watchlist_id"]),
        rules_version=str(publication["rules_version"]),
    )


def rule_states(row: Record) -> WatchlistRuleStates:
    return WatchlistRuleStates.model_validate(
        {column.removesuffix("_state"): row[column] for _, column in _RULE_COLUMNS}
    )


def _threshold_evidence(row: Record, basis: ThresholdBasis) -> ThresholdEvidence | None:
    """Бере підготовлений поріг серії або смуги для відповідного правила."""
    if basis == "series" and row.get("series_threshold") is not None:
        return ThresholdEvidence(
            threshold=_required_money(row["series_threshold"]),
            basis=basis,
            value_to_threshold_ratio=_finite(row.get("series_value_to_threshold_ratio")),
        )
    if row.get("threshold_basis") != basis or row.get("threshold_amount") is None:
        return None
    return ThresholdEvidence(
        threshold=_required_money(row["threshold_amount"]),
        basis=basis,
        value_to_threshold_ratio=_finite(row.get("value_to_threshold_ratio")),
    )


def _series_evidence(row: Record) -> SeriesEvidence | None:
    if row.get("series_id") is None:
        return None
    members = row.get("series_member_ids")
    return SeriesEvidence(
        series_id=str(row["series_id"]),
        total=money(row.get("series_total"), _CURRENCY),
        n_members=_count(row.get("series_n_members")),
        member_ids=[str(item) for item in members] if isinstance(members, list) else [],
    )


def _series_summary(series: SeriesEvidence, threshold: ThresholdEvidence | None) -> str:
    text = "Процедури серії"
    if series.n_members is not None:
        text += f" ({series.n_members})"
    text += " у сумі"
    if series.total is not None:
        text += f" {_uah(series.total.amount)}"
    text += " перетинають поріг"
    if threshold is not None:
        text += f" {_uah(threshold.threshold.amount)}"
        if threshold.value_to_threshold_ratio is not None:
            text += f" (відношення {threshold.value_to_threshold_ratio:.3f})"
    return text


def _band_summary(row: Record, threshold: ThresholdEvidence | None) -> str:
    text = f"Очікувана вартість {_uah(row['tender_value'])}"
    if threshold is not None and threshold.value_to_threshold_ratio is not None:
        return f"{text} становить {threshold.value_to_threshold_ratio:.3f} порога {_uah(threshold.threshold.amount)}"
    return f"{text} лежить у смузі 1 % під порогом"


def _buyer_summary(buyer: BuyerEvidence) -> str:
    parts = []
    if buyer.hhi is not None:
        parts.append(f"HHI {buyer.hhi:.2f}")
    if buyer.top_supplier_share is not None:
        parts.append(f"частка найбільшого постачальника {buyer.top_supplier_share:.0%}")
    if buyer.procedures_365d is not None:
        parts.append(f"процедур замовника {buyer.procedures_365d}")
    prefix = "Концентрація витрат замовника за 365 днів"
    return f"{prefix}: {', '.join(parts)}" if parts else prefix


def _pair_summary(pair: PairEvidence) -> str:
    text = "Попередніх договорів пари за 365 днів"
    if pair.prior_count_365d is not None:
        text += f": {pair.prior_count_365d}"
    if pair.censored:
        text += " (нижня оцінка: вікно обрізане відкладеним розкриттям)"
    return text


def watchlist_rules(row: Record) -> list[WatchlistRule]:
    """Пояснює лише спрацьовані правила даними вітринного рядка; невідомі та неспрацьовані не показуються."""
    fired = {code for code, column in _RULE_COLUMNS if row[column] == "fired"}
    series = _series_evidence(row) if "I1" in fired else None
    series_threshold = _threshold_evidence(row, "series") if "I1" in fired else None
    band_threshold = _threshold_evidence(row, "band") if "I2" in fired else None
    buyer = (
        BuyerEvidence(
            hhi=_share(row.get("buyer_hhi_window")),
            top_supplier_share=_share(row.get("top_supplier_share_window")),
            procedures_365d=_count(row.get("buyer_procedures_365d")),
        )
        if "I3" in fired
        else None
    )
    pair = (
        PairEvidence(
            prior_count_365d=_count(row.get("pair_prior_count_365d")),
            censored=cast("bool | None", row.get("pair_censored_365d")),
        )
        if "I4" in fired
        else None
    )
    rules = []
    for code, _ in _RULE_COLUMNS:
        if code not in fired:
            continue
        if code == "I1":
            summary = (
                _series_summary(series, series_threshold)
                if series is not None
                else "Сума серії перетинає поріг; склад серії у джерелі не визначено"
            )
        elif code == "I2":
            summary = _band_summary(row, band_threshold)
        elif code == "I3":
            assert buyer is not None
            summary = _buyer_summary(buyer)
        else:
            assert pair is not None
            summary = _pair_summary(pair)
        rules.append(
            WatchlistRule(
                code=code,  # type: ignore[arg-type]  # код береться з фіксованого переліку
                name=RULE_NAMES[code],
                state="fired",
                summary=summary,
                threshold=series_threshold if code == "I1" else band_threshold if code == "I2" else None,
                series=series if code == "I1" else None,
                buyer=buyer if code == "I3" else None,
                pair=pair if code == "I4" else None,
            )
        )
    return rules


def watchlist_item(row: Record) -> WatchlistItem:
    """Будує елемент черги з колонок вітрини без доменних обчислень."""
    buyer_id = row.get("buyer_id")
    level = int(str(row["level"]))
    return WatchlistItem(
        tender_id=str(row["tender_id"]),
        tender_code=cast("str | None", row.get("tender_code")),
        level=level,  # type: ignore[arg-type]  # обмеження 1..3 перевіряє модель
        level_label=_LEVEL_LABELS[level],  # type: ignore[arg-type]
        fired_count=int(str(row["fired_count"])),
        rule_states=rule_states(row),
        rules=watchlist_rules(row),
        amount=_required_money(row["tender_value"]),
        regime_date=cast("date", row["regime_date"]),
        buyer=BuyerRef(id=str(buyer_id), name=cast("str | None", row.get("buyer_name"))) if buyer_id else None,
        region=cast("str | None", row.get("region")),
        cpv2=cast("str | None", row.get("cpv2")),
        amount_band=str(row["amount_band"]),
        buyer_rank=_count(row.get("buyer_rank")),
        queue_position=int(str(row["queue_position"])),
    )


def _manifest_section(manifest: Record, name: str) -> Record:
    section = manifest.get(name)
    if not isinstance(section, dict):
        raise ApiError(503, "watchlist_unavailable", "Метадані вітрини предметних індикаторів недоступні")
    return cast("Record", section)


def watchlist_summary(publication: Record) -> WatchlistSummary:
    """Переносить лічильники й покриття з маніфесту вітрини без обчислень над рядками."""
    manifest = mapping(publication["manifest"])
    coverage = _manifest_section(manifest, "coverage")
    levels = _manifest_section(coverage, "levels")
    rules = _manifest_section(coverage, "rules")
    candidates = _manifest_section(coverage, "candidates")
    queue = _manifest_section(coverage, "queue")
    series = _manifest_section(coverage, "i1_series")
    funnel = _manifest_section(coverage, "funnel")
    try:
        return WatchlistSummary(
            watchlist=watchlist_ref(publication),
            levels=[
                WatchlistLevelCount(
                    level=number,  # type: ignore[arg-type]  # ключі рівнів фіксовані
                    level_label=label,  # type: ignore[arg-type]
                    count=int(str(_manifest_section(levels, label)["n"])),
                    share=_share(_manifest_section(levels, label).get("share")),
                )
                for number, label in _LEVEL_LABELS.items()
            ],
            rules=[
                WatchlistRuleCount(
                    code=code,  # type: ignore[arg-type]
                    name=RULE_NAMES[code],
                    fired=int(str(_manifest_section(rules, code)["fired"])),
                    not_fired=int(str(_manifest_section(rules, code)["not_fired"])),
                    unknown=int(str(_manifest_section(rules, code)["unknown"])),
                )
                for code in RULE_NAMES
            ],
            coverage=WatchlistCoverage(
                candidates=int(str(candidates["n"])),
                queue_rows=int(str(queue["rows"])),
                default_list_rows=_count(queue.get("rows_buyer_rank_le_3")),
                buyers=_count(queue.get("buyers")),
                without_features_row=int(str(candidates["without_features_row"])),
                without_value=int(str(candidates["without_value"])),
                i1_without_series=int(str(series["without_series"])),
                funnel={name: int(str(value)) for name, value in funnel.items()},
            ),
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise ApiError(503, "watchlist_unavailable", "Метадані вітрини предметних індикаторів недоступні") from exc


def legal_key(row: Record) -> tuple[date, str, Decimal] | str:
    """Ключ пошуку норми з рядка каталогу або причина, чому норму шукати не можна."""
    if row.get("currency") != _CURRENCY:
        return NOT_UAH_REASON
    if row.get("threshold_applied") is None:
        return NO_THRESHOLD_REASON
    if not row.get("category"):
        return NO_CATEGORY_REASON
    return cast("date", row["regime_date"]), str(row["category"]), Decimal(str(row["threshold_applied"]))


def legal_context(rule: Record, entry: Record | None) -> LegalContext:
    """Показує норму й підготовлене відношення вартості процедури до застосованого правового порога."""
    article = str(rule["legal_article"]) if rule.get("legal_article") else None
    upper = rule.get("upper_threshold")
    has_ratio = entry is not None and entry.get("legal_threshold") is not None
    return LegalContext.model_validate(
        {
            "threshold": money(rule["threshold"], _CURRENCY),
            "range": AmountRange(
                lower=_required_money(rule["threshold"]), upper=money(upper, _CURRENCY) if upper is not None else None
            ),
            "obligation": str(rule["obligation"]),
            "obligation_label": obligation_label(str(rule["obligation"])),
            "disclosure": rule["disclosure"],
            "disclosure_label": disclosure_label(str(rule["disclosure"])),
            "value_to_threshold_ratio": _finite(entry.get("legal_value_to_threshold_ratio"))
            if entry and has_ratio
            else None,
            "ratio_threshold": money(entry["legal_threshold"], _CURRENCY) if entry and has_ratio else None,
            "valid_from": rule["valid_from"],
            "valid_to": rule["valid_to"],
            "legal_source": str(rule["legal_source"]),
            "legal_article": article,
            "rule_version": str(rule["rule_version"]),
        }
    )


def card_indicators(entry: Record | None, rule: Record | None, reason: str | None) -> CardIndicators:
    """Збирає блок картки: рівень і правила з вітрини, норму з довідника або причину її відсутності."""
    return CardIndicators.model_validate(
        {
            "indicator_level": _count(entry.get("level")) if entry is not None else None,
            "watchlist_rules": watchlist_rules(entry) if entry is not None else [],
            "legal_context": legal_context(rule, entry) if rule is not None else None,
            "legal_context_unavailable_reason": None if rule is not None else (reason or NO_RULE_REASON),
        }
    )
