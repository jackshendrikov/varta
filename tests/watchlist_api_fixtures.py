from copy import deepcopy
from datetime import date

from varta.repository.models import Record

DATASET_ID = "synthetic-dataset"
WATCHLIST_ID = "ab" * 32
THRESHOLDS_SHA = "cd" * 32
TENDER_1 = "0" * 31 + "1"
TENDER_2 = "0" * 31 + "2"


def entry(**overrides: object) -> Record:
    """Синтетичний рядок вітрини: I-2 зі спрацьованим I2 поруч із порогом 100 000 грн."""
    row: Record = {
        "tender_id": TENDER_1,
        "tender_code": "SYNTHETIC-1",
        "buyer_id": "11111111",
        "buyer_name": "Синтетичний замовник",
        "regime_date": date(2024, 3, 1),
        "region": "Київ",
        "cpv2": "09",
        "amount_band": "50k_100k",
        "tender_value": "99500.00",
        "level": 2,
        "fired_count": 1,
        "i1_state": "not_fired",
        "i2_state": "fired",
        "i3_state": "unknown",
        "i4_state": "not_fired",
        "threshold_amount": "100000.00",
        "threshold_basis": "band",
        "value_to_threshold_ratio": 0.995,
        "legal_threshold": "50000.00",
        "legal_value_to_threshold_ratio": 1.99,
        "series_threshold": None,
        "series_value_to_threshold_ratio": None,
        "series_id": None,
        "series_total": None,
        "series_n_members": None,
        "series_member_ids": None,
        "buyer_hhi_window": None,
        "top_supplier_share_window": None,
        "buyer_procedures_365d": None,
        "pair_prior_count_365d": None,
        "pair_censored_365d": None,
        "buyer_rank": 1,
        "queue_position": 1,
    }
    return {**row, **overrides}


def series_entry(**overrides: object) -> Record:
    """I-1: серія перетинає поріг 100 000 грн, а замовник концентрований."""
    return entry(
        **{
            "tender_id": TENDER_2,
            "tender_code": "SYNTHETIC-2",
            "level": 1,
            "fired_count": 2,
            "i1_state": "fired",
            "i2_state": "not_fired",
            "i3_state": "fired",
            "threshold_amount": "100000.00",
            "threshold_basis": "series",
            "value_to_threshold_ratio": 1.2,
            "series_threshold": "100000.00",
            "series_value_to_threshold_ratio": 1.2,
            "series_id": "S1",
            "series_total": "120000.00",
            "series_n_members": 2,
            "series_member_ids": [TENDER_1, TENDER_2],
            "buyer_hhi_window": 0.4,
            "top_supplier_share_window": 0.8,
            "buyer_procedures_365d": 12,
            **overrides,
        }
    )


def legal_rule(**overrides: object) -> Record:
    """Рядок довідника норм: діапазон від 50 000 грн до 100 000 грн для товарів."""
    row: Record = {
        "threshold": "50000.00",
        "category": "goods",
        "obligation": "report",
        "disclosure": "mandatory",
        "valid_from": date(2022, 10, 19),
        "valid_to": date(2026, 8, 31),
        "legal_source": "Постанова КМУ від 12.10.2022 № 1178",
        "legal_article": "п. 11",
        "rule_version": THRESHOLDS_SHA,
        "upper_threshold": "100000.00",
    }
    return {**row, **overrides}


_LEVELS = {"I-1": {"n": 10, "share": 0.1}, "I-2": {"n": 30, "share": 0.3}, "I-3": {"n": 5, "share": 0.05}}
_RULES = {
    "I1": {"fired": 12, "not_fired": 80, "unknown": 8},
    "I2": {"fired": 20, "not_fired": 70, "unknown": 10},
    "I3": {"fired": 7, "not_fired": 60, "unknown": 33},
    "I4": {"fired": 9, "not_fired": 91, "unknown": 0},
}


def publication(**overrides: object) -> Record:
    """Запис публікації вітрини з маніфестом у форматі збирача."""
    manifest = {
        "thresholds_sha256": THRESHOLDS_SHA,
        "coverage": {
            "funnel": {"fact_tender": 1000, "segment_a": 900, "scored": 0},
            "candidates": {"n": 100, "sum_kop": 1, "without_features_row": 3, "without_value": 0},
            "levels": {**deepcopy(_LEVELS), "none": {"n": 55, "share": 0.55}},
            "rules": deepcopy(_RULES),
            "i1_series": {"fired": 12, "without_series": 1, "without_series_share": 0.083},
            "queue": {"rows": 45, "buyers": 20, "max_buyer_rank": 9, "rows_buyer_rank_le_3": 30},
        },
    }
    row: Record = {
        "dataset_id": DATASET_ID,
        "watchlist_id": WATCHLIST_ID,
        "rules_version": "rules_v1",
        "manifest": manifest,
    }
    return {**row, **overrides}
