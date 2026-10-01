"""Синтетичні таблиці каркаса, API і позицій для тестів звірки валідності."""

from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl

KYIV = ZoneInfo("Europe/Kyiv")

FRAME_SCHEMA: dict[str, Any] = {
    "id": pl.String,
    "published_date": pl.Datetime("us", "Europe/Kyiv"),
    "buyer_id": pl.String,
    "supplier_id": pl.String,
    "procurement_method": pl.String,
    "main_procurement_category": pl.String,
    "main_cpv_code": pl.String,
    "main_cpv_2_digit": pl.String,
    "main_cpv_4_digit": pl.String,
    "tender_value": pl.Int64,
    "award_value": pl.Int64,
    "currency": pl.String,
    "number_of_tenderers": pl.Int64,
    "number_of_bids": pl.Int64,
}

API_SCHEMA: dict[str, Any] = {
    "id": pl.String,
    "tender_id": pl.String,
    "procurement_method": pl.String,
    "procurement_method_type": pl.String,
    "main_procurement_category": pl.String,
    "date": pl.Datetime("us", "Europe/Kyiv"),
    "date_created": pl.Datetime("us", "Europe/Kyiv"),
    "date_modified": pl.Datetime("us", "Europe/Kyiv"),
    "value_amount_kop": pl.Int64,
    "value_currency": pl.String,
    "procuring_entity_id": pl.String,
    "procuring_entity_scheme": pl.String,
    "procuring_entity_kind": pl.String,
    "n_bids": pl.Int64,
    "n_tenderers": pl.Int64,
    "n_awards": pl.Int64,
    "award_statuses": pl.List(pl.String),
    "award_amount_kop": pl.Int64,
    "supplier_ids": pl.List(pl.String),
    "supplier_schemes": pl.List(pl.String),
    "cause_scheme": pl.String,
}

ITEMS_SCHEMA: dict[str, Any] = {
    "id": pl.String,
    "item_index": pl.Int64,
    "classification_id": pl.String,
    "unit_value_amount_kop": pl.Int64,
}

CPV_MAP_SCHEMA: dict[str, Any] = {"cpv_division": pl.String, "category": pl.String}

COVERAGE_SCHEMA: dict[str, Any] = {
    "published_date": pl.Datetime("us", "Europe/Kyiv"),
    "year": pl.Int64,
    "procurement_method": pl.String,
    "currency": pl.String,
    "tender_value": pl.Int64,
    "award_value": pl.Int64,
    "is_competitive": pl.Int64,
    "is_single_bidder": pl.Int64,
}

FRAME_ROW: dict[str, Any] = {
    "id": "aaaa0000000000000000000000000001",
    "published_date": datetime(2024, 5, 15, 10, 0, tzinfo=KYIV),
    "buyer_id": "01234567",
    "supplier_id": "87654321",
    "procurement_method": "limited",
    "main_procurement_category": "goods",
    "main_cpv_code": "09134200-9",
    "main_cpv_2_digit": "09",
    "main_cpv_4_digit": "0913",
    "tender_value": 100_000,
    "award_value": 95_000,
    "currency": "UAH",
    "number_of_tenderers": 1,
    "number_of_bids": 0,
}

API_ROW: dict[str, Any] = {
    "id": "aaaa0000000000000000000000000001",
    "tender_id": "UA-2024-05-15-000001-a",
    "procurement_method": "limited",
    "procurement_method_type": "reporting",
    "main_procurement_category": "goods",
    "date": datetime(2024, 5, 15, 10, 0, tzinfo=KYIV),
    "date_created": datetime(2024, 5, 15, 9, 0, tzinfo=KYIV),
    "date_modified": datetime(2024, 5, 15, 10, 0, tzinfo=KYIV),
    "value_amount_kop": 100_000,
    "value_currency": "UAH",
    "procuring_entity_id": "1234567",
    "procuring_entity_scheme": "UA-EDR",
    "procuring_entity_kind": "general",
    "n_bids": 0,
    "n_tenderers": 1,
    "n_awards": 1,
    "award_statuses": ["active"],
    "award_amount_kop": 95_000,
    "supplier_ids": ["87654321"],
    "supplier_schemes": ["UA-EDR"],
    "cause_scheme": None,
}

ITEM_ROW: dict[str, Any] = {
    "id": "aaaa0000000000000000000000000001",
    "item_index": 0,
    "classification_id": "09134200-9",
    "unit_value_amount_kop": None,
}


def _rows(template: dict[str, Any], overrides: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    """Розгортає шаблонний рядок у список рядків із точковими замінами."""
    return [template | override for override in overrides]


def frame_table(*overrides: dict[str, Any]) -> pl.DataFrame:
    """Каркас із одного або кількох рядків bronze."""
    return pl.DataFrame(_rows(FRAME_ROW, overrides or ({},)), schema=FRAME_SCHEMA)


def api_table(*overrides: dict[str, Any]) -> pl.DataFrame:
    """Первинне джерело: рядки api_tenders."""
    return pl.DataFrame(_rows(API_ROW, overrides or ({},)), schema=API_SCHEMA)


def items_table(*overrides: dict[str, Any]) -> pl.DataFrame:
    """Позиції процедур із розібраних відповідей API."""
    return pl.DataFrame(_rows(ITEM_ROW, overrides or ({},)), schema=ITEMS_SCHEMA)


def cpv_map_table(*pairs: tuple[str, str]) -> pl.DataFrame:
    """Довідник відповідності дивізіону CPV і категорії предмета закупівлі."""
    rows = pairs or (("09", "goods"),)
    return pl.DataFrame([{"cpv_division": d, "category": c} for d, c in rows], schema=CPV_MAP_SCHEMA)


def coverage_row(year: int, month: int, day: int = 15, **overrides: Any) -> dict[str, Any]:
    """Рядок каркаса в наборі колонок, який читає крок coverage."""
    row: dict[str, Any] = {
        "published_date": datetime(year, month, day, 12, 0, tzinfo=KYIV),
        "year": year,
        "procurement_method": "limited",
        "currency": "UAH",
        "tender_value": 100_000,
        "award_value": 90_000,
        "is_competitive": 0,
        "is_single_bidder": 1,
    }
    return row | overrides


def coverage_table(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Каркас у колонках кроку coverage."""
    return pl.DataFrame(rows, schema=COVERAGE_SCHEMA)


_MONEY_INT = pl.Int64

PROFILE_SCHEMA: dict[str, Any] = {
    "tender_id": pl.String,
    "published_date": pl.Datetime("us", "Europe/Kyiv"),
    "main_procurement_category": pl.String,
    "main_cpv_2_digit": pl.String,
    "currency": pl.String,
    "tender_value": _MONEY_INT,
    "award_value": _MONEY_INT,
    "award_value_total": _MONEY_INT,
    "award_value_max": _MONEY_INT,
    "award_value_min": _MONEY_INT,
    "award_value_mean": _MONEY_INT,
    "award_value_std": _MONEY_INT,
    "number_of_awards": pl.Int64,
    "buyer_id": pl.String,
    "procuring_entity_id": pl.String,
    "supplier_id": pl.String,
}


def profile_row(year: int = 2023, month: int = 5, day: int = 15, **overrides: Any) -> dict[str, Any]:
    """Рядок каркаса в наборі колонок, який читає крок profile."""
    row: dict[str, Any] = {
        "tender_id": "UA-2023-05-15-000001-a",
        "published_date": datetime(year, month, day, 12, 0, tzinfo=KYIV),
        "main_procurement_category": "goods",
        "main_cpv_2_digit": "09",
        "currency": "UAH",
        "tender_value": 100_000,
        "award_value": 90_000,
        "award_value_total": 90_000,
        "award_value_max": 90_000,
        "award_value_min": 90_000,
        "award_value_mean": 90_000,
        "award_value_std": 0,
        "number_of_awards": 1,
        "buyer_id": "32855961",
        "procuring_entity_id": "32855961",
        "supplier_id": "87654321",
    }
    return row | overrides


def profile_table(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Каркас у колонках кроку profile."""
    return pl.DataFrame(rows, schema=PROFILE_SCHEMA)


BUNCHING_SCHEMA: dict[str, Any] = {
    "regime_date": pl.Date,
    "tender_value_kop": _MONEY_INT,
    "currency": pl.String,
    "cpv2": pl.String,
    "category": pl.String,
    "year": pl.Int64,
    "value_source": pl.String,
    "n_lots": pl.Int64,
    "value_vat_included": pl.Boolean,
    "threshold_ambiguous": pl.Boolean,
}

_AMBIGUOUS_WINDOW = (date(2022, 1, 1), date(2022, 2, 27))


def bunching_row(value_kop: int, regime_date: date | None = date(2023, 6, 1), **overrides: Any) -> dict[str, Any]:
    """Рядок silver у наборі колонок, який читає крок bunching; типовий режим - постанова № 1178."""
    row: dict[str, Any] = {
        "regime_date": regime_date,
        "tender_value_kop": value_kop,
        "currency": "UAH",
        "cpv2": "09",
        "category": "goods",
        "year": None if regime_date is None else regime_date.year,
        "value_source": None,
        "n_lots": None,
        "value_vat_included": None,
        "threshold_ambiguous": regime_date is not None and _AMBIGUOUS_WINDOW[0] <= regime_date <= _AMBIGUOUS_WINDOW[1],
    }
    return row | overrides


def bunching_table(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Зріз silver у колонках кроку bunching."""
    return pl.DataFrame(rows, schema=BUNCHING_SCHEMA)
