import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.segments import Segment, SegmentMap
from varta.services.analysis.population._types import (
    _ALLOWED_SEGMENTS,
    _FLOOR_CATEGORY,
    _GENERAL_BUYER,
    _KOPIYKAS_PER_UAH,
    _MANDATORY,
    _SEGMENT_COLUMNS,
    _THRESHOLD_COLUMNS,
    CENSUS_YEARS,
    DisclosureBand,
)


def load_segment_map(csv_path: Path) -> SegmentMap:
    """Завантажує довідник зіставлення типів закупівель із сегментами."""
    frame = _read_reference(csv_path, _SEGMENT_COLUMNS)

    bad = frame.filter(pl.col("segment").is_null() | ~pl.col("segment").is_in(_ALLOWED_SEGMENTS))
    if bad.height:
        values = sorted({str(value) for value in bad.get_column("segment").to_list()})
        raise SchemaError(f"{csv_path.name}: 'segment' поза переліком {sorted(_ALLOWED_SEGMENTS)} - {values}")

    types: list[str] = [str(value) for value in frame.get_column("procurement_method_type").to_list()]
    if any(not value for value in types):
        raise SchemaError(f"{csv_path.name}: порожній 'procurement_method_type'")

    type_counts: dict[str, int] = {}
    for value in types:
        type_counts[value] = type_counts.get(value, 0) + 1
    duplicated = sorted(value for value, count in type_counts.items() if count > 1)
    if duplicated:
        raise SchemaError(f"{csv_path.name}: 'procurement_method_type' повторюється - {', '.join(duplicated)}")

    segments = [Segment(str(value)) for value in frame.get_column("segment").to_list()]
    return SegmentMap(mapping=dict(zip(types, segments, strict=True)))


def load_disclosure_bands(thresholds_path: Path) -> tuple[DisclosureBand, ...]:
    """Формує часові смуги режимів розкриття інформації на основі порогів сум."""
    frame = _read_reference(thresholds_path, _THRESHOLD_COLUMNS).filter(pl.col("buyer_kind") == _GENERAL_BUYER)
    rows = frame.to_dicts()
    floors = sorted(
        (row for row in rows if row["category"] == _FLOOR_CATEGORY and row["threshold_uah"] == 0),
        key=lambda row: row["valid_from"],
    )

    if not floors:
        raise SchemaError(f"{thresholds_path.name}: немає рядків all/general із нульовим порогом")

    bands: list[DisclosureBand] = []
    for floor in floors:
        start: date = floor["valid_from"]
        end: date | None = floor["valid_to"]
        overlapping = [row for row in rows if row["threshold_uah"] > 0 and _overlaps(row, start, end)]
        _reject_partial_cover(overlapping, floor, thresholds_path.name)
        _reject_non_mandatory(overlapping, start, thresholds_path.name)

        limits = [int(row["threshold_uah"]) for row in overlapping]
        bands.append(
            DisclosureBand(
                start=start,
                end=end,
                limit_kop=min(limits) * _KOPIYKAS_PER_UAH if limits else None,
                below=str(floor["disclosure"]),
            )
        )

    return tuple(bands)


def load_census_counts(metrics_path: Path, years: Sequence[int] = CENSUS_YEARS) -> dict[str, int]:
    """Агрегує кількість процедур за типами закупівлі для заданих років перепису."""
    if not metrics_path.exists():
        raise SchemaError(f"Метрики перепису не знайдено: {metrics_path}")
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaError(f"{metrics_path.name}: не читається як JSON ({exc})") from exc

    distribution = payload.get("distribution_by_year")
    if not isinstance(distribution, dict):
        raise SchemaError(f"{metrics_path.name}: немає об'єкта 'distribution_by_year'")

    missing = [year for year in years if str(year) not in distribution]
    if missing:
        raise SchemaError(f"{metrics_path.name}: у 'distribution_by_year' немає років {missing}")

    counts: dict[str, int] = {}
    for year in years:
        for method_type, number in distribution[str(year)].items():
            key = str(method_type)
            counts[key] = counts.get(key, 0) + int(number)
    return counts


def _read_reference(path: Path, schema: dict[str, pl.DataType | type[pl.DataType]]) -> pl.DataFrame:
    """Зчитує довідковий CSV-файл із перевіркою існування та наявності даних."""
    if not path.exists():
        raise SchemaError(f"Довідник не знайдено: {path}")
    try:
        frame = pl.read_csv(path, schema_overrides=schema, infer_schema_length=0).select(list(schema))
    except pl.exceptions.PolarsError as exc:
        first_line = str(exc).strip().splitlines()[0]
        raise SchemaError(f"{path.name}: не вдалося прочитати ({first_line})") from exc
    if frame.height == 0:
        raise SchemaError(f"{path.name}: жодного рядка")
    return frame


def _overlaps(row: dict[str, Any], start: date, end: date | None) -> bool:
    """Перевіряє перетин часового інтервалу рядка з базовим діапазоном."""
    row_end: date | None = row["valid_to"]
    after_start = end is None or row["valid_from"] <= end
    before_end = row_end is None or start <= row_end
    return bool(after_start and before_end)


def _reject_partial_cover(rows: Sequence[dict[str, Any]], floor: dict[str, Any], source: str) -> None:
    """Валідує неперервність дії порогових значень протягом усього періоду підлогової смуги."""
    start: date = floor["valid_from"]
    end: date | None = floor["valid_to"]
    partial = [
        row
        for row in rows
        if row["valid_from"] > start or (end is not None and (row["valid_to"] is None or row["valid_to"] < end))
    ]
    if partial:
        threshold = partial[0]["threshold_uah"]
        raise SchemaError(
            f"{source}: поріг {threshold} чинний лише частину періоду {start}..{end} - "
            "режим розкриття не зводиться до однієї межі суми"
        )


def _reject_non_mandatory(rows: Sequence[dict[str, Any]], start: date, source: str) -> None:
    """Перевіряє, що всі смуги вище порогу мають статус обов'язкового розкриття."""
    other = sorted({str(row["disclosure"]) for row in rows if row["disclosure"] != _MANDATORY})
    if other:
        raise SchemaError(
            f"{source}: на {start} смуги над порогом мають disclosure {other}, очікується лише '{_MANDATORY}'"
        )
