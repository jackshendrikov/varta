import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.error_text import brief_exception as _brief
from varta.core.exceptions import SchemaError
from varta.domain.enums import DisclosureRegime, PlaceholderAction
from varta.domain.identifiers import ValidationRule
from varta.domain.segments import Segment, SegmentMap
from varta.domain.thresholds import ThresholdRow

_POLARS_READ_ERRORS: Final = (
    pl.exceptions.ColumnNotFoundError,
    pl.exceptions.NoDataError,
    pl.exceptions.ComputeError,
    pl.exceptions.InvalidOperationError,
    pl.exceptions.SchemaError,
)

_THRESHOLD_CATEGORIES: Final[frozenset[str]] = frozenset({"all", "goods", "services", "works", "current_repair"})
_BUYER_KINDS: Final[frozenset[str]] = frozenset({"general", "utility"})
_OBLIGATIONS: Final[frozenset[str]] = frozenset({"report", "simplified", "open_tender", "law_applies"})
_DISCLOSURES: Final[frozenset[str]] = frozenset(regime.value for regime in DisclosureRegime)

_CPV_CATEGORIES: Final[frozenset[str]] = frozenset({"goods", "services", "works"})

_PLACEHOLDER_ACTIONS: Final[frozenset[str]] = frozenset(action.value for action in PlaceholderAction)
_PLACEHOLDER_KINDS: Final[frozenset[str]] = frozenset({"pattern", "literal"})
_VALIDATION_KINDS: Final[frozenset[str]] = frozenset({"pattern", "rule"})
_VALIDATION_APPLIES_TO: Final[frozenset[str]] = frozenset({"legal_entity", "natural_person", "non_resident"})

_SEGMENTS: Final[frozenset[str]] = frozenset({"A", "B", "C", "X"})

_ECATALOG_OBLIGATION: Final = "ecatalog"

_CPI_TOLERANCE: Final = Decimal("0.5")
_CPI_EXPECTED_ROWS: Final = 48
_CPI_START_YEAR: Final = 2022
_CPI_START_MONTH: Final = 1

_THRESHOLDS_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "valid_from": pl.Date,
    "valid_to": pl.Date,
    "category": pl.String,
    "buyer_kind": pl.String,
    "threshold_uah": pl.Int64,
    "obligation": pl.String,
    "disclosure": pl.String,
    "legal_source": pl.String,
    "legal_article": pl.String,
    "note": pl.String,
}

_ECATALOG_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "valid_from": pl.Date,
    "valid_to": pl.Date,
    "cpv_prefix": pl.String,
    "list_ref": pl.String,
    "threshold_uah": pl.Int64,
    "obligation": pl.String,
    "legal_source": pl.String,
    "legal_article": pl.String,
    "note": pl.String,
}

_CPI_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "year": pl.Int64,
    "month": pl.Int64,
    "cpi_mom": pl.String,
    "cpi_yoy": pl.String,
    "cpi_index_base_2022_01": pl.String,
    "source": pl.String,
}

_CPV_CATEGORY_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "cpv_division": pl.String,
    "category": pl.String,
    "division_name": pl.String,
}

_ENRICHMENT_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {"cpv_code": pl.String, "label": pl.String}

_EDRPOU_VALIDATION_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "rule_id": pl.String,
    "kind": pl.String,
    "pattern_or_rule": pl.String,
    "applies_to": pl.String,
    "description": pl.String,
}

_EDRPOU_PLACEHOLDERS_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "value": pl.String,
    "kind": pl.String,
    "action": pl.String,
    "description": pl.String,
}

_PROCUREMENT_SEGMENTS_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "procurement_method_type": pl.String,
    "segment": pl.String,
    "title_uk": pl.String,
    "note": pl.String,
}

_REFERENCE_SCHEMAS: Final[dict[str, dict[str, pl.DataType | type[pl.DataType]]]] = {
    "thresholds": _THRESHOLDS_SCHEMA,
    "ecatalog_rules": _ECATALOG_SCHEMA,
    "cpi_deflator": _CPI_SCHEMA,
    "cpv_category_map": _CPV_CATEGORY_SCHEMA,
    "enrichment_basket": _ENRICHMENT_SCHEMA,
    "edrpou_validation": _EDRPOU_VALIDATION_SCHEMA,
    "edrpou_placeholders": _EDRPOU_PLACEHOLDERS_SCHEMA,
    "procurement_segments": _PROCUREMENT_SEGMENTS_SCHEMA,
}


@dataclass(slots=True, frozen=True)
class PlaceholderRule:
    """Зберігає параметри правила-заглушки ідентифікатора ЄДРПОУ."""

    value: str
    kind: str
    action: str
    description: str


@cache
def compile_placeholder_pattern(pattern: str) -> re.Pattern[str]:
    """Повертає скомпільований та кешований регулярний вираз для патерну-заглушки."""
    return re.compile(pattern)


@dataclass(slots=True, frozen=True)
class ReferenceReport:
    """Містить підсумок кількості оброблених рядків окремого довідника."""

    name: str
    rows: int


@dataclass(slots=True, frozen=True)
class ExternalReport:
    """Зберігає результати завантаження та конвертації всіх зовнішніх довідників."""

    references: tuple[ReferenceReport, ...]

    def as_metrics(self) -> dict[str, Any]:
        """Формує словник метрик кількості рядків за кожним довідником."""
        return {"references": {ref.name: {"rows": ref.rows} for ref in self.references}}


def load_external_references(external_dir: Path, out_dir: Path) -> ExternalReport:
    """Завантажує, валідує та зберігає зовнішні CSV-довідники у формат Parquet."""
    frames = {name: _read_csv(external_dir / f"{name}.csv", schema) for name, schema in _REFERENCE_SCHEMAS.items()}

    _validate_thresholds(frames["thresholds"])
    _validate_ecatalog_rules(frames["ecatalog_rules"])
    _validate_cpi_deflator(frames["cpi_deflator"])
    _validate_cpv_category_map(frames["cpv_category_map"])
    _validate_enrichment_basket(frames["enrichment_basket"])
    _validate_edrpou_cross_check(frames["edrpou_placeholders"], frames["edrpou_validation"])
    _validate_procurement_segments(frames["procurement_segments"])

    out_dir.mkdir(parents=True, exist_ok=True)
    references = []
    for name, frame in frames.items():
        frame.write_parquet(out_dir / f"{name}.parquet")
        references.append(ReferenceReport(name=name, rows=frame.height))

    return ExternalReport(references=tuple(references))


def load_threshold_rows(path: Path) -> list[ThresholdRow]:
    """Зчитує та валідує файл thresholds.csv, повертаючи список об'єктів ThresholdRow."""
    frame = _read_csv(path, _THRESHOLDS_SCHEMA)
    _validate_thresholds(frame)
    return [
        ThresholdRow(
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            category=row["category"],
            buyer_kind=row["buyer_kind"],
            threshold_uah=row["threshold_uah"],
            obligation=row["obligation"],
            disclosure=row["disclosure"],
            legal_source=row["legal_source"],
            legal_article=row["legal_article"] or "",
        )
        for row in frame.to_dicts()
    ]


def load_edrpou_validation_rows(path: Path) -> list[ValidationRule]:
    """Зчитує правила класифікації кодів з edrpou_validation.csv у список ValidationRule."""
    frame = _read_csv(path, _EDRPOU_VALIDATION_SCHEMA)
    return [
        ValidationRule(
            rule_id=row["rule_id"],
            kind=row["kind"],
            pattern_or_rule=row["pattern_or_rule"],
            applies_to=row["applies_to"],
        )
        for row in frame.to_dicts()
    ]


def load_edrpou_placeholders(path: Path) -> list[PlaceholderRule]:
    """Зчитує технічні заглушки кодів з edrpou_placeholders.csv у список PlaceholderRule."""
    frame = _read_csv(path, _EDRPOU_PLACEHOLDERS_SCHEMA)
    return [
        PlaceholderRule(value=row["value"], kind=row["kind"], action=row["action"], description=row["description"])
        for row in frame.to_dicts()
    ]


def load_cpv_category_map(path: Path) -> dict[str, str]:
    """Зчитує cpv_category_map.csv у словник відповідності двозначних дивізіонів CPV категоріям."""
    frame = _read_csv(path, _CPV_CATEGORY_SCHEMA)
    return {str(row["cpv_division"]).zfill(2): row["category"] for row in frame.to_dicts()}


def load_segment_map(path: Path) -> SegmentMap:
    """Зчитує та валідує procurement_segments.csv, повертаючи мапінг SegmentMap."""
    frame = _read_csv(path, _PROCUREMENT_SEGMENTS_SCHEMA)
    _validate_procurement_segments(frame)
    return SegmentMap(mapping={row["procurement_method_type"]: Segment(row["segment"]) for row in frame.to_dicts()})


def _read_csv(path: Path, schema: dict[str, pl.DataType | type[pl.DataType]]) -> pl.DataFrame:
    """Зчитує CSV-файл із суворою схемою типів після перевірки заголовка."""
    if not path.exists():
        raise SchemaError(f"Довідник не знайдено: {path}")
    _check_header(path, tuple(schema))
    try:
        return pl.read_csv(path, schema=schema)
    except _POLARS_READ_ERRORS as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({_brief(exc)})") from exc


def _check_header(path: Path, expected_columns: tuple[str, ...]) -> None:
    """Звіряє порядок і назви колонок заголовка CSV-файлу з очікуваним кортежем."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        header = handle.readline().rstrip("\r\n")

    actual = header.split(",")
    for index, (found, wanted) in enumerate(zip(actual, expected_columns, strict=False)):
        if found != wanted:
            raise SchemaError(f"{path.name}: колонка {index} - очікувано '{wanted}', фактично '{found}'")
    if len(actual) != len(expected_columns):
        raise SchemaError(f"{path.name}: {len(actual)} колонок проти {len(expected_columns)}")


def _check_allowed(frame: pl.DataFrame, column: str, allowed: frozenset[str], label: str) -> None:
    """Перевіряє належність значень зазначеної колонки дозволеній множині."""
    bad = frame.filter(pl.col(column).is_null() | ~pl.col(column).is_in(allowed))
    if bad.height:
        values = sorted({val if val is not None else "<null>" for val in bad.get_column(column).to_list()})
        raise SchemaError(f"{label}: '{column}' поза дозволеним переліком {sorted(allowed)} - зустрілось {values}")


def _check_not_blank(frame: pl.DataFrame, column: str, label: str) -> None:
    """Перевіряє відсутність Null та порожніх рядків у колонці датафрейму."""
    blank = frame.filter(pl.col(column).is_null() | (pl.col(column) == ""))
    if blank.height:
        raise SchemaError(f"{label}: '{column}' порожній у {blank.height} рядках")


def _check_date_not_null(frame: pl.DataFrame, column: str, label: str) -> None:
    """Перевіряє повну заповненість дат у зазначеній колонці датафрейму."""
    if frame.filter(pl.col(column).is_null()).height:
        raise SchemaError(f"{label}: '{column}' не заповнено в усіх рядках")


def _check_non_negative(frame: pl.DataFrame, column: str, label: str) -> None:
    """Перевіряє, що всі числові значення колонки визначені та невід'ємні."""
    if frame.filter(pl.col(column).is_null() | (pl.col(column) < 0)).height:
        raise SchemaError(f"{label}: '{column}' має бути заповненим і невід'ємним")


def _check_period_order(frame: pl.DataFrame, label: str) -> None:
    """Перевіряє, що дата початку періоду не перевищує дату завершення."""
    bad = frame.filter(pl.col("valid_to").is_not_null() & (pl.col("valid_from") > pl.col("valid_to")))
    if bad.height:
        raise SchemaError(f"{label}: 'valid_from' пізніше за 'valid_to' у {bad.height} рядках")


def _validate_thresholds(frame: pl.DataFrame) -> None:
    """Здійснює комплексну бізнес-валідацію правил і часових інтервалів довідника порогів."""
    _check_allowed(frame, "category", _THRESHOLD_CATEGORIES, "thresholds")
    _check_allowed(frame, "buyer_kind", _BUYER_KINDS, "thresholds")
    _check_allowed(frame, "obligation", _OBLIGATIONS, "thresholds")
    _check_allowed(frame, "disclosure", _DISCLOSURES, "thresholds")
    _check_not_blank(frame, "disclosure", "thresholds")
    _check_date_not_null(frame, "valid_from", "thresholds")
    _check_non_negative(frame, "threshold_uah", "thresholds")
    _check_period_order(frame, "thresholds")

    rows = frame.to_dicts()
    _check_no_overlaps(rows, ("category", "buyer_kind"), "thresholds")
    _check_all_category_gapless(rows)


def _check_no_overlaps(rows: list[dict[str, Any]], group_keys: tuple[str, ...], label: str) -> None:
    """Перевіряє відсутність перетинів між часовими вікнами в розрізі груп ключів."""
    groups: dict[tuple[Any, ...], set[tuple[date, date | None]]] = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        groups.setdefault(key, set()).add((row["valid_from"], row["valid_to"]))

    for key, windows in groups.items():
        ordered = sorted(windows, key=lambda w: w[0])
        total_windows = len(ordered)
        for index, (start, end) in enumerate(ordered):
            if end is None and index != total_windows - 1:
                raise SchemaError(f"{label}: {key} - рядок з відкритим valid_to (з {start}) не останній у групі")
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            prev_end = prev[1]
            if prev_end is not None and curr[0] <= prev_end:
                raise SchemaError(
                    f"{label}: {key} - періоди {prev[0]}..{prev_end} і {curr[0]}..{curr[1]} перетинаються"
                )


def _check_all_category_gapless(rows: list[dict[str, Any]]) -> None:
    """Перевіряє безперервність та актуальність ланцюжка періодів для базової категорії general/all."""
    windows = {
        (row["valid_from"], row["valid_to"])
        for row in rows
        if row["category"] == "all" and row["buyer_kind"] == "general"
    }
    all_rows = sorted(windows, key=lambda w: w[0])
    if not all_rows:
        raise SchemaError("thresholds: немає рядка category=all/buyer_kind=general - резолвер лишиться без фолбеку")

    for (prev_from, prev_end), (curr_from, _) in zip(all_rows, all_rows[1:], strict=False):
        if prev_end is None:
            raise SchemaError(f"thresholds: category=all - рядок з відкритим valid_to (з {prev_from}) не останній")
        expected_next = prev_end + timedelta(days=1)
        if curr_from != expected_next:
            raise SchemaError(
                f"thresholds: category=all - розрив між {prev_end} і {curr_from} "
                f"(очікувано продовження з {expected_next})"
            )

    if all_rows[-1][1] is not None:
        raise SchemaError("thresholds: category=all - останній рядок хронології має мати відкритий valid_to")


def _validate_ecatalog_rules(frame: pl.DataFrame) -> None:
    """Перевіряє коректність обов'язків та порогових значень у правилах електронних каталогів."""
    bad_obligation = frame.filter(pl.col("obligation") != _ECATALOG_OBLIGATION)
    if bad_obligation.height:
        raise SchemaError(f"ecatalog_rules: 'obligation' має дорівнювати '{_ECATALOG_OBLIGATION}' у кожному рядку")
    _check_non_negative(frame, "threshold_uah", "ecatalog_rules")


def _validate_cpi_deflator(frame: pl.DataFrame) -> None:
    """Валідує хронологічну послідовність та математичну узгодженість індексів дефлятора CPI."""
    if frame.height != _CPI_EXPECTED_ROWS:
        raise SchemaError(f"cpi_deflator: очікувано {_CPI_EXPECTED_ROWS} рядків, фактично {frame.height}")

    rows = frame.sort(["year", "month"]).to_dicts()
    _verify_cpi_sequence(rows)

    index = Decimal("100")
    for i, row in enumerate(rows):
        published = Decimal(row["cpi_index_base_2022_01"])
        if i > 0:
            index = index * Decimal(row["cpi_mom"]) / Decimal("100")
        if abs(index - published) > _CPI_TOLERANCE:
            raise SchemaError(
                f"cpi_deflator: {row['year']}-{row['month']:02d} - ланцюг cpi_mom дає {index}, "
                f"контрольна колонка {published}, розбіжність понад {_CPI_TOLERANCE}"
            )


def _verify_cpi_sequence(rows: Sequence[dict[str, Any]]) -> None:
    """Перевіряє відсутність пропусків або дублів місяців у хронології дефлятора."""
    year, month = _CPI_START_YEAR, _CPI_START_MONTH
    for row in rows:
        row_year, row_month = row["year"], row["month"]
        if (row_year, row_month) != (year, month):
            raise SchemaError(
                f"cpi_deflator: очікувано {year}-{month:02d}, фактично {row_year}-{row_month:02d} "
                "- пропущений або дубльований місяць"
            )
        month += 1
        if month == 13:
            month = 1
            year += 1


def _validate_cpv_category_map(frame: pl.DataFrame) -> None:
    """Перевіряє унікальність і двозначний числовий формат кодів дивізіонів CPV."""
    _check_allowed(frame, "category", _CPV_CATEGORIES, "cpv_category_map")

    if frame.height != frame.select("cpv_division").unique().height:
        raise SchemaError("cpv_category_map: 'cpv_division' не унікальний")

    bad = frame.filter(~pl.col("cpv_division").str.contains(r"^\d{2}$"))
    if bad.height:
        raise SchemaError(f"cpv_category_map: 'cpv_division' має бути двома цифрами - {bad['cpv_division'].to_list()}")


def _validate_enrichment_basket(frame: pl.DataFrame) -> None:
    """Перевіряє унікальність кодів CPV у кошику збагачення та відповідність префіксу 0913."""
    if frame.height != frame.select("cpv_code").unique().height:
        raise SchemaError("enrichment_basket: 'cpv_code' не унікальний")

    bad = frame.filter(~pl.col("cpv_code").str.starts_with("0913"))
    if bad.height:
        raise SchemaError(f"enrichment_basket: код поза префіксом 0913 - {bad['cpv_code'].to_list()}")


def _validate_procurement_segments(frame: pl.DataFrame) -> None:
    """Перевіряє валідність сегментів та унікальність методів закупівель у класифікаторі."""
    _check_allowed(frame, "segment", _SEGMENTS, "procurement_segments")
    _check_not_blank(frame, "procurement_method_type", "procurement_segments")

    if frame.height != frame.select("procurement_method_type").unique().height:
        duplicated = (
            frame.group_by("procurement_method_type")
            .len()
            .filter(pl.col("len") > 1)
            .get_column("procurement_method_type")
        )
        raise SchemaError(f"procurement_segments: 'procurement_method_type' повторюється - {sorted(duplicated)}")


def _validate_edrpou_cross_check(placeholders: pl.DataFrame, validation: pl.DataFrame) -> None:
    """Перевіряє допустимі типи правил та виключає колізії між заглушками й валідними шаблонами ЄДРПОУ."""
    _check_allowed(placeholders, "action", _PLACEHOLDER_ACTIONS, "edrpou_placeholders")
    _check_allowed(placeholders, "kind", _PLACEHOLDER_KINDS, "edrpou_placeholders")
    _check_allowed(validation, "kind", _VALIDATION_KINDS, "edrpou_validation")
    _check_allowed(validation, "applies_to", _VALIDATION_APPLIES_TO, "edrpou_validation")

    validation_patterns = set(validation.filter(pl.col("kind") == "pattern").get_column("pattern_or_rule").to_list())
    excluded_patterns = set(
        placeholders.filter((pl.col("action") == PlaceholderAction.EXCLUDE.value) & (pl.col("kind") == "pattern"))
        .get_column("value")
        .to_list()
    )

    collision = validation_patterns & excluded_patterns
    if collision:
        raise SchemaError(
            f"edrpou_placeholders: рядок action=exclude збігається з правилом валідності - {sorted(collision)}"
        )
