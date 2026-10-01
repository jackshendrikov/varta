from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any, Final

import polars as pl

from varta.core.math_utils import safe_share as _share
from varta.services.analysis.verification._stats import _share_block

_TOLERANCE_KOP: Final = 1
_DIMENSIONS: Final[tuple[str, ...]] = ("procurement_method", "procurement_method_type")


class AgreementClass(StrEnum):
    """Визначає класи узгодженості значень між каркасом та первинним API."""

    EXACT = "exact"
    WITHIN_TOLERANCE = "within_tolerance"
    MISMATCH = "mismatch"
    MISSING_IN_API = "missing_in_api"
    INCOMPARABLE = "incomparable"


class CategoryOrigin(StrEnum):
    """Визначає класифікацію походження категорії закупівлі."""

    AUTHENTIC = "authentic"
    DERIVED_FROM_CPV = "derived_from_cpv"
    UNUSABLE = "unusable"
    UNMAPPED = "unmapped"
    ABSENT_IN_BOTH = "absent_in_both"
    ABSENT_IN_DATASET = "absent_in_dataset"


@dataclass(slots=True, frozen=True)
class FieldAgreement:
    """Зберігає розподіл узгодженості та приклади ідентифікаторів для конкретного поля."""

    field: str
    frame_column: str
    api_column: str
    counts: dict[str, int]
    examples: dict[str, tuple[str, ...]]

    @property
    def total(self) -> int:
        """Повертає загальну кількість валідованих записів поля."""
        return sum(self.counts.values())

    @property
    def agreed(self) -> int:
        """Обчислює сумарну кількість точних збігів та збігів у межах встановленого допуску."""
        return self.counts[AgreementClass.EXACT] + self.counts[AgreementClass.WITHIN_TOLERANCE]


@dataclass(slots=True, frozen=True)
class StratumAgreement:
    """Зберігає показники узгодженості поля в розрізі аналітичної страти."""

    dimension: str
    stratum: str
    field: str
    counts: dict[str, int]

    @property
    def total(self) -> int:
        """Повертає загальну кількість записів у страті."""
        return sum(self.counts.values())

    @property
    def agreed(self) -> int:
        """Обчислює сумарну кількість узгоджених записів для поточної страти."""
        return self.counts[AgreementClass.EXACT] + self.counts[AgreementClass.WITHIN_TOLERANCE]


@dataclass(slots=True, frozen=True)
class CategoryOutcome:
    """Зберігає агреговані обсяги та приклади процедур для конкретного походження категорії."""

    origin: str
    n: int
    examples: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class CategoryCell:
    """Зберігає комбінацію значень категорії з різних джерел та її результуючий статус."""

    dataset: str | None
    api: str | None
    cpv_map: str | None
    origin: str
    n: int


@dataclass(slots=True, frozen=True)
class CategoryAnalysis:
    """Зберігає матрицю зіставлення та розподіл категорій закупівель між джерелами."""

    total: int
    outcomes: tuple[CategoryOutcome, ...] = ()
    matrix: tuple[CategoryCell, ...] = ()


@dataclass(slots=True, frozen=True)
class PublishedDateAnalysis:
    """Зберігає статистику порівняння дати публікації з хронологією записів API."""

    total: int
    equal_api_date: int
    equal_date_modified: int
    equal_date_created: int
    tender_id_year_parsed: int
    tender_id_year_differs: int
    lag_min_days: int | None = None
    lag_median_days: float | None = None
    lag_p90_days: float | None = None
    lag_max_days: int | None = None
    lag_positive: int = 0
    lag_over_30: int = 0
    lag_over_180: int = 0

    @property
    def conclusion(self) -> str:
        """Формує текстовий висновок щодо семантики поля published_date."""
        if self.total == 0:
            return "Порівняння не виконано: жодна процедура каркаса не зіставилася з первинним джерелом."
        to_date = _share(self.equal_api_date, self.total) * 100
        to_modified = _share(self.equal_date_modified, self.total) * 100
        to_created = _share(self.equal_date_created, self.total) * 100
        shifted = _share(self.tender_id_year_differs, self.tender_id_year_parsed) * 100
        verdict = (
            "published_date відповідає даті останньої зміни запису (dateModified), а не даті оприлюднення"
            if max(to_date, to_modified) > to_created
            else "published_date ближча до дати створення процедури, ніж до дат зміни запису"
        )
        return (
            f"published_date збігається з полем API date у {to_date:.2f} % процедур "
            f"і з dateModified у {to_modified:.2f} %, а з dateCreated - лише у {to_created:.2f} %; "
            f"у {shifted:.2f} % процедур рік у tenderID не збігається з роком published_date. "
            f"Отже, {verdict}; для прив'язки процедури до періоду за dateCreated."
        )


@dataclass(slots=True, frozen=True)
class AwardShape:
    """Зберігає кількісні характеристики та аномалії рішень про визначення переможців."""

    total: int
    multi_award: int
    non_active_award: int
    affected: int
    examples: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class CauseSchemeCheck:
    """Зберігає розподіл правових підстав закупівель з моменту набрання чинності постановою № 1178."""

    eligible: int
    with_scheme: int
    decree1178: int
    law922: int
    other: int


@dataclass(slots=True, frozen=True)
class VerificationReport:
    """Зберігає повний набір результатів звірки аналітичного каркаса з первинним джерелом."""

    api_rows: int
    matched_rows: int
    unmatched_api_rows: int
    fields: tuple[FieldAgreement, ...]
    strata: tuple[StratumAgreement, ...]
    category: CategoryAnalysis
    published_date: PublishedDateAnalysis
    award_shape: AwardShape
    cause_scheme: CauseSchemeCheck
    defense_entities: int
    decree1178_start: date

    def as_metrics(self) -> dict[str, Any]:
        """Конвертує структуру звіту у формат словника метрик verification.json."""
        return {
            "api_rows": self.api_rows,
            "matched_rows": self.matched_rows,
            "unmatched_api_rows": self.unmatched_api_rows,
            "tolerance_kop": _TOLERANCE_KOP,
            "sampling": {
                "strata_proportional": False,
                "population_generalization": "not_yet_implemented",
                "interval": "wilson_95_srs",
                "note": (
                    "Страти вибірки непропорційні до сукупності: наведені частки описують вибірку, "
                    "а не генеральну сукупність. Інтервали Вілсона обчислено за припущенням простої "
                    "випадкової вибірки і в цій задачі є лише нижньою межею невизначеності."
                ),
            },
            "fields": [_field_metrics(item) for item in self.fields],
            "by_procurement_method": [_stratum_metrics(row) for row in self.strata if row.dimension == _DIMENSIONS[0]],
            "by_procurement_method_type": [
                _stratum_metrics(row) for row in self.strata if row.dimension == _DIMENSIONS[1]
            ],
            "main_procurement_category": self._category_metrics(),
            "published_date_analysis": self._published_date_metrics(),
            "defense_share": _share_block(self.defense_entities, self.matched_rows),
            "award_shape": {
                "multi_award": _share_block(self.award_shape.multi_award, self.award_shape.total),
                "non_active_award": _share_block(self.award_shape.non_active_award, self.award_shape.total),
                "affected": _share_block(self.award_shape.affected, self.award_shape.total),
                "examples": list(self.award_shape.examples),
            },
            "cause_scheme_check": {
                "cutoff_date": self.decree1178_start.isoformat(),
                "eligible": self.cause_scheme.eligible,
                "with_scheme": self.cause_scheme.with_scheme,
                "decree1178": _share_block(self.cause_scheme.decree1178, self.cause_scheme.with_scheme),
                "law922": _share_block(self.cause_scheme.law922, self.cause_scheme.with_scheme),
                "other": self.cause_scheme.other,
            },
        }

    def as_agreement_table(self) -> pl.DataFrame:
        """Формує нормалізовану довгу таблицю розподілу класів узгодженості за полями."""
        rows = [
            {
                "field": item.field,
                "frame_column": item.frame_column,
                "api_column": item.api_column,
                "class": str(name),
                "n": item.counts[name],
                "share": _share(item.counts[name], item.total),
            }
            for item in self.fields
            for name in AgreementClass
        ]
        return pl.DataFrame(
            rows,
            schema={
                "field": pl.String,
                "frame_column": pl.String,
                "api_column": pl.String,
                "class": pl.String,
                "n": pl.Int64,
                "share": pl.Float64,
            },
        )

    def _category_metrics(self) -> dict[str, Any]:
        """Формує структуру метрик тристороннього аналізу категорій закупівель."""
        observed = {outcome.origin: outcome for outcome in self.category.outcomes}
        return {
            "total": self.category.total,
            "origins": {
                str(origin): {
                    **_share_block(observed[origin].n if origin in observed else 0, self.category.total),
                    "examples": list(observed[origin].examples) if origin in observed else [],
                }
                for origin in CategoryOrigin
            },
            "matrix": [
                {"dataset": cell.dataset, "api": cell.api, "cpv_map": cell.cpv_map, "origin": cell.origin, "n": cell.n}
                for cell in self.category.matrix
            ],
        }

    def _published_date_metrics(self) -> dict[str, Any]:
        """Формує блок метрик валідації дати публікації та часового розриву."""
        analysis = self.published_date
        return {
            "total": analysis.total,
            "equal_api_date": _share_block(analysis.equal_api_date, analysis.total),
            "equal_date_modified": _share_block(analysis.equal_date_modified, analysis.total),
            "equal_date_created": _share_block(analysis.equal_date_created, analysis.total),
            "tender_id_year_parsed": analysis.tender_id_year_parsed,
            "tender_id_year_differs": _share_block(analysis.tender_id_year_differs, analysis.tender_id_year_parsed),
            "lag_days": {
                "min": analysis.lag_min_days,
                "median": analysis.lag_median_days,
                "p90": analysis.lag_p90_days,
                "max": analysis.lag_max_days,
                "over_0": _share_block(analysis.lag_positive, analysis.total),
                "over_30": _share_block(analysis.lag_over_30, analysis.total),
                "over_180": _share_block(analysis.lag_over_180, analysis.total),
            },
            "conclusion": analysis.conclusion,
        }


@dataclass(slots=True, frozen=True)
class _FieldSpec:
    """Визначає параметри зіставлення стовпчика каркаса з полем первинного API."""

    name: str
    frame_column: str
    api_column: str
    expr: pl.Expr


def _field_metrics(item: FieldAgreement) -> dict[str, Any]:
    """Формує словник метрик узгодженості для окремого поля."""
    return {
        "field": item.field,
        "frame_column": item.frame_column,
        "api_column": item.api_column,
        "total": item.total,
        "counts": dict(item.counts),
        "shares": {name: _share(value, item.total) for name, value in item.counts.items()},
        "agreement": _share_block(item.agreed, item.total),
        "examples": {name: list(values) for name, values in item.examples.items() if values},
    }


def _stratum_metrics(row: StratumAgreement) -> dict[str, Any]:
    """Формує словник показників узгодженості поля для поточної страти."""
    return {
        "stratum": row.stratum,
        "field": row.field,
        "total": row.total,
        "counts": dict(row.counts),
        "agreement": _share_block(row.agreed, row.total),
    }
