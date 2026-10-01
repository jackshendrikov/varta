from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import polars as pl

from varta.domain.enums import DisclosureRegime
from varta.domain.segments import Segment

UNIT_PROCEDURE: Final[str] = "procedure"
UNIT_ITEM: Final[str] = "item"
UNIT_VALUE: Final[str] = "кошти"

VARIANCE_LINEARIZED: Final[str] = "linearized"
VARIANCE_CAPPED: Final[str] = "linearized_capped"
VARIANCE_DESIGN: Final[str] = "design_weights"

# Допуск на похибку float при порівнянні ефективного обсягу із сирим
_CAP_TOLERANCE: Final[float] = 1e-9

CENSUS_YEARS: Final[tuple[int, ...]] = (2022, 2023, 2024, 2025)

_POPULATION: Final[str] = "population"
_FRAME_CURRENCY: Final[str] = "UAH"
_KOPIYKAS_PER_UAH: Final[int] = 100

_MANDATORY: Final[str] = DisclosureRegime.MANDATORY.value
_VOLUNTARY: Final[str] = DisclosureRegime.VOLUNTARY.value
_DEFERRED: Final[str] = DisclosureRegime.DEFERRED.value
_MIXED: Final[str] = "mixed"
_ALL_PERIODS: Final[str] = "all_periods"
_FLOOR_CATEGORY: Final[str] = "all"
_GENERAL_BUYER: Final[str] = "general"
_ALLOWED_SEGMENTS: Final[frozenset[str]] = frozenset({"A", "B", "C", "X"})
_MEASURE_COUNT: Final[str] = "count"
_MEASURE_VALUE: Final[str] = "value"

_FRAME_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "year",
    "procurement_method",
    "tender_value",
    "currency",
    "published_date",
)
_API_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "procurement_method_type",
    "value_amount_kop",
    "date_created",
    "cause_code",
)
_ITEM_COLUMNS: Final[tuple[str, ...]] = ("id", "quantity", "unit_code", "unit_value_amount_kop")
_SEGMENT_COLUMNS: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "procurement_method_type": pl.String,
    "segment": pl.String,
    "title_uk": pl.String,
    "note": pl.String,
}

_THRESHOLD_COLUMNS: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "valid_from": pl.Date,
    "valid_to": pl.Date,
    "category": pl.String,
    "buyer_kind": pl.String,
    "threshold_uah": pl.Int64,
    "disclosure": pl.String,
}

_DOMAIN_NOTES: Final[dict[str, str]] = {
    _ALL_PERIODS: (
        "Змішані режими розкриття: у смузі до 50 тис. з 19.10.2022 оприлюднення добровільне, "
        "а у вікні 28.02-18.10.2022 звіти відкладено законом. Для часових порівнянь не придатне."
    ),
    _MANDATORY: (
        "Смуги над порогом (від 50 тис.), де оприлюднення обов'язкове в усіх періодах 2022–2025. "
        "Смугу до 50 тис. виключено: до 27.02.2022 вона була обов'язковою, а з 19.10.2022 - добровільною, "
        "тож у часовому порівнянні незіставна. Єдиний зріз для часових порівнянь."
    ),
    _VOLUNTARY: "Смуга до 50 тис. з 19.10.2022: сукупність самовідібрана, оцінка є нижньою межею.",
    _DEFERRED: (
        "Вікно 28.02-18.10.2022: прямі договори за постановою № 169 не оприлюднювалися, "
        "тому склад смуги зміщений. Наводиться довідково, у часові порівняння не входить."
    ),
}


@dataclass(slots=True, frozen=True)
class DisclosureBand:
    """Зберігає параметри часового вікна та режиму розкриття інформації."""

    start: date
    end: date | None
    limit_kop: int | None
    below: str


@dataclass(slots=True, frozen=True)
class Estimate:
    """Зберігає статистичні показники стратифікованої вибіркової оцінки."""

    label: str
    unit: str
    point: float
    ci_low: float
    ci_high: float
    n: int
    sample_numerator: int
    sample_denominator: int
    n_eff: float
    n_eff_unbounded: float
    design_effect: float
    strata: int
    min_stratum_n: int
    population: int
    frame_population: int
    variance: str

    def as_dict(self) -> dict[str, Any]:
        """Конвертує атрибути оцінки у словник числових значень."""
        return {
            "label": self.label,
            "unit": self.unit,
            "point": self.point,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n": self.n,
            "sample_numerator": self.sample_numerator,
            "sample_denominator": self.sample_denominator,
            "n_eff": self.n_eff,
            "n_eff_unbounded": self.n_eff_unbounded,
            "design_effect": self.design_effect,
            "strata": self.strata,
            "min_stratum_n": self.min_stratum_n,
            "population": self.population,
            "frame_population": self.frame_population,
            "variance": self.variance,
        }


@dataclass(slots=True, frozen=True)
class DesignSummary:
    """Зберігає агреговані параметри схеми стратифікації вибірки."""

    strata: int
    frame_population: int
    covered_population: int
    sample_procedures: int
    sample_items: int
    min_stratum_n: int
    z: float

    def as_dict(self) -> dict[str, Any]:
        """Конвертує параметри дизайну вибірки у формат словника."""
        return {
            "strata": self.strata,
            "frame_population": self.frame_population,
            "covered_population": self.covered_population,
            "sample_procedures": self.sample_procedures,
            "sample_items": self.sample_items,
            "min_stratum_n": self.min_stratum_n,
            "z": self.z,
            "estimator": "stratified_point_with_wilson_on_effective_n",
            "variance": "linearized, without finite population correction (conservative)",
            "weights": "W_h = N_h / N з каркаса data/bronze/tenders.parquet",
            "n_eff_cap": (
                "Ефективний обсяг обмежено кількістю інформативних спостережень: плагін-оцінка "
                "pₕ(1−pₕ) вироджується в стратах без жодного успіху або без жодної невдачі й занижує "
                "дисперсію. Необмежене значення збережено полем n_eff_unbounded."
            ),
        }


@dataclass(slots=True, frozen=True)
class MethodTypeCheck:
    """Зберігає результати верифікації вибіркової частки типу проти даних перепису."""

    method_type: str
    segment: Segment
    estimate: Estimate
    census_count: int
    census_share: float
    census_in_ci: bool

    def as_dict(self) -> dict[str, Any]:
        """Серіалізує результати звірки типу закупівлі у словник."""
        return {
            "method_type": self.method_type,
            "segment": str(self.segment),
            "census_count": self.census_count,
            "census_share": self.census_share,
            "census_in_ci": self.census_in_ci,
            **self.estimate.as_dict(),
        }


@dataclass(slots=True, frozen=True)
class DomainEstimates:
    """Зберігає популяційні оцінки часток сегментів у межах аналітичного домену."""

    domain: str
    disclosure: str
    comparable_over_time: bool
    note: str
    sample_procedures: int
    by_count: tuple[Estimate, ...]
    by_value: tuple[Estimate, ...]
    share_x: Estimate

    def as_dict(self) -> dict[str, Any]:
        """Конвертує оцінки домену у структуру словника."""
        return {
            "domain": self.domain,
            "disclosure": self.disclosure,
            "comparable_over_time": self.comparable_over_time,
            "note": self.note,
            "sample_procedures": self.sample_procedures,
            "share_by_count": [estimate.as_dict() for estimate in self.by_count],
            "share_by_value": [estimate.as_dict() for estimate in self.by_value],
            "share_out_of_scope": self.share_x.as_dict(),
        }


@dataclass(slots=True, frozen=True)
class PopulationReport:
    """Зберігає агреговані результати статистичного аналізу генеральної сукупності."""

    design: DesignSummary
    method_types: tuple[MethodTypeCheck, ...]
    census_total: int
    domains: tuple[DomainEstimates, ...]
    completeness: tuple[Estimate, ...]
    regime_disagreement: int
    outside_reference: int

    def as_metrics(self) -> dict[str, Any]:
        """Формує структурований словник підсумкових метрик дослідження."""
        return {
            "design": self.design.as_dict(),
            "method_type_distribution": {
                "role": "cross_check_vs_census",
                "census_source": "reports/metrics/feed_census.json",
                "census_years": list(CENSUS_YEARS),
                "census_total": self.census_total,
                "note": (
                    "Розподіл типів процедур є переписом стрічки (правило суцільного перепису типів "
                    "процедур), а не вибірковою оцінкою. "
                    "Вибіркові частки наведено лише як перехресна перевірка. Сукупності різні: перепис "
                    "охоплює всі процедури стрічки, каркас - лише завершені процедури в гривні, тому "
                    "розбіжність поза інтервалом означає різницю сукупностей, а не помилку вибірки."
                ),
                "types": [check.as_dict() for check in self.method_types],
            },
            "segments": {
                "segment_source": "procurement_method_type з bronze/api (не procurement_method каркаса)",
                "regime_date_field": "date_created",
                "regime_disagreement_with_published_date": self.regime_disagreement,
                "procedures_outside_reference_period": self.outside_reference,
                "domains": [domain.as_dict() for domain in self.domains],
            },
            "completeness": [estimate.as_dict() for estimate in self.completeness],
        }

    def as_table(self) -> pl.DataFrame:
        """Перетворює всі розраховані оцінки у плоский DataFrame для експорту."""
        rows: list[dict[str, Any]] = [
            _table_row("розподіл типів", check.estimate, str(check.segment)) for check in self.method_types
        ]

        for domain in self.domains:
            domain_group = f"сегменти · {domain.domain}"
            for estimate in (*domain.by_count, *domain.by_value, domain.share_x):
                rows.append(_table_row(domain_group, estimate, domain.disclosure))

        for estimate in self.completeness:
            rows.append(_table_row("заповненість", estimate, ""))

        return pl.DataFrame(rows)


def _table_row(group: str, estimate: Estimate, extra: str) -> dict[str, Any]:
    """Формує рядок зведеної таблиці статистичних оцінок для експорту."""
    return {
        "group": group,
        "label": estimate.label,
        "context": extra,
        "unit": estimate.unit,
        "point_pct": round(estimate.point * 100.0, 4),
        "ci_low_pct": round(estimate.ci_low * 100.0, 4),
        "ci_high_pct": round(estimate.ci_high * 100.0, 4),
        "n": estimate.n,
        "n_eff": round(estimate.n_eff, 2),
        "n_eff_unbounded": round(estimate.n_eff_unbounded, 2),
        "design_effect": round(estimate.design_effect, 4),
        "variance": estimate.variance,
        "strata": estimate.strata,
        "population": estimate.population,
    }
