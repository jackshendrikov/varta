import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.segments import Segment, SegmentMap
from varta.services.analysis.verification import Z_95, wilson_interval
from varta.services.prozorro.sampling import STRATUM_KEYS, Regime, price_bin_columns

UNIT_PROCEDURE: Final = "procedure"
UNIT_ITEM: Final = "item"
UNIT_VALUE: Final = "кошти"

VARIANCE_LINEARIZED: Final = "linearized"
VARIANCE_CAPPED: Final = "linearized_capped"
VARIANCE_DESIGN: Final = "design_weights"

# Допуск на похибку float при порівнянні ефективного обсягу із сирим.
_CAP_TOLERANCE: Final = 1e-9

CENSUS_YEARS: Final = (2022, 2023, 2024, 2025)

_POPULATION: Final = "population"
_FRAME_CURRENCY: Final = "UAH"
_KOPIYKAS_PER_UAH: Final = 100

_MANDATORY: Final = "mandatory"
_VOLUNTARY: Final = "voluntary"
_DEFERRED: Final = "deferred"
_MIXED: Final = "mixed"
_ALL_PERIODS: Final = "all_periods"
_FLOOR_CATEGORY: Final = "all"
_GENERAL_BUYER: Final = "general"
_ALLOWED_SEGMENTS: Final = frozenset({"A", "B", "C", "X"})
_ANALYSED: Final = (Segment.A, Segment.B, Segment.C)
_SEGMENT_X: Final = str(Segment.X)

_MEASURE_COUNT: Final = "count"
_MEASURE_VALUE: Final = "value"

_FRAME_COLUMNS: Final = ("id", "year", "procurement_method", "tender_value", "currency", "published_date")
_API_COLUMNS: Final = ("id", "procurement_method_type", "value_amount_kop", "date_created", "cause_code")
_ITEM_COLUMNS: Final = ("id", "quantity", "unit_code", "unit_value_amount_kop")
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
    """Смуга режиму розкриття: період дії, межа суми в копійках і режим під межею."""

    start: date
    end: date | None
    limit_kop: int | None
    below: str


@dataclass(slots=True, frozen=True)
class Estimate:
    """Стратифікована оцінка частки: точка, інтервал Вілсона на ефективному обсязі й параметри дизайну."""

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
        """Оцінка у вигляді, придатному для reports/metrics: числа числами, без форматування."""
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
    """Параметри дизайну, з яких походять ваги страт і ефективні обсяги."""

    strata: int
    frame_population: int
    covered_population: int
    sample_procedures: int
    sample_items: int
    min_stratum_n: int
    z: float

    def as_dict(self) -> dict[str, Any]:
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
    """Вибіркова оцінка частки типу процедури поряд із часткою того самого типу з перепису."""

    method_type: str
    segment: Segment
    estimate: Estimate
    census_count: int
    census_share: float
    census_in_ci: bool

    def as_dict(self) -> dict[str, Any]:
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
    """Оцінки сегментів в одному домені режиму розкриття."""

    domain: str
    disclosure: str
    comparable_over_time: bool
    note: str
    sample_procedures: int
    by_count: tuple[Estimate, ...]
    by_value: tuple[Estimate, ...]
    share_x: Estimate

    def as_dict(self) -> dict[str, Any]:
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
    """Повний набір популяційних оцінок верифікаційної вибірки."""

    design: DesignSummary
    method_types: tuple[MethodTypeCheck, ...]
    census_total: int
    domains: tuple[DomainEstimates, ...]
    completeness: tuple[Estimate, ...]
    regime_disagreement: int
    outside_reference: int

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI."""
        return {
            "design": self.design.as_dict(),
            "method_type_distribution": {
                "role": "cross_check_vs_census",
                "census_source": "reports/metrics/feed_census.json",
                "census_years": list(CENSUS_YEARS),
                "census_total": self.census_total,
                "note": (
                    "Розподіл типів процедур є переписом стрічки (ADR-016), а не вибірковою оцінкою. "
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
        """Усі оцінки одним довгим рядком-на-оцінку для експорту в CSV і LaTeX."""
        rows: list[dict[str, Any]] = []
        for check in self.method_types:
            rows.append(_table_row("розподіл типів", check.estimate, str(check.segment)))
        for domain in self.domains:
            for estimate in (*domain.by_count, *domain.by_value, domain.share_x):
                rows.append(_table_row(f"сегменти · {domain.domain}", estimate, domain.disclosure))
        for estimate in self.completeness:
            rows.append(_table_row("заповненість", estimate, ""))
        return pl.DataFrame(rows)


def load_segment_map(csv_path: Path) -> SegmentMap:
    """Читає довідник сегментів процедур; перелік закритий, тому будь-яка вада файлу - помилка схеми."""
    frame = _read_reference(csv_path, _SEGMENT_COLUMNS)

    bad = frame.filter(pl.col("segment").is_null() | ~pl.col("segment").is_in(_ALLOWED_SEGMENTS))
    if bad.height:
        values = sorted({str(value) for value in bad.get_column("segment").to_list()})
        raise SchemaError(f"{csv_path.name}: 'segment' поза переліком {sorted(_ALLOWED_SEGMENTS)} - {values}")

    types = [str(value) for value in frame.get_column("procurement_method_type").to_list()]
    if any(not value for value in types):
        raise SchemaError(f"{csv_path.name}: порожній 'procurement_method_type'")
    duplicated = sorted({value for value in types if types.count(value) > 1})
    if duplicated:
        raise SchemaError(f"{csv_path.name}: 'procurement_method_type' повторюється - {', '.join(duplicated)}")

    segments = [Segment(str(value)) for value in frame.get_column("segment").to_list()]
    return SegmentMap(mapping=dict(zip(types, segments, strict=True)))


def load_disclosure_bands(thresholds_path: Path) -> tuple[DisclosureBand, ...]:
    """Смуги режиму розкриття з довідника порогів: підлогова смуга несе режим, смуги над порогом - mandatory."""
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
        start, end = floor["valid_from"], floor["valid_to"]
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
    """Кількість процедур кожного типу за переписом стрічки у заданих роках."""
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
            counts[str(method_type)] = counts.get(str(method_type), 0) + int(number)
    return counts


def stratified_proportion(
    sample: pl.DataFrame,
    weights: pl.DataFrame,
    *,
    success: str,
    label: str,
    unit: str = UNIT_PROCEDURE,
    strata: Sequence[str] = tuple(STRATUM_KEYS),
    z: float = Z_95,
) -> Estimate:
    """Стратифікована частка p̂ = Σ Wₕ·pₕ з інтервалом Вілсона на ефективному обсязі n_eff = p̂(1−p̂)/Var(p̂)."""
    keys = list(strata)
    _require_columns(sample, [*keys, success], "вибірка")
    aggregated = sample.group_by(keys).agg(pl.len().alias("n"), pl.col(success).cast(pl.Int64).sum().alias("successes"))
    joined = _join_weights(aggregated, weights, keys)

    populations = [int(value) for value in joined.get_column(_POPULATION).to_list()]
    sizes = [int(value) for value in joined.get_column("n").to_list()]
    successes = [int(value) for value in joined.get_column("successes").to_list()]
    covered = sum(populations)

    point = float(_weighted_mean(populations, sizes, successes, covered))
    # Лінеаризована дисперсія без поправки на скінченність сукупності: нехтування нею робить інтервал ширшим
    variance = sum(
        (population / covered) ** 2 * (hits / size) * (1 - hits / size) / size
        for population, size, hits in zip(populations, sizes, successes, strict=True)
    )

    return _assemble(
        label=label,
        unit=unit,
        point=point,
        variance=variance,
        populations=populations,
        sizes=sizes,
        informative=sum(sizes),
        numerator=sum(successes),
        denominator=sum(sizes),
        frame_population=int(weights.get_column(_POPULATION).sum()),
        z=z,
    )


def stratified_ratio(
    sample: pl.DataFrame,
    weights: pl.DataFrame,
    *,
    numerator: str,
    denominator: str,
    label: str,
    unit: str = UNIT_PROCEDURE,
    strata: Sequence[str] = tuple(STRATUM_KEYS),
    z: float = Z_95,
) -> Estimate:
    """Стратифіковане відношення R̂ = Σ Wₕ·ūₕ / Σ Wₕ·v̄ₕ з лінеаризованою дисперсією залишків uᵢ − R̂·vᵢ."""
    keys = list(strata)
    _require_columns(sample, [*keys, numerator, denominator], "вибірка")
    aggregated = sample.group_by(keys).agg(
        pl.len().alias("n"),
        pl.col(numerator).cast(pl.Int64).sum().alias("num"),
        pl.col(denominator).cast(pl.Int64).sum().alias("den"),
    )
    joined = _join_weights(aggregated, weights, keys)

    populations = [int(value) for value in joined.get_column(_POPULATION).to_list()]
    sizes = [int(value) for value in joined.get_column("n").to_list()]
    top_sums = [int(value) for value in joined.get_column("num").to_list()]
    bottom_sums = [int(value) for value in joined.get_column("den").to_list()]
    covered = sum(populations)

    # Точкова оцінка рахується точною раціональною арифметикою: копійки й обсяги страт цілі.
    top = _weighted_mean(populations, sizes, top_sums, covered)
    bottom = _weighted_mean(populations, sizes, bottom_sums, covered)
    if bottom == 0:
        raise SchemaError(f"{label}: зважений знаменник відношення дорівнює нулю - оцінювати нічого")
    point = float(top / bottom)

    variance = _ratio_variance(sample, keys, numerator, denominator, point, joined, covered, float(bottom))

    domain_sizes = sample.filter(pl.col(denominator) != 0).group_by(keys).agg(pl.len().alias("n_domain"))
    footprint = joined.join(domain_sizes, on=list(keys), how="inner").sort(list(keys))
    footprint_populations = [
        int(total) * int(hits) / int(size)
        for total, hits, size in zip(
            footprint.get_column(_POPULATION).to_list(),
            footprint.get_column("n_domain").to_list(),
            footprint.get_column("n").to_list(),
            strict=True,
        )
    ]
    footprint_sizes = [int(value) for value in footprint.get_column("n_domain").to_list()]

    return _assemble(
        label=label,
        unit=unit,
        point=point,
        variance=variance,
        populations=populations,
        sizes=sizes,
        footprint_populations=footprint_populations,
        footprint_sizes=footprint_sizes,
        informative=sum(footprint_sizes),
        numerator=sum(top_sums),
        denominator=sum(bottom_sums),
        frame_population=int(weights.get_column(_POPULATION).sum()),
        z=z,
    )


def estimate_population(
    *,
    frame: pl.LazyFrame,
    api: pl.DataFrame,
    items: pl.DataFrame,
    segment_map: SegmentMap,
    regimes: Sequence[Regime],
    bands: Sequence[DisclosureBand],
    census: Mapping[str, int],
) -> PopulationReport:
    """Рахує популяційні оцінки вибірки: розподіл типів, сегменти за режимами розкриття, заповненість полів."""
    _require_columns(api, _API_COLUMNS, "api_tenders")
    _require_columns(items, _ITEM_COLUMNS, "api_items")
    api = api.select(_API_COLUMNS)
    items = items.select(_ITEM_COLUMNS)

    assigned = _assign_strata(frame, regimes)
    weights = assigned.group_by(STRATUM_KEYS).len(name=_POPULATION).sort(STRATUM_KEYS).collect()
    sample = _sample_with_strata(assigned, api, items, segment_map, bands)

    design = DesignSummary(
        strata=weights.height,
        frame_population=int(weights.get_column(_POPULATION).sum()),
        covered_population=_covered_population(sample, weights),
        sample_procedures=sample.height,
        sample_items=items.height,
        min_stratum_n=int(sample.group_by(STRATUM_KEYS).len().select(pl.col("len").min()).item()),
        z=Z_95,
    )

    return PopulationReport(
        design=design,
        method_types=_method_type_checks(sample, weights, segment_map, census),
        census_total=sum(census.values()),
        domains=_domain_estimates(sample, weights, _regime_change_years(bands)),
        completeness=_completeness(sample, weights),
        regime_disagreement=sample.filter(pl.col("regime").ne_missing(pl.col("regime_published"))).height,
        outside_reference=int(sample.filter(pl.col("regime").is_null()).height),
    )


def render_markdown(report: PopulationReport) -> str:
    """Рендерить артефакт reports/tables/population_estimates.md."""
    design = report.design
    lines = [
        "# Популяційні оцінки на верифікаційній вибірці",
        "",
        f"- Каркас: {design.frame_population} процедур, {design.strata} страт, "
        f"мінімум {design.min_stratum_n} спостережень на страту",
        f"- Вибірка: {design.sample_procedures} процедур, {design.sample_items} позицій",
        f"- Оцінка: p̂ = Σ Wₕ·pₕ за вагами каркаса; інтервал Вілсона на ефективному обсязі "
        f"n_eff = p̂(1−p̂)/Var(p̂), z = {design.z:.4f}",
        "- Дисперсія лінеаризована, без поправки на скінченність сукупності: інтервал консервативний",
        "- Ефективний обсяг обмежено кількістю інформативних спостережень: у стратах, де у вибірці немає "
        "жодного успіху або жодної невдачі, плагін-оцінка `pₕ(1−pₕ)` вироджується й занижує дисперсію. "
        "Рядки з `deff = 1.00` - саме такі: виграш стратифікації в них не зараховано",
        "",
        "## Розподіл `procurementMethodType` - перехресна перевірка перепису",
        "",
        "Розподіл типів є **переписом** стрічки (ADR-016). Вибіркові частки наведено лише для звірки. "
        f"Перепис охоплює {report.census_total} процедур 2022–2025 років, каркас - {design.frame_population} "
        "завершених процедур у гривні, тому вихід перепису за межі інтервалу означає різницю сукупностей, "
        "а не помилку вибірки.",
        "",
        *_markdown_table(
            ["Тип", "Сегмент", "Оцінка, %", "95 % ДІ, %", "n (типу в вибірці)", "Перепис, %", "Перепис у ДІ"],
            [
                [
                    f"`{check.method_type}`",
                    str(check.segment),
                    f"{check.estimate.point * 100:.3f}",
                    _interval(check.estimate),
                    str(check.estimate.sample_numerator),
                    f"{check.census_share * 100:.3f}",
                    "так" if check.census_in_ci else "ні",
                ]
                for check in report.method_types
            ],
        ),
        "",
        "## Сегменти A / B / C за режимами розкриття",
        "",
        "Сегмент визначено за `procurementMethodType` з первинного джерела. Сегмент `X` "
        "(`complexAsset.arma`) виключено зі знаменника часток A/B/C і показано окремим рядком. "
        f"Режим розкриття резолвиться за `dateCreated` і сумою: у {report.regime_disagreement} процедур "
        "вибірки він відрізняється від режиму за `published_date` каркаса, "
        f"а {report.outside_reference} процедур створено до початку довідника порогів.",
        "",
        *_markdown_table(
            ["Домен", "Режим", "Міра", "Сегмент", "Оцінка, %", "95 % ДІ, %", "n", "n_eff", "deff"],
            [
                [
                    domain.domain,
                    domain.disclosure,
                    measure,
                    estimate.label.rsplit("·", 1)[-1].strip(),
                    f"{estimate.point * 100:.2f}",
                    _interval(estimate),
                    str(estimate.n),
                    f"{estimate.n_eff:.0f}",
                    f"{estimate.design_effect:.2f}",
                ]
                for domain in report.domains
                for measure, group in (
                    ("процедури", domain.by_count),
                    ("кошти", domain.by_value),
                    ("процедури", (domain.share_x,)),
                )
                for estimate in group
            ],
        ),
        "",
        *[f"- **{domain.domain}** - {domain.note}" for domain in report.domains],
        "",
        "## Заповненість полів первинного джерела",
        "",
        "Одиниця спостереження вказана в кожному рядку. Для позицій оцінка кластерна: "
        "кластером є процедура-власник, тому всередині процедури позиції не вважаються незалежними.",
        "",
        *_markdown_table(
            ["Поле", "Одиниця", "Оцінка, %", "95 % ДІ, %", "Спостережень", "Кластерів", "n_eff", "deff"],
            [
                [
                    estimate.label,
                    "позиція" if estimate.unit == UNIT_ITEM else "процедура",
                    f"{estimate.point * 100:.2f}",
                    _interval(estimate),
                    str(estimate.sample_denominator),
                    str(estimate.n),
                    f"{estimate.n_eff:.0f}",
                    f"{estimate.design_effect:.2f}",
                ]
                for estimate in report.completeness
            ],
        ),
        "",
    ]

    return "\n".join(lines)


def _read_reference(path: Path, schema: dict[str, pl.DataType | type[pl.DataType]]) -> pl.DataFrame:
    """Читає довідник із перевіркою заголовка: схема Polars застосовується позиційно."""
    if not path.exists():
        raise SchemaError(f"Довідник не знайдено: {path}")
    try:
        frame = pl.read_csv(path, schema_overrides=schema, infer_schema_length=0).select(list(schema))
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc
    if frame.height == 0:
        raise SchemaError(f"{path.name}: жодного рядка")
    return frame


def _overlaps(row: dict[str, Any], start: date, end: date | None) -> bool:
    """Чи перетинається період рядка довідника з періодом підлогової смуги."""
    row_end: date | None = row["valid_to"]
    after_start = end is None or row["valid_from"] <= end
    before_end = row_end is None or start <= row_end
    return bool(after_start and before_end)


def _reject_partial_cover(rows: Sequence[dict[str, Any]], floor: dict[str, Any], source: str) -> None:
    """Смуга режиму розкриття має незмінну межу: поріг, чинний лише частину періоду, ламає цю модель."""
    start, end = floor["valid_from"], floor["valid_to"]
    partial = [
        row
        for row in rows
        if row["valid_from"] > start or (end is not None and (row["valid_to"] is None or row["valid_to"] < end))
    ]
    if partial:
        raise SchemaError(
            f"{source}: поріг {partial[0]['threshold_uah']} чинний лише частину періоду {start}..{end} - "
            "режим розкриття не зводиться до однієї межі суми"
        )


def _reject_non_mandatory(rows: Sequence[dict[str, Any]], start: date, source: str) -> None:
    """Над підлоговою смугою розкриття завжди обов'язкове; інакше режим залежав би ще й від категорії."""
    other = sorted({str(row["disclosure"]) for row in rows if row["disclosure"] != _MANDATORY})
    if other:
        raise SchemaError(
            f"{source}: на {start} смуги над порогом мають disclosure {other}, очікується лише '{_MANDATORY}'"
        )


def _require_columns(table: pl.DataFrame, columns: Sequence[str], source: str) -> None:
    """Перевіряє наявність обов'язкових колонок."""
    missing = [name for name in columns if name not in table.columns]
    if missing:
        raise SchemaError(f"{source}: бракує колонок {', '.join(missing)}")


def _join_weights(aggregated: pl.DataFrame, weights: pl.DataFrame, keys: Sequence[str]) -> pl.DataFrame:
    """Приєднує обсяги страт до вибіркових підсумків; страта поза каркасом - розірваний ключ, а не нуль."""
    _require_columns(weights, [*keys, _POPULATION], "ваги страт")
    joined = aggregated.join(weights, on=list(keys), how="left").sort(list(keys))
    orphans = joined.filter(pl.col(_POPULATION).is_null())
    if orphans.height:
        shown = orphans.select(keys).head(3).rows()
        raise SchemaError(f"ваги страт: у каркасі немає {orphans.height} страт вибірки, напр. {shown}")
    return joined


def _weighted_mean(populations: Sequence[int], sizes: Sequence[int], sums: Sequence[int], covered: int) -> Fraction:
    """Зважене середнє Σ Wₕ·(Σyₕ/nₕ) у точній раціональній арифметиці."""
    return sum(
        (
            Fraction(population, covered) * Fraction(total, size)
            for population, size, total in zip(populations, sizes, sums, strict=True)
        ),
        Fraction(0),
    )


def _ratio_variance(
    sample: pl.DataFrame,
    keys: Sequence[str],
    numerator: str,
    denominator: str,
    point: float,
    joined: pl.DataFrame,
    covered: int,
    bottom: float,
) -> float:
    """Дисперсія відношення через залишки zᵢ = uᵢ − R̂·vᵢ: двопрохідна вибіркова дисперсія в кожній страті."""
    residual = pl.col(numerator).cast(pl.Float64) - point * pl.col(denominator).cast(pl.Float64)
    spread = (
        sample.with_columns(residual.alias("_residual"))
        .group_by(list(keys))
        .agg(pl.col("_residual").var(ddof=1).alias("_var"))
    )

    merged = joined.join(spread, on=list(keys), how="left")
    total = 0.0
    for row in merged.iter_rows(named=True):
        # Страта з єдиним спостереженням не дає оцінки дисперсії; її внесок нульовий.
        stratum_var = float(row["_var"]) if row["_var"] is not None else 0.0
        weight = int(row[_POPULATION]) / covered
        total += weight * weight * stratum_var / int(row["n"])
    return total / (bottom * bottom)


def _assemble(
    *,
    label: str,
    unit: str,
    point: float,
    variance: float,
    populations: Sequence[int],
    sizes: Sequence[int],
    informative: int,
    numerator: int,
    denominator: int,
    frame_population: int,
    z: float,
    footprint_populations: Sequence[float] | None = None,
    footprint_sizes: Sequence[int] | None = None,
) -> Estimate:
    """Збирає оцінку: ефективний обсяг, інтервал Вілсона й параметри дизайну."""
    # Футпринт за замовчуванням = всі страти вибірки; для доменної оцінки він вужчий (задається викликом).
    fp_populations = (
        list(footprint_populations) if footprint_populations is not None else [float(v) for v in populations]
    )
    fp_sizes = list(footprint_sizes) if footprint_sizes is not None else list(sizes)
    covered = sum(fp_populations)
    # Ваговий (кішівський) ефективний обсяг: за нерівністю Коші-Буняковського ніколи не перевищує n спостережень.
    design_n = 1.0 / sum(
        (population / covered) ** 2 / size for population, size in zip(fp_populations, fp_sizes, strict=True)
    )

    if variance <= 0.0:
        unbounded, source = design_n, VARIANCE_DESIGN
    else:
        unbounded = point * (1.0 - point) / variance
        # Плагін-оцінка pₕ(1−pₕ) вироджується без жодного успіху або невдачі в страті й занижує дисперсію.
        source = VARIANCE_LINEARIZED if unbounded <= informative * (1.0 + _CAP_TOLERANCE) else VARIANCE_CAPPED
    n_eff = min(unbounded, float(informative))
    low, high = wilson_interval(point * n_eff, n_eff, z)
    return Estimate(
        label=label,
        unit=unit,
        point=point,
        ci_low=low,
        ci_high=high,
        n=informative,
        sample_numerator=numerator,
        sample_denominator=denominator,
        n_eff=n_eff,
        n_eff_unbounded=unbounded,
        design_effect=informative / n_eff,
        strata=len(fp_populations),
        min_stratum_n=min(fp_sizes),
        population=int(round(covered)),
        frame_population=frame_population,
        variance=source,
    )


def _assign_strata(frame: pl.LazyFrame, regimes: Sequence[Regime]) -> pl.LazyFrame:
    """Приписує рядкам каркаса ключі страти тим самим правилом, що й план вибірки (bronze, копійки цілі)."""
    missing = [name for name in _FRAME_COLUMNS if name not in frame.collect_schema().names()]
    if missing:
        raise SchemaError(f"каркас: бракує колонок {', '.join(missing)}")
    return (
        frame.select(_FRAME_COLUMNS)
        .filter(pl.col("currency") == _FRAME_CURRENCY)
        .with_columns(
            pl.col("tender_value").alias("value_kop"), pl.col("published_date").dt.date().alias("published_day")
        )
        .filter(pl.col("value_kop").is_not_null() & (pl.col("value_kop") > 0))
        .with_columns(price_bin_columns(regimes))
        .filter(pl.col("price_bin").is_not_null())
        .select("id", "published_day", "value_kop", *STRATUM_KEYS)
    )


def _sample_with_strata(
    assigned: pl.LazyFrame,
    api: pl.DataFrame,
    items: pl.DataFrame,
    segment_map: SegmentMap,
    bands: Sequence[DisclosureBand],
) -> pl.DataFrame:
    """Готує вибірку: страта з каркаса, сегмент за типом, режим розкриття й підсумки позицій."""
    sample = api.lazy().join(assigned, on="id", how="left").collect()
    orphans = sample.filter(pl.col("price_bin").is_null())
    if orphans.height:
        raise SchemaError(f"вибірка: {orphans.height} процедур немає в каркасі - ваги для них невизначені")

    types = sorted({str(value) for value in sample.get_column("procurement_method_type").to_list()})
    segment_map.classify_all(types)
    mapping = {key: str(value) for key, value in segment_map.mapping.items()}

    unknown_items = items.join(sample.select("id"), on="id", how="anti")
    if unknown_items.height:
        raise SchemaError(f"позиції: {unknown_items.height} рядків посилаються на процедури поза вибіркою")

    per_tender = items.group_by("id").agg(
        pl.len().alias("items_total"),
        pl.col("quantity").is_not_null().sum().alias("items_quantity"),
        pl.col("unit_code").is_not_null().sum().alias("items_unit_code"),
        pl.col("unit_value_amount_kop").is_not_null().sum().alias("items_unit_value"),
    )

    counters = ("items_total", "items_quantity", "items_unit_code", "items_unit_value")
    return (
        sample.with_columns(
            pl.col("procurement_method_type").replace_strict(mapping, return_dtype=pl.String).alias("segment"),
            pl.col("date_created").dt.date().alias("created_day"),
        )
        .with_columns(
            _regime_column(bands, "created_day", "value_amount_kop").alias("regime"),
            _regime_column(bands, "published_day", "value_kop").alias("regime_published"),
            _above_threshold_column(bands, "created_day", "value_amount_kop").alias("mandatory_comparable"),
            pl.col("created_day").dt.year().alias("created_year"),
            pl.col("cause_code").is_not_null().alias("has_cause"),
        )
        .join(per_tender, on="id", how="left")
        .with_columns(pl.col(column).fill_null(0).cast(pl.Int64) for column in counters)
    )


def _regime_change_years(bands: Sequence[DisclosureBand]) -> frozenset[int]:
    """Роки, які перетинає зміна режиму розкриття: усередині них діяли різні правила, тож рік не порівнюваний."""
    changes: set[date] = set()
    for band in bands:
        changes.add(band.start)
        if band.end is not None:
            changes.add(band.end + timedelta(days=1))
    # Зміна рівно на 1 січня не розриває календарний рік; будь-яка інша дата всередині року - розриває.
    return frozenset(day.year for day in changes if (day.month, day.day) != (1, 1))


def _above_threshold_column(bands: Sequence[DisclosureBand], day: str, value: str) -> pl.Expr:
    """Чи лежить процедура над порогом смуги - у зоні, де оприлюднення обов'язкове в усіх періодах."""
    result: pl.Expr = pl.lit(value=False)
    for band in bands:
        if band.limit_kop is None:
            continue
        inside = pl.col(day) >= pl.lit(band.start)
        if band.end is not None:
            inside = inside & (pl.col(day) <= pl.lit(band.end))
        result = pl.when(inside & (pl.col(value) >= band.limit_kop)).then(pl.lit(value=True)).otherwise(result)
    return result


def _regime_column(bands: Sequence[DisclosureBand], day: str, value: str) -> pl.Expr:
    """Режим розкриття смуги, у яку потрапляє процедура: смуга задається датою і сумою."""
    result = pl.lit(None, dtype=pl.String)
    for band in bands:
        inside = pl.col(day) >= pl.lit(band.start)
        if band.end is not None:
            inside = inside & (pl.col(day) <= pl.lit(band.end))
        if band.limit_kop is None:
            result = pl.when(inside).then(pl.lit(band.below)).otherwise(result)
            continue
        result = pl.when(inside & (pl.col(value) < band.limit_kop)).then(pl.lit(band.below)).otherwise(result)
        result = pl.when(inside & (pl.col(value) >= band.limit_kop)).then(pl.lit(_MANDATORY)).otherwise(result)
    return result


def _covered_population(sample: pl.DataFrame, weights: pl.DataFrame) -> int:
    """Обсяг тієї частини каркаса, страти якої представлені у вибірці."""
    present = sample.select(STRATUM_KEYS).unique()
    return int(weights.join(present, on=STRATUM_KEYS, how="semi").get_column(_POPULATION).sum())


def _method_type_checks(
    sample: pl.DataFrame, weights: pl.DataFrame, segment_map: SegmentMap, census: Mapping[str, int]
) -> tuple[MethodTypeCheck, ...]:
    """Вибіркова частка кожного типу процедури поряд із часткою з перепису."""
    census_total = sum(census.values())
    types = sorted({str(value) for value in sample.get_column("procurement_method_type").to_list()})
    checks: list[MethodTypeCheck] = []
    for method_type in types:
        marked = sample.with_columns((pl.col("procurement_method_type") == method_type).alias("_hit"))
        estimate = stratified_proportion(marked, weights, success="_hit", label=method_type, unit=UNIT_PROCEDURE)
        count = int(census.get(method_type, 0))
        share = count / census_total if census_total else 0.0
        checks.append(
            MethodTypeCheck(
                method_type=method_type,
                segment=segment_map.of(method_type),
                estimate=estimate,
                census_count=count,
                census_share=share,
                census_in_ci=bool(census_total) and estimate.ci_low <= share <= estimate.ci_high,
            )
        )
    return tuple(sorted(checks, key=lambda check: -check.estimate.point))


def _domain_estimates(
    sample: pl.DataFrame, weights: pl.DataFrame, mixed_years: frozenset[int]
) -> tuple[DomainEstimates, ...]:
    """Оцінки сегментів по доменах режиму розкриття; домени без спостережень пропускаються."""
    domains: list[tuple[str, str, bool, pl.Expr]] = [
        (_ALL_PERIODS, _MIXED, False, pl.col("regime").is_not_null()),
        (_MANDATORY, _MANDATORY, True, pl.col("mandatory_comparable")),
        (_VOLUNTARY, _VOLUNTARY, False, pl.col("regime") == _VOLUNTARY),
        (_DEFERRED, _DEFERRED, False, pl.col("regime") == _DEFERRED),
    ]

    years = sorted({int(value) for value in sample.get_column("created_year").drop_nulls().to_list()})
    for year in years:
        domains.append(
            (
                f"{_MANDATORY}_{year}",
                _MANDATORY,
                year not in mixed_years,
                pl.col("mandatory_comparable") & (pl.col("created_year") == year),
            )
        )

    result: list[DomainEstimates] = []
    for name, disclosure, comparable, condition in domains:
        marked = sample.with_columns(
            condition.fill_null(False).alias("_domain"),
            (condition.fill_null(False) & (pl.col("segment") != _SEGMENT_X)).alias("_base"),
        )
        rows = int(marked.get_column("_domain").sum())
        if rows == 0 or int(marked.get_column("_base").sum()) == 0:
            continue
        result.append(
            DomainEstimates(
                domain=name,
                disclosure=disclosure,
                comparable_over_time=comparable,
                note=_DOMAIN_NOTES.get(name, _year_note(name, comparable)),
                sample_procedures=rows,
                by_count=tuple(_segment_share(marked, weights, name, segment, _MEASURE_COUNT) for segment in _ANALYSED),
                by_value=tuple(_segment_share(marked, weights, name, segment, _MEASURE_VALUE) for segment in _ANALYSED),
                share_x=_out_of_scope_share(marked, weights, name),
            )
        )
    return tuple(result)


def _year_note(domain: str, comparable: bool) -> str:
    """Підпис річного зрізу домену над порогом."""
    year = domain.rsplit("_", 1)[-1]
    if comparable:
        return f"Зона над порогом, {year} рік за `dateCreated`; порівнюваний із сусідніми роками."
    return (
        f"Зона над порогом, {year} рік за `dateCreated`. Усередині року діяли три різні режими "
        "(Закон 922 до 27.02, постанова 169 до 18.10, Особливості з 19.10), тому рік не порівнюваний."
    )


def _segment_share(
    marked: pl.DataFrame, weights: pl.DataFrame, domain: str, segment: Segment, measure: str
) -> Estimate:
    """Частка сегмента в домені: за кількістю процедур або за коштами; знаменник не містить сегмента X."""
    hit = pl.col("_base") & (pl.col("segment") == str(segment))
    if measure == _MEASURE_COUNT:
        top, bottom = hit.cast(pl.Int64), pl.col("_base").cast(pl.Int64)
    else:
        amount = pl.col("value_amount_kop")
        top = pl.when(hit).then(amount).otherwise(0)
        bottom = pl.when(pl.col("_base")).then(amount).otherwise(0)
    label = f"{domain} · {'кошти' if measure == _MEASURE_VALUE else 'процедури'} · {segment}"
    return stratified_ratio(
        marked.with_columns(top.alias("_top"), bottom.alias("_bottom")),
        weights,
        numerator="_top",
        denominator="_bottom",
        label=label,
        unit=UNIT_VALUE if measure == _MEASURE_VALUE else UNIT_PROCEDURE,
    )


def _out_of_scope_share(marked: pl.DataFrame, weights: pl.DataFrame, domain: str) -> Estimate:
    """Частка процедур поза класифікацією (сегмент X) від усього домену - показник, а не знаменник."""
    top = (pl.col("_domain") & (pl.col("segment") == _SEGMENT_X)).cast(pl.Int64)
    return stratified_ratio(
        marked.with_columns(top.alias("_top"), pl.col("_domain").cast(pl.Int64).alias("_bottom")),
        weights,
        numerator="_top",
        denominator="_bottom",
        label=f"{domain} · процедури · {Segment.X}",
        unit=UNIT_PROCEDURE,
    )


def _completeness(sample: pl.DataFrame, weights: pl.DataFrame) -> tuple[Estimate, ...]:
    """Заповненість полів первинного джерела: позиції з кластерною поправкою, підстава - на рівні процедури."""
    item_fields = (
        ("items[].quantity", "items_quantity"),
        ("items[].unit.code", "items_unit_code"),
        ("items[].unit.value.amount", "items_unit_value"),
    )
    estimates = [
        stratified_ratio(sample, weights, numerator=column, denominator="items_total", label=label, unit=UNIT_ITEM)
        for label, column in item_fields
    ]
    estimates.append(
        stratified_proportion(sample, weights, success="has_cause", label="causeDetails", unit=UNIT_PROCEDURE)
    )
    return tuple(estimates)


def _table_row(group: str, estimate: Estimate, extra: str) -> dict[str, Any]:
    """Рядок зведеної таблиці оцінок для експорту."""
    return {
        "group": group,
        "label": estimate.label,
        "context": extra,
        "unit": estimate.unit,
        "point_pct": round(estimate.point * 100, 4),
        "ci_low_pct": round(estimate.ci_low * 100, 4),
        "ci_high_pct": round(estimate.ci_high * 100, 4),
        "n": estimate.n,
        "n_eff": round(estimate.n_eff, 2),
        "n_eff_unbounded": round(estimate.n_eff_unbounded, 2),
        "design_effect": round(estimate.design_effect, 4),
        "variance": estimate.variance,
        "strata": estimate.strata,
        "population": estimate.population,
    }


def _interval(estimate: Estimate) -> str:
    """Підпис довірчого інтервалу у відсотках."""
    return f"{estimate.ci_low * 100:.3f} – {estimate.ci_high * 100:.3f}"


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Формує рядки Markdown-таблиці із заголовком, роздільником і рядками даних."""
    return [
        f"| {' | '.join(headers)} |",
        f"| {' | '.join(['---'] * len(headers))} |",
        *(f"| {' | '.join(row)} |" for row in rows),
    ]
