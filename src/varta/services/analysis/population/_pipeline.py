from collections.abc import Mapping, Sequence
from datetime import date, timedelta

import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.segments import Segment, SegmentMap
from varta.services.analysis._schema import require_columns as _require_columns
from varta.services.analysis.population._estimators import stratified_proportion, stratified_ratio
from varta.services.analysis.population._types import (
    _ALL_PERIODS,
    _API_COLUMNS,
    _DEFERRED,
    _DOMAIN_NOTES,
    _FRAME_COLUMNS,
    _FRAME_CURRENCY,
    _ITEM_COLUMNS,
    _MANDATORY,
    _MEASURE_COUNT,
    _MEASURE_VALUE,
    _MIXED,
    _POPULATION,
    _VOLUNTARY,
    UNIT_ITEM,
    UNIT_PROCEDURE,
    UNIT_VALUE,
    DesignSummary,
    DisclosureBand,
    DomainEstimates,
    Estimate,
    MethodTypeCheck,
    PopulationReport,
)
from varta.services.analysis.verification import Z_95
from varta.services.prozorro.sampling import STRATUM_KEYS, Regime, price_bin_columns

_ANALYSED: tuple[Segment, ...] = (Segment.A, Segment.B, Segment.C)
_SEGMENT_X: str = str(Segment.X)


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
    """Обчислює сукупні популяційні оцінки, розподіл сегментів та якість заповнення полів."""
    _require_columns(api, _API_COLUMNS, "api_tenders")
    _require_columns(items, _ITEM_COLUMNS, "api_items")
    api_clean = api.select(_API_COLUMNS)
    items_clean = items.select(_ITEM_COLUMNS)

    assigned = _assign_strata(frame, regimes)
    weights = assigned.group_by(STRATUM_KEYS).len(name=_POPULATION).sort(STRATUM_KEYS).collect()
    sample = _sample_with_strata(assigned, api_clean, items_clean, segment_map, bands)

    min_n = int(sample.group_by(STRATUM_KEYS).len().select(pl.col("len").min()).item())
    design = DesignSummary(
        strata=weights.height,
        frame_population=int(weights.get_column(_POPULATION).sum()),
        covered_population=_covered_population(sample, weights),
        sample_procedures=sample.height,
        sample_items=items_clean.height,
        min_stratum_n=min_n,
        z=Z_95,
    )

    regime_disagreements = sample.filter(pl.col("regime").ne_missing(pl.col("regime_published"))).height
    outside_ref = int(sample.filter(pl.col("regime").is_null()).height)

    return PopulationReport(
        design=design,
        method_types=_method_type_checks(sample, weights, segment_map, census),
        census_total=sum(census.values()),
        domains=_domain_estimates(sample, weights, _regime_change_years(bands)),
        completeness=_completeness(sample, weights),
        regime_disagreement=regime_disagreements,
        outside_reference=outside_ref,
    )


def _assign_strata(frame: pl.LazyFrame, regimes: Sequence[Regime]) -> pl.LazyFrame:
    """Призначає ключі стратифікації рядкам генеральної сукупності на основі правил відбору."""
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


def _aggregate_items_per_tender(items: pl.DataFrame) -> pl.DataFrame:
    """Агрегує лічильники заповненості обов'язкових полів позицій у розрізі тендерів."""
    return items.group_by("id").agg(
        pl.len().alias("items_total"),
        pl.col("quantity").is_not_null().sum().alias("items_quantity"),
        pl.col("unit_code").is_not_null().sum().alias("items_unit_code"),
        pl.col("unit_value_amount_kop").is_not_null().sum().alias("items_unit_value"),
    )


def _sample_with_strata(
    assigned: pl.LazyFrame,
    api: pl.DataFrame,
    items: pl.DataFrame,
    segment_map: SegmentMap,
    bands: Sequence[DisclosureBand],
) -> pl.DataFrame:
    """Формує вибірковий датасет із визначеними стратами, сегментами та ознаками розкриття."""
    sample = api.lazy().join(assigned, on="id", how="left").collect()
    orphans = sample.filter(pl.col("price_bin").is_null())
    if orphans.height:
        raise SchemaError(f"вибірка: {orphans.height} процедур немає в каркасі - ваги для них невизначені")

    types = sorted({str(v) for v in sample.get_column("procurement_method_type").to_list()})
    segment_map.classify_all(types)
    mapping = {key: str(value) for key, value in segment_map.mapping.items()}

    unknown_items = items.join(sample.select("id"), on="id", how="anti")
    if unknown_items.height:
        raise SchemaError(f"позиції: {unknown_items.height} рядків посилаються на процедури поза вибіркою")

    per_tender = _aggregate_items_per_tender(items)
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
    """Визначає календарні роки, в середині яких відбувалася зміна режиму розкриття."""
    changes: set[date] = set()
    for band in bands:
        changes.add(band.start)
        if band.end is not None:
            changes.add(band.end + timedelta(days=1))
    return frozenset(day.year for day in changes if (day.month, day.day) != (1, 1))


def _above_threshold_column(bands: Sequence[DisclosureBand], day: str, value: str) -> pl.Expr:
    """Генерує вираз перевірки потрапляння процедури в зону безумовно обов'язкового розкриття."""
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
    """Генерує вираз обчислення типу режиму розкриття для кожної процедури."""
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
    """Обчислює сумарний генеральний обсяг представлених у вибірці страт."""
    present = sample.select(STRATUM_KEYS).unique()
    return int(weights.join(present, on=STRATUM_KEYS, how="semi").get_column(_POPULATION).sum())


def _method_type_checks(
    sample: pl.DataFrame, weights: pl.DataFrame, segment_map: SegmentMap, census: Mapping[str, int]
) -> tuple[MethodTypeCheck, ...]:
    """Звіряє зважені вибіркові частки типів процедур із контрольними даними суцільного перепису."""
    census_total = sum(census.values())
    types = sorted({str(v) for v in sample.get_column("procurement_method_type").to_list()})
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


def _build_domain_definitions(
    sample: pl.DataFrame, mixed_years: frozenset[int]
) -> list[tuple[str, str, bool, pl.Expr]]:
    """Формує перелік специфікацій аналітичних доменів розкриття інформації."""
    domains: list[tuple[str, str, bool, pl.Expr]] = [
        (_ALL_PERIODS, _MIXED, False, pl.col("regime").is_not_null()),
        (_MANDATORY, _MANDATORY, True, pl.col("mandatory_comparable")),
        (_VOLUNTARY, _VOLUNTARY, False, pl.col("regime") == _VOLUNTARY),
        (_DEFERRED, _DEFERRED, False, pl.col("regime") == _DEFERRED),
    ]

    years = sorted({int(v) for v in sample.get_column("created_year").drop_nulls().to_list()})
    for year in years:
        domains.append(
            (
                f"{_MANDATORY}_{year}",
                _MANDATORY,
                year not in mixed_years,
                pl.col("mandatory_comparable") & (pl.col("created_year") == year),
            )
        )
    return domains


def _domain_estimates(
    sample: pl.DataFrame, weights: pl.DataFrame, mixed_years: frozenset[int]
) -> tuple[DomainEstimates, ...]:
    """Обчислює стратифіковані оцінки часток сегментів за всіма визначеними доменами."""
    domains = _build_domain_definitions(sample, mixed_years)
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
    """Формує текстову примітку щодо порівнюваності річного зрізу зони обов'язкового розкриття."""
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
    """Оцінює частку сегмента в межах домену за кількістю процедур або за вартістю."""
    hit = pl.col("_base") & (pl.col("segment") == str(segment))
    if measure == _MEASURE_COUNT:
        top, bottom = hit.cast(pl.Int64), pl.col("_base").cast(pl.Int64)
    else:
        amount = pl.col("value_amount_kop")
        top = pl.when(hit).then(amount).otherwise(0)
        bottom = pl.when(pl.col("_base")).then(amount).otherwise(0)

    measure_name = "кошти" if measure == _MEASURE_VALUE else "процедури"
    label = f"{domain} · {measure_name} · {segment}"

    return stratified_ratio(
        marked.with_columns(top.alias("_top"), bottom.alias("_bottom")),
        weights,
        numerator="_top",
        denominator="_bottom",
        label=label,
        unit=UNIT_VALUE if measure == _MEASURE_VALUE else UNIT_PROCEDURE,
    )


def _out_of_scope_share(marked: pl.DataFrame, weights: pl.DataFrame, domain: str) -> Estimate:
    """Оцінює частку процедур сегмента X від загального обсягу домену."""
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
    """Обчислює стратифіковані показники повноти заповнення позицій та підстав процедур."""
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
