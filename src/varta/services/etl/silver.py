import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import duckdb
import polars as pl
from pydantic import SecretStr

from varta.core.crypto import hash_code as _hash_code
from varta.core.diagnostics import MemorySampler
from varta.core.error_text import brief_exception_or_type as _brief
from varta.core.exceptions import IngestError, SchemaError
from varta.core.sql_utils import as_literal as _as_literal
from varta.domain.identifiers import IdentifierClassifier, IdentifierForm
from varta.domain.segments import SegmentMap
from varta.domain.thresholds import TIER0_AMBIGUOUS_WINDOW, ThresholdResolver
from varta.services.etl.external import (
    load_cpv_category_map,
    load_edrpou_validation_rows,
    load_segment_map,
    load_threshold_rows,
)

_UAH: Final = "UAH"
_CATEGORIES: Final[tuple[str, ...]] = ("goods", "services", "works")
_OPEN_TENDER: Final = "open_tender"
_STAGE_NAME: Final = "_stage_tenders.parquet"

_STAGE_ERRORS: Final[tuple[type[Exception], ...]] = (pl.exceptions.PolarsError, duckdb.Error)
_PERSON_FORMS: Final[frozenset[IdentifierForm]] = frozenset({IdentifierForm.NATURAL_PERSON, IdentifierForm.PASSPORT})

_SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "cpv2",
    "cpv4",
    "cpv5",
    "segment",
    "enriched",
    "regime_date",
    "category_raw",
    "category",
    "procurement_method_type",
    "procuring_entity_region",
    "procuring_entity_kind",
    "procuring_entity_scheme",
    "value_source",
    "n_lots",
    "value_vat_included",
    "tender_value_kop",
    "award_value_kop",
    "value_amount_kop",
    "contract_amount_net_kop",
    "value_net_kop",
    "value_net_source",
    "currency",
    "year",
    "published_date",
    "contract_date_signed",
    "supplier_region",
    "buyer_id",
    "procuring_entity_id",
    "supplier_id",
    "supplier_ids",
    "supplier_is_natural_person",
    "cause_code",
    "cause_scheme",
    "cause_title",
    "threshold_applied_kop",
    "is_above_salient_threshold",
    "is_above_category_threshold",
    "threshold_applicable",
    "threshold_ambiguous",
    "disclosure",
)


@dataclass(slots=True, frozen=True)
class SilverReport:
    """Зберігає результати трансформації, агрегати покриття порогів та метрики ресурсів шару silver."""

    total_rows: int
    bronze_rows: int
    active_award_rows: int
    contract_date_signed_share: float
    supplier_region_share: float
    rows_by_segment: dict[str, int]
    value_by_segment: dict[str, int]
    x_rows: int
    enriched_rows: int
    enriched_share: float
    expected_enriched_rows: int
    non_uah_rows: int
    rows_without_method_type: int
    threshold_salient_coverage: float
    threshold_resolve_coverage: float
    ambiguous_window_rows: int
    value_net_null_share: float
    duration_s: float
    peak_memory_bytes: int

    def as_metrics(self) -> dict[str, Any]:
        """Формує словник розрахованих метрик для серіалізації у звіт."""
        return {
            "total_rows": self.total_rows,
            "bronze_rows": self.bronze_rows,
            "active_award_rows": self.active_award_rows,
            "contract_date_signed_share": self.contract_date_signed_share,
            "supplier_region_share": self.supplier_region_share,
            "rows_by_segment": self.rows_by_segment,
            "value_by_segment": self.value_by_segment,
            "value_by_segment_currency": _UAH,
            "x_rows": self.x_rows,
            "enriched_rows": self.enriched_rows,
            "enriched_share": self.enriched_share,
            "expected_enriched_rows": self.expected_enriched_rows,
            "non_uah_rows": self.non_uah_rows,
            "rows_without_method_type": self.rows_without_method_type,
            "threshold_salient_coverage": self.threshold_salient_coverage,
            "threshold_resolve_coverage": self.threshold_resolve_coverage,
            "ambiguous_window_rows": self.ambiguous_window_rows,
            "value_net_null_share": self.value_net_null_share,
            "duration_s": self.duration_s,
            "peak_memory_bytes": self.peak_memory_bytes,
            "peak_memory_mb": self.peak_memory_bytes / 1024 / 1024,
        }


def expected_enriched_count(bronze_path: Path, api_tenders_path: Path) -> int:
    """Обчислює кількість унікальних ідентифікаторів плану, наявних у шарі bronze."""
    if api_tenders_path.exists() and bronze_path.exists():
        return int(
            pl.scan_parquet(bronze_path)
            .select("id")
            .join(pl.scan_parquet(api_tenders_path).select("id").unique(), on="id", how="semi")
            .select(pl.len())
            .collect()
            .item()
        )
    return 0


def build_silver(
    bronze_path: Path,
    census_path: Path,
    api_tenders_path: Path,
    external_dir: Path,
    out_path: Path,
    sql_path: Path,
    *,
    expected_enriched: int,
    pii_hash_pepper: SecretStr,
) -> SilverReport:
    """Трансформує та очищує дані шару bronze зі збагаченням за категоріями, сегментами та порогами."""
    inputs = {"bronze": bronze_path, "census": census_path, "api_tenders": api_tenders_path, "sql": sql_path}
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"Silver: не знайдено вхідних файлів: {', '.join(missing)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_path = out_path.parent / _STAGE_NAME
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")

    resolver = ThresholdResolver(load_threshold_rows(external_dir / "thresholds.csv"))
    segment_map = load_segment_map(external_dir / "procurement_segments.csv")
    cpv_map = load_cpv_category_map(external_dir / "cpv_category_map.csv")
    classifier = IdentifierClassifier(load_edrpou_validation_rows(external_dir / "edrpou_validation.csv"))

    sampler = MemorySampler("silver-mem-sampler")
    started = time.perf_counter()
    sampler.start()
    try:
        _run_stage_sql(sql_path, bronze_path, census_path, api_tenders_path, stage_path)

        bronze_rows = int(pl.scan_parquet(bronze_path).select(pl.len()).collect().item())
        stage_rows = int(pl.scan_parquet(stage_path).select(pl.len()).collect().item())
        if stage_rows != bronze_rows:
            raise SchemaError(
                f"Silver: {stage_rows} рядків проти {bronze_rows} у bronze - LEFT join розмножив рядки "
                "(дублікати id у переписі або збагаченні)"
            )

        lf = pl.scan_parquet(stage_path)
        lf = _with_segment(lf, segment_map)
        lf = _with_category(lf, cpv_map)
        lookup, ladder_values = _threshold_lookup(lf, resolver)
        lf = _with_thresholds(lf, lookup, ladder_values)
        lf = _with_value_net(lf)
        lf = _with_pii(lf, classifier, pii_hash_pepper.get_secret_value())
        lf.select(_SILVER_COLUMNS).sink_parquet(tmp_path, compression="zstd")

        duration_s = time.perf_counter() - started
        report = _build_report(tmp_path, bronze_rows, expected_enriched, duration_s, sampler.peak)
        tmp_path.replace(out_path)
        return report
    except _STAGE_ERRORS as exc:
        raise SchemaError(f"Silver: не вдалося побудувати шар ({_brief(exc)})") from exc
    finally:
        sampler.stop()
        stage_path.unlink(missing_ok=True)
        tmp_path.unlink(missing_ok=True)


def _run_stage_sql(sql_path: Path, bronze: Path, census: Path, api: Path, stage: Path) -> None:
    """Виконує stage-трансформацію в пам'яті DuckDB зі збереженням у проміжний Parquet."""
    template = sql_path.read_text(encoding="utf-8")
    sql = (
        template.replace("__BRONZE__", _as_literal(bronze))
        .replace("__CENSUS__", _as_literal(census))
        .replace("__API__", _as_literal(api))
        .replace("__STAGE__", _as_literal(stage))
    )
    connection = duckdb.connect()
    try:
        connection.execute(sql)
    finally:
        connection.close()


def _with_segment(lf: pl.LazyFrame, segment_map: SegmentMap) -> pl.LazyFrame:
    """Приєднує сегмент за типом процедури закупівлі з перевіркою допустимості типу."""
    types = [
        val
        for val in lf.select("procurement_method_type")
        .unique()
        .collect()
        .get_column("procurement_method_type")
        .to_list()
        if val is not None
    ]
    segments = segment_map.classify_all(types)
    lookup = pl.DataFrame(
        {"procurement_method_type": types, "segment": [str(item) for item in segments]},
        schema={"procurement_method_type": pl.String, "segment": pl.String},
    )
    return lf.join(lookup.lazy(), on="procurement_method_type", how="left")


def _with_category(lf: pl.LazyFrame, cpv_map: dict[str, str]) -> pl.LazyFrame:
    """Визначає цільову категорію предмета закупівлі із сирого значення або за кодом CPV."""
    derived = pl.col("cpv2").replace_strict(cpv_map, default=None, return_dtype=pl.String)
    combined = pl.coalesce(pl.col("category_raw"), derived)
    return lf.with_columns(pl.when(combined.is_in(_CATEGORIES)).then(combined).otherwise(None).alias("category"))


def _threshold_lookup(lf: pl.LazyFrame, resolver: ThresholdResolver) -> tuple[pl.DataFrame, list[int]]:
    """Будує таблицю відображення пар дати режиму та категорії на сходинки вартісних порогів."""
    pairs = (
        lf.filter((pl.col("currency") == _UAH) & pl.col("regime_date").is_not_null())
        .select("regime_date", "category")
        .unique()
        .collect()
    )
    raw: list[tuple[date, str | None, tuple[int, ...], dict[int, str] | None]] = []
    ladder: set[int] = set()
    for record in pairs.iter_rows(named=True):
        day: date = record["regime_date"]
        category: str | None = record["category"]
        salient = resolver.salient_thresholds(day)
        bands = _category_bands(resolver, day, category, salient)
        if bands is not None:
            ladder.update(bands)
        raw.append((day, category, salient, bands))
    ladder_values = sorted(ladder)

    rows = [
        {
            "regime_date": day,
            "category": category,
            "min_salient_kop": min(salient) if salient else None,
            "open_tender_kop": _open_tender_kop(resolver, day, category, salient),
            "salient_ok": bool(salient),
            "cat_ladder": sorted(bands) if bands is not None else None,
            "disclosure_global": [bands.get(value) for value in ladder_values] if bands is not None else None,
        }
        for day, category, salient, bands in raw
    ]
    lookup = pl.DataFrame(
        rows,
        schema={
            "regime_date": pl.Date,
            "category": pl.String,
            "min_salient_kop": pl.Int64,
            "open_tender_kop": pl.Int64,
            "salient_ok": pl.Boolean,
            "cat_ladder": pl.List(pl.Int64),
            "disclosure_global": pl.List(pl.String),
        },
    )
    return lookup, ladder_values


def _category_bands(
    resolver: ThresholdResolver, day: date, category: str | None, salient: tuple[int, ...]
) -> dict[int, str] | None:
    """Визначає режими розкриття для категорійних порогів на вказану дату."""
    if category is None:
        return None
    bands: dict[int, str] = {}
    for amount in (0, *salient):
        band = resolver.resolve(day, category, amount)
        if band is not None:
            bands[band.amount_kop] = band.disclosure
    return bands


def _open_tender_kop(
    resolver: ThresholdResolver, day: date, category: str | None, salient: tuple[int, ...]
) -> int | None:
    """Знаходить мінімальний поріг обов'язкових відкритих торгів для категорії на дату."""
    if category is None:
        return None
    for amount in salient:
        band = resolver.resolve(day, category, amount)
        if band is not None and band.obligation == _OPEN_TENDER:
            return amount
    return None


def _with_thresholds(lf: pl.LazyFrame, lookup: pl.DataFrame, ladder_values: list[int]) -> pl.LazyFrame:
    """Додає колонки застосовних вартісних порогів, статусів перевищення та режимів розкриття."""
    joined = lf.join(lookup.lazy(), on=["regime_date", "category"], how="left", nulls_equal=True).with_columns(
        pl.col("salient_ok").fill_null(value=False)
    )

    ambiguous = pl.col("regime_date").is_between(*TIER0_AMBIGUOUS_WINDOW)
    salient_applicable = (pl.col("currency") == _UAH) & ~ambiguous & pl.col("salient_ok")
    category_applicable = (
        salient_applicable
        & pl.col("category").is_not_null()
        & pl.col("tender_value_kop").is_not_null()
        & (pl.col("tender_value_kop") >= 0)
        & (pl.col("cat_ladder").list.len() > 0).fill_null(value=False)
    )

    applied: pl.Expr = pl.lit(None, dtype=pl.Int64)
    disclosure: pl.Expr = pl.lit(None, dtype=pl.String)
    for index, value in enumerate(ladder_values):
        hit = (pl.col("tender_value_kop") >= value) & pl.col("cat_ladder").list.contains(value)
        applied = pl.when(hit).then(pl.lit(value, dtype=pl.Int64)).otherwise(applied)
        disclosure = (
            pl.when(hit).then(pl.col("disclosure_global").list.get(index, null_on_oob=True)).otherwise(disclosure)
        )

    joined = joined.with_columns(
        ambiguous.alias("threshold_ambiguous"), category_applicable.alias("threshold_applicable")
    )
    return joined.with_columns(
        pl.when(pl.col("threshold_applicable"))
        .then(applied)
        .otherwise(pl.lit(None, dtype=pl.Int64))
        .alias("threshold_applied_kop"),
        pl.when(pl.col("threshold_applicable"))
        .then(disclosure)
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("disclosure"),
        pl.when(salient_applicable)
        .then(pl.col("tender_value_kop") >= pl.col("min_salient_kop"))
        .otherwise(pl.lit(None, dtype=pl.Boolean))
        .alias("is_above_salient_threshold"),
        pl.when(pl.col("threshold_applicable") & pl.col("open_tender_kop").is_not_null())
        .then(pl.col("tender_value_kop") >= pl.col("open_tender_kop"))
        .otherwise(pl.lit(None, dtype=pl.Boolean))
        .alias("is_above_category_threshold"),
    )


def _with_value_net(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Обчислює суму закупівлі без ПДВ та фіксує джерело походження розрахунку."""
    gross = pl.coalesce(pl.col("value_amount_kop"), pl.col("tender_value_kop"))
    return lf.with_columns(
        pl.when(pl.col("contract_amount_net_kop").is_not_null())
        .then(pl.col("contract_amount_net_kop"))
        .when(~pl.col("value_vat_included"))
        .then(gross)
        .otherwise(pl.lit(None, dtype=pl.Int64))
        .cast(pl.Int64)
        .alias("value_net_kop"),
        pl.when(pl.col("contract_amount_net_kop").is_not_null())
        .then(pl.lit("contract_net"))
        .when(~pl.col("value_vat_included"))
        .then(pl.lit("tender_gross_vat_excluded"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("value_net_source"),
    )


def _with_pii(lf: pl.LazyFrame, classifier: IdentifierClassifier, pepper: str) -> pl.LazyFrame:
    """Знеособлює ідентифікатори постачальників, які не підтверджено як юридичні особи."""
    scalar_codes = lf.select("supplier_id").unique().collect().get_column("supplier_id").to_list()
    list_codes = (
        lf.select("supplier_ids")
        .explode("supplier_ids", empty_as_null=True)
        .unique()
        .collect()
        .get_column("supplier_ids")
        .to_list()
    )
    unique_codes = {c for c in (*scalar_codes, *list_codes) if c}
    forms = {code: classifier.form(code) for code in unique_codes}
    is_natural_person = {code: form in _PERSON_FORMS for code, form in forms.items()}
    code_map = {
        code: _hash_code(code, pepper) for code, form in forms.items() if form is not IdentifierForm.LEGAL_ENTITY
    }

    lf = lf.with_columns(
        pl.col("supplier_id")
        .replace_strict(is_natural_person, default=False, return_dtype=pl.Boolean)
        .fill_null(value=False)
        .alias("supplier_is_natural_person")
    )
    if not code_map:
        return lf
    return lf.with_columns(
        pl.col("supplier_id").replace(code_map), pl.col("supplier_ids").list.eval(pl.element().replace(code_map))
    )


def _build_report(
    out_path: Path, bronze_rows: int, expected_enriched: int, duration_s: float, peak_memory_bytes: int
) -> SilverReport:
    """Обчислює агреговані показники цілісності, розподіли та формує об'єкт SilverReport."""
    silver = pl.scan_parquet(out_path)
    active_award = pl.col("supplier_ids").list.len().fill_null(0) > 0

    summary = (
        silver.select(
            pl.len().alias("total"),
            (pl.col("currency") != _UAH).sum().alias("non_uah"),
            pl.col("procurement_method_type").is_null().sum().alias("no_method_type"),
            pl.col("segment").is_null().sum().alias("no_segment"),
            pl.col("enriched").sum().alias("enriched"),
            pl.col("threshold_ambiguous").sum().alias("ambiguous"),
            pl.col("value_net_kop").is_null().mean().alias("net_null_share"),
            (pl.col("segment") == "X").sum().alias("x_rows"),
            active_award.sum().alias("active_award"),
            (pl.col("contract_date_signed").is_not_null() & active_award).sum().alias("contract_date_signed_ok"),
            (pl.col("supplier_region").is_not_null() & active_award).sum().alias("supplier_region_ok"),
        )
        .collect()
        .row(0, named=True)
    )

    no_segment = int(summary["no_segment"]) or int(summary["no_method_type"])
    if no_segment:
        raise SchemaError(
            f"Silver: {no_segment} рядків без типу процедури в переписі - сегмент не визначений; "
            "перепис не покриває каркас"
        )

    total = int(summary["total"])
    if total != bronze_rows:
        raise SchemaError(
            f"Silver: {total} рядків проти {bronze_rows} у bronze - LEFT join розмножив рядки "
            "(дублікати id у переписі або збагаченні)"
        )

    by_segment = (
        silver.group_by("segment")
        .agg(pl.len().alias("n"), pl.col("tender_value_kop").filter(pl.col("currency") == _UAH).sum().alias("value"))
        .collect()
    )
    rows_by_segment = {_segment_key(row["segment"]): int(row["n"]) for row in by_segment.iter_rows(named=True)}
    value_by_segment = {
        _segment_key(row["segment"]): int(row["value"] or 0) for row in by_segment.iter_rows(named=True)
    }

    uah_value = (
        (pl.col("currency") == _UAH) & pl.col("tender_value_kop").is_not_null() & (pl.col("tender_value_kop") >= 0)
    )
    coverage = (
        silver.select(
            pl.col("threshold_applied_kop")
            .filter(uah_value & pl.col("category").is_not_null())
            .is_not_null()
            .mean()
            .alias("resolve"),
            pl.col("is_above_salient_threshold").filter(uah_value).is_not_null().mean().alias("salient"),
        )
        .collect()
        .row(0, named=True)
    )

    enriched_rows = int(summary["enriched"])
    active_award_rows = int(summary["active_award"])
    return SilverReport(
        total_rows=total,
        bronze_rows=bronze_rows,
        active_award_rows=active_award_rows,
        contract_date_signed_share=(
            int(summary["contract_date_signed_ok"]) / active_award_rows if active_award_rows else 0.0
        ),
        supplier_region_share=int(summary["supplier_region_ok"]) / active_award_rows if active_award_rows else 0.0,
        rows_by_segment=dict(sorted(rows_by_segment.items())),
        value_by_segment=dict(sorted(value_by_segment.items())),
        x_rows=int(summary["x_rows"]),
        enriched_rows=enriched_rows,
        enriched_share=enriched_rows / total if total else 0.0,
        expected_enriched_rows=expected_enriched,
        non_uah_rows=int(summary["non_uah"]),
        rows_without_method_type=int(summary["no_method_type"]),
        threshold_salient_coverage=float(coverage["salient"] or 0.0),
        threshold_resolve_coverage=float(coverage["resolve"] or 0.0),
        ambiguous_window_rows=int(summary["ambiguous"]),
        value_net_null_share=float(summary["net_null_share"] or 0.0),
        duration_s=duration_s,
        peak_memory_bytes=peak_memory_bytes,
    )


def _segment_key(value: str | None) -> str:
    """Нормалізує ключ сегмента для словника розподілу або повертає рядок 'null'."""
    return value if value is not None else "null"
