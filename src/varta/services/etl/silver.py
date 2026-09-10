import hashlib
import hmac
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import duckdb
import polars as pl
import psutil
from pydantic import SecretStr

from varta.core.exceptions import IngestError, SchemaError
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
_CATEGORIES: Final = ("goods", "services", "works")
_OPEN_TENDER: Final = "open_tender"
_STAGE_NAME: Final = "_stage_tenders.parquet"

_STAGE_ERRORS: Final[tuple[type[Exception], ...]] = (pl.exceptions.PolarsError, duckdb.Error)

# Колонки silver.parquet у фіксованому порядку; службові порогові величини лишаються поза виходом.
# IND-5: contract_date_signed -> TemporalRecord.award_date, supplier_region -> TemporalRecord.supplier_region,
# procuring_entity_region -> TemporalRecord.buyer_region. Два наслідки мапінгу, які IND-5 має врахувати:
# для reporting (сегмент A) дата підпису передує regime_date, тому days_to_award там від'ємний за побудовою,
# а не як дефект дат; contract_date_signed зрідка несе рік поза 2022-2025 (брудні дати Prozorro), що зсуває
# first_seen постачальника - потрібен нижній поріг у розрахунку supplier_age_days.
_SILVER_COLUMNS: Final = (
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
    """Підсумок побудови silver: обсяг, сегменти, покриття порогів, вхід IND-5, ресурси прогону."""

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
        """Метрики у форматі reports/metrics/silver.json."""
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


class _MemorySampler:
    """Фоновий замір пікового RSS: sink_parquet стрімить, тож потрібен максимум за прогін, а не кінцеве значення."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self._interval_s = interval_s
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="silver-mem-sampler", daemon=True)
        self.peak = 0

    def _run(self) -> None:
        """Знімає RSS кожні interval_s секунд і зберігає максимум, поки не встановлено прапорець зупинки."""
        while not self._stop.is_set():
            self.peak = max(self.peak, self._process.memory_info().rss)
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        """Фіксує стартовий RSS і запускає фоновий потік заміру."""
        self.peak = self._process.memory_info().rss
        self._thread.start()

    def stop(self) -> None:
        """Зупиняє фоновий потік і чекає на його завершення."""
        self._stop.set()
        self._thread.join(timeout=1.0)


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
    """bronze + перепис + збагачення API -> silver: сегмент, категорія предмета, вартісні пороги, знеособлення."""
    inputs = {"bronze": bronze_path, "census": census_path, "api_tenders": api_tenders_path, "sql": sql_path}
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"Silver: не знайдено вхідних файлів: {', '.join(missing)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_path = out_path.parent / _STAGE_NAME
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    resolver = ThresholdResolver(load_threshold_rows(external_dir / "thresholds.csv"))
    segment_map = load_segment_map(external_dir / "procurement_segments.csv")
    cpv_map = load_cpv_category_map(external_dir / "cpv_category_map.csv")
    classifier = IdentifierClassifier(load_edrpou_validation_rows(external_dir / "edrpou_validation.csv"))

    sampler = _MemorySampler()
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
    """Виконує stage-SQL у DuckDB in-memory зі стрімом у проміжний Parquet без матеріалізації фрейму."""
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


def _as_literal(path: Path) -> str:
    """Шлях у формі, придатній для вставки в одинарні лапки рядкового літерала DuckDB."""
    return path.as_posix().replace("'", "''")


def _with_segment(lf: pl.LazyFrame, segment_map: SegmentMap) -> pl.LazyFrame:
    """Додає segment за procurement_method_type; незнаний тип валить крок (перелік закритий)."""
    types = [
        value
        for value in lf.select("procurement_method_type")
        .unique()
        .collect()
        .get_column("procurement_method_type")
        .to_list()
        if value is not None
    ]
    segments = segment_map.classify_all(types)  # SchemaError із повним переліком незнаних типів
    lookup = pl.DataFrame(
        {"procurement_method_type": types, "segment": [str(item) for item in segments]},
        schema={"procurement_method_type": pl.String, "segment": pl.String},
    )
    return lf.join(lookup.lazy(), on="procurement_method_type", how="left")


def _with_category(lf: pl.LazyFrame, cpv_map: dict[str, str]) -> pl.LazyFrame:
    """category = наявна категорія предмета або похідна з дивізіону CPV; лишає тільки goods/services/works."""
    derived = pl.col("cpv2").replace_strict(cpv_map, default=None, return_dtype=pl.String)
    combined = pl.coalesce(pl.col("category_raw"), derived)
    return lf.with_columns(pl.when(combined.is_in(_CATEGORIES)).then(combined).otherwise(None).alias("category"))


def _threshold_lookup(lf: pl.LazyFrame, resolver: ThresholdResolver) -> tuple[pl.DataFrame, list[int]]:
    """Довідник (regime_date, category) -> категорійна сходинка порогів; малий, бо це distinct дат на категорії."""
    pairs = (
        lf.filter((pl.col("currency") == _UAH) & pl.col("regime_date").is_not_null())
        .select("regime_date", "category")
        .unique()
        .collect()
    )
    # Перший прохід: пороги й режими розкриття кожної пари; збираємо глобальний набір сходинок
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

    # Другий прохід: disclosure_global вирівняний із глобальним ladder_values (None там, де смуги немає)
    rows: list[dict[str, Any]] = []
    for day, category, salient, bands in raw:
        rows.append(
            {
                "regime_date": day,
                "category": category,
                "min_salient_kop": min(salient) if salient else None,
                "open_tender_kop": _open_tender_kop(resolver, day, category, salient),
                "salient_ok": len(salient) > 0,
                "cat_ladder": sorted(bands) if bands is not None else None,
                "disclosure_global": [bands.get(value) for value in ladder_values] if bands is not None else None,
            }
        )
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
    """Порогова смуга категорії -> режим розкриття: досяжні resolve значення на цю дату; None без категорії."""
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
    """Найменший значущий поріг на дату, з якого для категорії настає обов'язок відкритих торгів."""
    if category is None:
        return None
    for amount in salient:
        band = resolver.resolve(day, category, amount)
        if band is not None and band.obligation == _OPEN_TENDER:
            return amount
    return None


def _with_thresholds(lf: pl.LazyFrame, lookup: pl.DataFrame, ladder_values: list[int]) -> pl.LazyFrame:
    """Порогові колонки: категорійна сходинка порогів, режим розкриття смуги суми, прапорці перевищення."""
    joined = lf.join(lookup.lazy(), on=["regime_date", "category"], how="left", nulls_equal=True).with_columns(
        pl.col("salient_ok").fill_null(value=False)
    )

    ambiguous = pl.col("regime_date").is_between(*TIER0_AMBIGUOUS_WINDOW)
    # Безкатегорійна застосовність: від множини значущих порогів дати, без вимоги категорії
    salient_applicable = (pl.col("currency") == _UAH) & ~ambiguous & pl.col("salient_ok")
    # Категорійна застосовність: потрібні категорія й непорожня сходинка, щоб визначити поріг саме категорії
    category_applicable = (
        salient_applicable
        & pl.col("category").is_not_null()
        & pl.col("tender_value_kop").is_not_null()
        & (pl.col("tender_value_kop") >= 0)
        & (pl.col("cat_ladder").list.len() > 0).fill_null(value=False)
    )

    # Серед досяжних для категорії порогів перемагає найбільший, що не перевищує суму;
    # disclosure_global вирівняний із глобальним ladder_values, тож береться за тим самим індексом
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
    """value_net_kop: сума без ПДВ, якщо відома напряму або якщо ціна вже без податку (money.net_from_gross)."""
    gross = pl.coalesce(pl.col("value_amount_kop"), pl.col("tender_value_kop"))
    return lf.with_columns(
        pl.when(pl.col("contract_amount_net_kop").is_not_null())
        .then(pl.col("contract_amount_net_kop"))
        .when(~pl.col("value_vat_included"))
        .then(gross)
        .otherwise(pl.lit(None, dtype=pl.Int64))
        .cast(pl.Int64)
        .alias("value_net_kop"),
        # Джерело value_net_kop: реалізована ціна договору чи брутто без ПДВ; null - коли сума без ПДВ невідома
        pl.when(pl.col("contract_amount_net_kop").is_not_null())
        .then(pl.lit("contract_net"))
        .when(~pl.col("value_vat_included"))
        .then(pl.lit("tender_gross_vat_excluded"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("value_net_source"),
    )


def _with_pii(lf: pl.LazyFrame, classifier: IdentifierClassifier, pepper: str) -> pl.LazyFrame:
    """Знеособлює будь-який код постачальника, що не підтверджено формою юрособи (ING-6b + рев'ю CORE-4/CORE-5)."""
    # distinct коди постачальників - обмежена множина коротких рядків, класифікація в Python дешева
    scalar_codes = lf.select("supplier_id").unique().collect().get_column("supplier_id").to_list()
    list_codes = (
        lf.select("supplier_ids")
        .explode("supplier_ids", empty_as_null=True)
        .unique()
        .collect()
        .get_column("supplier_ids")
        .to_list()
    )
    forms = {code: classifier.form(code) for code in {*scalar_codes, *list_codes} if code}
    _person_forms = {IdentifierForm.NATURAL_PERSON, IdentifierForm.PASSPORT}
    is_natural_person = {code: form in _person_forms for code, form in forms.items()}
    # Маскується все, що не підтверджено формою юрособи - вільний текст (`ІПН 2067003230`, ПІБ) теж
    # проходить через `edrpou_validation.csv` як `OTHER`, а не як розпізнана персональна форма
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
    """Збирає метрики окремими агрегатними проходами по silver.parquet; кожен агрегат малий."""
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

    # Перепис перезбирається щоразу й має покривати каркас на 100 % - неповне покриття це стоп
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

    # Чесне покриття: частка eligible-рядків, для яких поріг реально визначено у silver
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


def _hash_code(code: str, pepper: str) -> str:
    """HMAC-SHA256 із ключем із конфігу - на відміну від голого sha256, не оборотний перебором 10^10 РНОКПП."""
    return hmac.new(pepper.encode(), code.encode(), hashlib.sha256).hexdigest()


def _segment_key(value: str | None) -> str:
    """Ключ розподілу за сегментом; відсутній сегмент іде під рядком 'null'."""
    return value if value is not None else "null"


def _brief(exc: Exception) -> str:
    """Повертає перший рядок повідомлення - решта, зазвичай, службові підказки бібліотеки."""
    text = str(exc).strip()
    return text.splitlines()[0] if text else exc.__class__.__name__
