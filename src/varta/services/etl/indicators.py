import hashlib
import hmac
import json
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import StatisticsError, correlation, median, quantiles
from tempfile import TemporaryDirectory
from typing import Any, Final, Literal

import duckdb
import polars as pl
import psutil
from pydantic import SecretStr

from varta.core.exceptions import IngestError, SchemaError
from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    FeatureSource,
    LabelProvenance,
    RobustScalerParams,
    apply_robust_scaler,
    feature_space,
    fit_robust_scaler,
    render_feature_registry,
    robust_scaler_to_dict,
)
from varta.domain.indicators.bunching import proximity
from varta.domain.indicators.splitting import crosses_threshold as splitting_crosses
from varta.domain.indicators.splitting import exclusions as splitting_exclusions
from varta.domain.indicators.temporal import TemporalRecord
from varta.domain.indicators.temporal import features as temporal_features
from varta.domain.thresholds import ThresholdResolver, ThresholdRow
from varta.services.analysis.splitting import _records as splitting_records
from varta.services.analysis.splitting import _stage_frame as splitting_stage_frame
from varta.services.etl.external import PlaceholderRule, load_edrpou_placeholders, load_threshold_rows

_UAH: Final = "UAH"
_DEFERRED: Final = "deferred"
# Смуга-підлога довідника - категорія "all" загального замовника (звірено з varta.domain.thresholds)
_FLOOR_CATEGORY: Final = "all"
_GENERAL_BUYER: Final = "general"
_LOT_VALUE_SOURCE: Final = "lot"
_ZERO_NATURAL_PERSON: Final = "0" * 10
_EXCLUDE_ACTION: Final = "exclude"
# Межі каркаса Prozorro 2022-2025: стрічна дата поза ними трактується як відсутня
_SPAN_MIN_YEAR: Final = 2022
_SPAN_MAX_YEAR: Final = 2025

_SILVER_COLUMNS: Final = (
    "id",
    "buyer_id",
    "supplier_id",
    "cpv5",
    "currency",
    "regime_date",
    "category",
    "tender_value_kop",
    "award_value_kop",
    "value_source",
    "n_lots",
    "contract_date_signed",
    "published_date",
    "supplier_region",
    "procuring_entity_region",
    "segment",
    "threshold_ambiguous",
)

_DATING_SEGMENTS: Final[tuple[str, ...]] = ("A", "B", "C")

# Колонки ind_tender - усі ознаки FEATURES, крім precomputed-агрегатів Kaggle.
_EMITTED: Final[tuple[str, ...]] = tuple(
    name for name, spec in FEATURES.items() if spec.source is not FeatureSource.PRECOMPUTED
)
# Масштабується: computed + неперервна/лічильник + без збагачення + не відкладена. Виводиться з FEATURES.
_SCALED_FEATURES: Final[tuple[str, ...]] = tuple(
    name
    for name, spec in FEATURES.items()
    if spec.source is FeatureSource.COMPUTED
    and spec.dtype in (FeatureDtype.CONTINUOUS, FeatureDtype.COUNT)
    and not spec.requires_enrichment
    and not spec.deferred
)
_STAGE_ERRORS: Final[tuple[type[Exception], ...]] = (pl.exceptions.PolarsError, duckdb.Error)


def _parquet_schema() -> dict[str, pl.DataType | type[pl.DataType]]:
    """Явна схема gold/indicators.parquet: бінарні - Int8 (0/1), лічильник - Int64, решта ознак - Float64."""
    schema: dict[str, pl.DataType | type[pl.DataType]] = {"tender_id": pl.String}
    for name in _EMITTED:
        spec = FEATURES[name]
        if spec.dtype is FeatureDtype.BINARY:
            schema[name] = pl.Int8
        elif spec.dtype is FeatureDtype.COUNT:
            schema[name] = pl.Int64
        else:
            schema[name] = pl.Float64
    return schema


@dataclass(slots=True, frozen=True)
class IndicatorsReport:
    """Підсумок побудови ind_tender: обсяг, покриття ознак, зведення scaler, ресурси прогону."""

    total_rows: int
    train_window_rows: int
    null_share: dict[str, float]
    concentration_left_censored_share: float
    contract_date_signed_out_of_span_rows: int
    contract_date_signed_out_of_span_share: float
    # Рядки, де порогові ознаки NULL, бо сума - це сума кількох лотів, а не окремого лота (IND-1)
    threshold_multi_lot_excluded_rows: int
    threshold_multi_lot_excluded_share: float
    scaler: dict[str, dict[str, float | int]]
    scaler_n_fit_rows: int
    post_scaling_train_medians: dict[str, float | None]
    features_outside_internal_space: list[str]
    # Зсув датування віконної концентрації: regime_date-проксі проти справжньої дати підпису договору
    dating_shift: dict[str, Any]
    out_path: str
    scaler_path: str
    registry_path: str
    duration_s: float
    peak_memory_bytes: int

    def as_metrics(self) -> dict[str, Any]:
        """Метрики у форматі reports/metrics/indicators.json."""
        return {
            "total_rows": self.total_rows,
            "train_window_rows": self.train_window_rows,
            "null_share": self.null_share,
            "concentration_left_censored_share": self.concentration_left_censored_share,
            "contract_date_signed_out_of_span_rows": self.contract_date_signed_out_of_span_rows,
            "contract_date_signed_out_of_span_share": self.contract_date_signed_out_of_span_share,
            "threshold_multi_lot_excluded_rows": self.threshold_multi_lot_excluded_rows,
            "threshold_multi_lot_excluded_share": self.threshold_multi_lot_excluded_share,
            "scaler": {
                "n_fit_rows": self.scaler_n_fit_rows,
                "features": self.scaler,
                "post_scaling_train_medians": self.post_scaling_train_medians,
            },
            "features_outside_supervised_internal_space": self.features_outside_internal_space,
            "dating_shift": self.dating_shift,
            "out_path": self.out_path,
            "scaler_path": self.scaler_path,
            "registry_path": self.registry_path,
            "duration_s": self.duration_s,
            "peak_memory_bytes": self.peak_memory_bytes,
            "peak_memory_mb": self.peak_memory_bytes / 1024 / 1024,
        }


class _MemorySampler:
    """Фоновий замір пікового RSS: DuckDB-етапи стрімлять, тож потрібен максимум за прогін, а не кінцеве значення."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self._interval_s = interval_s
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="indicators-mem-sampler", daemon=True)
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


def build_ind_tender(
    silver_path: Path,
    external_dir: Path,
    splitting_sql: Path,
    concentration_sql: Path,
    out_path: Path,
    scaler_path: Path,
    registry_path: Path,
    *,
    train_start: date,
    train_end: date,
    concentration_window_days: int,
    scaler_version: str,
    pii_hash_pepper: SecretStr,
) -> IndicatorsReport:
    """silver -> вектор ознак ind_tender (gold/indicators.parquet) + models/scaler_<version>.json + реєстр ознак."""
    thresholds_csv = external_dir / "thresholds.csv"
    placeholders_csv = external_dir / "edrpou_placeholders.csv"
    inputs = {
        "silver": silver_path,
        "splitting_sql": splitting_sql,
        "concentration_sql": concentration_sql,
        "thresholds": thresholds_csv,
        "edrpou_placeholders": placeholders_csv,
    }
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"Indicators: не знайдено вхідних файлів: {', '.join(missing)}")

    threshold_rows = load_threshold_rows(thresholds_csv)
    resolver = ThresholdResolver(threshold_rows)
    # Місяці вікна deferred беруться з довідника: без них невидимий місяць 2022 року зарахувався б
    # у базу медіани виміряним нулем і завищив december_weight/q4_weight (домен дат не хардкодить)
    blackout_months = _deferred_calendar_months(threshold_rows)
    placeholders = load_edrpou_placeholders(placeholders_csv)
    hashed_zero = _hash_code(_ZERO_NATURAL_PERSON, pii_hash_pepper.get_secret_value())
    # Єдиний набір заглушкових кодів постачальника для SQL-фільтра концентрації і для серій дроблення
    placeholder_literals, placeholder_patterns = _placeholder_rules(placeholders, hashed_zero)
    supplier_filter = _supplier_filter_sql(placeholder_literals, placeholder_patterns)

    sampler = _MemorySampler()
    started = time.perf_counter()
    sampler.start()
    try:
        silver = _read_silver(silver_path)
        n_rows = silver.height

        # Драбини й режим розкриття кешуються за датою: інакше resolver перебирав би весь довідник на кожен рядок
        days = [day for day in silver.get_column("regime_date").unique().to_list() if day is not None]
        ladders = {day: resolver.salient_thresholds(day) for day in days}
        floors = {day: resolver.floor_disclosure(day) for day in days}

        split_map = _splitting_features(
            silver_path, splitting_sql, resolver, placeholders, placeholder_literals, placeholder_patterns
        )
        multi_lot_rows = int(
            silver.select(
                ((pl.col("value_source") == _LOT_VALUE_SOURCE) & (pl.col("n_lots") > 1)).fill_null(value=False).sum()
            ).item()
        )
        concentration = _concentration_frame(silver_path, concentration_sql, concentration_window_days, supplier_filter)
        conc_map = {
            row["tender_id"]: (
                row["buyer_hhi_window"],
                row["top_supplier_share_window"],
                row["top_supplier_share_cpv5_window"],
            )
            for row in concentration.iter_rows(named=True)
        }
        left_censored_rows = int(concentration.get_column("left_censored").fill_null(value=False).sum())
        dating_shift = _dating_shift(
            silver_path,
            concentration_window_days,
            supplier_filter,
            {tid: values[0] for tid, values in conc_map.items()},
        )

        temporal_map, out_of_span_rows, signed_rows = _temporal_features(silver, floors, blackout_months)

        rows_out: list[dict[str, Any]] = []
        train_input: list[dict[str, float | None]] = []
        for row in silver.iter_rows(named=True):
            tid = row["id"]
            day = row["regime_date"]
            feat: dict[str, Any] = dict.fromkeys(_EMITTED)

            distance, in_band = _threshold_features(row, day, ladders, floors)
            feat["distance_to_salient_threshold"] = distance
            feat["in_salient_band_1pct"] = in_band

            length, crosses = split_map.get(tid, (None, None))
            feat["series_length"] = length
            feat["series_sum_crosses_threshold"] = crosses

            hhi, top_share, top_share_cpv5 = conc_map.get(tid, (None, None, None))
            feat["buyer_hhi_window"] = hhi
            feat["top_supplier_share_window"] = top_share
            feat["top_supplier_share_cpv5_window"] = top_share_cpv5

            temporal = temporal_map.get(tid)
            if temporal is not None:
                feat["december_weight"] = temporal.december_weight
                feat["q4_weight"] = temporal.q4_weight
                feat["days_to_award"] = temporal.days_to_award
                feat["supplier_age_days"] = temporal.supplier_age_days
                feat["is_cross_region"] = None if temporal.is_cross_region is None else int(temporal.is_cross_region)

            rows_out.append({"tender_id": tid, **feat})
            if day is not None and train_start <= day <= train_end:
                train_input.append({name: feat[name] for name in _SCALED_FEATURES})

        params = fit_robust_scaler(train_input, _SCALED_FEATURES, version=scaler_version)
        post_medians = _post_scaling_medians(train_input, params)
        _write_scaler(scaler_path, params)

        frame = pl.DataFrame(rows_out, schema=_parquet_schema())
        _write_parquet(frame, out_path)
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        registry_path.write_text(render_feature_registry(), encoding="utf-8", newline="\n")

        null_counts = frame.null_count().row(0, named=True)
        null_share = {name: (int(null_counts[name]) / n_rows if n_rows else 0.0) for name in _EMITTED}
        internal = set(feature_space(LabelProvenance.INTERNAL))
        duration_s = time.perf_counter() - started
        return IndicatorsReport(
            total_rows=n_rows,
            train_window_rows=len(train_input),
            null_share=null_share,
            concentration_left_censored_share=left_censored_rows / n_rows if n_rows else 0.0,
            contract_date_signed_out_of_span_rows=out_of_span_rows,
            contract_date_signed_out_of_span_share=out_of_span_rows / signed_rows if signed_rows else 0.0,
            threshold_multi_lot_excluded_rows=multi_lot_rows,
            threshold_multi_lot_excluded_share=multi_lot_rows / n_rows if n_rows else 0.0,
            scaler={
                name: {
                    "center": params.centers[name],
                    "scale": params.scales[name],
                    "n_observed": params.n_observed[name],
                }
                for name in _SCALED_FEATURES
            },
            scaler_n_fit_rows=params.n_fit_rows,
            post_scaling_train_medians=post_medians,
            features_outside_internal_space=[name for name in _EMITTED if name not in internal],
            dating_shift=dating_shift,
            out_path=str(out_path),
            scaler_path=str(scaler_path),
            registry_path=str(registry_path),
            duration_s=duration_s,
            peak_memory_bytes=sampler.peak,
        )
    except _STAGE_ERRORS as exc:
        raise SchemaError(f"Indicators: не вдалося побудувати ind_tender ({_brief(exc)})") from exc
    finally:
        sampler.stop()


def _read_silver(path: Path) -> pl.DataFrame:
    """Читає потрібні колонки silver; брак колонки - SchemaError до будь-яких обчислень."""
    try:
        present = set(pl.scan_parquet(path).collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({_brief(exc)})") from exc
    absent = [name for name in _SILVER_COLUMNS if name not in present]
    if absent:
        raise SchemaError(f"silver/tenders.parquet: бракує колонок {', '.join(absent)}")
    return pl.scan_parquet(path).select(_SILVER_COLUMNS).collect()


def _threshold_features(
    row: dict[str, Any], day: date | None, ladders: dict[date, tuple[int, ...]], floors: dict[date, str | None]
) -> tuple[float | None, int | None]:
    """distance_to_salient_threshold та in_salient_band_1pct; NULL за виключень порогового індикатора."""
    value = row["tender_value_kop"]
    if (
        row["currency"] != _UAH
        or value is None
        or value < 0
        or bool(row["threshold_ambiguous"])
        or day is None
        or floors.get(day) == _DEFERRED
        or _is_multi_lot_value(row)
    ):
        return None, None
    ladder = ladders.get(day, ())
    if not ladder:
        return None, None
    prox = proximity(value, ladder)
    if prox.threshold_kop is None or prox.distance_to_threshold is None:
        return None, None
    return prox.distance_to_threshold, int(bool(prox.in_band_1pct))


def _is_multi_lot_value(row: dict[str, Any]) -> bool:
    """Сума кількох лотів, а не вартість окремого лота: IND-1 виключає такі рядки (bunching.py MULTI_LOT_VALUE)."""
    n_lots = row["n_lots"]
    return row["value_source"] == _LOT_VALUE_SOURCE and n_lots is not None and n_lots > 1


def _splitting_features(
    silver_path: Path,
    sql_path: Path,
    resolver: ThresholdResolver,
    placeholders: list[PlaceholderRule],
    placeholder_literals: frozenset[str],
    placeholder_patterns: tuple[str, ...],
) -> dict[str, tuple[int | None, int | None]]:
    """series_length (сире значення вікна) і series_sum_crosses_threshold (IND-2) для кожного tender_id.

    Ковзне 30-денне вікно рахує indicators_splitting.sql; резолвінг порога серії й облік виключень -
    той самий код, що й IND-2 (varta.services.analysis.splitting). Заглушкові коди постачальника
    виключаються тим самим набором, що й у SQL-фільтрі концентрації (_placeholder_rules), включно із
    захешованим нульовим - інакше вікно, зібране SQL по такому коду, злило б непов'язаних контрагентів.
    """
    frame = splitting_stage_frame(silver_path, sql_path)
    result: dict[str, tuple[int | None, int | None]] = {}
    ids = frame.get_column("id").to_list()
    raw_suppliers = frame.get_column("supplier_id").to_list()
    records = splitting_records(frame, resolver, placeholders)
    for tender_id, raw_supplier, record in zip(ids, raw_suppliers, records, strict=True):
        if (
            _is_placeholder_code(raw_supplier, placeholder_literals, placeholder_patterns)
            or splitting_exclusions(record)
            or record.series_length is None
            or record.series_max_value_kop is None
            or record.threshold_kop is None
        ):
            result[tender_id] = (None, None)
        else:
            crosses = splitting_crosses(record.series_max_value_kop, record.threshold_kop)
            result[tender_id] = (record.series_length, 1 if crosses else 0)
    return result


def _concentration_frame(silver_path: Path, sql_path: Path, window_days: int, supplier_filter: str) -> pl.DataFrame:
    """Виконує indicators_concentration.sql у DuckDB зі стрімом у проміжний Parquet і читає результат назад."""
    template = sql_path.read_text(encoding="utf-8")
    with TemporaryDirectory() as tmp_dir:
        stage_path = Path(tmp_dir) / "concentration.parquet"
        sql = (
            template.replace("__SILVER__", _as_literal(silver_path))
            .replace("__STAGE__", _as_literal(stage_path))
            .replace("__SUPPLIER_FILTER__", supplier_filter)
            .replace("__WINDOW__", str(int(window_days)))
        )
        connection = duckdb.connect()
        try:
            connection.execute(sql)
        finally:
            connection.close()
        return pl.read_parquet(stage_path)


# Діагностика зсуву датування: той самий join, але на зрізі рядків із заповненим contract_date_signed.
# hhi_signed - HHI, порахований датуванням за справжньою датою підпису; pairs_* - записи портфеля
# regime-датування, у яких відома дата підпису, і скільки з них підписано вже після дати фокуса.
_DATING_SHIFT_SQL: Final = """
SET TimeZone='Europe/Kyiv';
COPY (
    WITH s AS (SELECT * FROM read_parquet('__SILVER__')),
    awards AS (
        SELECT buyer_id, supplier_id, regime_date AS ad_regime,
               CAST(contract_date_signed AS DATE) AS ad_signed,
               CAST(award_value_kop AS HUGEINT) AS v
        FROM s
        WHERE currency = 'UAH' AND regime_date IS NOT NULL
          AND award_value_kop IS NOT NULL AND award_value_kop >= 0
          AND __SUPPLIER_FILTER__
    ),
    focal AS (
        SELECT id, buyer_id, segment, regime_date,
               CAST(contract_date_signed AS DATE) AS cds,
               CAST(published_date AS DATE) AS pub
        FROM s
        WHERE contract_date_signed IS NOT NULL
          -- Стрічна дата поза каркасом 2022-2025 - брудна (silver.py:34-38), у зріз зсуву не входить
          AND CAST(contract_date_signed AS DATE) BETWEEN DATE '2022-01-01' AND DATE '2025-12-31'
    ),
    sig AS (
        SELECT f.id, a.supplier_id, SUM(a.v) AS sv
        FROM focal f JOIN awards a
          ON a.buyer_id = f.buyer_id
         AND a.ad_signed IS NOT NULL
         AND a.ad_signed < f.regime_date
         AND a.ad_signed >= f.regime_date - __WINDOW__
        GROUP BY f.id, a.supplier_id
    ),
    sig_h AS (
        SELECT id, CAST(SUM(sv * sv) AS DOUBLE) / (CAST(SUM(sv) AS DOUBLE) * CAST(SUM(sv) AS DOUBLE)) AS hhi
        FROM sig GROUP BY id HAVING SUM(sv) > 0
    ),
    reg_pairs AS (
        SELECT f.id,
               COUNT(*) FILTER (WHERE a.ad_signed IS NOT NULL) AS known,
               COUNT(*) FILTER (WHERE a.ad_signed IS NOT NULL AND a.ad_signed > f.regime_date) AS future
        FROM focal f JOIN awards a
          ON a.buyer_id = f.buyer_id
         AND a.ad_regime < f.regime_date
         AND a.ad_regime >= f.regime_date - __WINDOW__
        GROUP BY f.id
    )
    SELECT f.id AS tender_id, f.segment AS segment,
           (f.cds - f.regime_date) AS days_cds,
           (f.pub - f.regime_date) AS days_pub,
           sh.hhi AS hhi_signed,
           COALESCE(rp.known, 0) AS pairs_known,
           COALESCE(rp.future, 0) AS pairs_future
    FROM focal f
    LEFT JOIN sig_h sh ON sh.id = f.id
    LEFT JOIN reg_pairs rp ON rp.id = f.id
) TO '__STAGE__' (FORMAT PARQUET, CODEC 'zstd');
"""


def _dating_shift(
    silver_path: Path, window_days: int, supplier_filter: str, regime_hhi: dict[str, float | None]
) -> dict[str, Any]:
    """Вимір зсуву regime_date-проксі проти справжньої дати підпису на зрізі рядків із заповненим contract_date_signed.

    На data/samples зріз малий (сотні рядків); репрезентативне число буде на першому повному прогоні.
    """
    with TemporaryDirectory() as tmp_dir:
        stage_path = Path(tmp_dir) / "dating_shift.parquet"
        sql = (
            _DATING_SHIFT_SQL.replace("__SILVER__", _as_literal(silver_path))
            .replace("__STAGE__", _as_literal(stage_path))
            .replace("__SUPPLIER_FILTER__", supplier_filter)
            .replace("__WINDOW__", str(int(window_days)))
        )
        connection = duckdb.connect()
        try:
            connection.execute(sql)
        finally:
            connection.close()
        frame = pl.read_parquet(stage_path)

    by_segment_cds: dict[str, dict[str, float | int | None]] = {}
    by_segment_pub: dict[str, dict[str, float | int | None]] = {}
    for segment in _DATING_SEGMENTS:
        segment_frame = frame.filter(pl.col("segment") == segment)
        by_segment_cds[segment] = _summary_stats(segment_frame.get_column("days_cds").drop_nulls().to_list())
        by_segment_pub[segment] = _summary_stats(segment_frame.get_column("days_pub").drop_nulls().to_list())

    pairs_known = int(frame.get_column("pairs_known").sum() or 0)
    pairs_future = int(frame.get_column("pairs_future").sum() or 0)

    regime_values: list[float] = []
    signed_values: list[float] = []
    for tid, signed in zip(
        frame.get_column("tender_id").to_list(), frame.get_column("hhi_signed").to_list(), strict=True
    ):
        regime = regime_hhi.get(tid)
        if signed is not None and regime is not None:
            regime_values.append(float(regime))
            signed_values.append(float(signed))

    return {
        "signed_slice_rows": frame.height,
        "note": "зріз малий на data/samples; репрезентативне число - на першому повному прогоні",
        "days_contract_minus_regime_by_segment": by_segment_cds,
        "days_published_minus_regime_by_segment": by_segment_pub,
        "future_award_pairs": {
            "pairs_with_known_sign_date": pairs_known,
            "future": pairs_future,
            "share": pairs_future / pairs_known if pairs_known else None,
            "note": (
                f"share рахується на pairs_with_known_sign_date (тут {pairs_known}); "
                "репрезентативне лише на повному прогоні, де дата підпису відома в багатьох записах портфеля"
            ),
        },
        "buyer_hhi_window_dating_agreement": {
            "n": len(regime_values),
            "pearson": _correlation_or_marker(regime_values, signed_values, method="linear"),
            "spearman": _correlation_or_marker(regime_values, signed_values, method="ranked"),
        },
    }


def _summary_stats(values: list[int]) -> dict[str, float | int | None]:
    """Розподіл цілих днів однією клітинкою: n, median, p10, p90, max; порожній або одноточковий зріз - None."""
    if not values:
        return {"n": 0, "median": None, "p10": None, "p90": None, "max": None}
    if len(values) < 2:
        return {"n": 1, "median": values[0], "p10": values[0], "p90": values[0], "max": values[0]}
    deciles = quantiles(values, n=10)
    return {"n": len(values), "median": median(values), "p10": deciles[0], "p90": deciles[8], "max": max(values)}


def _correlation_or_marker(x: list[float], y: list[float], *, method: Literal["linear", "ranked"]) -> float | str:
    """Кореляція двох датувань HHI або явний маркер причини її відсутності.

    'insufficient_n' - менше двох спільних пар; 'constant_series' - пар досить, але один ряд сталий
    (усі HHI = 1.0 на вибірці). Один None приховав би, що саме сталося.
    """
    if len(x) < 2:
        return "insufficient_n"
    try:
        return correlation(x, y, method=method)
    except StatisticsError:
        return "constant_series"


def _temporal_features(
    silver: pl.DataFrame, floors: dict[date, str | None], blackout_months: set[tuple[int, int]]
) -> tuple[dict[str, Any], int, int]:
    """Часові й контрагентські ознаки одним викликом temporal.features() на повній історії набору.

    Рядок без regime_date у розрахунок не входить (ознаки лишаться NULL). contract_date_signed із роком
    поза 2022-2025 трактується як None: брудні стрічні дати Prozorro роздули б supplier_age_days і
    зсунули б first_seen (silver.py:34-38). blackout_months - місяці вікна deferred із довідника, які
    домен виключає з бази медіани. Повертає (map за tender_id, к-сть таких дат, к-сть заповнених дат).
    """
    records: list[TemporalRecord] = []
    out_of_span = 0
    signed = 0
    for row in silver.iter_rows(named=True):
        day = row["regime_date"]
        if day is None:
            continue
        award_date = row["contract_date_signed"]
        if award_date is not None:
            signed += 1
            if not _SPAN_MIN_YEAR <= award_date.year <= _SPAN_MAX_YEAR:
                out_of_span += 1
                award_date = None
        records.append(
            TemporalRecord(
                tender_id=row["id"],
                buyer_id=row["buyer_id"] or "",
                supplier_id=row["supplier_id"],
                regime_date=day,
                award_date=award_date,
                floor_disclosure=floors.get(day),
                buyer_region=row["procuring_entity_region"],
                supplier_region=row["supplier_region"],
            )
        )
    features = temporal_features(records, blackout_months=blackout_months)
    return {item.tender_id: item for item in features}, out_of_span, signed


def _deferred_calendar_months(rows: Sequence[ThresholdRow]) -> set[tuple[int, int]]:
    """Календарні (рік, місяць), які накриває смуга-підлога disclosure=deferred (постанова КМУ 169).

    У цьому вікні прямі договори не оприлюднювалися, тому місяць без жодного рядка замовника описує
    дію закону, а не відсутність активності. Відкрите вікно deferred - дефект довідника: без valid_to
    множина місяців нескінченна, і мовчазна межа тут була б вигаданою.
    """
    months: set[tuple[int, int]] = set()
    for row in rows:
        if row.category != _FLOOR_CATEGORY or row.buyer_kind != _GENERAL_BUYER or row.disclosure != _DEFERRED:
            continue
        if row.valid_to is None:
            raise SchemaError("thresholds: рядок disclosure=deferred без valid_to - межу вікна не визначено")
        months |= _months_between(row.valid_from, row.valid_to)
    return months


def _months_between(start: date, end: date) -> set[tuple[int, int]]:
    """Усі (рік, місяць) від start до end включно; місяць із частковим покриттям входить цілком."""
    months: set[tuple[int, int]] = set()
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.add((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def _post_scaling_medians(
    train_input: list[dict[str, float | None]], params: RobustScalerParams
) -> dict[str, float | None]:
    """Медіани ознак навчального вікна після застосування scaler; контроль коректності (мають бути ~0)."""
    collected: dict[str, list[float]] = {name: [] for name in params.feature_names}
    for row in train_input:
        for name, value in apply_robust_scaler(row, params).items():
            if value is not None:
                collected[name].append(value)
    return {name: (median(values) if values else None) for name, values in collected.items()}


def _placeholder_rules(placeholders: list[PlaceholderRule], hashed_zero: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """Єдиний набір заглушкових кодів постачальника: exclude-літерали (+ захешований нульовий) і exclude-патерни.

    Один набір для SQL-фільтра концентрації (_supplier_filter_sql) і для серій дроблення
    (_is_placeholder_code) - інакше два індикатори виключали б різні рядки: сирий "0000000000" у silver
    уже захешований silver._with_pii, тож літеральна звірка ловить його лише через hashed_zero.
    """
    literals = {hashed_zero}
    patterns: list[str] = []
    for rule in placeholders:
        if rule.action != _EXCLUDE_ACTION:
            continue
        if rule.kind == "literal":
            literals.add(rule.value)
        elif rule.kind == "pattern":
            patterns.append(rule.value)
    return frozenset(literals), tuple(patterns)


def _is_placeholder_code(code: str | None, literals: frozenset[str], patterns: tuple[str, ...]) -> bool:
    """Код постачальника порожній або збігається із заглушкою з єдиного набору _placeholder_rules."""
    if not code:
        return True
    return code in literals or any(re.search(pattern, code) for pattern in patterns)


def _supplier_filter_sql(literals: frozenset[str], patterns: tuple[str, ...]) -> str:
    """Той самий набір заглушок, що й _is_placeholder_code, як предикат DuckDB (re.search -> regexp_matches)."""
    conditions = ["supplier_id IS NOT NULL", "supplier_id <> ''"]
    conditions += [f"supplier_id <> '{_sql_quote(value)}'" for value in sorted(literals)]
    conditions += [f"NOT regexp_matches(supplier_id, '{_sql_quote(pattern)}')" for pattern in patterns]
    return "(" + " AND ".join(conditions) + ")"


def _write_scaler(path: Path, params: RobustScalerParams) -> None:
    """models/scaler_<version>.json - контракт нормалізації SCR-1; версія в імені файлу незмінна.

    Той самий вміст - файл не переписуємо (ідемпотентність без dirty-стану). Та сама версія, інші числа -
    IngestError: підняти SCALER_VERSION, а не мовчки затерти ваги, за якими вже щось могло навчитися.
    """
    payload = json.dumps(robust_scaler_to_dict(params), ensure_ascii=False, indent=2)
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise IngestError(
            f"Indicators: {path.name} уже існує з іншими числами для версії '{params.version}' - "
            "підніми SCALER_VERSION (файл версії незмінний)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8", newline="\n")


def _write_parquet(frame: pl.DataFrame, out_path: Path) -> None:
    """Атомарний запис gold/indicators.parquet: tmp -> replace, щоб повторний прогін не лишав недописаний файл."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    frame.write_parquet(tmp_path, compression="zstd")
    tmp_path.replace(out_path)


def _hash_code(code: str, pepper: str) -> str:
    """HMAC-SHA256 із тим самим пеппером, яким silver._with_pii маскує неюрособові коди (ідентична формула)."""
    return hmac.new(pepper.encode(), code.encode(), hashlib.sha256).hexdigest()


def _sql_quote(value: str) -> str:
    """Екранує одинарну лапку для вставки в рядковий літерал DuckDB."""
    return value.replace("'", "''")


def _as_literal(path: Path) -> str:
    """Шлях у формі, придатній для вставки в одинарні лапки рядкового літерала DuckDB."""
    return path.as_posix().replace("'", "''")


def _brief(exc: Exception) -> str:
    """Повертає перший рядок повідомлення - решта зазвичай службові підказки бібліотеки."""
    text = str(exc).strip()
    return text.splitlines()[0] if text else exc.__class__.__name__
