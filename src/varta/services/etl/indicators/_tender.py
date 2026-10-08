import time
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import polars as pl
from pydantic import SecretStr

from varta.core.crypto import hash_code as _hash_code
from varta.core.diagnostics import MemorySampler
from varta.core.exceptions import IngestError, SchemaError
from varta.domain.features import (
    DEFAULT_FEATURE_SET_VERSION,
    FEATURES,
    CategoryVocabulary,
    FeatureSetVersion,
    LabelProvenance,
    feature_space,
    fit_robust_scaler,
    render_feature_registry,
)
from varta.domain.indicators.bunching import proximity
from varta.domain.indicators.splitting import crosses_threshold as splitting_crosses
from varta.domain.indicators.splitting import exclusions as splitting_exclusions
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.splitting import _extract_exclude_matchers
from varta.services.analysis.splitting import _records as splitting_records
from varta.services.analysis.splitting import _stage_frame as splitting_stage_frame
from varta.services.etl.external import (
    PlaceholderRule,
    compile_placeholder_pattern,
    load_edrpou_placeholders,
    load_threshold_rows,
)

from ._concentration import _concentration_sweep
from ._constants import (
    _DEFERRED,
    _LOT_VALUE_SOURCE,
    _PAIR_HISTORY_SQL,
    _SILVER_COLUMNS,
    _STAGE_ERRORS,
    _SUPPLIER_HISTORY_SQL,
    _UAH,
    _ZERO_NATURAL_PERSON,
    _emitted,
    _parquet_schema,
    _released,
    _scaled_features,
    _silver_columns,
)
from ._dating import _dating_sensitivity, _dating_shift
from ._db import _brief
from ._history import _check_pair_history_artifact, _supplier_history_frame, _write_vocabularies
from ._reports import IndicatorsReport
from ._scaling import (
    _check_scaler_version_early,
    _context_frame,
    _fit_vocabularies,
    _is_placeholder_code,
    _placeholder_rules,
    _post_scaling_medians,
    _supplier_filter_sql,
    _write_parquet,
    _write_scaler,
)
from ._temporal import _deferred_calendar_months, _temporal_features

__all__ = [
    "_check_silver_schema",
    "_is_multi_lot_value",
    "_read_silver",
    "_splitting_features",
    "_threshold_features",
    "build_ind_tender",
]

_THRESHOLD_EVAL_COLUMNS: Final[tuple[str, ...]] = (
    "tender_value_kop",
    "currency",
    "threshold_ambiguous",
    "value_source",
    "n_lots",
    "regime_date",
)


def _validate_inputs(
    out_path: Path, scaler_path: Path, inputs: Mapping[str, Path | None], feature_set_version: FeatureSetVersion
) -> None:
    """Перевіряє суфікси версіонування вихідних файлів та наявність обов'язкових вхідних артефактів."""
    if feature_set_version is not FeatureSetVersion.V1:
        suffix = f"_{feature_set_version.value}"
        unversioned = [p.name for p in (out_path, scaler_path) if not p.stem.endswith(suffix)]
        if unversioned:
            raise IngestError(
                f"Indicators: артефакти версії {feature_set_version.value} мають закінчуватися на {suffix} "
                f"(versioned_artifact_path): {', '.join(unversioned)}"
            )

    missing = [f"{name}={path}" for name, path in inputs.items() if path is None or not path.exists()]
    if missing:
        raise IngestError(f"Indicators: не знайдено вхідних файлів: {', '.join(missing)}")


def _materialize_v2_stages(
    silver_path: Path,
    supplier_history_sql: Path,
    pair_history_sql: Path,
    pair_history_path: Path | None,
    resolver: ThresholdResolver,
    supplier_filter: str,
    vocabularies: Mapping[str, CategoryVocabulary],
    has_pair_history: bool,
    with_threshold_bands: bool,
    n_rows: int,
    tmp_dir: str,
) -> list[Path]:
    """Генерує проміжні таблиці історії та контексту V2/V3 зі збереженням на диск."""
    paths: list[Path] = []

    history_path = Path(tmp_dir) / "supplier_history.parquet"
    history_frame = _supplier_history_frame(silver_path, supplier_history_sql, resolver, supplier_filter)
    history_frame.write_parquet(history_path, compression="zstd")
    paths.append(history_path)
    del history_frame

    context_path = Path(tmp_dir) / "context.parquet"
    context_frame = _context_frame(silver_path, vocabularies, with_threshold_bands=with_threshold_bands)
    context_frame.write_parquet(context_path, compression="zstd")
    paths.append(context_path)
    del context_frame

    if has_pair_history:
        if pair_history_path is None:
            # Звернення через фасад для підтримки перехоплення виклику в тестах.
            from varta.services.etl import indicators as _facade  # noqa: PLC0415

            pair_stage_path = Path(tmp_dir) / "pair_history.parquet"
            _facade._write_pair_history(silver_path, pair_history_sql, resolver, supplier_filter, pair_stage_path)
            paths.append(pair_stage_path)
        else:
            _check_pair_history_artifact(pair_history_path, expected_rows=n_rows)
            paths.append(pair_history_path)

    return paths


def _evaluate_threshold_series(
    joined: pl.DataFrame, ladders: Mapping[date, tuple[int, ...]], floors: Mapping[date, str | None]
) -> tuple[pl.Series, pl.Series]:
    """Обчислює відстань до порога та потрапляння у смугу 1% для кожного рядка вибірки."""
    distances: list[float | None] = []
    bands: list[int | None] = []

    for row in joined.select(_THRESHOLD_EVAL_COLUMNS).iter_rows(named=True):
        distance, in_band = _threshold_features(row, row["regime_date"], ladders, floors)
        distances.append(distance)
        bands.append(in_band)

    return (
        pl.Series("distance_to_salient_threshold", distances, dtype=pl.Float64),
        pl.Series("in_salient_band_1pct", bands, dtype=pl.Int8),
    )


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
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    supplier_history_sql: Path = _SUPPLIER_HISTORY_SQL,
    pair_history_sql: Path = _PAIR_HISTORY_SQL,
    pair_history_path: Path | None = None,
) -> IndicatorsReport:
    """Будує вектор індикаторів ind_tender, параметри скейлера та оновлює реєстр ознак."""
    emitted = _emitted(feature_set_version)
    scaled_features = _scaled_features(feature_set_version)
    schema = _parquet_schema(feature_set_version)
    is_v1 = feature_set_version is FeatureSetVersion.V1
    has_pair_history = FeatureSetVersion.V3 in _released(feature_set_version)

    thresholds_csv = external_dir / "thresholds.csv"
    placeholders_csv = external_dir / "edrpou_placeholders.csv"
    inputs: dict[str, Path | None] = {
        "silver": silver_path,
        "splitting_sql": splitting_sql,
        "concentration_sql": concentration_sql,
        "thresholds": thresholds_csv,
        "edrpou_placeholders": placeholders_csv,
    }
    if not is_v1:
        inputs["supplier_history_sql"] = supplier_history_sql
    if has_pair_history:
        inputs["pair_history"] = pair_history_path if pair_history_path is not None else pair_history_sql

    _validate_inputs(out_path, scaler_path, inputs, feature_set_version)

    threshold_rows = load_threshold_rows(thresholds_csv)
    resolver = ThresholdResolver(threshold_rows)
    blackout_months = _deferred_calendar_months(threshold_rows)
    placeholders = load_edrpou_placeholders(placeholders_csv)
    hashed_zero = _hash_code(_ZERO_NATURAL_PERSON, pii_hash_pepper.get_secret_value())
    placeholder_literals, placeholder_patterns = _placeholder_rules(placeholders, hashed_zero)
    supplier_filter = _supplier_filter_sql(placeholder_literals, placeholder_patterns)

    sampler = MemorySampler("indicators-mem-sampler")
    started = time.perf_counter()
    sampler.start()
    try:
        _check_silver_schema(silver_path, feature_set_version)
        lazy_silver = pl.scan_parquet(silver_path)
        n_rows = int(lazy_silver.select(pl.len()).collect().item())

        _check_scaler_version_early(scaler_path, lazy_silver, train_start, train_end)

        vocabularies: dict[str, CategoryVocabulary] = {}
        vocabulary_path: Path | None = None
        if not is_v1:
            vocabularies = _fit_vocabularies(lazy_silver, train_start, train_end, scaler_version)
            vocabulary_path = scaler_path.with_name(
                f"category_vocabulary_{scaler_version}_{feature_set_version.value}.json"
            )
            _write_vocabularies(vocabulary_path, vocabularies)

        v2_stage: TemporaryDirectory[str] | None = None
        v2_paths: list[Path] = []
        if not is_v1:
            v2_stage = TemporaryDirectory()
            v2_paths = _materialize_v2_stages(
                silver_path=silver_path,
                supplier_history_sql=supplier_history_sql,
                pair_history_sql=pair_history_sql,
                pair_history_path=pair_history_path,
                resolver=resolver,
                supplier_filter=supplier_filter,
                vocabularies=vocabularies,
                has_pair_history=has_pair_history,
                with_threshold_bands=FeatureSetVersion.V4 in _released(feature_set_version),
                n_rows=n_rows,
                tmp_dir=v2_stage.name,
            )

        days = [
            day
            for day in lazy_silver.select(pl.col("regime_date").unique()).collect().get_column("regime_date").to_list()
            if day is not None
        ]
        ladders = {day: resolver.salient_thresholds(day) for day in days}
        floors = {day: resolver.floor_disclosure(day) for day in days}
        multi_lot_rows = int(
            lazy_silver.select(
                ((pl.col("value_source") == _LOT_VALUE_SOURCE) & (pl.col("n_lots") > 1)).fill_null(value=False).sum()
            )
            .collect()
            .item()
        )

        splitting_df = _splitting_features(
            silver_path, splitting_sql, resolver, placeholders, placeholder_literals, placeholder_patterns
        )
        concentration = _concentration_sweep(
            silver_path, concentration_window_days, placeholder_literals, placeholder_patterns
        )
        left_censored_rows = int(concentration.get_column("left_censored").fill_null(value=False).sum())

        dating_focal = concentration.select("tender_id", "buyer_hhi_window")
        dating_shift = _dating_shift(silver_path, concentration_window_days, supplier_filter, dating_focal)
        dating_sensitivity = _dating_sensitivity(silver_path, concentration_window_days, supplier_filter, dating_focal)

        silver = _read_silver(silver_path, feature_set_version)
        temporal_df, out_of_span_rows, signed_rows = _temporal_features(silver, floors, blackout_months)

        joined = (
            silver.join(splitting_df, left_on="id", right_on="tender_id", how="left")
            .join(concentration.drop("left_censored"), left_on="id", right_on="tender_id", how="left")
            .join(temporal_df, left_on="id", right_on="tender_id", how="left")
        )
        del silver, splitting_df, concentration, temporal_df

        joined = joined.with_columns(
            [pl.lit(None, dtype=schema[name]).alias(name) for name in emitted if FEATURES[name].deferred]
        )

        dist_series, band_series = _evaluate_threshold_series(joined, ladders, floors)
        joined = joined.with_columns(dist_series, band_series)
        del dist_series, band_series

        if not is_v1:
            joined = joined.select("id", "regime_date", *_emitted(FeatureSetVersion.V1))
            for stage_path in v2_paths:
                v2_frame = pl.read_parquet(stage_path)
                joined = joined.join(v2_frame, left_on="id", right_on="tender_id", how="left")
                del v2_frame

            joined = joined.with_columns(
                [
                    pl.lit(None, dtype=schema[name]).alias(name)
                    for name in emitted
                    if FEATURES[name].deferred and name not in joined.columns
                ]
            )

        if v2_stage is not None:
            v2_stage.cleanup()
        del v2_paths

        train_selection = joined.filter(pl.col("regime_date").is_between(train_start, train_end)).select(
            scaled_features
        )
        train_input_height = train_selection.height

        params = fit_robust_scaler(train_selection.iter_rows(named=True), scaled_features, version=scaler_version)
        post_medians = _post_scaling_medians(train_selection.iter_rows(named=True), params)
        del train_selection
        _write_scaler(scaler_path, params)

        frame = joined.select(pl.col("id").alias("tender_id"), *emitted)
        del joined
        _write_parquet(frame, out_path, feature_set_version)
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        registry_path.write_text(render_feature_registry(), encoding="utf-8", newline="\n")

        null_counts = frame.null_count().row(0, named=True)
        null_share = {name: (int(null_counts[name]) / n_rows if n_rows else 0.0) for name in emitted}
        internal = frozenset(feature_space(LabelProvenance.INTERNAL))
        duration_s = time.perf_counter() - started

        return IndicatorsReport(
            total_rows=n_rows,
            train_window_rows=train_input_height,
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
                for name in scaled_features
            },
            scaler_n_fit_rows=params.n_fit_rows,
            post_scaling_train_medians=post_medians,
            features_outside_internal_space=[name for name in emitted if name not in internal],
            dating_shift=dating_shift,
            dating_sensitivity=dating_sensitivity,
            out_path=str(out_path),
            scaler_path=str(scaler_path),
            registry_path=str(registry_path),
            duration_s=duration_s,
            peak_memory_bytes=sampler.peak,
            feature_set_version=feature_set_version.value,
            vocabulary_path=None if vocabulary_path is None else str(vocabulary_path),
        )
    except _STAGE_ERRORS as exc:
        raise SchemaError(f"Indicators: не вдалося побудувати ind_tender ({_brief(exc)})") from exc
    finally:
        sampler.stop()


def _check_silver_schema(path: Path, version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION) -> None:
    """Перевіряє наявність усіх обов'язкових колонок silver-таблиці перед початком конвеєра."""
    try:
        present = set(pl.scan_parquet(path).collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({_brief(exc)})") from exc

    absent = sorted(set(_silver_columns(version)) - present)
    if absent:
        raise SchemaError(f"silver/tenders.parquet: бракує колонок {', '.join(absent)}")


def _read_silver(path: Path, version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION) -> pl.DataFrame:
    """Зчитує необхідні для базових індикаторів колонки silver-таблиці."""
    _check_silver_schema(path, version)
    return pl.scan_parquet(path).select(_SILVER_COLUMNS).collect()


def _threshold_features(
    row: Mapping[str, Any], day: date | None, ladders: Mapping[date, tuple[int, ...]], floors: Mapping[date, str | None]
) -> tuple[float | None, int | None]:
    """Обчислює відстань до регуляторного порога та індикатор 1% зони з урахуванням виключень."""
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


def _is_multi_lot_value(row: Mapping[str, Any]) -> bool:
    """Визначає, чи є вартість закупівлі сумою кількох лотів."""
    n_lots = row["n_lots"]
    return row["value_source"] == _LOT_VALUE_SOURCE and n_lots is not None and n_lots > 1


def _splitting_features(
    silver_path: Path,
    sql_path: Path,
    resolver: ThresholdResolver,
    placeholders: list[PlaceholderRule],
    placeholder_literals: frozenset[str],
    placeholder_patterns: tuple[str, ...],
) -> pl.DataFrame:
    """Обчислює довжину серії закупівель та факт перетину порога дроблення."""
    frame = splitting_stage_frame(silver_path, sql_path)
    ids = frame.get_column("id").to_list()
    raw_suppliers = frame.get_column("supplier_id").to_list()
    rule_literals, rule_patterns = _extract_exclude_matchers(placeholders)
    patterns = (*rule_patterns, *(compile_placeholder_pattern(pattern) for pattern in placeholder_patterns))
    records = splitting_records(frame, resolver, placeholder_literals | rule_literals, patterns)

    lengths: list[int | None] = []
    crosses_flags: list[int | None] = []

    for raw_supplier, record in zip(raw_suppliers, records, strict=True):
        if (
            _is_placeholder_code(raw_supplier, placeholder_literals, placeholder_patterns)
            or splitting_exclusions(record)
            or record.series_length is None
            or record.series_max_value_kop is None
            or record.threshold_kop is None
        ):
            lengths.append(None)
            crosses_flags.append(None)
        else:
            crosses = splitting_crosses(record.series_max_value_kop, record.threshold_kop)
            lengths.append(record.series_length)
            crosses_flags.append(1 if crosses else 0)

    return pl.DataFrame(
        {"tender_id": ids, "series_length": lengths, "series_sum_crosses_threshold": crosses_flags},
        schema={"tender_id": pl.String, "series_length": pl.Int64, "series_sum_crosses_threshold": pl.Int8},
    )
