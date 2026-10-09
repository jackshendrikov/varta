import hashlib
import hmac
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import polars as pl
from pydantic import SecretStr

from varta.core.crypto import hash_code as _hash_code
from varta.core.diagnostics import MemorySampler
from varta.core.exceptions import IngestError, SchemaError
from varta.core.sql_utils import as_literal as _as_literal
from varta.domain.features import (
    FEATURES,
    CategoryVocabulary,
    FeatureGroup,
    FeatureSetVersion,
    category_vocabulary_from_dict,
    category_vocabulary_to_dict,
)
from varta.domain.indicators.supplier_history import left_censor_window
from varta.domain.thresholds import ThresholdResolver
from varta.services.etl.external import load_edrpou_placeholders, load_threshold_rows

from ._constants import _CONCENTRATION_FLOOR, _DEFERRED, _STAGE_ERRORS, _ZERO_NATURAL_PERSON, _parquet_schema
from ._db import _PAIR_HISTORY_MEMORY_LIMIT, _SUPPLIER_HISTORY_MEMORY_LIMIT, _bounded_connection, _brief
from ._scaling import _placeholder_rules, _supplier_filter_sql

__all__ = [
    "HistoryFeaturesReport",
    "_check_pair_history_artifact",
    "_pair_history_names",
    "_supplier_history_frame",
    "_write_pair_history",
    "build_pair_history",
    "read_vocabularies",
    "validate_pair_history_artifact",
]

_REQUIRED_SILVER_COLUMNS: Final[frozenset[str]] = frozenset(
    {"id", "buyer_id", "supplier_id", "currency", "regime_date", "award_value_kop", "disclosure", "enriched"}
)


def _supplier_history_frame(
    silver_path: Path, sql_path: Path, resolver: ThresholdResolver, supplier_filter: str
) -> pl.DataFrame:
    """Обчислює метрики історії постачальника через віконні функції SQL над таблицею silver."""
    window_start, window_end = left_censor_window(resolver)
    template = sql_path.read_text(encoding="utf-8")
    with TemporaryDirectory() as tmp_dir:
        stage_path = Path(tmp_dir) / "supplier_history.parquet"
        sql = (
            template.replace("__SILVER__", _as_literal(silver_path))
            .replace("__STAGE__", _as_literal(stage_path))
            .replace("__SUPPLIER_FILTER__", supplier_filter)
            .replace("__CENSOR_START__", window_start.isoformat())
            .replace("__CENSOR_END__", window_end.isoformat())
        )
        connection = _bounded_connection(tmp_dir, memory_limit=_SUPPLIER_HISTORY_MEMORY_LIMIT)
        try:
            connection.execute(sql)
        finally:
            connection.close()
        return pl.read_parquet(stage_path).select(
            pl.col("id").alias("tender_id"),
            pl.col("observed_age_days").cast(pl.Float64).alias("supplier_observed_age_days"),
            pl.col("support").cast(pl.Int64).alias("supplier_history_support"),
            pl.col("left_censored").cast(pl.Int8).alias("supplier_left_censored"),
            pl.col("no_previous_history").cast(pl.Int8).alias("supplier_no_previous_history"),
        )


def _pair_history_names() -> tuple[str, ...]:
    """Повертає назви колонок ознак історії пари в порядку визначення в реєстрі."""
    return tuple(name for name, spec in FEATURES.items() if spec.group is FeatureGroup.PAIR_HISTORY)


def _write_pair_history(
    silver_path: Path,
    sql_path: Path,
    resolver: ThresholdResolver,
    supplier_filter: str,
    out_path: Path,
    focal_ids_path: Path | None = None,
) -> None:
    """Генерує та зберігає індикатори історії взаємодії замовника і постачальника у Parquet."""
    window_start, window_end = left_censor_window(resolver)
    focal_filter = (
        "TRUE"
        if focal_ids_path is None
        else f"id IN (SELECT tender_id FROM read_parquet('{_as_literal(focal_ids_path)}'))"
    )
    template = sql_path.read_text(encoding="utf-8")
    schema = _parquet_schema(FeatureSetVersion.V3)
    with TemporaryDirectory() as tmp_dir:
        stage_path = Path(tmp_dir) / "pair_history.parquet"
        sql = (
            template.replace("__SILVER__", _as_literal(silver_path))
            .replace("__STAGE__", _as_literal(stage_path))
            .replace("__SUPPLIER_FILTER__", supplier_filter)
            .replace("__FOCAL_FILTER__", focal_filter)
            .replace("__FRAME_START__", _CONCENTRATION_FLOOR.isoformat())
            .replace("__CENSOR_START__", window_start.isoformat())
            .replace("__CENSOR_END__", window_end.isoformat())
        )
        connection = _bounded_connection(tmp_dir, memory_limit=_PAIR_HISTORY_MEMORY_LIMIT)
        try:
            connection.execute(sql)
        finally:
            connection.close()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_name(f"{out_path.name}.tmp")
        pl.scan_parquet(stage_path).select(
            pl.col("id").alias("tender_id"), *(pl.col(name).cast(schema[name]) for name in _pair_history_names())
        ).sink_parquet(tmp_out, compression="zstd", metadata={"varta_feature_set_version": FeatureSetVersion.V3.value})
        tmp_out.replace(out_path)


@dataclass(slots=True, frozen=True)
class HistoryFeaturesReport:
    """Зберігає показники покриття та діагностики процесу побудови ознак історії пари."""

    scope: str
    n_rows: int
    null_share: dict[str, float]
    deferred_rows: int
    deferred_share: float
    deferred_all_null_share: float | None
    ineligible_non_deferred_rows: int
    censored_share: dict[str, float | None]
    enriched_rows: int
    enriched_multi_supplier_rows: int | None
    enriched_multi_supplier_share: float | None
    invariant_violations: dict[str, int]
    input_sha256: dict[str, str]
    out_sha256: str
    out_path: str
    out_bytes: int
    duration_s: float
    peak_memory_bytes: int
    feature_set_version: str = FeatureSetVersion.V3.value

    def as_metrics(self) -> dict[str, Any]:
        """Формує словник зведених метрик для серіалізації у звіт."""
        return {
            "feature_set_version": self.feature_set_version,
            "scope": self.scope,
            "n_rows": self.n_rows,
            "null_share": self.null_share,
            "deferred_rows": self.deferred_rows,
            "deferred_share": self.deferred_share,
            "deferred_all_null_share": self.deferred_all_null_share,
            "ineligible_non_deferred_rows": self.ineligible_non_deferred_rows,
            "censored_share_among_eligible": self.censored_share,
            "enriched_rows": self.enriched_rows,
            "enriched_multi_supplier_rows": self.enriched_multi_supplier_rows,
            "enriched_multi_supplier_share": self.enriched_multi_supplier_share,
            "invariant_violations": self.invariant_violations,
            "input_sha256": self.input_sha256,
            "out_sha256": self.out_sha256,
            "out_path": self.out_path,
            "out_bytes": self.out_bytes,
            "duration_s": self.duration_s,
            "peak_memory_bytes": self.peak_memory_bytes,
            "peak_memory_mb": self.peak_memory_bytes / 1024 / 1024,
        }


def build_pair_history(
    silver_path: Path,
    external_dir: Path,
    sql_path: Path,
    out_path: Path,
    *,
    pii_hash_pepper: SecretStr,
    focal_ids_path: Path | None = None,
) -> HistoryFeaturesReport:
    """Будує таблицю ознак історії взаємодії замовника і постачальника та формує діагностичний звіт."""
    thresholds_csv = external_dir / "thresholds.csv"
    placeholders_csv = external_dir / "edrpou_placeholders.csv"
    inputs = {
        "silver": silver_path,
        "pair_history_sql": sql_path,
        "thresholds": thresholds_csv,
        "edrpou_placeholders": placeholders_csv,
    }
    if focal_ids_path is not None:
        inputs["focal_ids"] = focal_ids_path

    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"PairHistory: не знайдено вхідних файлів: {', '.join(missing)}")

    resolver = ThresholdResolver(load_threshold_rows(thresholds_csv))
    hashed_zero = _hash_code(_ZERO_NATURAL_PERSON, pii_hash_pepper.get_secret_value())
    literals, patterns = _placeholder_rules(load_edrpou_placeholders(placeholders_csv), hashed_zero)
    supplier_filter = _supplier_filter_sql(literals, patterns)

    sampler = MemorySampler("indicators-mem-sampler")
    started = time.perf_counter()
    sampler.start()
    try:
        _check_pair_history_silver(silver_path)
        _write_pair_history(silver_path, sql_path, resolver, supplier_filter, out_path, focal_ids_path)
        coverage = _pair_history_coverage(out_path, silver_path)
        input_sha256 = {name: _sha256(path) for name, path in inputs.items()}
        out_sha256 = _sha256(out_path)
        duration_s = time.perf_counter() - started
        return HistoryFeaturesReport(
            scope="full" if focal_ids_path is None else "pilot",
            **coverage,
            input_sha256=input_sha256,
            out_sha256=out_sha256,
            out_path=str(out_path),
            out_bytes=out_path.stat().st_size,
            duration_s=duration_s,
            peak_memory_bytes=sampler.peak,
        )
    except _STAGE_ERRORS as exc:
        raise SchemaError(f"PairHistory: не вдалося побудувати ознаки історії пари ({_brief(exc)})") from exc
    finally:
        sampler.stop()


def _check_pair_history_silver(path: Path) -> None:
    """Перевіряє наявність обов'язкових колонок у silver-таблиці перед побудовою історії пари."""
    present = set(pl.scan_parquet(path).collect_schema().names())
    absent = sorted(_REQUIRED_SILVER_COLUMNS - present)
    if absent:
        raise SchemaError(f"silver/tenders.parquet: бракує колонок {', '.join(absent)}")


def _check_pair_history_artifact(path: Path, *, expected_rows: int) -> None:
    """Перевіряє відповідність схеми та кількості рядків у збереженому артефакті історії."""
    expected = {"tender_id", *_pair_history_names()}
    frame = pl.scan_parquet(path)
    present = set(frame.collect_schema().names())
    if present != expected:
        missing = sorted(expected - present)
        extra = sorted(present - expected)
        raise SchemaError(
            f"pair_history_v3.parquet: неправильна схема (бракує: {missing or '-'}; зайві: {extra or '-'})"
        )
    rows = int(frame.select(pl.len()).collect().item())
    if rows != expected_rows:
        raise SchemaError(
            f"pair_history_v3.parquet: {rows} рядків, очікувалося {expected_rows}; "
            "перебудуйте `varta etl history-features` на поточному silver"
        )


def validate_pair_history_artifact(pair_path: Path, metrics_path: Path, silver_path: Path) -> None:
    """Перевіряє цілісність та відповідність артефакту історії поточному стану silver-даних."""
    missing = [str(path) for path in (pair_path, metrics_path) if not path.exists()]
    if missing:
        raise IngestError(
            f"Indicators V3: спочатку виконайте `varta etl history-features`; не знайдено {', '.join(missing)}"
        )
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        expected_silver = payload["input_sha256"]["silver"]
        expected_out = payload["out_sha256"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SchemaError(
            "Indicators V3: history_features.json не містить повного контракту відтворюваності; "
            "перебудуйте `varta etl history-features`"
        ) from exc
    if payload.get("scope") != "full" or payload.get("feature_set_version") != FeatureSetVersion.V3.value:
        raise SchemaError("Indicators V3: потрібен повний history_features.json для feature set v3")
    if not hmac.compare_digest(str(expected_silver), _sha256(silver_path)):
        raise SchemaError(
            "Indicators V3: pair_history_v3.parquet побудовано з іншого silver; повторіть `varta etl history-features`"
        )
    if not hmac.compare_digest(str(expected_out), _sha256(pair_path)):
        raise SchemaError(
            "Indicators V3: pair_history_v3.parquet не збігається з history_features.json; "
            "повторіть `varta etl history-features`"
        )


def _build_history_invariant_expressions(names: tuple[str, ...], censored: tuple[str, ...]) -> dict[str, pl.Expr]:
    """Створює перевіркові вирази для бізнес-інваріантів показників історії пари."""
    non_negative = tuple(
        name
        for name in names
        if name.startswith(
            (
                "pair_prior_count_",
                "pair_prior_value_kop_",
                "buyer_supplier_diversity_",
                "supplier_buyer_diversity_",
                "buyer_history_support_",
            )
        )
    )
    shares = tuple(name for name in names if name.startswith("supplier_share_in_buyer_"))
    binaries = (*censored, "pair_first_time")

    violations: dict[str, pl.Expr] = {
        **{f"negative_{name}": pl.col(name) < 0 for name in non_negative},
        **{f"outside_unit_interval_{name}": (pl.col(name) < 0) | (pl.col(name) > 1) for name in shares},
        **{f"invalid_binary_{name}": pl.col(name).is_not_null() & ~pl.col(name).is_in([0, 1]) for name in binaries},
        "pair_count_90d_exceeds_365d": pl.col("pair_prior_count_90d") > pl.col("pair_prior_count_365d"),
        "pair_value_90d_exceeds_365d": pl.col("pair_prior_value_kop_90d") > pl.col("pair_prior_value_kop_365d"),
        "buyer_diversity_90d_exceeds_365d": (
            pl.col("buyer_supplier_diversity_90d") > pl.col("buyer_supplier_diversity_365d")
        ),
        "supplier_diversity_90d_exceeds_365d": (
            pl.col("supplier_buyer_diversity_90d") > pl.col("supplier_buyer_diversity_365d")
        ),
        "buyer_support_90d_exceeds_365d": pl.col("buyer_history_support_90d") > pl.col("buyer_history_support_365d"),
        "first_time_with_last_day": (pl.col("pair_first_time") == 1) & pl.col("pair_days_since_last").is_not_null(),
        "known_pair_without_last_day": (pl.col("pair_first_time") == 0) & pl.col("pair_days_since_last").is_null(),
        "non_positive_days_since_last": pl.col("pair_days_since_last") <= 0,
    }
    return violations


def _pair_history_coverage(out_path: Path, silver_path: Path) -> dict[str, Any]:
    """Обчислює зведені частки пропусків та порушень інваріантів для ознак історії пари."""
    names = _pair_history_names()
    silver_columns = pl.scan_parquet(silver_path).collect_schema().names()
    has_suppliers = "supplier_ids" in silver_columns
    multi = (pl.col("supplier_ids").list.len() > 1).fill_null(value=False) if has_suppliers else pl.lit(value=False)

    silver = pl.scan_parquet(silver_path).select(
        pl.col("id").alias("tender_id"),
        (pl.col("disclosure") == _DEFERRED).fill_null(value=False).alias("_deferred"),
        pl.col("enriched").fill_null(value=False).alias("_enriched"),
        multi.alias("_multi"),
    )
    frame = pl.scan_parquet(out_path).join(silver, on="tender_id", how="left")
    censored = tuple(name for name in names if name.startswith("pair_window_censored_"))
    all_null = pl.all_horizontal(pl.col(name).is_null() for name in names)
    violations = _build_history_invariant_expressions(names, censored)

    row = (
        frame.select(
            pl.len().alias("n"),
            *(pl.col(name).is_null().sum().alias(f"null|{name}") for name in names),
            pl.col("_deferred").sum().alias("deferred"),
            (pl.col("_deferred") & all_null).sum().alias("deferred_all_null"),
            (~pl.col("_deferred") & all_null).sum().alias("ineligible"),
            pl.col("_enriched").sum().alias("enriched"),
            (pl.col("_enriched") & pl.col("_multi")).sum().alias("enriched_multi"),
            *(pl.col(name).cast(pl.Float64).mean().alias(f"censored|{name}") for name in censored),
            *(expr.fill_null(value=False).sum().alias(f"violation|{name}") for name, expr in violations.items()),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )

    n = int(row["n"])
    deferred = int(row["deferred"])
    enriched = int(row["enriched"])
    return {
        "n_rows": n,
        "null_share": {name: (int(row[f"null|{name}"]) / n if n else 0.0) for name in names},
        "deferred_rows": deferred,
        "deferred_share": deferred / n if n else 0.0,
        "deferred_all_null_share": int(row["deferred_all_null"]) / deferred if deferred else None,
        "ineligible_non_deferred_rows": int(row["ineligible"]),
        "censored_share": {name: row[f"censored|{name}"] for name in censored},
        "enriched_rows": enriched,
        "enriched_multi_supplier_rows": int(row["enriched_multi"]) if has_suppliers else None,
        "enriched_multi_supplier_share": int(row["enriched_multi"]) / enriched if has_suppliers and enriched else None,
        "invariant_violations": {name: int(row[f"violation|{name}"]) for name in violations},
    }


def _sha256(path: Path) -> str:
    """Обчислює хеш SHA-256 файлу в потоковому режимі."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_vocabularies(path: Path, vocabularies: Mapping[str, CategoryVocabulary]) -> None:
    """Зберігає словники категорій у JSON-файл за умови відсутності змін у їхньому вмісті."""
    payload = json.dumps(
        {name: category_vocabulary_to_dict(vocabulary) for name, vocabulary in sorted(vocabularies.items())},
        ensure_ascii=False,
        indent=2,
    )
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise IngestError(f"Indicators: {path.name} уже існує з іншими словниками - підніми SCALER_VERSION")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8", newline="\n")


def read_vocabularies(path: Path) -> dict[str, CategoryVocabulary]:
    """Зчитує збережені словники категорій із JSON-файлу."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {name: category_vocabulary_from_dict(data) for name, data in raw.items()}
