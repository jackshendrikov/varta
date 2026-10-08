import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path
from statistics import median
from typing import Final

import polars as pl

from varta.core.exceptions import IngestError
from varta.domain.features import (
    DEFAULT_FEATURE_SET_VERSION,
    CategoryVocabulary,
    FeatureSetVersion,
    RobustScalerParams,
    apply_robust_scaler,
    fit_category_vocabulary,
    robust_scaler_from_dict,
    robust_scaler_to_dict,
)
from varta.domain.scoring.support import THRESHOLD_BAND_FEATURES, THRESHOLD_RATIO_BAND_EDGES
from varta.services.etl.external import PlaceholderRule

from ._constants import (
    _ABSENT_CODE,
    _DEFERRED,
    _EXCLUDE_ACTION,
    _KOPIYKY_PER_UAH,
    _LOT_VALUE_SOURCE,
    _NOT_ENRICHED_CODE,
    _STRUCTURAL_CATEGORICALS,
    _UAH,
    _UNKNOWN_CODE,
)
from ._db import _sql_quote

__all__ = [
    "_check_scaler_version_early",
    "_context_frame",
    "_fit_vocabularies",
    "_is_placeholder_code",
    "_placeholder_rules",
    "_post_scaling_medians",
    "_supplier_filter_sql",
    "_write_parquet",
    "_write_scaler",
    "amount_context_exprs",
    "threshold_band_exprs",
]

_CONTEXT_FRAME_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "regime_date",
    "currency",
    "tender_value_kop",
    "value_source",
    "n_lots",
    "threshold_ambiguous",
    "threshold_applied_kop",
    "threshold_applicable",
    "enriched",
    "category",
    "cpv2",
    "cpv4",
    "procurement_method_type",
    "procuring_entity_kind",
    "procuring_entity_region",
    "disclosure",
)


def _post_scaling_medians(
    train_input: Iterable[Mapping[str, float | None]], params: RobustScalerParams
) -> dict[str, float | None]:
    """Обчислює медіани нормалізованих ознак на вибірці навчального вікна."""
    collected: dict[str, list[float]] = {name: [] for name in params.feature_names}
    for row in train_input:
        for name, value in apply_robust_scaler(row, params).items():
            if value is not None:
                collected[name].append(value)
    return {name: (median(values) if values else None) for name, values in collected.items()}


def _placeholder_rules(placeholders: list[PlaceholderRule], hashed_zero: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """Формує множину точних значень і патернів для виключення технічних кодів постачальників."""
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
    """Визначає, чи є код постачальника порожнім або технічною заглушкою."""
    if not code:
        return True
    return code in literals or any(re.search(pattern, code) for pattern in patterns)


def _supplier_filter_sql(literals: frozenset[str], patterns: tuple[str, ...]) -> str:
    """Генерує SQL-предикат DuckDB для виключення постачальників-заглушок."""
    conditions = ["supplier_id IS NOT NULL", "supplier_id <> ''"]
    conditions.extend(f"supplier_id <> '{_sql_quote(value)}'" for value in sorted(literals))
    conditions.extend(f"NOT regexp_matches(supplier_id, '{_sql_quote(pattern)}')" for pattern in patterns)
    return f"({' AND '.join(conditions)})"


def _check_scaler_version_early(path: Path, lazy_silver: pl.LazyFrame, train_start: date, train_end: date) -> None:
    """Перевіряє сумісність збереженого артефакту скейлера з поточним навчальним вікном."""
    if not path.exists():
        return
    existing = robust_scaler_from_dict(json.loads(path.read_text(encoding="utf-8")))
    train_row_count = int(
        lazy_silver.filter(pl.col("regime_date").is_between(train_start, train_end)).select(pl.len()).collect().item()
    )
    if existing.n_fit_rows != train_row_count:
        raise IngestError(
            f"Indicators: {path.name} уже існує для версії '{existing.version}' з n_fit_rows="
            f"{existing.n_fit_rows}, а поточне навчальне вікно дає {train_row_count} рядків - "
            "підніми SCALER_VERSION (файл версії незмінний)"
        )


def _write_scaler(path: Path, params: RobustScalerParams) -> None:
    """Зберігає параметри скейлера в JSON-файл за умови валідності версії та ідемпотентності."""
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


def _write_parquet(
    frame: pl.DataFrame, out_path: Path, version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION
) -> None:
    """Зберігає DataFrame у формат Parquet через проміжний файл з метаданими версії."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    frame.write_parquet(tmp_path, compression="zstd", metadata={"varta_feature_set_version": version.value})
    tmp_path.replace(out_path)


def _is_filled(column: pl.Expr) -> pl.Expr:
    """Перевіряє, що рядковий вираз не є NULL та не складається виключно з пробілів."""
    return column.is_not_null() & (column.str.strip_chars() != "")


def _pad_code(column: str, width: int) -> pl.Expr:
    """Доповнює рядковий код нулями зліва до вказаної фіксованої ширини."""
    return pl.col(column).cast(pl.String).str.pad_start(width, "0")


_CATEGORY_SOURCES: Final[dict[str, Callable[[], pl.Expr]]] = {
    "category_code": lambda: pl.col("category"),
    "cpv2_code": lambda: _pad_code("cpv2", 2),
    "cpv4_code": lambda: _pad_code("cpv4", 4),
    "method_code": lambda: pl.col("procurement_method_type"),
    "entity_kind_code": lambda: pl.col("procuring_entity_kind"),
    "disclosure_code": lambda: pl.col("disclosure"),
    "month": lambda: pl.col("regime_date").dt.strftime("%m"),
    "buyer_region_code": lambda: pl.col("procuring_entity_region"),
}


def _fit_vocabularies(
    lazy_silver: pl.LazyFrame, train_start: date, train_end: date, version: str
) -> dict[str, CategoryVocabulary]:
    """Підбирає словники числових кодів категорійних ознак на навчальному зрізі даних."""
    train = lazy_silver.filter(pl.col("regime_date").is_between(train_start, train_end))
    n_train = int(train.select(pl.len()).collect().item())
    vocabularies: dict[str, CategoryVocabulary] = {}

    for feature, source in _CATEGORY_SOURCES.items():
        values = train.select(source().alias("v")).filter(_is_filled(pl.col("v")))
        distinct = values.unique().collect().get_column("v").to_list()
        observed = int(values.select(pl.len()).collect().item())
        fitted = fit_category_vocabulary(distinct, feature_name=feature, version=version)
        vocabularies[feature] = replace(fitted, n_fit_rows=n_train, n_observed=observed)

    return vocabularies


def _encode_category(feature: str, vocabulary: CategoryVocabulary) -> pl.Expr:
    """Кодує категорійну колонку відповідними числовими ідентифікаторами зі словника."""
    value = _CATEGORY_SOURCES[feature]()
    if vocabulary.codes:
        mapped = value.replace_strict(
            list(vocabulary.codes), list(vocabulary.codes.values()), default=_UNKNOWN_CODE, return_dtype=pl.Int32
        )
    else:
        mapped = pl.lit(_UNKNOWN_CODE, dtype=pl.Int32)

    expr = pl.when(_is_filled(value)).then(mapped).otherwise(pl.lit(_ABSENT_CODE, dtype=pl.Int32))
    if feature in _STRUCTURAL_CATEGORICALS:
        expr = (
            pl.when(pl.col("enriched").fill_null(value=False))
            .then(expr)
            .otherwise(pl.lit(_NOT_ENRICHED_CODE, dtype=pl.Int32))
        )
    return expr.alias(feature)


def _uah_value_expr() -> pl.Expr:
    """Формує предикат гривневої невід'ємної суми."""
    value = pl.col("tender_value_kop")
    return (pl.col("currency") == _UAH) & value.is_not_null() & (value >= 0)


def _ratio_ok_expr() -> pl.Expr:
    """Формує предикат, за якого сума співставна з додатним застосовним порогом."""
    multi_lot = ((pl.col("value_source") == _LOT_VALUE_SOURCE) & (pl.col("n_lots") > 1)).fill_null(value=False)

    return (
        _uah_value_expr()
        & pl.col("threshold_applicable").fill_null(value=False)
        & ~pl.col("threshold_ambiguous").fill_null(value=False)
        & ~multi_lot
        & ~(pl.col("disclosure") == _DEFERRED).fill_null(value=False)
        & (pl.col("threshold_applied_kop") > 0).fill_null(value=False)
    )


def amount_context_exprs() -> tuple[pl.Expr, pl.Expr]:
    """Формує вирази логарифма суми та відношення суми закупівлі до відповідного порога."""
    value = pl.col("tender_value_kop")
    threshold = pl.col("threshold_applied_kop")

    return (
        pl.when(_uah_value_expr())
        .then((value.cast(pl.Float64) / _KOPIYKY_PER_UAH).log1p())
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("log_amount"),
        pl.when(_ratio_ok_expr())
        .then(value.cast(pl.Float64) / threshold.cast(pl.Float64))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("amount_to_threshold_ratio"),
    )


def threshold_band_exprs() -> tuple[pl.Expr, ...]:
    """Формує one-hot смуги відношення суми до порога; неспівставна сума дає нулі в усіх шести."""
    # Int128: добуток суми на знаменник межі не переповнює Int64 навіть на хибно великих сумах
    value = pl.col("tender_value_kop").cast(pl.Int128)
    threshold = pl.col("threshold_applied_kop").cast(pl.Int128)
    # Відношення value/threshold >= p/q порівнюється цілими value*q >= p*threshold: межа не зсувається float-похибкою
    reached = [(value * edge.denominator) >= (threshold * edge.numerator) for edge in THRESHOLD_RATIO_BAND_EDGES]
    ok = _ratio_ok_expr()
    zero = pl.lit(0, dtype=pl.Int8)
    in_band = [~reached[0], *(reached[i - 1] & ~reached[i] for i in range(1, len(reached))), reached[-1]]

    return tuple(
        pl.when(ok).then(flag.cast(pl.Int8)).otherwise(zero).alias(name)
        for name, flag in zip(THRESHOLD_BAND_FEATURES, in_band, strict=True)
    )


def _context_frame(
    silver_path: Path, vocabularies: Mapping[str, CategoryVocabulary], *, with_threshold_bands: bool = False
) -> pl.DataFrame:
    """Генерує набір ознак фінансового та предметного контексту закупівлі."""
    bands = threshold_band_exprs() if with_threshold_bands else ()
    return (
        pl.scan_parquet(silver_path)
        .select(_CONTEXT_FRAME_COLUMNS)
        .select(
            pl.col("id").alias("tender_id"),
            *amount_context_exprs(),
            *bands,
            *(_encode_category(feature, vocabularies[feature]) for feature in _CATEGORY_SOURCES),
            (~pl.col("enriched").fill_null(value=False)).cast(pl.Int8).alias("context_not_enriched"),
        )
        .collect()
    )
