import hashlib
import hmac
import json
import re
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from math import ceil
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
    DEFAULT_FEATURE_SET_VERSION,
    FEATURES,
    RESERVED_CATEGORY_CODES,
    CategoryState,
    CategoryVocabulary,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
    FeatureSource,
    LabelProvenance,
    RobustScalerParams,
    apply_robust_scaler,
    category_vocabulary_from_dict,
    category_vocabulary_to_dict,
    feature_space,
    fit_category_vocabulary,
    fit_robust_scaler,
    render_feature_registry,
    robust_scaler_from_dict,
    robust_scaler_to_dict,
)
from varta.domain.indicators.bunching import proximity
from varta.domain.indicators.concentration import herfindahl
from varta.domain.indicators.splitting import crosses_threshold as splitting_crosses
from varta.domain.indicators.splitting import exclusions as splitting_exclusions
from varta.domain.indicators.supplier_history import left_censor_window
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
# Ліва межа вікна концентрації (indicators_concentration.sql і _concentration_sweep): дані Prozorro
# в каркасі починаються з 2022-01-01, тож вікно, що виходить за неї, - ліво-цензуроване, а не помилка
_CONCENTRATION_FLOOR: Final = date(2022, 1, 1)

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

# Колонки silver, потрібні лише набору V2: без них збірка V1 працює на старіших silver-файлах.
_V2_SILVER_COLUMNS: Final = (
    "cpv2",
    "cpv4",
    "procurement_method_type",
    "procuring_entity_kind",
    "threshold_applied_kop",
    "threshold_applicable",
    "disclosure",
    "enriched",
)
_SUPPLIER_HISTORY_SQL: Final = Path(__file__).resolve().parents[4] / "sql" / "supplier_history.sql"
_PAIR_HISTORY_SQL: Final = Path(__file__).resolve().parents[4] / "sql" / "pair_history.sql"

_DATING_SEGMENTS: Final[tuple[str, ...]] = ("A", "B", "C")
_VERSIONS: Final[tuple[FeatureSetVersion, ...]] = tuple(FeatureSetVersion)
_KOPIYKY_PER_UAH: Final = 100
_UNKNOWN_CODE: Final = RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN]
_NOT_ENRICHED_CODE: Final = RESERVED_CATEGORY_CODES[CategoryState.NOT_ENRICHED]
_ABSENT_CODE: Final = RESERVED_CATEGORY_CODES[CategoryState.ABSENT]
# Ознаки, чиє поле існує лише на збагаченому зрізі: на решті рядків вони відсутні структурно, а не як пропуск
_STRUCTURAL_CATEGORICALS: Final[frozenset[str]] = frozenset({"entity_kind_code", "buyer_region_code"})


def _released(version: FeatureSetVersion) -> frozenset[FeatureSetVersion]:
    """Версії, випущені не пізніше за задану, у порядку випуску."""
    return frozenset(_VERSIONS[: _VERSIONS.index(version) + 1])


def _emitted(version: FeatureSetVersion) -> tuple[str, ...]:
    """Колонки ind_tender версії: усі не-precomputed ознаки реєстру, що входять до версії (з deferred-колонками)."""
    released = _released(version)
    return tuple(
        name
        for name, spec in FEATURES.items()
        if spec.source is not FeatureSource.PRECOMPUTED and spec.since in released
    )


def _scaled_features(version: FeatureSetVersion) -> tuple[str, ...]:
    """Ознаки під робастний скейлер версії; категорійні й бінарні нормалізації не підлягають."""
    released = _released(version)
    return tuple(
        name
        for name, spec in FEATURES.items()
        if spec.source is FeatureSource.COMPUTED
        and spec.dtype in (FeatureDtype.CONTINUOUS, FeatureDtype.COUNT)
        and not spec.deferred
        and spec.since in released
    )


def _silver_columns(version: FeatureSetVersion) -> tuple[str, ...]:
    """Колонки silver, які читає збірка версії."""
    return _SILVER_COLUMNS if version is FeatureSetVersion.V1 else (*_SILVER_COLUMNS, *_V2_SILVER_COLUMNS)


def versioned_artifact_path(path: Path, version: FeatureSetVersion) -> Path:
    """Шлях артефакту версії набору: V1 лишається як є, пізніші версії дістають суфікс _<версія> перед розширенням."""
    if version is FeatureSetVersion.V1:
        return path
    return path.with_name(f"{path.stem}_{version.value}{path.suffix}")


# Колонки ind_tender за замовчуванням (V1) - усі ознаки FEATURES версії V1, крім precomputed-агрегатів Kaggle.
_EMITTED: Final[tuple[str, ...]] = _emitted(FeatureSetVersion.V1)
# Масштабується: computed + неперервна/лічильник + не відкладена. Збагачені ознаки (days_to_award,
# supplier_age_days) теж входять - fit_robust_scaler фітується лише на train_input (навчальне вікно),
# тож розрідженість не є витоком; охоплення n_observed фіксується окремо для кожної ознаки.
_SCALED_FEATURES: Final[tuple[str, ...]] = _scaled_features(FeatureSetVersion.V1)
_STAGE_ERRORS: Final[tuple[type[Exception], ...]] = (pl.exceptions.PolarsError, duckdb.Error)


def _parquet_schema(
    version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
) -> dict[str, pl.DataType | type[pl.DataType]]:
    """Явна схема gold/indicators.parquet: бінарні - Int8, категорійні - Int32, лічильник - Int64, решта - Float64."""
    schema: dict[str, pl.DataType | type[pl.DataType]] = {"tender_id": pl.String}
    for name in _emitted(version):
        spec = FEATURES[name]
        if spec.dtype is FeatureDtype.BINARY:
            schema[name] = pl.Int8
        elif spec.dtype is FeatureDtype.CATEGORICAL:
            schema[name] = pl.Int32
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
    # Той самий зсув, але розкладений на ефект осі й ефект покриття портфеля
    dating_sensitivity: "DatingSensitivityReport"
    out_path: str
    scaler_path: str
    registry_path: str
    duration_s: float
    peak_memory_bytes: int
    feature_set_version: str = DEFAULT_FEATURE_SET_VERSION.value
    vocabulary_path: str | None = None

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
            "feature_set_version": self.feature_set_version,
            "vocabulary_path": self.vocabulary_path,
        }


@dataclass(slots=True, frozen=True)
class DatingSensitivityReport:
    """Діагностика датування HHI: осі на однаковому портфелі, покриття портфеля, поточна пара, знаменники."""

    window_days: int
    focal_rows: int
    focal_by_regime_year: dict[str, int]
    comparable_by_regime_year: dict[str, dict[str, int]]
    left_censoring: dict[str, int | float | None]
    missingness: dict[str, Any]
    future_pairs: dict[str, int | float | str | None]
    comparisons: dict[str, dict[str, Any]]
    top_k: dict[str, dict[str, dict[str, int | float | None]]]
    scope: str
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        """Метрики у форматі reports/metrics/dating_sensitivity.json."""
        return {
            "window_days": self.window_days,
            "focal_rows": self.focal_rows,
            "focal_by_regime_year": self.focal_by_regime_year,
            "comparable_by_regime_year": self.comparable_by_regime_year,
            "left_censoring": self.left_censoring,
            "missingness": self.missingness,
            "future_pairs": self.future_pairs,
            "comparisons": self.comparisons,
            "top_k": self.top_k,
            "scope": self.scope,
            "interpretation": self.interpretation,
        }


def render_dating_sensitivity_markdown(report: DatingSensitivityReport) -> str:
    """reports/tables/dating_sensitivity.md: три порівняння датувань, знаменники й стійкість top-k."""
    lines = [
        "# Діагностика датування HHI",
        "",
        f"Вікно портфеля: {report.window_days} днів. Рядків фокуса: {report.focal_rows}.",
        "",
        f"Область узагальнення: {report.scope}.",
        "",
        report.interpretation,
        "",
        "### Рядки фокуса за роком regime_date",
        "",
        "| Рік | Рядків фокуса | Спільних для axis_effect | Спільних для current_pair |",
        "|---|---|---|---|",
    ]
    for year, count in report.focal_by_regime_year.items():
        lines.append(
            f"| {year} | {count} | {report.comparable_by_regime_year['axis_effect'][year]} | "
            f"{report.comparable_by_regime_year['current_pair'][year]} |"
        )
    lines += [
        "",
        "## Порівняння датувань",
        "",
        "| Порівняння | Ліва вісь | Права вісь | n ліва | n права | n пар | Pearson | Spearman |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, block in report.comparisons.items():
        lines.append(
            f"| {name} | {block['left']} | {block['right']} | {block['n_left']} | {block['n_right']} | "
            f"{block['n']} | {_dating_cell(block['pearson'])} | {_dating_cell(block['spearman'])} |"
        )
    lines += [
        "",
        "## Знаменники",
        "",
        "| Показник | Значення |",
        "|---|---|",
        f"| Активні UAH-award | {report.missingness['active_uah_awards']} |",
        f"| З них із датою договору | {report.missingness['with_contract_date_signed']} |",
        f"| Частка без дати договору | {_dating_cell(report.missingness['missing_share'])} |",
        f"| Фокус ліво-цензурований за віссю режиму | {_dating_cell(report.left_censoring['regime_axis_share'])} |",
        f"| Фокус ліво-цензурований за віссю підпису | {_dating_cell(report.left_censoring['signed_axis_share'])} |",
        f"| Пари портфеля з відомою датою підпису | {report.future_pairs['pairs_known']} |",
        f"| З них підписані після дати фокуса | {report.future_pairs['pairs_future']} |",
        f"| Частка таких пар | {_dating_cell(report.future_pairs['share'])} |",
        "",
        "### Частка без дати договору за роком regime_date",
        "",
        "| Рік | Активні UAH-award | З датою договору | Частка без дати |",
        "|---|---|---|---|",
    ]
    for year, cell in report.missingness["by_regime_year"].items():
        lines.append(
            f"| {year} | {cell['awards']} | {cell['with_contract_date_signed']} | "
            f"{_dating_cell(cell['missing_share'])} |"
        )
    lines += [
        "",
        "## Стійкість top-k до зміни осі",
        "",
        "| Набір | Частка | k | n | Перетин | Jaccard |",
        "|---|---|---|---|---|---|",
    ]
    for pair_name, blocks in report.top_k.items():
        for label, cell in blocks.items():
            lines.append(
                f"| {pair_name} | {label} | {cell['k']} | {cell['n']} | {cell['intersection']} | "
                f"{_dating_cell(cell['jaccard'])} |"
            )
    lines += [
        "",
        "Це top-k самих значень HHI на спільній підтримці, із розв'язанням рівних значень за tender_id. "
        "Вплив концентрації на підсумковий модельний рейтинг цією діагностикою не оцінюється.",
        "",
    ]
    return "\n".join(lines)


def _dating_cell(value: float | int | str | None) -> str:
    """Клітинка таблиці: число з шістьма знаками, текстовий маркер причини або прочерк для невизначеного."""
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    return f"{value:.6f}"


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
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    supplier_history_sql: Path = _SUPPLIER_HISTORY_SQL,
    pair_history_sql: Path = _PAIR_HISTORY_SQL,
    pair_history_path: Path | None = None,
) -> IndicatorsReport:
    """silver -> вектор ознак ind_tender + models/scaler_<version>.json + реєстр ознак; склад задає версія набору.

    Версія V1 відтворює наявний склад колонок; пізніші версії пишуться в окремі файли
    (versioned_artifact_path), тож випущений артефакт не перезаписується.
    """
    emitted = _emitted(feature_set_version)
    scaled_features = _scaled_features(feature_set_version)
    schema = _parquet_schema(feature_set_version)
    is_v1 = feature_set_version is FeatureSetVersion.V1
    has_pair_history = FeatureSetVersion.V3 in _released(feature_set_version)
    if not is_v1:
        suffix = f"_{feature_set_version.value}"
        unversioned = [p.name for p in (out_path, scaler_path) if not p.stem.endswith(suffix)]
        if unversioned:
            raise IngestError(
                f"Indicators: артефакти версії {feature_set_version.value} мають закінчуватися на {suffix} "
                f"(versioned_artifact_path): {', '.join(unversioned)}"
            )
    thresholds_csv = external_dir / "thresholds.csv"
    placeholders_csv = external_dir / "edrpou_placeholders.csv"
    inputs = {
        "silver": silver_path,
        "splitting_sql": splitting_sql,
        "concentration_sql": concentration_sql,
        **({} if is_v1 else {"supplier_history_sql": supplier_history_sql}),
        **(
            {"pair_history": pair_history_path}
            if has_pair_history and pair_history_path is not None
            else {"pair_history_sql": pair_history_sql}
            if has_pair_history
            else {}
        ),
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
        _check_silver_schema(silver_path, feature_set_version)
        lazy_silver = pl.scan_parquet(silver_path)
        n_rows = int(lazy_silver.select(pl.len()).collect().item())

        # Дешева передперевірка конфлікту версії скейлера - до важких обчислень, не після них.
        # Повний збіг вмісту (єдина гарантія коректності) усе одно перевіряє _write_scaler наприкінці;
        # тут лише швидкий фільтр найчастішого випадку (інший обсяг даних під тією самою версією),
        # щоб не спалювати десятки хвилин на прогін, приречений впасти на останньому кроці запису.
        _check_scaler_version_early(scaler_path, lazy_silver, train_start, train_end)
        # Словники категорій підбираються лише на навчальному вікні й перевіряються одразу: розбіжність із
        # уже записаним файлом версії має зупинити прогін до важких обчислень
        vocabularies: dict[str, CategoryVocabulary] = {}
        vocabulary_path: Path | None = None
        if not is_v1:
            vocabularies = _fit_vocabularies(lazy_silver, train_start, train_end, scaler_version)
            vocabulary_path = scaler_path.with_name(
                f"category_vocabulary_{scaler_version}_{feature_set_version.value}.json"
            )
            _write_vocabularies(vocabulary_path, vocabularies)

        # V2-кадри обчислюємо до важких splitting/concentration і відразу скидаємо на диск.
        # Інакше вони додали б мільйони рядків до вже майже граничного піку пам'яті V1.
        v2_stage: TemporaryDirectory[str] | None = None
        v2_paths: list[Path] = []
        if not is_v1:
            v2_stage = TemporaryDirectory()
            history_path = Path(v2_stage.name) / "supplier_history.parquet"
            history_frame = _supplier_history_frame(silver_path, supplier_history_sql, resolver, supplier_filter)
            history_frame.write_parquet(history_path, compression="zstd")
            v2_paths.append(history_path)
            del history_frame
            context_path = Path(v2_stage.name) / "context.parquet"
            context_frame = _context_frame(silver_path, vocabularies)
            context_frame.write_parquet(context_path, compression="zstd")
            v2_paths.append(context_path)
            del context_frame
            if has_pair_history:
                if pair_history_path is None:
                    pair_path = Path(v2_stage.name) / "pair_history.parquet"
                    _write_pair_history(silver_path, pair_history_sql, resolver, supplier_filter, pair_path)
                else:
                    pair_path = pair_history_path
                    _check_pair_history_artifact(pair_path, expected_rows=n_rows)
                v2_paths.append(pair_path)

        # Драбини, режим розкриття й multi_lot_rows рахуються ліниво лише з потрібних колонок: повний
        # 17-колонковий silver вантажиться нижче (_read_silver) лише один раз, безпосередньо перед
        # temporal/join, щоб не жити одночасно з важкою внутрішньою роботою _splitting_features/
        # _concentration_sweep - обидві самі читають silver_path незалежно від цієї змінної, і саме
        # такий одночасний дубль (повний silver + власний внутрішній прохід concentration) на реальних
        # 12,9 млн рядків підняв пікову пам'ять до ~8,3 ГБ і впритул до системного ліміту машини.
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
        # regime-датований HHI приєднується join-ом до вузького focal-зрізу _dating_shift, а не через
        # Python dict на 12,9 млн ключів - інакше це була б п'ята повнорозмірна структура поруч
        # із трьома, що прибираються нижче, і самим rows_out.
        dating_shift = _dating_shift(
            silver_path,
            concentration_window_days,
            supplier_filter,
            concentration.select("tender_id", "buyer_hhi_window"),
        )
        dating_sensitivity = _dating_sensitivity(
            silver_path,
            concentration_window_days,
            supplier_filter,
            concentration.select("tender_id", "buyer_hhi_window"),
        )

        # Повний silver вантажиться востаннє - для temporal і join, коли важка одноразова робота
        # попередніх кроків уже завершена й звільнена.
        silver = _read_silver(silver_path, feature_set_version)
        temporal_df, out_of_span_rows, signed_rows = _temporal_features(silver, floors, blackout_months)

        # Три векторизовані left-join замість трьох Python dict на 12,9 млн ключів (split_map/conc_map/
        # temporal_map) і list[dict] rows_out: пам'ять росте пропорційно колонкам ознак, а не окремому
        # представленню "id -> кортеж значень" плюс ще один dict-merge на кожен рядок.
        joined = (
            silver.join(splitting_df, left_on="id", right_on="tender_id", how="left")
            .join(concentration.drop("left_censored"), left_on="id", right_on="tender_id", how="left")
            .join(temporal_df, left_on="id", right_on="tender_id", how="left")
        )
        del silver, splitting_df, concentration, temporal_df

        # Ознаки, спроєктовані в реєстрі, але ще не реалізовані (IND-1 категорійний варіант, local density) -
        # конвеєр емітує їх тотожно NULL, щоб контракт ind_tender лишався повним.
        joined = joined.with_columns(
            [pl.lit(None, dtype=schema[name]).alias(name) for name in emitted if FEATURES[name].deferred]
        )

        # Порогова ознака єдина лишається Python-циклом по рядках: резолвінг залежить від ladders/floors,
        # підібраних по regime_date, а не від чужого join-ключа - вектор join тут не застосовний.
        threshold_columns = (
            "tender_value_kop",
            "currency",
            "threshold_ambiguous",
            "value_source",
            "n_lots",
            "regime_date",
        )
        distances: list[float | None] = []
        bands: list[int | None] = []
        for row in joined.select(*threshold_columns).iter_rows(named=True):
            distance, in_band = _threshold_features(row, row["regime_date"], ladders, floors)
            distances.append(distance)
            bands.append(in_band)
        joined = joined.with_columns(
            pl.Series("distance_to_salient_threshold", distances, dtype=pl.Float64),
            pl.Series("in_salient_band_1pct", bands, dtype=pl.Int8),
        )
        del distances, bands

        if not is_v1:
            # До широких V2 join прибираємо сирі silver-колонки: пороговий розрахунок їх уже
            # використав, а скейлерові та кінцевому Parquet потрібні лише ознаки і дата відбору.
            joined = joined.select("id", "regime_date", *_emitted(FeatureSetVersion.V1))
            for stage_path in v2_paths:
                v2_frame = pl.read_parquet(stage_path)
                joined = joined.join(v2_frame, left_on="id", right_on="tender_id", how="left")
                del v2_frame
            # Відкладені ознаки пізніших версій (історія моніторингу замовника) не приходять зі stage-кадрів:
            # конвеєр емітує їх тотожно NULL, щоб контракт ind_tender лишався повним для своєї версії.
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

        # regime_date відсутній у фінальній схемі ind_tender (лише tender_id + ознаки), тому навчальне
        # вікно фільтрується тут, поки joined ще має колонку, а не на вже звуженому frame нижче. Реальне
        # вікно (train_start=2022-10-19..train_end=2024-12-31) покриває ~80% усього масиву, а не малу
        # частку, як здавалося на вибірці: .to_dicts() тут матеріалізував би 10+ млн Python dict-ів -
        # той самий rows_out-антипатерн, який весь цей фікс мав прибрати. select() звужує до 9 потрібних
        # колонок ДО фільтра-матеріалізації; .iter_rows(named=True) стрімить по одному dict-у за раз і
        # викликається двічі (для fit і для post-медіан) - трохи дорожче по CPU, дешево по пам'яті.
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
        internal = set(feature_space(LabelProvenance.INTERNAL))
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
    """Наявність усіх колонок silver до будь-яких обчислень - brak колонки має спинити конвеєр одразу,
    а не після того, як splitting/concentration/dating_shift уже відпрацювали на неповній схемі."""
    try:
        present = set(pl.scan_parquet(path).collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({_brief(exc)})") from exc
    absent = [name for name in _silver_columns(version) if name not in present]
    if absent:
        raise SchemaError(f"silver/tenders.parquet: бракує колонок {', '.join(absent)}")


def _read_silver(path: Path, version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION) -> pl.DataFrame:
    """Читає потрібні колонки silver; брак колонки - SchemaError до будь-яких обчислень.

    Колонки V2 сюди не входять: вони читаються вузькими кадрами (контекст, історія), а не повним silver.
    """
    _check_silver_schema(path, version)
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
) -> pl.DataFrame:
    """series_length (сире значення вікна) і series_sum_crosses_threshold (IND-2) для кожного tender_id.

    Ковзне 30-денне вікно рахує indicators_splitting.sql; резолвінг порога серії й облік виключень -
    той самий код, що й IND-2 (varta.services.analysis.splitting). Заглушкові коди постачальника
    виключаються тим самим набором, що й у SQL-фільтрі концентрації (_placeholder_rules), включно із
    захешованим нульовим - інакше вікно, зібране SQL по такому коду, злило б непов'язаних контрагентів.
    Повертає pl.DataFrame(tender_id, series_length, series_sum_crosses_threshold) для join у
    build_ind_tender - dict на 12,9 млн ключів тут був однією з п'яти паралельних структур, що
    розганяли пам'ять без стелі.
    """
    frame = splitting_stage_frame(silver_path, sql_path)
    ids = frame.get_column("id").to_list()
    raw_suppliers = frame.get_column("supplier_id").to_list()
    records = splitting_records(frame, resolver, placeholders)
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
        connection = _bounded_connection(tmp_dir)
        try:
            connection.execute(sql)
        finally:
            connection.close()
        return pl.read_parquet(stage_path)


_CONCENTRATION_COLUMNS: Final = ("id", "buyer_id", "cpv5", "regime_date", "supplier_id", "currency", "award_value_kop")
# Сентінел «немає категорії» для UInt32-кодів buyer_id/cpv5 (замінює NULL): недосяжний як реальний код,
# бо кількість різних buyer_id/cpv5 у датасеті на порядки менша за 2^32-1
_NULL_CODE: Final = 2**32 - 1
_EPOCH: Final = date(1970, 1, 1)
# Дата фізично зберігається в Polars як Int32 - днів від епохи; та сама величина, що й _CONCENTRATION_FLOOR
_CONCENTRATION_FLOOR_ORDINAL: Final = (_CONCENTRATION_FLOOR - _EPOCH).days


def _shared_enum(*columns: pl.Series) -> pl.Enum:
    """Спільний словник категорій для кількох колонок: фізичний код = індекс у відсортованому переліку значень."""
    values = pl.concat([column.rename("v").drop_nulls().unique() for column in columns]).unique().sort()
    return pl.Enum(values)


def _enum_code(column: str, categories: pl.Enum) -> pl.Expr:
    """Рядкову колонку -> цілий код спільного словника; фізичний тип Enum звужується до UInt16, тож нормалізуємо."""
    return pl.col(column).cast(categories).to_physical().cast(pl.UInt32).fill_null(_NULL_CODE)


def _concentration_sweep(
    silver_path: Path, window_days: int, placeholder_literals: frozenset[str], placeholder_patterns: tuple[str, ...]
) -> pl.DataFrame:
    """Індикатори скупчення в ковзному вікні: два вказівники на замовника замість equi-self-join DuckDB.

    indicators_concentration.sql рахує повний equi-join по buyer_id: для замовника з тисячами процедур
    це O(n^2) пар лише для нього самого, і на 12,9 млн рядків silver жоден ліміт пам'яті DuckDB це не
    рятує. Тут кожен замовник опрацьовується незалежно одним проходом по датах (сортування - O(N log N),
    прохід - O(N)); пам'ять обмежена вікном найбільшого одного замовника, а не добутком по всій таблиці.
    buyer_id/cpv5/regime_date переводяться в цілі коди (категорія/фізичний день) ще до Python-циклу:
    12,9 млн повторюваних рядків/дат інакше самі по собі стали б новим джерелом розпухання пам'яті.
    Контракт (набір і семантика колонок) - той самий, що й у SQL-шляху; регресійний тест звіряє обидва
    на спільній синтетичній фікстурі.
    """
    frame = pl.scan_parquet(silver_path).select(_CONCENTRATION_COLUMNS).collect()

    tenders = frame.select("id", "buyer_id", "cpv5", "regime_date")

    eligible = frame.filter(
        (pl.col("currency") == _UAH)
        & pl.col("regime_date").is_not_null()
        & pl.col("award_value_kop").is_not_null()
        & (pl.col("award_value_kop") >= 0)
        # NULL = NULL не істинне в SQL-семантиці self-join: award без buyer_id ніколи ні з ким не зійдеться,
        # тому такий рядок заздалегідь виключається, а не потрапляє в буфер "порожнього" замовника
        & pl.col("buyer_id").is_not_null()
        # _is_placeholder_code(None, ...) все одно поверне True - виключаємо тут, щоб unique() нижче
        # не тягнув None у join-ключ (для null там своя, менш очевидна семантика збігу в Polars)
        & pl.col("supplier_id").is_not_null()
    ).select(
        "buyer_id",
        pl.col("cpv5").alias("award_cpv5"),
        "supplier_id",
        pl.col("regime_date").alias("award_date"),
        "award_value_kop",
    )
    del frame

    # _is_placeholder_code залежить лише від коду - рахуємо раз на унікальний supplier_id (набагато менше
    # за кількість award-рядків), далі приєднуємо назад векторизованим join замість Python-циклу по рядках
    unique_suppliers = eligible.get_column("supplier_id").unique()
    placeholder_values = [
        _is_placeholder_code(code, placeholder_literals, placeholder_patterns) for code in unique_suppliers.to_list()
    ]
    placeholder_lookup = pl.DataFrame(
        {
            "supplier_id": unique_suppliers,
            # dtype явний: порожній список (усі рядки відфільтровано раніше) інакше вивідиться як Null,
            # і подальше заперечення ~is_placeholder впаде на 'not' для непідтримуваного типу
            "is_placeholder": pl.Series(placeholder_values, dtype=pl.Boolean),
        }
    )
    awards = (
        eligible.join(placeholder_lookup, on="supplier_id", how="left")
        .filter(~pl.col("is_placeholder"))
        .drop("is_placeholder")
    )
    del eligible, placeholder_lookup

    # buyer_id і cpv5 порівнюються між tenders і awards, тож код має бути спільним для обох фреймів.
    # Categorical.to_physical() цього не дає: код призначається в порядку першої появи, а cast іде
    # паралельно по чанках відсортованого фрейму, тож порядок появи гонковий - той самий buyer_id
    # діставав різні коди в tenders і в awards (і різні коди між викликами в одному процесі), через
    # що замовник зіставлявся з чужим діапазоном award. pl.Enum з явним відсортованим переліком
    # значень дає код = індекс у переліку: однаковий в обох фреймах і відтворюваний між викликами.
    buyer_enum = _shared_enum(tenders.get_column("buyer_id"), awards.get_column("buyer_id"))
    cpv5_enum = _shared_enum(tenders.get_column("cpv5"), awards.get_column("award_cpv5"))
    supplier_enum = _shared_enum(awards.get_column("supplier_id"))
    tenders = tenders.with_columns(
        _enum_code("buyer_id", buyer_enum).alias("buyer_code"),
        _enum_code("cpv5", cpv5_enum).alias("cpv5_code"),
        # Ключ сортування повний: id унікальний у silver, тож порядок рядків однозначний
    ).sort(["buyer_code", "regime_date", "id"])
    awards = awards.with_columns(
        _enum_code("buyer_id", buyer_enum).alias("buyer_code"),
        _enum_code("award_cpv5", cpv5_enum).alias("cpv5_code"),
        _enum_code("supplier_id", supplier_enum).alias("supplier_code"),
        # Ключ сортування покриває всі поля, які читає цикл: рядки, що лишилися рівними, для нього
        # взаємозамінні, тож порядок вставки в active однозначний і HHI відтворюється побітово
    ).sort(["buyer_code", "award_date", "cpv5_code", "supplier_code", "award_value_kop"])

    tender_id = tenders.get_column("id")
    tender_buyer = tenders.get_column("buyer_code").to_list()
    tender_date_ord = tenders.get_column("regime_date").to_physical().to_list()
    tender_cpv5 = tenders.get_column("cpv5_code").to_list()
    del tenders

    award_buyer = awards.get_column("buyer_code").to_list()
    award_date_ord = awards.get_column("award_date").to_physical().to_list()
    award_supplier = awards.get_column("supplier_code").to_list()
    award_cpv5 = awards.get_column("cpv5_code").to_list()
    award_value = awards.get_column("award_value_kop").to_list()
    del awards

    # Межі кожного buyer_id у вже відсортованому awards - один прохід, групи суцільні за побудовою
    buyer_bounds: dict[int, tuple[int, int]] = {}
    n_awards = len(award_buyer)
    start = 0
    for i in range(1, n_awards + 1):
        if i == n_awards or award_buyer[i] != award_buyer[start]:
            buyer_bounds[award_buyer[start]] = (start, i)
            start = i

    out_left_censored: list[bool] = []
    out_hhi: list[float | None] = []
    out_top_share: list[float | None] = []
    out_top_share_cpv5: list[float | None] = []

    active: dict[int, int] = {}
    active_by_cpv5: dict[int, dict[int, int]] = {}
    enter_idx = exit_idx = group_start = group_end = 0
    # Сентінел, що ніколи не збігається з жодним фактичним кодом buyer_id - форсує ініціалізацію стану
    # на першому рядку без спеціального case'а "перший буде завжди новою групою"
    current_buyer = -1

    for i in range(len(tender_buyer)):
        buyer = tender_buyer[i]
        if buyer != current_buyer:
            current_buyer = buyer
            active = {}
            active_by_cpv5 = {}
            group_start, group_end = buyer_bounds.get(buyer, (0, 0))
            enter_idx = exit_idx = group_start

        day = tender_date_ord[i]
        if day is None:
            # base не фільтрується по даті; без дати вікно не визначене, а own-award фільтр теж не спрацює
            out_left_censored.append(False)
            out_hhi.append(None)
            out_top_share.append(None)
            out_top_share_cpv5.append(None)
            continue

        floor_ord = day - window_days
        while enter_idx < group_end and award_date_ord[enter_idx] < day:
            supplier = award_supplier[enter_idx]
            cpv5_of_award = award_cpv5[enter_idx]
            value = award_value[enter_idx]
            active[supplier] = active.get(supplier, 0) + value
            if cpv5_of_award != _NULL_CODE:
                sub = active_by_cpv5.setdefault(cpv5_of_award, {})
                sub[supplier] = sub.get(supplier, 0) + value
            enter_idx += 1

        while exit_idx < enter_idx and award_date_ord[exit_idx] < floor_ord:
            supplier = award_supplier[exit_idx]
            cpv5_of_award = award_cpv5[exit_idx]
            value = award_value[exit_idx]
            # Видаляти ключ при сумі 0 небезпечно: award з award_value_kop=0 (легітимне значення,
            # concentration.py:exclusions - "нуль відома сума, а не її відсутність") того самого
            # постачальника, що ще лишається у вікні, дав би KeyError на власному виході. Ключ живе,
            # доки сам buyer_id не зміниться (рядок active = {} вище) - обмежена пам'ять, не глобальна.
            active[supplier] -= value
            if cpv5_of_award != _NULL_CODE:
                active_by_cpv5[cpv5_of_award][supplier] -= value
            exit_idx += 1

        left_censored = floor_ord < _CONCENTRATION_FLOOR_ORDINAL
        out_left_censored.append(left_censored)
        if left_censored:
            out_hhi.append(None)
            out_top_share.append(None)
            out_top_share_cpv5.append(None)
            continue

        total = sum(active.values())
        if total > 0:
            out_hhi.append(herfindahl(active.values()))
            out_top_share.append(max(active.values()) / total)
        else:
            out_hhi.append(None)
            out_top_share.append(None)

        cpv5_group = active_by_cpv5.get(tender_cpv5[i]) if tender_cpv5[i] != _NULL_CODE else None
        if cpv5_group:
            total_cpv5 = sum(cpv5_group.values())
            out_top_share_cpv5.append(max(cpv5_group.values()) / total_cpv5 if total_cpv5 > 0 else None)
        else:
            out_top_share_cpv5.append(None)

    return pl.DataFrame(
        {
            "tender_id": tender_id,
            "left_censored": out_left_censored,
            "buyer_hhi_window": out_hhi,
            "top_supplier_share_window": out_top_share,
            "top_supplier_share_cpv5_window": out_top_share_cpv5,
        },
        schema={
            "tender_id": pl.String,
            "left_censored": pl.Boolean,
            "buyer_hhi_window": pl.Float64,
            "top_supplier_share_window": pl.Float64,
            "top_supplier_share_cpv5_window": pl.Float64,
        },
    )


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
    silver_path: Path, window_days: int, supplier_filter: str, concentration: pl.DataFrame
) -> dict[str, Any]:
    """Вимір зсуву regime_date-проксі проти справжньої дати підпису на зрізі рядків із заповненим contract_date_signed.

    На data/samples зріз малий (сотні рядків); репрезентативне число буде на першому повному прогоні.
    Той самий equi-self-join по buyer_id, що переписаний у _concentration_sweep через O(n^2)-ризик на
    повному масиві - тут поки лишається SQL-шляхом, бо focal (рядки із заповненим contract_date_signed)
    склав ~0.2-0.3% від 12,9 млн рядків на попередньому вимірюванні. Якщо focal перестане бути малим
    зрізом, це той самий клас блоу-апу пам'яті, і функцію доведеться переписати так само.

    concentration (tender_id, buyer_hhi_window) приєднується join-ом до вузького focal-зрізу, а не
    через Python dict на всі 12,9 млн рядків - той dict був би непотрібним повнорозмірним двійником
    concentration заради вибірки в кілька тисяч рядків.
    """
    with TemporaryDirectory() as tmp_dir:
        stage_path = Path(tmp_dir) / "dating_shift.parquet"
        sql = (
            _DATING_SHIFT_SQL.replace("__SILVER__", _as_literal(silver_path))
            .replace("__STAGE__", _as_literal(stage_path))
            .replace("__SUPPLIER_FILTER__", supplier_filter)
            .replace("__WINDOW__", str(int(window_days)))
        )
        connection = _bounded_connection(tmp_dir)
        try:
            connection.execute(sql)
        finally:
            connection.close()
        frame = pl.read_parquet(stage_path)

    frame = frame.join(concentration, on="tender_id", how="left")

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
    for regime, signed in zip(
        frame.get_column("buyer_hhi_window").to_list(), frame.get_column("hhi_signed").to_list(), strict=True
    ):
        if regime is not None and signed is not None:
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


# Чотири датування HHI на одному й тому самому focal-зрізі. M (matched) - awards із відомою
# датою підпису в каркасі 2022-2025; кожна вісь відсікає портфель строго до своєї дати фокуса тим самим
# вікном, тож різниця між regime_matched і signed_matched - чистий ефект осі, а не різниця покриття.
# sgn_o повторює поточне визначення дослівно (вісь підпису, дата фокуса - regime_date), щоб пара
# regime_full/signed_observed відтворювала вже опубліковане число.
_DATING_SENSITIVITY_SQL: Final = """
SET TimeZone='Europe/Kyiv';
COPY (
    WITH s AS (SELECT * FROM read_parquet('__SILVER__')),
    base AS (
        SELECT buyer_id, supplier_id, regime_date AS ad_regime,
               CAST(contract_date_signed AS DATE) AS ad_signed,
               CAST(award_value_kop AS HUGEINT) AS v
        FROM s
        WHERE currency = 'UAH' AND regime_date IS NOT NULL
          AND award_value_kop IS NOT NULL AND award_value_kop >= 0
          AND __SUPPLIER_FILTER__
    ),
    matched AS (
        SELECT * FROM base
        WHERE ad_signed IS NOT NULL
          AND ad_signed BETWEEN DATE '2022-01-01' AND DATE '2025-12-31'
    ),
    focal AS (
        SELECT id, buyer_id, regime_date, CAST(contract_date_signed AS DATE) AS cds
        FROM s
        WHERE regime_date IS NOT NULL AND contract_date_signed IS NOT NULL
          AND CAST(contract_date_signed AS DATE) BETWEEN DATE '2022-01-01' AND DATE '2025-12-31'
    ),
    reg_m AS (
        SELECT f.id AS id, a.supplier_id AS supplier_id, SUM(a.v) AS sv
        FROM focal f JOIN matched a
          ON a.buyer_id = f.buyer_id
         AND a.ad_regime < f.regime_date
         AND a.ad_regime >= f.regime_date - __WINDOW__
        GROUP BY 1, 2
    ),
    reg_m_h AS (
        SELECT id, CAST(SUM(sv * sv) AS DOUBLE) / (CAST(SUM(sv) AS DOUBLE) * CAST(SUM(sv) AS DOUBLE)) AS hhi
        FROM reg_m GROUP BY id HAVING SUM(sv) > 0
    ),
    sgn_m AS (
        SELECT f.id AS id, a.supplier_id AS supplier_id, SUM(a.v) AS sv
        FROM focal f JOIN matched a
          ON a.buyer_id = f.buyer_id
         AND a.ad_signed < f.cds
         AND a.ad_signed >= f.cds - __WINDOW__
        GROUP BY 1, 2
    ),
    sgn_m_h AS (
        SELECT id, CAST(SUM(sv * sv) AS DOUBLE) / (CAST(SUM(sv) AS DOUBLE) * CAST(SUM(sv) AS DOUBLE)) AS hhi
        FROM sgn_m GROUP BY id HAVING SUM(sv) > 0
    ),
    sgn_o AS (
        SELECT f.id AS id, a.supplier_id AS supplier_id, SUM(a.v) AS sv
        FROM focal f JOIN base a
          ON a.buyer_id = f.buyer_id
         AND a.ad_signed IS NOT NULL
         AND a.ad_signed < f.regime_date
         AND a.ad_signed >= f.regime_date - __WINDOW__
        GROUP BY 1, 2
    ),
    sgn_o_h AS (
        SELECT id, CAST(SUM(sv * sv) AS DOUBLE) / (CAST(SUM(sv) AS DOUBLE) * CAST(SUM(sv) AS DOUBLE)) AS hhi
        FROM sgn_o GROUP BY id HAVING SUM(sv) > 0
    ),
    fut AS (
        SELECT f.id AS id,
               COUNT(*) AS pairs_known,
               COUNT(*) FILTER (WHERE a.ad_signed > f.regime_date) AS pairs_future
        FROM focal f JOIN matched a
          ON a.buyer_id = f.buyer_id
         AND a.ad_regime < f.regime_date
         AND a.ad_regime >= f.regime_date - __WINDOW__
        GROUP BY 1
    )
    SELECT f.id AS tender_id,
           CAST(EXTRACT(year FROM f.regime_date) AS INTEGER) AS regime_year,
           (f.regime_date - DATE '2022-01-01') < __WINDOW__ AS regime_censored,
           (f.cds - DATE '2022-01-01') < __WINDOW__ AS signed_censored,
           rm.hhi AS regime_matched,
           sm.hhi AS signed_matched,
           so.hhi AS signed_observed,
           COALESCE(fp.pairs_known, 0) AS pairs_known,
           COALESCE(fp.pairs_future, 0) AS pairs_future
    FROM focal f
    LEFT JOIN reg_m_h rm ON rm.id = f.id
    LEFT JOIN sgn_m_h sm ON sm.id = f.id
    LEFT JOIN sgn_o_h so ON so.id = f.id
    LEFT JOIN fut fp ON fp.id = f.id
) TO '__STAGE__' (FORMAT PARQUET, CODEC 'zstd');
"""

# Знаменник missingness - активні UAH-award (той самий предикат, що й base вище), у розрізі року regime_date
_DATING_MISSINGNESS_SQL: Final = """
SELECT CAST(EXTRACT(year FROM regime_date) AS INTEGER) AS y,
       COUNT(*) AS awards,
       COUNT(*) FILTER (
           WHERE contract_date_signed IS NOT NULL
             AND CAST(contract_date_signed AS DATE) BETWEEN DATE '2022-01-01' AND DATE '2025-12-31'
       ) AS signed_known
FROM read_parquet('__SILVER__')
WHERE currency = 'UAH' AND regime_date IS NOT NULL
  AND award_value_kop IS NOT NULL AND award_value_kop >= 0
  AND __SUPPLIER_FILTER__
GROUP BY 1 ORDER BY 1
"""

# Частки top-k, на яких перевіряється стійкість рангу до зміни осі датування
_TOP_K_SHARES: Final[tuple[tuple[str, float], ...]] = (("1pct", 0.01), ("5pct", 0.05), ("10pct", 0.10))
_DATING_SCOPE: Final = (
    "focal-зріз - лише рядки silver із заповненою contract_date_signed у каркасі 2022-2025; "
    "розкриття дати договору самовідібране, тому результат узагальнюється на сукупність розкритих "
    "договорів, а не на всі процедури"
)


def _dating_scope(focal_by_regime_year: Mapping[str, int]) -> str:
    """Область узагальнення з фактичним покриттям 2025 року, а не лише з номінальним каркасом дат."""
    scope = _DATING_SCOPE
    if focal_by_regime_year.get("2025", 0) == 0:
        scope += (
            "; у focal-зрізі немає процедур із regime_date 2025 року, тому висновок про осі "
            "не узагальнюється на процедури 2025 року"
        )
    return scope


def _dating_sensitivity(
    silver_path: Path, window_days: int, supplier_filter: str, concentration: pl.DataFrame
) -> DatingSensitivityReport:
    """Діагностика датування HHI за осями й покриттям портфеля.

    Три порівняння на одному focal-зрізі: axis_effect (regime_matched проти signed_matched - однаковий
    портфель M, різні осі), coverage_effect (regime_full проти regime_matched - одна вісь, різне покриття)
    і current_pair (regime_full проти signed_observed - поточне визначення, у якому змішані обидва
    чинники). regime_full береться з уже порахованого _concentration_sweep, тож current_pair відтворює
    опубліковане число один-в-один; решта трьох датувань рахуються в DuckDB однаковою формулою.
    Відсутня дата договору ніколи не підміняється published_date: published_date у Prozorro фактично
    dateModified, тож така підстановка видавала б факт публікації за факт договору.
    """
    with TemporaryDirectory() as tmp_dir:
        stage_path = Path(tmp_dir) / "dating_sensitivity.parquet"
        sql = (
            _DATING_SENSITIVITY_SQL.replace("__SILVER__", _as_literal(silver_path))
            .replace("__STAGE__", _as_literal(stage_path))
            .replace("__SUPPLIER_FILTER__", supplier_filter)
            .replace("__WINDOW__", str(int(window_days)))
        )
        missingness_sql = _DATING_MISSINGNESS_SQL.replace("__SILVER__", _as_literal(silver_path)).replace(
            "__SUPPLIER_FILTER__", supplier_filter
        )
        connection = _bounded_connection(tmp_dir)
        try:
            connection.execute(sql)
            missingness_rows = connection.execute(missingness_sql).fetchall()
        finally:
            connection.close()
        frame = pl.read_parquet(stage_path)

    frame = frame.join(concentration.rename({"buyer_hhi_window": "regime_full"}), on="tender_id", how="left")
    # Ліве цензурування однакове для всіх осей: вікно, що починається до 2022-01-01, неповне за побудовою
    # каркаса, тому HHI на ньому не визначений. Вісь підпису цензурується за своєю датою фокуса (cds),
    # regime_full/signed_observed - за regime_date, бо саме вона лишається датою фокуса в їхньому вікні.
    frame = frame.with_columns(
        pl.when(pl.col("regime_censored"))
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("regime_matched"))
        .alias("regime_matched"),
        pl.when(pl.col("signed_censored"))
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("signed_matched"))
        .alias("signed_matched"),
        pl.when(pl.col("regime_censored"))
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("signed_observed"))
        .alias("signed_observed"),
    )

    rows = frame.height
    observed_years = frame.group_by("regime_year").len().iter_rows()
    focal_by_regime_year = {str(year): count for year, count in observed_years}
    focal_by_regime_year = {
        str(year): focal_by_regime_year.get(str(year), 0)
        for year in sorted({2022, 2023, 2024, 2025} | {int(year) for year in focal_by_regime_year})
    }
    comparable_by_regime_year = {
        name: {
            year: frame.filter(
                (pl.col("regime_year") == int(year)) & pl.col(left).is_not_null() & pl.col(right).is_not_null()
            ).height
            for year in focal_by_regime_year
        }
        for name, left, right in (
            ("axis_effect", "regime_matched", "signed_matched"),
            ("current_pair", "regime_full", "signed_observed"),
        )
    }
    regime_censored = int(frame.get_column("regime_censored").sum() or 0)
    signed_censored = int(frame.get_column("signed_censored").sum() or 0)
    pairs_known = int(frame.get_column("pairs_known").sum() or 0)
    pairs_future = int(frame.get_column("pairs_future").sum() or 0)

    return DatingSensitivityReport(
        window_days=window_days,
        focal_rows=rows,
        focal_by_regime_year=focal_by_regime_year,
        comparable_by_regime_year=comparable_by_regime_year,
        left_censoring={
            "regime_axis_rows": regime_censored,
            "regime_axis_share": regime_censored / rows if rows else None,
            "signed_axis_rows": signed_censored,
            "signed_axis_share": signed_censored / rows if rows else None,
        },
        missingness=_dating_missingness(missingness_rows),
        future_pairs={
            "pairs_known": pairs_known,
            "pairs_future": pairs_future,
            "share": pairs_future / pairs_known if pairs_known else None,
            "note": (
                "знаменник - пари (фокус, award) портфеля regime_matched, у яких дата підпису відома "
                "за побудовою M; future - award, підписаний уже після дати фокуса"
            ),
        },
        comparisons={
            "axis_effect": _dating_pair(frame, "regime_matched", "signed_matched"),
            "coverage_effect": _dating_pair(frame, "regime_full", "regime_matched"),
            "current_pair": _dating_pair(frame, "regime_full", "signed_observed"),
        },
        top_k={
            "matched": _dating_top_k(frame, "regime_matched", "signed_matched"),
            "full_observed": _dating_top_k(frame, "regime_full", "signed_observed"),
        },
        scope=_dating_scope(focal_by_regime_year),
        interpretation=(
            "M — договори з відомою датою підпису в каркасі 2022–2025. Сукупність M однакова, "
            f"але склад {window_days}-денного вікна за двома осями може відрізнятися. "
            "`axis_effect` змінює також дату фокуса; `current_pair` для обох сторін зберігає "
            "дату фокуса `regime_date`. Кореляції мають різні спільні підтримки й не утворюють "
            "адитивного розкладу. Причина залишкової різниці між ними без окремого аналізу невідома."
        ),
    )


def _dating_missingness(rows: list[Any]) -> dict[str, Any]:
    """Частка активних UAH-award без дати договору - загалом і по роках regime_date."""
    by_year: dict[str, dict[str, int | float | None]] = {}
    total_awards = total_signed = 0
    for year, awards, signed in rows:
        total_awards += int(awards)
        total_signed += int(signed)
        by_year[str(int(year))] = {
            "awards": int(awards),
            "with_contract_date_signed": int(signed),
            "missing_share": (int(awards) - int(signed)) / int(awards) if int(awards) else None,
        }
    return {
        "active_uah_awards": total_awards,
        "with_contract_date_signed": total_signed,
        "missing_share": (total_awards - total_signed) / total_awards if total_awards else None,
        "by_regime_year": by_year,
        "note": (
            "активний UAH-award: відома regime_date, сума невід'ємна, код постачальника не заглушковий; "
            "дата підпису поза каркасом 2022-2025 рахується відсутньою"
        ),
    }


def _dating_pair(frame: pl.DataFrame, left: str, right: str) -> dict[str, Any]:
    """Одне порівняння двох датувань: покриття кожної осі окремо, спільні пари й кореляції на них."""
    left_values: list[float] = []
    right_values: list[float] = []
    for a, b in zip(frame.get_column(left).to_list(), frame.get_column(right).to_list(), strict=True):
        if a is not None and b is not None:
            left_values.append(float(a))
            right_values.append(float(b))
    return {
        "left": left,
        "right": right,
        "n_left": int(frame.get_column(left).is_not_null().sum()),
        "n_right": int(frame.get_column(right).is_not_null().sum()),
        "n": len(left_values),
        "pearson": _correlation_or_marker(left_values, right_values, method="linear"),
        "spearman": _correlation_or_marker(left_values, right_values, method="ranked"),
    }


def _dating_top_k(frame: pl.DataFrame, left: str, right: str) -> dict[str, dict[str, int | float | None]]:
    """Перетин і Жаккар top-k двох датувань на спільній підтримці; tie-break (HHI спадно, tender_id зростно).

    Кореляція описує весь ряд, а рішення приймаються за верхівкою списку - якщо зміна осі перемішує саме
    її, майже нульова кореляція вже не є достатньою підставою вважати датування взаємозамінними.
    """
    common = frame.filter(pl.col(left).is_not_null() & pl.col(right).is_not_null())
    n = common.height
    result: dict[str, dict[str, int | float | None]] = {}
    for label, share in _TOP_K_SHARES:
        # Непорожня підтримка завжди дає щонайменше один рядок: k=0 читалося б як "перетину немає"
        k = min(max(ceil(n * share), 1), n) if n else 0
        if k == 0:
            result[label] = {"k": 0, "n": 0, "intersection": 0, "jaccard": None}
            continue
        left_top = set(_dating_top_ids(common, left, k))
        right_top = set(_dating_top_ids(common, right, k))
        intersection = len(left_top & right_top)
        union = len(left_top | right_top)
        result[label] = {
            "k": k,
            "n": n,
            "intersection": intersection,
            "jaccard": intersection / union if union else None,
        }
    return result


def _dating_top_ids(frame: pl.DataFrame, column: str, k: int) -> list[str]:
    """k найконцентрованіших tender_id за однією віссю; порядок повністю детермінований."""
    ordered = frame.sort([column, "tender_id"], descending=[True, False]).head(k)
    return [str(value) for value in ordered.get_column("tender_id").to_list()]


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
) -> tuple[pl.DataFrame, int, int]:
    """Часові й контрагентські ознаки одним викликом temporal.features() на повній історії набору.

    Рядок без regime_date у розрахунок не входить (ознаки лишаться NULL). contract_date_signed із роком
    поза 2022-2025 трактується як None: брудні стрічні дати Prozorro роздули б supplier_age_days і
    зсунули б first_seen (silver.py:34-38). blackout_months - місяці вікна deferred із довідника, які
    домен виключає з бази медіани. Повертає (pl.DataFrame(tender_id, december_weight, q4_weight,
    days_to_award, supplier_age_days, is_cross_region), к-сть таких дат, к-сть заповнених дат) - dict
    на 12,9 млн ключів тут був однією з п'яти паралельних структур без стелі росту пам'яті.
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
    del records

    tender_ids: list[str] = []
    december: list[float | None] = []
    q4: list[float | None] = []
    days_to_award: list[int | None] = []
    supplier_age: list[int | None] = []
    cross_region: list[int | None] = []
    for item in features:
        tender_ids.append(item.tender_id)
        december.append(item.december_weight)
        q4.append(item.q4_weight)
        days_to_award.append(item.days_to_award)
        supplier_age.append(item.supplier_age_days)
        cross_region.append(None if item.is_cross_region is None else int(item.is_cross_region))
    del features

    temporal_df = pl.DataFrame(
        {
            "tender_id": tender_ids,
            "december_weight": december,
            "q4_weight": q4,
            "days_to_award": days_to_award,
            "supplier_age_days": supplier_age,
            "is_cross_region": cross_region,
        },
        schema={
            "tender_id": pl.String,
            "december_weight": pl.Float64,
            "q4_weight": pl.Float64,
            "days_to_award": pl.Float64,
            "supplier_age_days": pl.Float64,
            "is_cross_region": pl.Int8,
        },
    )
    return temporal_df, out_of_span, signed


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
    train_input: Iterable[Mapping[str, float | None]], params: RobustScalerParams
) -> dict[str, float | None]:
    """Медіани ознак навчального вікна після застосування scaler; контроль коректності (мають бути ~0).

    Iterable, не list: викликається на .iter_rows(named=True) навчального вікна, яке на повному масиві
    покриває ~80% рядків - матеріалізований список тут повторив би саме той dict-per-row антипатерн,
    який build_ind_tender прибирає.
    """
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


def _check_scaler_version_early(path: Path, lazy_silver: pl.LazyFrame, train_start: date, train_end: date) -> None:
    """Дешева передперевірка конфлікту версії скейлера - до важких обчислень, а не після.

    n_fit_rows наявного файлу версії звіряється з кількістю рядків навчального вікна, порахованою
    ліниво по silver (той самий фільтр regime_date, що дає train_selection нижче) - секунди, не хвилини.
    Розбіжність тут означає, що прогін майже напевно впаде на _write_scaler наприкінці (інший обсяг
    даних під тією самою версією), тож немає сенсу спершу рахувати важкі ознаки. Збіг n_fit_rows не
    гарантує збігу самого вмісту (інші параметри могли дати ті самі центри/масштаби на інших рядках,
    або навпаки) - точну відповідність усе одно перевіряє _write_scaler по факту готових чисел.
    """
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


def _write_parquet(
    frame: pl.DataFrame, out_path: Path, version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION
) -> None:
    """Атомарний запис gold/indicators.parquet: tmp -> replace; версія набору ознак іде в метадані файлу."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    frame.write_parquet(tmp_path, compression="zstd", metadata={"varta_feature_set_version": version.value})
    tmp_path.replace(out_path)


def _fit_vocabularies(
    lazy_silver: pl.LazyFrame, train_start: date, train_end: date, version: str
) -> dict[str, CategoryVocabulary]:
    """Словники категорійних ознак V2, підібрані лише на рядках навчального вікна.

    Різні значення й лічильники рахує Polars, а не Python-цикл по мільйонах рядків; самі коди призначає
    fit_category_vocabulary, тож правило упорядкування залишається в одному місці. Кожен кадр тут - унікальні
    значення однієї колонки (сотні), тобто агрегат, а не копія масиву.
    """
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


def _is_filled(column: pl.Expr) -> pl.Expr:
    """Значення непорожнє: NULL і рядок із самих пробілів категорією не є."""
    return column.is_not_null() & (column.str.strip_chars() != "")


def _pad_code(column: str, width: int) -> pl.Expr:
    """Код CPV як рядок, доповнений нулями зліва до заданої ширини; NULL лишається NULL."""
    return pl.col(column).cast(pl.String).str.pad_start(width, "0")


# Джерело кожної категорійної ознаки V2: вираз рядкового значення до кодування
_CATEGORY_SOURCES: Final[dict[str, Any]] = {
    "category_code": lambda: pl.col("category"),
    "cpv2_code": lambda: _pad_code("cpv2", 2),
    "cpv4_code": lambda: _pad_code("cpv4", 4),
    "method_code": lambda: pl.col("procurement_method_type"),
    "entity_kind_code": lambda: pl.col("procuring_entity_kind"),
    "disclosure_code": lambda: pl.col("disclosure"),
    "month": lambda: pl.col("regime_date").dt.strftime("%m"),
    "buyer_region_code": lambda: pl.col("procuring_entity_region"),
}


def _encode_category(feature: str, vocabulary: CategoryVocabulary) -> pl.Expr:
    """Код категорії: зі словника; невідоме -> UNKNOWN, порожнє -> ABSENT, структурно відсутнє -> NOT_ENRICHED."""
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


def amount_context_exprs() -> tuple[pl.Expr, pl.Expr]:
    """log_amount і amount_to_threshold_ratio над колонками silver: один вираз для ind_tender і для підставленої суми.

    Суми - лише гривня (курсу на дату процедури в даних немає). Відношення до порога NULL для сум кількох
    лотів (той самий виняток, що й у порогових ознак), для невизначеного вікна типу замовника й незастосовного
    порога; log_amount лишається для multi-lot і ambiguous - сума процедури від порога не залежить.
    Від'ємна сума дає NULL, а не помилку: прогін на повному масиві не має падати на одному брудному рядку.
    """
    value = pl.col("tender_value_kop")
    uah_value = (pl.col("currency") == _UAH) & value.is_not_null() & (value >= 0)
    multi_lot = ((pl.col("value_source") == _LOT_VALUE_SOURCE) & (pl.col("n_lots") > 1)).fill_null(value=False)
    threshold = pl.col("threshold_applied_kop")
    ratio_ok = (
        uah_value
        & pl.col("threshold_applicable").fill_null(value=False)
        & ~pl.col("threshold_ambiguous").fill_null(value=False)
        & ~multi_lot
        & ~(pl.col("disclosure") == _DEFERRED).fill_null(value=False)
        & (threshold > 0).fill_null(value=False)
    )
    return (
        pl.when(uah_value)
        .then((value.cast(pl.Float64) / _KOPIYKY_PER_UAH).log1p())
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("log_amount"),
        pl.when(ratio_ok)
        .then(value.cast(pl.Float64) / threshold.cast(pl.Float64))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("amount_to_threshold_ratio"),
    )


def _context_frame(silver_path: Path, vocabularies: Mapping[str, CategoryVocabulary]) -> pl.DataFrame:
    """Ознаки контексту V2 (tender_id + 11 колонок): сума, відношення до порога, категорійні коди, маркер збагачення."""
    columns = (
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
    return (
        pl.scan_parquet(silver_path)
        .select(columns)
        .select(
            pl.col("id").alias("tender_id"),
            *amount_context_exprs(),
            *(_encode_category(feature, vocabularies[feature]) for feature in _CATEGORY_SOURCES),
            (~pl.col("enriched").fill_null(value=False)).cast(pl.Int8).alias("context_not_enriched"),
        )
        .collect()
    )


def _supplier_history_frame(
    silver_path: Path, sql_path: Path, resolver: ThresholdResolver, supplier_filter: str
) -> pl.DataFrame:
    """Спостережена історія постачальника (tender_id + 4 колонки) віконними функціями DuckDB по всьому silver.

    Історія береться з усього silver, а не з сегмента A чи збагаченого зрізу: вужчий набір вкорочував би
    видиму історію. Заглушкові коди постачальника й рядки без дати в результат не входять, тож після
    join мають NULL у всіх чотирьох колонках, а не хибний нуль історії. Збігається з
    varta.domain.indicators.supplier_history.observed_history (перевіряється тестом на малій вибірці).
    """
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
    """Колонки пакета історії пари в порядку реєстру; SQL віддає їх під тими самими іменами."""
    return tuple(name for name, spec in FEATURES.items() if spec.group is FeatureGroup.PAIR_HISTORY)


def _write_pair_history(
    silver_path: Path,
    sql_path: Path,
    resolver: ThresholdResolver,
    supplier_filter: str,
    out_path: Path,
    focal_ids_path: Path | None = None,
) -> None:
    """Історія пари замовник-постачальник (tender_id + ознаки пакета): DuckDB над повним silver -> Parquet.

    Історія завжди береться з повного silver; focal_ids_path (Parquet із колонкою tender_id) звужує лише перелік
    рядків-фокусів. Рядки без дати, замовника, валідного постачальника й режиму deferred мають NULL у всіх ознаках.
    Збігається з varta.domain.indicators.pair_history (перевіряється тестом на малій вибірці).
    """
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
        tmp_out = out_path.with_name(out_path.name + ".tmp")
        pl.scan_parquet(stage_path).select(
            pl.col("id").alias("tender_id"), *(pl.col(name).cast(schema[name]) for name in _pair_history_names())
        ).sink_parquet(tmp_out, compression="zstd", metadata={"varta_feature_set_version": FeatureSetVersion.V3.value})
        tmp_out.replace(out_path)


@dataclass(slots=True, frozen=True)
class HistoryFeaturesReport:
    """Покриття й ресурси побудови ознак історії пари; пишеться в reports/metrics/history_features.json."""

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
        """Метрики у форматі reports/metrics/history_features.json."""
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
    """silver -> таблиця ознак історії пари (tender_id + пакет B) і звіт покриття, ресурсів та відбитків входів.

    Без focal_ids_path будується повна сукупність; з ним - лише рядки зі списку (labeled pilot), а історія
    все одно береться з повного silver, тож значення збігаються з відповідними рядками повного прогону.
    """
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

    sampler = _MemorySampler()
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
    """Наявність колонок silver, потрібних SQL історії пари, до запуску важкого запиту."""
    present = set(pl.scan_parquet(path).collect_schema().names())
    needed = ("id", "buyer_id", "supplier_id", "currency", "regime_date", "award_value_kop", "disclosure", "enriched")
    absent = [name for name in needed if name not in present]
    if absent:
        raise SchemaError(f"silver/tenders.parquet: бракує колонок {', '.join(absent)}")


def _check_pair_history_artifact(path: Path, *, expected_rows: int) -> None:
    """Перевіряє схему й обсяг готової таблиці перед приєднанням до V3."""
    expected = {"tender_id", *_pair_history_names()}
    frame = pl.scan_parquet(path)
    schema = frame.collect_schema()
    present = set(schema.names())
    if present != expected:
        missing = sorted(expected - present)
        extra = sorted(present - expected)
        raise SchemaError(
            f"pair_history_v3.parquet: неправильна схема (бракує: {missing or '—'}; зайві: {extra or '—'})"
        )
    rows = int(frame.select(pl.len()).collect().item())
    if rows != expected_rows:
        raise SchemaError(
            f"pair_history_v3.parquet: {rows} рядків, очікувалося {expected_rows}; "
            "перебудуйте `varta etl history-features` на поточному silver"
        )


def validate_pair_history_artifact(pair_path: Path, metrics_path: Path, silver_path: Path) -> None:
    """Доводить, що повна таблиця історії відповідає поточному silver і не змінилася після побудови."""
    missing = [str(path) for path in (pair_path, metrics_path) if not path.exists()]
    if missing:
        raise IngestError(
            "Indicators V3: спочатку виконайте `varta etl history-features`; не знайдено " + ", ".join(missing)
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


def _pair_history_coverage(out_path: Path, silver_path: Path) -> dict[str, Any]:
    """Агрегати покриття таблиці історії пари: один рядок часток і лічильників, стрімінговий прохід.

    Результат - десятки чисел, не копія масиву. Multi-supplier діагностика читає supplier_ids, якщо колонка є.
    """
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
        "buyer_diversity_90d_exceeds_365d": pl.col("buyer_supplier_diversity_90d")
        > pl.col("buyer_supplier_diversity_365d"),
        "supplier_diversity_90d_exceeds_365d": pl.col("supplier_buyer_diversity_90d")
        > pl.col("supplier_buyer_diversity_365d"),
        "buyer_support_90d_exceeds_365d": pl.col("buyer_history_support_90d") > pl.col("buyer_history_support_365d"),
        "first_time_with_last_day": (pl.col("pair_first_time") == 1) & pl.col("pair_days_since_last").is_not_null(),
        "known_pair_without_last_day": (pl.col("pair_first_time") == 0) & pl.col("pair_days_since_last").is_null(),
        "non_positive_days_since_last": pl.col("pair_days_since_last") <= 0,
    }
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
    """sha256 файлу потоково: silver може бути гігабайтним."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_vocabularies(path: Path, vocabularies: Mapping[str, CategoryVocabulary]) -> None:
    """Словники категорій поруч зі скейлером; той самий вміст - файл не переписуємо, інший - IngestError."""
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
    """Читає словники категорій, збережені збіркою V2."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {name: category_vocabulary_from_dict(data) for name, data in raw.items()}


# Частка кожного стану пропуску в колонці ознаки: категорійні - за зарезервованими кодами
_STATE_SHARES: Final[tuple[tuple[str, CategoryState], ...]] = (
    ("unknown_share", CategoryState.UNKNOWN),
    ("not_enriched_share", CategoryState.NOT_ENRICHED),
    ("absent_share", CategoryState.ABSENT),
)


def _coverage_exprs(names: Sequence[str]) -> list[pl.Expr]:
    """Вирази часток по кожній новій ознаці; аліас <ознака>|<показник>, бо група й агрегат мають плоский вигляд."""
    exprs: list[pl.Expr] = []
    for name in names:
        spec = FEATURES[name]
        column = pl.col(name)
        exprs.append(column.is_null().mean().alias(f"{name}|null_share"))
        if spec.dtype is FeatureDtype.CATEGORICAL:
            exprs.extend(
                (column == RESERVED_CATEGORY_CODES[state]).mean().alias(f"{name}|{stat}")
                for stat, state in _STATE_SHARES
            )
        if spec.group is FeatureGroup.SUPPLIER_HISTORY:
            exprs.append(
                (pl.col("supplier_no_previous_history") == 1).mean().alias(f"{name}|no_previous_history_share")
            )
            exprs.append((pl.col("supplier_left_censored") == 1).mean().alias(f"{name}|left_censored_share"))
    return exprs


def _nest_shares(row: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any]:
    """Плоский рядок агрегату -> {ознака: {показник: частка}} з лічильником рядків."""
    features: dict[str, dict[str, float | None]] = {name: {} for name in names}
    for key, value in row.items():
        if "|" in key:
            feature, stat = key.split("|", 1)
            features[feature][stat] = None if value is None else float(value)
    return {"n_rows": int(row["__n"]), "features": features}


def _sliced_shares(frame: pl.LazyFrame, key: str, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Частки по значеннях ключа зрізу; NULL-ключ іде під назвою unknown."""
    grouped = (
        frame.group_by(key)
        .agg(*_coverage_exprs(names), pl.len().alias("__n"))
        .sort(key, nulls_last=True)
        .collect(engine="streaming")
    )
    return {
        "unknown" if row[key] is None else str(row[key]): _nest_shares(row, names)
        for row in grouped.iter_rows(named=True)
    }


def build_feature_coverage(
    indicators_path: Path, silver_path: Path, *, version: FeatureSetVersion, labeled_ids: Iterable[str] | None = None
) -> dict[str, Any]:
    """Покриття нових ознак версії: частки NULL і станів пропуску загалом та за роками, збагаченням, наявністю мітки.

    Читає лише колонки нових ознак із готового ind_tender і три вузькі колонки silver (id, regime_date,
    enriched): результат - агрегат зі сотень чисел, кадр у пам'яті - ~15 колонок цілих і дробових. Рік -
    за regime_date (уже київський календар). labeled_ids - ідентифікатори процедур із наявною міткою;
    без них зріз за міткою не будується (by_label = None), а не підміняється порожнім.
    """
    baseline = set(_emitted(FeatureSetVersion.V1))
    names = tuple(name for name in _emitted(version) if name not in baseline and not FEATURES[name].deferred)
    indicators = pl.scan_parquet(indicators_path).select("tender_id", *names)
    silver = pl.scan_parquet(silver_path).select(
        pl.col("id").alias("tender_id"),
        pl.col("regime_date").dt.year().alias("year"),
        pl.when(pl.col("enriched").fill_null(value=False))
        .then(pl.lit("enriched"))
        .otherwise(pl.lit("not_enriched"))
        .alias("enrichment"),
    )
    frame = indicators.join(silver, on="tender_id", how="left")
    labeled: set[str] | None = None if labeled_ids is None else set(labeled_ids)
    if labeled is not None:
        frame = frame.with_columns(
            pl.when(pl.col("tender_id").is_in(list(labeled)))
            .then(pl.lit("labeled"))
            .otherwise(pl.lit("unlabeled"))
            .alias("label_state")
        )
    overall = (
        frame.select(*_coverage_exprs(names), pl.len().alias("__n")).collect(engine="streaming").row(0, named=True)
    )
    return {
        "feature_set_version": version.value,
        "features": list(names),
        "overall": _nest_shares(overall, names),
        "by_year": _sliced_shares(frame, "year", names),
        "by_enrichment": _sliced_shares(frame, "enrichment", names),
        "by_label": None if labeled is None else _sliced_shares(frame, "label_state", names),
    }


def _hash_code(code: str, pepper: str) -> str:
    """HMAC-SHA256 із тим самим пеппером, яким silver._with_pii маскує неюрособові коди (ідентична формула)."""
    return hmac.new(pepper.encode(), code.encode(), hashlib.sha256).hexdigest()


def _sql_quote(value: str) -> str:
    """Екранує одинарну лапку для вставки в рядковий літерал DuckDB."""
    return value.replace("'", "''")


_DUCKDB_MEMORY_LIMIT: Final = "1GB"
_SUPPLIER_HISTORY_MEMORY_LIMIT: Final = "4GB"
_PAIR_HISTORY_MEMORY_LIMIT: Final = "4GB"


def _bounded_connection(tmp_dir: str, *, memory_limit: str = _DUCKDB_MEMORY_LIMIT) -> duckdb.DuckDBPyConnection:
    """З'єднання DuckDB з явним лімітом пам'яті й каталогом скиду на диск для self-join'ів по silver.

    Дефолтне `duckdb.connect()` бере ~80% ОЗУ як memory_limit і на self-join `indicators_concentration.sql`
    (буфер по buyer_id у вікні 365 днів на повних 12,9 млн рядків silver) вичерпує машину повністю ще до
    власного ліміту DuckDB - процес гине від ОС, а не від контрольованої помилки бібліотеки. Явний ліміт
    нижче фізичної пам'яті разом із temp_directory змушує DuckDB скидати проміжний хеш на диск замість
    росту в пам'яті без стелі. DuckDB вбудований (in-process), тож його пам'ять додається до RSS того
    самого процеса Python, що вже тримає splitting_df/concentration - 12GB був виміряний без урахування
    цього: ізольований прогін _dating_shift на реальному silver_path (isolate_dating_shift.py, поза
    репозиторієм) показав пік 4,4 ГБ за необмеженого ліміту, тоді як build_ind_tender на той момент уже
    тримає ~5,6 ГБ (концентрація + фрагментація алокатора після 10-хвилинного Python-циклу
    _concentration_sweep) - разом це двічі штовхнуло повний прогін за захисну стелю ватчдога 7 ГБ (з 12GB
    і з проміжним 2GB). 1GB на тому самому ізольованому прогоні дає пік 1,1 ГБ (тривалість 38 с проти
    4,1 с без ліміту - прийнятна ціна для одноразового пакетного кроку, що й так займає ~10 хв на
    _concentration_sweep) і лишає реальний запас над тим, що вже живе в процесі.
    """
    connection = duckdb.connect()
    connection.execute(f"SET memory_limit='{memory_limit}'")
    connection.execute(f"SET temp_directory='{_as_literal(Path(tmp_dir))}'")
    return connection


def _as_literal(path: Path) -> str:
    """Шлях у формі, придатній для вставки в одинарні лапки рядкового літерала DuckDB."""
    return path.as_posix().replace("'", "''")


def _brief(exc: Exception) -> str:
    """Повертає перший рядок повідомлення - решта зазвичай службові підказки бібліотеки."""
    text = str(exc).strip()
    return text.splitlines()[0] if text else exc.__class__.__name__
