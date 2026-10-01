import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import (
    FEATURES,
    FIRST_FITTED_CATEGORY_CODE,
    RESERVED_CATEGORY_CODES,
    CategoryState,
    FeatureDtype,
    FeatureSetVersion,
    LabelProvenance,
    RobustScalerParams,
    feature_space,
    fit_robust_scaler,
)
from varta.domain.scoring.artifact import (
    ScorerArtifact,
    category_column_name,
    deserialize_artifact,
    presence_column_name,
    serialize_artifact,
)
from varta.domain.scoring.categorical import fold_seen_category_codes, map_unseen_categories_to_unknown
from varta.domain.scoring.gbm import GBM_DEFAULT_PARAMS
from varta.domain.segments import Segment
from varta.services.analysis.audit_labels import binary_labels_from_audit

_NONCOMPETITIVE_SEGMENT: Final[str] = str(Segment.A)

_ADDRESSED: Final[str] = "addressed"
_ACTIVE: Final[str] = "active"
_DECLINED: Final[str] = "declined"

_SILVER_COLUMNS: Final[tuple[str, ...]] = ("id", "segment", "regime_date")
_MANIFEST_POPULATION_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "regime_date")
_REQUIRED_WEIGHT_COLUMNS: Final[tuple[str, ...]] = ("feature_name", "group", "weight", "direction")
_REQUIRED_GRID_COLUMNS: Final[tuple[str, ...]] = ("param", "values", "note")

_HIGHER: Final[str] = "higher_is_riskier"
_LOWER: Final[str] = "lower_is_riskier"
_GROUP_SUM_TOLERANCE: Final[float] = 1e-6
_VERSION_PATTERN: Final[re.Pattern[str]] = re.compile(r"^scoring_weights_(?P<version>.+)$")
_GRID_VERSION_PATTERN: Final[re.Pattern[str]] = re.compile(r"^gbm_tuning_grid_(?P<version>.+)$")
_INTEGER_TOKEN: Final[re.Pattern[str]] = re.compile(r"^-?\d+$")

_PRECISION_KS: Final[tuple[int, ...]] = (100, 500, 1000)
_QUANTILES: Final[tuple[float, ...]] = (0.0, 0.25, 0.5, 0.75, 1.0)
_SCORE_BATCH_ROWS: Final[int] = 20_000

# Пороги робастного стиснення хвостів ознак для захисту від виродженого розмаху
_SCALED_KNEE: Final[float] = 3.0
_SCALED_BOUND: Final[float] = 5.0

_TUNING_GRID_PATH: Final[Path] = Path(__file__).resolve().parents[5] / "config" / "gbm_tuning_grid_v1.csv"
_PROTOCOL_SPEC_PATH: Final[Path] = Path(__file__).resolve().parents[5] / "config" / "model_evaluation_protocol_v1.json"
_N_ESTIMATORS_PARAM: Final[str] = "n_estimators"
_TUNABLE_PARAMS: Final[tuple[str, ...]] = tuple(name for name in GBM_DEFAULT_PARAMS if name != _N_ESTIMATORS_PARAM)

_SEARCH_N_ITER: Final[int] = 24
_SEARCH_N_SPLITS: Final[int] = 5
_SEARCH_MAX_ESTIMATORS: Final[int] = 400
_EARLY_STOPPING_ROUNDS: Final[int] = 50
_SEARCH_SCORING: Final[str] = "roc_auc"
_FINGERPRINT_CHARS: Final[int] = 16

_TRAIN_WINDOW_FLOOR: Final[date] = date(2022, 10, 19)
_DEVELOPMENT_END: Final[date] = date(2024, 12, 31)
_KYIV_TZ: Final[ZoneInfo] = ZoneInfo("Europe/Kyiv")
_LABEL_AVAILABILITY_COLUMN: Final[str] = "label_available_at"

# Зсув на мінімальну одиницю роздільності дат для сумісності зрізів
_CUTOFF_EPSILON: Final[timedelta] = timedelta(microseconds=1)

CohortStatus = Literal["development", "reused_test", "confirmatory"]
_REUSED_TEST_STATUS: Final[CohortStatus] = "reused_test"

_BOOTSTRAP_REPEATS: Final[int] = 2000
_BOOTSTRAP_PERCENTILES: Final[tuple[float, float]] = (2.5, 97.5)

_UNKNOWN_CATEGORY_CODE: Final[int] = RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN]
_UNSCALED_DTYPES: Final[frozenset[FeatureDtype]] = frozenset({FeatureDtype.BINARY, FeatureDtype.CATEGORICAL})


@dataclass(slots=True, frozen=True)
class FoldSpec:
    """Зберігає часові межі та когортний статус фолду протоколу оцінки."""

    fold_id: str
    train_start: date
    train_end: date
    eval_start: date
    eval_end: date
    cohort_status: CohortStatus

    def as_dict(self) -> dict[str, str]:
        """Серіалізує межі фолду у формат словника для збереження в маніфесті."""
        return {
            "fold_id": self.fold_id,
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "eval_start": self.eval_start.isoformat(),
            "eval_end": self.eval_end.isoformat(),
            "cohort_status": self.cohort_status,
        }


@dataclass(slots=True, frozen=True)
class TuningGrid:
    """Зберігає параметри та сирий вміст файлу сітки гіперпараметрів."""

    version: str
    params: Mapping[str, Sequence[float | int]]
    source: str


def _planned_folds() -> tuple[FoldSpec, ...]:
    """Повертає конфігурацію запланованих фолдів валідації та тестування."""
    return (
        FoldSpec(
            fold_id="dev_2024h1",
            train_start=_TRAIN_WINDOW_FLOOR,
            train_end=date(2023, 12, 31),
            eval_start=date(2024, 1, 1),
            eval_end=date(2024, 6, 30),
            cohort_status="development",
        ),
        FoldSpec(
            fold_id="dev_2024h2",
            train_start=_TRAIN_WINDOW_FLOOR,
            train_end=date(2024, 6, 30),
            eval_start=date(2024, 7, 1),
            eval_end=_DEVELOPMENT_END,
            cohort_status="development",
        ),
        FoldSpec(
            fold_id="reused_2025",
            train_start=_TRAIN_WINDOW_FLOOR,
            train_end=_DEVELOPMENT_END,
            eval_start=date(2025, 1, 1),
            eval_end=date(2025, 12, 31),
            cohort_status="reused_test",
        ),
    )


def _fit_cutoff(train_end: date) -> datetime:
    """Конвертує кінець доби дати за київським часом у момент часу UTC."""
    local_end = datetime(train_end.year, train_end.month, train_end.day, tzinfo=_KYIV_TZ) + timedelta(days=1)
    return local_end.astimezone(UTC)


def _require_both_classes(frame: pl.DataFrame, fold: FoldSpec, *, label_column: str, part: str) -> None:
    """Перевіряє наявність обох бінарних класів (0 та 1) у підвибірці."""
    present = sorted({int(value) for value in frame.get_column(label_column).to_list()})
    if present != [0, 1]:
        raise ScoringError(
            f"scoring: фолд {fold.fold_id} - {part} містить класи {present}, потрібні обидва; "
            f"змініть межі за підтримкою класів, перш ніж порівнювати моделі"
        )


def _validate_fold(frame: pl.DataFrame, fold: FoldSpec, *, label_column: str) -> None:
    """Валідує зрілість міток та наявність обох класів у вікнах навчання та оцінювання."""
    train = frame.filter(pl.col("regime_date").is_between(fold.train_start, fold.train_end))
    mature = train.filter(
        pl.col(label_column).is_not_null() & (pl.col(_LABEL_AVAILABILITY_COLUMN) < _fit_cutoff(fold.train_end))
    )
    if mature.height == 0:
        raise ScoringError(
            f"scoring: фолд {fold.fold_id} - зрілість міток нульова: з {train.height} процедур навчального "
            f"вікна жодна не мала висновку, опублікованого до {fold.train_end.isoformat()}"
        )
    _require_both_classes(mature, fold, label_column=label_column, part="зріла частина навчального вікна")
    evaluation = frame.filter(
        pl.col("regime_date").is_between(fold.eval_start, fold.eval_end) & pl.col(label_column).is_not_null()
    )
    _require_both_classes(evaluation, fold, label_column=label_column, part="вікно оцінювання")


def _checked_folds(
    population: pl.DataFrame, labels: pl.DataFrame, folds: tuple[FoldSpec, ...], *, label_column: str
) -> tuple[FoldSpec, ...]:
    """Звіряє схеми даних та верифікує валідність переданих фолдів."""
    pop_cols = set(population.columns)
    lbl_cols = set(labels.columns)
    missing = [name for name in _MANIFEST_POPULATION_COLUMNS if name not in pop_cols] + [
        name for name in ("tender_id", label_column, _LABEL_AVAILABILITY_COLUMN) if name not in lbl_cols
    ]
    if missing:
        raise SchemaError(f"scoring manifest: бракує колонок {', '.join(missing)}")

    joined = population.select(_MANIFEST_POPULATION_COLUMNS).join(
        labels.select("tender_id", label_column, _LABEL_AVAILABILITY_COLUMN), on="tender_id", how="left"
    )
    for fold in folds:
        _validate_fold(joined, fold, label_column=label_column)
    return folds


def build_split_manifest(
    population: pl.DataFrame, labels: pl.DataFrame, *, label_column: str = "primary_label"
) -> tuple[FoldSpec, ...]:
    """Формує та валідує повний зовнішній маніфест розбиття вибірки на фолди."""
    return _checked_folds(population, labels, _planned_folds(), label_column=label_column)


def development_folds(
    population: pl.DataFrame, labels: pl.DataFrame, *, label_column: str = "primary_label"
) -> tuple[FoldSpec, ...]:
    """Повертає та валідує виключно навчальні фолди категорії development."""
    folds = tuple(fold for fold in _planned_folds() if fold.cohort_status == "development")
    return _checked_folds(population, labels, folds, label_column=label_column)


def _parse_grid_value(token: str, param: str, file_name: str) -> float | int:
    """Парсить числовий токен у int або float зі збереженням типу."""
    if _INTEGER_TOKEN.match(token):
        return int(token)
    try:
        return float(token)
    except ValueError:
        raise ScoringError(f"scoring: {file_name} - нечислове значення '{token}' для '{param}'") from None


def load_tuning_grid(path: Path) -> TuningGrid:
    """Завантажує конфігурацію простору пошуку гіперпараметрів із CSV-файлу."""
    if not path.exists():
        raise ScoringError(f"scoring: файл сітки підбору не знайдено - {path}")
    source = path.read_text(encoding="utf-8")
    frame = pl.read_csv(path, schema_overrides={"param": pl.String, "values": pl.String})
    frame_cols = set(frame.columns)
    missing_columns = [name for name in _REQUIRED_GRID_COLUMNS if name not in frame_cols]
    if missing_columns:
        raise ScoringError(f"scoring: {path.name} без колонок {', '.join(missing_columns)}")

    params: dict[str, tuple[float | int, ...]] = {}
    tunable_set = set(_TUNABLE_PARAMS)
    for row in frame.iter_rows(named=True):
        param = str(row["param"]).strip()
        if param == _N_ESTIMATORS_PARAM:
            raise ScoringError(
                f"scoring: {path.name} - {_N_ESTIMATORS_PARAM} не підбирається сіткою, "
                f"кількість дерев визначає early stopping на inner-фолді"
            )
        if param not in tunable_set:
            raise ScoringError(
                f"scoring: {path.name} - невідомий параметр '{param}', дозволені: {', '.join(_TUNABLE_PARAMS)}"
            )
        if param in params:
            raise ScoringError(f"scoring: {path.name} - параметр '{param}' заданий двічі")
        values = tuple(_parse_grid_value(token, param, path.name) for token in str(row["values"]).split())
        if not values:
            raise ScoringError(f"scoring: {path.name} - порожній перелік значень для '{param}'")
        params[param] = values

    if not params:
        raise ScoringError(f"scoring: {path.name} не містить жодного параметра підбору")
    match = _GRID_VERSION_PATTERN.match(path.stem)
    return TuningGrid(version=match.group("version") if match else path.stem, params=params, source=source)


def tuning_fingerprint(grid_source: str, *, seed: int, configurations: Sequence[Mapping[str, float | int]]) -> str:
    """Генерує детермінований хеш sha256 конфігурацій сітки пошуку та сід-значення."""
    payload = {
        "grid_source": grid_source,
        "seed": seed,
        "configurations": sorted(
            json.dumps(dict(sorted(configuration.items())), sort_keys=True, ensure_ascii=False)
            for configuration in configurations
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:_FINGERPRINT_CHARS]


def load_scoring_weights(path: Path) -> tuple[str, dict[str, float]]:
    """Зчитує ваги ознак із CSV-файлу та перевіряє повноту простору й нормалізацію сум."""
    if not path.exists():
        raise ScoringError(f"scoring: файл ваг не знайдено - {path}")
    frame = pl.read_csv(path)
    frame_cols = set(frame.columns)
    missing_columns = [name for name in _REQUIRED_WEIGHT_COLUMNS if name not in frame_cols]
    if missing_columns:
        raise ScoringError(f"scoring: {path.name} без колонок {', '.join(missing_columns)}")

    names = frame.get_column("feature_name").to_list()
    names_set = set(names)
    unknown = [name for name in names if name not in FEATURES]
    if unknown:
        raise ScoringError(f"scoring: {path.name} містить імена поза реєстром ознак: {', '.join(unknown)}")

    external_space = set(feature_space(LabelProvenance.EXTERNAL, registry=FEATURES))
    uncovered = sorted(external_space - names_set)
    if uncovered:
        raise ScoringError(f"scoring: {path.name} не покриває простір зовнішньої мітки: {', '.join(uncovered)}")

    sums = frame.group_by("group").agg(pl.col("weight").sum().alias("total"))
    bad_groups = [
        f"{row['group']} ({row['total']:.4f})"
        for row in sums.iter_rows(named=True)
        if abs(row["total"] - 1.0) >= _GROUP_SUM_TOLERANCE
    ]
    if bad_groups:
        raise ScoringError(
            f"scoring: {path.name} - сума ваг групи має дорівнювати 1.0, порушено: {', '.join(bad_groups)}"
        )

    signed: dict[str, float] = {}
    for row in frame.iter_rows(named=True):
        direction = row["direction"]
        if direction not in (_HIGHER, _LOWER):
            raise ScoringError(f"scoring: {path.name} - невідомий напрям '{direction}' для {row['feature_name']}")
        weight = float(row["weight"])
        signed[row["feature_name"]] = weight if direction == _HIGHER else -weight

    match = _VERSION_PATTERN.match(path.stem)
    version = match.group("version") if match else path.stem
    return version, signed


def binary_labels_from_monitoring(monitoring: pl.DataFrame) -> dict[str, int]:
    """Витягує бінарні мітки аудиту процедур з урахуванням версії структури вхідних даних."""
    if "primary_label" in monitoring.columns:
        return binary_labels_from_audit(monitoring)
    if not {"tender_id", "status"}.issubset(monitoring.columns):
        raise SchemaError("scoring labels: потрібні primary_label або tender_id,status")
    grouped = monitoring.group_by("tender_id").agg(pl.col("status").unique().alias("statuses"))
    labels: dict[str, int] = {}
    for row in grouped.iter_rows(named=True):
        statuses = set(row["statuses"])
        if _ADDRESSED in statuses:
            labels[row["tender_id"]] = 1
        elif _ACTIVE in statuses:
            continue
        elif _DECLINED in statuses:
            labels[row["tender_id"]] = 0
    return labels


def _read_indicators(path: Path, feature_names: Sequence[str]) -> pl.DataFrame:
    """Зчитує сирі значення вказаних ознак та tender_id з parquet-файлу показників."""
    scan = pl.scan_parquet(path)
    present = set(scan.collect_schema().names())
    missing = [name for name in ("tender_id", *feature_names) if name not in present]
    if missing:
        raise SchemaError(f"gold/indicators.parquet: бракує колонок {', '.join(missing)}")
    return scan.select("tender_id", *feature_names).collect()


def _read_silver(path: Path, *, extra_columns: Sequence[str] = ()) -> pl.DataFrame:
    """Зчитує базові та додаткові атрибути процедур із середовища silver."""
    scan = pl.scan_parquet(path)
    present = set(scan.collect_schema().names())
    columns = (*_SILVER_COLUMNS, *extra_columns)
    missing = [name for name in columns if name not in present]
    if missing:
        raise SchemaError(f"silver/tenders.parquet: бракує колонок {', '.join(missing)}")
    return scan.select(columns).rename({"id": "tender_id"}).collect()


def _noncompetitive_population(
    indicators_path: Path, silver_path: Path, feature_names: Sequence[str], *, extra_columns: Sequence[str] = ()
) -> tuple[pl.DataFrame, int]:
    """Формує об'єднану популяцію неконкурентних процедур та підраховує втрати при з'єднанні."""
    indicators = pl.scan_parquet(indicators_path)
    indicator_columns = set(indicators.collect_schema().names())
    missing_indicators = [name for name in ("tender_id", *feature_names) if name not in indicator_columns]
    if missing_indicators:
        raise SchemaError(f"gold/indicators.parquet: бракує колонок {', '.join(missing_indicators)}")
    indicators = indicators.select("tender_id", *feature_names)

    silver = pl.scan_parquet(silver_path)
    silver_columns = set(silver.collect_schema().names())
    selected_silver_columns = (*_SILVER_COLUMNS, *extra_columns)
    missing_silver = [name for name in selected_silver_columns if name not in silver_columns]
    if missing_silver:
        raise SchemaError(f"silver/tenders.parquet: бракує колонок {', '.join(missing_silver)}")
    silver = silver.select(selected_silver_columns).rename({"id": "tender_id"})

    joined = indicators.join(silver, on="tender_id", how="inner")
    indicator_rows = int(indicators.select(pl.len()).collect(engine="streaming").item())
    joined_rows = int(joined.select(pl.len()).collect(engine="streaming").item())
    noncompetitive = (
        joined.filter(pl.col("segment") == _NONCOMPETITIVE_SEGMENT, pl.col("regime_date").is_not_null())
        .sort(["regime_date", "tender_id"])
        .collect(engine="streaming")
    )
    return noncompetitive, indicator_rows - joined_rows


def _scoring_populations(
    indicators_path: Path,
    silver_path: Path,
    feature_names: Sequence[str],
    *,
    train_start: date,
    train_end: date,
    test_year: int,
    extra_columns: Sequence[str] = (),
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Завантажує тренувальну та тестову вибірки процедур через оптимізовані потокові плани."""
    indicators = pl.scan_parquet(indicators_path)
    indicator_columns = set(indicators.collect_schema().names())
    missing_indicators = [name for name in ("tender_id", *feature_names) if name not in indicator_columns]
    if missing_indicators:
        raise SchemaError(f"gold/indicators.parquet: бракує колонок {', '.join(missing_indicators)}")
    indicators = indicators.select("tender_id", *feature_names)

    silver = pl.scan_parquet(silver_path)
    silver_columns = set(silver.collect_schema().names())
    selected_silver_columns = (*_SILVER_COLUMNS, *extra_columns)
    missing_silver = [name for name in selected_silver_columns if name not in silver_columns]
    if missing_silver:
        raise SchemaError(f"silver/tenders.parquet: бракує колонок {', '.join(missing_silver)}")
    silver = silver.select(selected_silver_columns).rename({"id": "tender_id"})

    joined = indicators.join(silver, on="tender_id", how="inner")
    indicator_rows = int(indicators.select(pl.len()).collect(engine="streaming").item())
    joined_rows = int(joined.select(pl.len()).collect(engine="streaming").item())
    population = joined.filter(pl.col("segment") == _NONCOMPETITIVE_SEGMENT, pl.col("regime_date").is_not_null())
    train_population = (
        population.filter(pl.col("regime_date").is_between(train_start, train_end))
        .sort(["regime_date", "tender_id"])
        .collect(engine="streaming")
    )
    test_population = (
        population.filter(pl.col("regime_date").dt.year() == test_year)
        .sort(["regime_date", "tender_id"])
        .collect(engine="streaming")
    )
    return train_population, test_population, indicator_rows - joined_rows


def _raw_matrix(frame: pl.DataFrame, feature_names: Sequence[str]) -> npt.NDArray[np.float64]:
    """Конвертує вибрані ознаки датафрейму в матрицю float64 без заповнення пропусків."""
    return frame.select([pl.col(name).cast(pl.Float64) for name in feature_names]).to_numpy()


def _impute_and_scale(
    frame: pl.DataFrame, feature_names: Sequence[str], scaler: RobustScalerParams
) -> npt.NDArray[np.float64]:
    """Масштабує ознаки робастним скейлером, застосовує soft-knee стиснення та імпутує пропуски."""
    scaled_names = set(scaler.feature_names)
    exprs: list[pl.Expr] = []
    knee_span = _SCALED_BOUND - _SCALED_KNEE

    for name in feature_names:
        col = pl.col(name).cast(pl.Float64)
        if name in scaled_names:
            center, scale = scaler.centers[name], scaler.scales[name]
            scaled = (col - center) / scale
            magnitude = scaled.abs()
            excess = (magnitude - _SCALED_KNEE).clip(lower_bound=0.0) / knee_span
            saturated = _SCALED_BOUND - knee_span / (1.0 + excess)
            expr = pl.when(magnitude <= _SCALED_KNEE).then(scaled).otherwise(scaled.sign() * saturated).fill_null(0.0)
        elif FEATURES[name].dtype is FeatureDtype.BINARY:
            expr = col.fill_null(0.0)
        elif FEATURES[name].dtype is FeatureDtype.CATEGORICAL:
            expr = col.fill_null(float(_UNKNOWN_CATEGORY_CODE))
        else:
            raise ScoringError(
                f"scoring: ознака '{name}' поза скейлером і не бінарна - простір ознак розійшовся з _SCALED_FEATURES"
            )
        exprs.append(expr.alias(name))
    return frame.select(exprs).to_numpy()


def _baseline_feature_names(feature_names: Sequence[str]) -> tuple[str, ...]:
    """Фільтрує ознаки, що належать до початкової версії простору V1."""
    return tuple(name for name in feature_names if FEATURES[name].since is FeatureSetVersion.V1)


def missingness_matrix(frame: pl.DataFrame, feature_names: Sequence[str]) -> npt.NDArray[np.float64]:
    """Формує бінарну матрицю індикаторів наявності даних для заданого переліку ознак."""
    exprs: list[pl.Expr] = []
    for name in feature_names:
        column = pl.col(name)
        filled = column.is_not_null()
        if FEATURES[name].dtype is FeatureDtype.CATEGORICAL:
            filled = filled & (column >= FIRST_FITTED_CATEGORY_CODE)
        exprs.append(filled.cast(pl.Float64).alias(name))
    return frame.select(exprs).to_numpy()


@dataclass(slots=True, frozen=True)
class LogisticPreprocessor:
    """Зберігає навчений препроцесор для трансформації ознак логістичної регресії."""

    source_feature_names: tuple[str, ...]
    numeric_feature_names: tuple[str, ...]
    categorical_feature_names: tuple[str, ...]
    category_levels: Mapping[str, tuple[int, ...]]
    scaler: RobustScalerParams

    @property
    def output_feature_names(self) -> tuple[str, ...]:
        """Формує результуючий список колонок після кодування категорій та індикаторів пропусків."""
        categories = tuple(
            category_column_name(name, code)
            for name in self.categorical_feature_names
            for code in self.category_levels[name]
        )
        presence = tuple(presence_column_name(name) for name in self.source_feature_names)
        return (*self.numeric_feature_names, *categories, *presence)

    def transform(self, frame: pl.DataFrame) -> npt.NDArray[np.float64]:
        """Трансформує сирий датафрейм у розширену матрицю ознак для оцінки моделлю."""
        parts: list[npt.NDArray[np.float64]] = []
        if self.numeric_feature_names:
            parts.append(_impute_and_scale(frame, self.numeric_feature_names, self.scaler))
        if self.categorical_feature_names:
            raw = _raw_matrix(frame, self.categorical_feature_names)
            seen = {name: frozenset(levels) for name, levels in self.category_levels.items()}
            mapped = map_unseen_categories_to_unknown(
                raw, feature_names=self.categorical_feature_names, seen_codes=seen
            )
            mapped[np.isnan(mapped)] = float(RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN])
            parts.extend(
                (mapped[:, index] == float(code)).astype(np.float64).reshape(-1, 1)
                for index, name in enumerate(self.categorical_feature_names)
                for code in self.category_levels[name]
            )
        parts.append(missingness_matrix(frame, self.source_feature_names))
        return np.hstack(parts)


def fit_logistic_preprocessor(
    train: pl.DataFrame, feature_names: Sequence[str], *, block_id: str
) -> LogisticPreprocessor:
    """Навчає препроцесор, калібруючи скейлер та фіксуючи рівні категорій за вибіркою."""
    names = tuple(feature_names)
    categorical = tuple(name for name in names if FEATURES[name].dtype is FeatureDtype.CATEGORICAL)
    categorical_set = set(categorical)
    numeric = tuple(name for name in names if name not in categorical_set)
    scaler = _fit_block_scaler(train, numeric, block_id=block_id)
    raw = _raw_matrix(train, names)
    seen = fold_seen_category_codes(raw, feature_names=names, categorical_features=categorical)
    reserved = frozenset(RESERVED_CATEGORY_CODES.values())
    levels = {name: tuple(sorted(seen[name] | reserved)) for name in categorical}
    return LogisticPreprocessor(names, numeric, categorical, levels, scaler)


def preprocessor_from_artifact(artifact: ScorerArtifact) -> LogisticPreprocessor:
    """Відтворює об'єкт препроцесора зі збереженого артефакту моделі."""
    preprocessor = LogisticPreprocessor(
        source_feature_names=artifact.feature_names,
        numeric_feature_names=artifact.numeric_feature_names,
        categorical_feature_names=artifact.categorical_feature_names,
        category_levels=dict(artifact.category_levels),
        scaler=artifact.scaler,
    )
    if preprocessor.output_feature_names != artifact.output_feature_names:
        raise ScoringError(
            "scoring: склад колонок артефакту не відтворюється його ж словником категорій - "
            "артефакт записано іншою версією препроцесора"
        )
    return preprocessor


def persist_scorer_artifact(artifact: ScorerArtifact, path: Path) -> None:
    """Зберігає серіалізований артефакт скорера у JSON-файл."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(serialize_artifact(artifact), handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def load_scorer_artifact(path: Path) -> ScorerArtifact:
    """Завантажує та десеріалізує артефакт скорера з файлу."""
    if not path.exists():
        raise IngestError(f"Scoring: не знайдено артефакт скорера - {path}")
    return deserialize_artifact(json.loads(path.read_text(encoding="utf-8")))


def feature_set_fingerprint(feature_names: Sequence[str], version: FeatureSetVersion) -> str:
    """Обчислює sha256-відбиток складу, типів і походження ознак для контролю версій."""
    lines = [f"version={version.value}"]
    for name in feature_names:
        spec = FEATURES.get(name)
        lines.append(f"{name}|{spec.dtype.value}|{spec.since.value}" if spec else f"{name}|unregistered|-")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _fit_block_scaler(train: pl.DataFrame, feature_names: Sequence[str], *, block_id: str) -> RobustScalerParams:
    """Навчає робастний скейлер для неперервних числових ознак у межах навчального блоку."""
    scaled = [name for name in feature_names if FEATURES[name].dtype not in _UNSCALED_DTYPES]
    return fit_robust_scaler(train.select(scaled).iter_rows(named=True), scaled, version=f"protocol_{block_id}")


def _file_sha256(path: Path) -> str:
    """Обчислює контрольний sha256-хеш файлу для фіксації версії вхідних даних."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
