import hashlib
import json
import re
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterSampler

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import (
    DEFAULT_FEATURE_SET_VERSION,
    FEATURES,
    FIRST_FITTED_CATEGORY_CODE,
    RESERVED_CATEGORY_CODES,
    CategoryState,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
    LabelProvenance,
    RobustScalerParams,
    feature_space,
    fit_robust_scaler,
    robust_scaler_from_dict,
)
from varta.domain.scoring.artifact import (
    ScorerArtifact,
    artifact_explainer,
    category_column_name,
    deserialize_artifact,
    presence_column_name,
    replay_scores,
    serialize_artifact,
)
from varta.domain.scoring.categorical import fold_seen_category_codes, map_unseen_categories_to_unknown
from varta.domain.scoring.explanation import explanation_to_dict, verify_explanation
from varta.domain.scoring.gbm import GBM_DEFAULT_PARAMS, ClassWeight, GBMScorer, balanced_scale_pos_weight
from varta.domain.scoring.isolation import IsolationForestScorer
from varta.domain.scoring.logistic import LearnedAdditiveIndexScorer
from varta.domain.scoring.weighted_index import WeightedIndexScorer
from varta.domain.segments import Segment
from varta.services.analysis.audit_history_features import (
    AUDIT_HISTORY_FEATURES,
    build_audit_history_features,
    read_audit_history_conclusions,
)
from varta.services.analysis.audit_labels import binary_labels_from_audit

# Сегмент A (звіт про прямий договір, переговорна процедура) - той самий перелік, що й
# _NONCOMPETITIVE в audit_client.py, звірений з data/external/procurement_segments.csv
_NONCOMPETITIVE_SEGMENT: Final = str(Segment.A)

_ADDRESSED: Final = "addressed"
_ACTIVE: Final = "active"
_DECLINED: Final = "declined"

_SILVER_COLUMNS: Final = ("id", "segment", "regime_date")

_REQUIRED_WEIGHT_COLUMNS: Final[tuple[str, ...]] = ("feature_name", "group", "weight", "direction")
_HIGHER: Final = "higher_is_riskier"
_LOWER: Final = "lower_is_riskier"
_GROUP_SUM_TOLERANCE: Final = 1e-6
_VERSION_PATTERN: Final = re.compile(r"^scoring_weights_(?P<version>.+)$")

_PRECISION_KS: Final[tuple[int, ...]] = (100, 500, 1000)
_QUANTILES: Final[tuple[float, ...]] = (0.0, 0.25, 0.5, 0.75, 1.0)
_SCORE_BATCH_ROWS: Final = 20_000
# Згладжена стеля скейленого значення: без неї ознака з виродженим міжквартильним розмахом
# (fit_robust_scaler повертає scale=1.0 - лише центрування) проходить у WeightedIndexScorer майже сирою
# величиною і домінує в лінійній сумі незалежно від заданої ваги (рев'ю SCR-1: series_length=483 дав 98,9%
# підсумкового бала на реальному прогоні). ±5 - консервативний робастний поріг (5 міжквартильних розмахів
# від медіани навчального вікна), той самий порядок, що й звичне відсікання викидів у робастній статистиці.
# Коліно на ±3: типовий діапазон робастно відскейленої ознаки проходить тотожно, стискається лише хвіст,
# заради якого стеля й заводилася. Глобальна стеля без коліна (softsign 5z/(5+|z|)) деформувала і його:
# z=1 -> 0,833, z=3 -> 1,875, тобто -17 % і -38 % там, де стискати нема чого (рев'ю SCR-1c).
_SCALED_KNEE: Final = 3.0
_SCALED_BOUND: Final = 5.0

# Підбір гіперпараметрів LightGBM (SCR-1c, уточнено в SCR-1e): випадкова вибірка комбінацій із
# forward-фолдами лише на навчальному вікні. Простір пошуку живе в config/gbm_tuning_grid_<версія>.csv,
# бо ставки й коефіцієнти в логіці не хардкодяться, а прогін звітує версію довідника.
_TUNING_GRID_PATH: Final = Path(__file__).resolve().parents[4] / "config" / "gbm_tuning_grid_v1.csv"
_PROTOCOL_SPEC_PATH: Final = Path(__file__).resolve().parents[4] / "config" / "model_evaluation_protocol_v1.json"
_REQUIRED_GRID_COLUMNS: Final[tuple[str, ...]] = ("param", "values", "note")
_GRID_VERSION_PATTERN: Final = re.compile(r"^gbm_tuning_grid_(?P<version>.+)$")
_INTEGER_TOKEN: Final = re.compile(r"^-?\d+$")
_N_ESTIMATORS_PARAM: Final = "n_estimators"
_TUNABLE_PARAMS: Final[tuple[str, ...]] = tuple(name for name in GBM_DEFAULT_PARAMS if name != _N_ESTIMATORS_PARAM)
# §14.5: не більше 24 конфігурацій на ≈2 тис. мічених рядків. Межа не технічна, а методологічна -
# що більше кандидатів оцінено на тих самих inner-фолдах, то більший виграш найкращого з них
# пояснюється шумом фолду, а не якістю кандидата; десятки тисяч trial на такій вибірці безглузді.
_SEARCH_N_ITER: Final = 24
# П'ять часових блоків дають чотири forward-фолди: перший блок валідаційним не буває (навчати нема на чому).
_SEARCH_N_SPLITS: Final = 5
# Стеля дерев для inner-фолду; фактичну кількість дає early stopping, тож у сітку вона не входить.
_SEARCH_MAX_ESTIMATORS: Final = 400
_EARLY_STOPPING_ROUNDS: Final = 50
_SEARCH_SCORING: Final = "roc_auc"
_FINGERPRINT_CHARS: Final = 16

# §14.5: незмінний outer-маніфест. Development закінчується 2024-12-31; 2025 рік лишається окремим
# фолдом зі статусом reused_test, бо його вже багаторазово переглядали (§14.3).
# ADR-010: до 19.10.2022 вікно disclosure=deferred, рядок раніший за цю дату навчив би моделі
# законодавчого артефакту. Число дублюється за стилем проєкту (те саме є в core/config.py і
# domain/scoring/gbm.py) - шар аналізу не імпортує приватних констант домену; збіг звіряє тест.
_ADR_010_TRAIN_FLOOR: Final = date(2022, 10, 19)
_DEVELOPMENT_END: Final = date(2024, 12, 31)
_KYIV_TZ: Final = ZoneInfo("Europe/Kyiv")
_MANIFEST_POPULATION_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "regime_date")
_LABEL_AVAILABILITY_COLUMN: Final = "label_available_at"

CohortStatus = Literal["development", "reused_test", "confirmatory"]
_REUSED_TEST_STATUS: Final = "reused_test"

# Перцентильний бутстреп довірчого інтервалу AUC: 666 мічених тестових рядків - вибірка, на якій
# точкове 0,571 без інтервалу не показує, чи відрізняється воно від 0,5 (рев'ю SCR-1).
_BOOTSTRAP_REPEATS: Final = 2000
_BOOTSTRAP_PERCENTILES: Final = (2.5, 97.5)


@dataclass(slots=True, frozen=True)
class FoldSpec:
    """Незмінні межі одного outer-фолду протоколу SCR-1e.

    Вікно навчання й вікно оцінювання зберігаються окремими парами дат, бо між ними буває розрив
    (рядки, дата яких потрапила в жодне з двох, з фолду просто випадають), а cohort_status несе те,
    чого з дат не видно: чи можна на цьому фолді ще приймати рішення. Для reused_test відповідь ні -
    2025 рік уже переглядався, тож він лишається benchmark із позначкою повторного використання
    (§14.3), і жоден вибір ваг, ознак чи порогів на ньому не робиться.
    """

    fold_id: str
    train_start: date
    train_end: date
    eval_start: date
    eval_end: date
    cohort_status: CohortStatus

    def as_dict(self) -> dict[str, str]:
        """Рядок маніфесту для JSON-артефакту протоколу."""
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
    """Простір пошуку GBM із довідника: версія для звіту, значення для семплера, текст для fingerprint."""

    version: str
    params: Mapping[str, Sequence[float | int]]
    source: str


def _planned_folds() -> tuple[FoldSpec, ...]:
    """Межі §14.5 як дані: два forward-фолди development-вікна і 2025 рік окремим повторно використаним test."""
    return (
        FoldSpec(
            fold_id="dev_2024h1",
            train_start=_ADR_010_TRAIN_FLOOR,
            train_end=date(2023, 12, 31),
            eval_start=date(2024, 1, 1),
            eval_end=date(2024, 6, 30),
            cohort_status="development",
        ),
        FoldSpec(
            fold_id="dev_2024h2",
            train_start=_ADR_010_TRAIN_FLOOR,
            train_end=date(2024, 6, 30),
            eval_start=date(2024, 7, 1),
            eval_end=_DEVELOPMENT_END,
            cohort_status="development",
        ),
        FoldSpec(
            fold_id="reused_2025",
            train_start=_ADR_010_TRAIN_FLOOR,
            train_end=_DEVELOPMENT_END,
            eval_start=date(2025, 1, 1),
            eval_end=date(2025, 12, 31),
            cohort_status="reused_test",
        ),
    )


def _fit_cutoff(train_end: date) -> datetime:
    """Момент, на який мітка вважається відомою: кінець доби train_end за київським часом.

    Бюджетний рік локальний, тому межа вікна - календарна дата Києва, а не UTC-доба: висновок,
    опублікований 31 грудня о 23:00 за Києвом, належить старому вікну, хоча в UTC це вже 21:00.
    Порівняння далі йде в UTC, бо саме в ньому зберігається label_available_at.
    """
    local_end = datetime(train_end.year, train_end.month, train_end.day, tzinfo=_KYIV_TZ) + timedelta(days=1)
    return local_end.astimezone(UTC)


def _require_both_classes(frame: pl.DataFrame, fold: FoldSpec, *, label_column: str, part: str) -> None:
    """Однокласове вікно не дає визначеного AUC, тож фолд непридатний - це причина зупинки, а не бал 0,5."""
    present = sorted({int(value) for value in frame.get_column(label_column).to_list()})
    if present != [0, 1]:
        raise ScoringError(
            f"scoring: фолд {fold.fold_id} - {part} містить класи {present}, потрібні обидва; "
            f"змініть межі за підтримкою класів, перш ніж порівнювати моделі"
        )


def _validate_fold(frame: pl.DataFrame, fold: FoldSpec, *, label_column: str) -> None:
    """Придатність фолду на реальних даних: зрілість міток на train_end і обидва класи в обох вікнах."""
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
    """Перевіряє придатність кожного переданого фолду на цих даних і повертає їх без змін."""
    missing = [name for name in _MANIFEST_POPULATION_COLUMNS if name not in population.columns] + [
        name for name in ("tender_id", label_column, _LABEL_AVAILABILITY_COLUMN) if name not in labels.columns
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
    """Незмінний outer-маніфест §14.5, перевірений на переданій популяції та мітках.

    Межі фіксовані протоколом і не залежать від входу - від нього залежить лише те, чи маніфест
    взагалі буде повернутий: фолд без обох класів або без жодної зрілої на train_end мітки
    зупиняє побудову типізованою помилкою. Мовчазне повернення такого фолду з подальшим AUC=0,5
    видавало б відсутність даних за результат моделі. Функція детермінована: той самий вхід дає
    рівні за значенням FoldSpec, тому маніфест придатний для fingerprint конфігурації.
    """
    return _checked_folds(population, labels, _planned_folds(), label_column=label_column)


def development_folds(
    population: pl.DataFrame, labels: pl.DataFrame, *, label_column: str = "primary_label"
) -> tuple[FoldSpec, ...]:
    """Ті самі межі, але лише фолди зі статусом development: на них ухвалюються рішення про модель.

    Повторно використаний тест 2025 року сюди не входить і на цих даних не перевіряється - жоден
    вибір ознак, конфігурації чи порога на ньому не робиться (§14.3), тому його придатність не має
    зупиняти порівняння кандидатів. Оцінка на ньому лишається окремим прогоном протоколу
    з уже обраною моделлю.
    """
    folds = tuple(fold for fold in _planned_folds() if fold.cohort_status == "development")
    return _checked_folds(population, labels, folds, label_column=label_column)


def _parse_grid_value(token: str, param: str, file_name: str) -> float | int:
    """Ціле лишається цілим: LightGBM не приймає num_leaves=31.0."""
    if _INTEGER_TOKEN.match(token):
        return int(token)
    try:
        return float(token)
    except ValueError:
        raise ScoringError(f"scoring: {file_name} - нечислове значення '{token}' для '{param}'") from None


def load_tuning_grid(path: Path) -> TuningGrid:
    """Читає config/gbm_tuning_grid_<версія>.csv -> простір пошуку GBM разом із текстом джерела.

    Значення параметра перелічуються через пробіл у колонці values. Кількість дерев у довіднику
    заборонена: її визначає early stopping на inner-фолді, і другий її носій у сітці розійшовся б
    із фактично навченою моделлю. Текст файлу повертається як є - саме з нього рахується fingerprint
    конфігурації, тому зміна навіть нотатки лишає слід у звіті прогону.
    """
    if not path.exists():
        raise ScoringError(f"scoring: файл сітки підбору не знайдено - {path}")
    source = path.read_text(encoding="utf-8")
    # values читається рядком примусово: якщо в кожному рядку довідника стоїть одне число, polars
    # типізує колонку як f64 і num_leaves=2 мовчки стає 2.0, що LightGBM відхиляє вже на фіті
    frame = pl.read_csv(path, schema_overrides={"param": pl.String, "values": pl.String})
    missing_columns = [name for name in _REQUIRED_GRID_COLUMNS if name not in frame.columns]
    if missing_columns:
        raise ScoringError(f"scoring: {path.name} без колонок {', '.join(missing_columns)}")

    params: dict[str, tuple[float | int, ...]] = {}
    for row in frame.iter_rows(named=True):
        param = str(row["param"]).strip()
        if param == _N_ESTIMATORS_PARAM:
            raise ScoringError(
                f"scoring: {path.name} - {_N_ESTIMATORS_PARAM} не підбирається сіткою, "
                f"кількість дерев визначає early stopping на inner-фолді"
            )
        if param not in _TUNABLE_PARAMS:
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
    """sha256 канонічного подання {текст сітки, seed, фактичні конфігурації} -> короткий відбиток бюджету.

    Порядок кандидатів у відбиток не входить: перелік упорядковується канонічно, тому зміна
    реалізації семплера при тому самому наборі конфігурацій відбитка не змінює, а зміна будь-якого
    значення сітки, seed або складу кандидатів - змінює. Файл тут не пишеться: це чиста функція,
    її результат кладе у звіт викликач.
    """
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
    """Читає config/scoring_weights_<версія>.csv -> (версія, підписані ваги для WeightedIndexScorer).

    Знак ваги переносить напрям із CSV: higher_is_riskier лишає вагу додатною, lower_is_riskier інвертує.
    Перевірка суми групи == 1.0 номінальна: вона звіряє задекларовані ваги в CSV, а не ефективний
    внесок на реальній популяції. Ознака, відсутня майже на кожному рядку (days_to_award/
    supplier_age_days - ярус збагачення), після імпутації в центр скейлера дає тотожно нульовий
    доданок - її вага фактично не діє, хоча в сумі групи врахована (рев'ю SCR-1). Перерозподіл ваг
    у v2 обґрунтований покриттям НАВЧАЛЬНОГО вікна (feature_null_share_train): вибір ваги за
    покриттям тестового року був би підбором за тією ж популяцією, на якій модель оцінюється.
    """
    if not path.exists():
        raise ScoringError(f"scoring: файл ваг не знайдено - {path}")
    frame = pl.read_csv(path)
    missing_columns = [name for name in _REQUIRED_WEIGHT_COLUMNS if name not in frame.columns]
    if missing_columns:
        raise ScoringError(f"scoring: {path.name} без колонок {', '.join(missing_columns)}")

    names = frame.get_column("feature_name").to_list()
    unknown = [name for name in names if name not in FEATURES]
    if unknown:
        raise ScoringError(f"scoring: {path.name} містить імена поза реєстром ознак: {', '.join(unknown)}")

    external_space = set(feature_space(LabelProvenance.EXTERNAL, registry=FEATURES))
    uncovered = sorted(external_space - set(names))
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
    """Читає conclusion labels ING-7b, зберігаючи стару status policy для сумісності.

    Нові accepted-входи містять ``primary_label`` і не виводять outcome зі status. Старий
    monitoring index підтримується лише для відтворення історичних звітів і тестів.
    """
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
    """Читає gold/indicators.parquet: tender_id + простір ознак зовнішньої мітки, у сирому (нескейленому) вигляді."""
    scan = pl.scan_parquet(path)
    present = set(scan.collect_schema().names())
    missing = [name for name in ("tender_id", *feature_names) if name not in present]
    if missing:
        raise SchemaError(f"gold/indicators.parquet: бракує колонок {', '.join(missing)}")
    return scan.select("tender_id", *feature_names).collect()


def _read_silver(path: Path, *, extra_columns: Sequence[str] = ()) -> pl.DataFrame:
    """Читає з silver сегмент і дату процедури, потрібні для фільтра і out-of-time спліту.

    extra_columns добирає поля, яких скорингу не треба, а протоколу треба (buyer_id для кластерного
    інтервалу й розбиття за замовниками): друге читання того самого файлу дало б два джерела однієї
    сукупності, які розходяться при першій же зміні фільтра.
    """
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
    """indicators + silver -> неконкурентна сукупність сегмента A з датою режиму і втрати join.

    Спільний вхід скорингу (compute_scoring) і замороженого протоколу (SCR-1e): обидва оцінюють ту
    саму сукупність, тому фільтр сегмента й умова непорожньої дати режиму мають жити в одному місці.
    """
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
    """Читає train і test окремими потоковими планами без повної копії об'єднаної сукупності."""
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
    """Матриця у сирій шкалі: None -> NaN, без імпутації; категорійні коди йдуть числами. Придатна лише для GBM."""
    return frame.select([pl.col(name).cast(pl.Float64) for name in feature_names]).to_numpy()


def _impute_and_scale(
    frame: pl.DataFrame, feature_names: Sequence[str], scaler: RobustScalerParams
) -> npt.NDArray[np.float64]:
    """Матриця для WeightedIndexScorer/IsolationForestScorer: скейлені ознаки IND-5 + імпутація пропусків.

    WeightedIndexScorer документовано очікує вже нормалізований вхід. Ознаки, підібрані робастним
    скейлером (IND-5) - усі неперервні й лічильникові COMPUTED-ознаки без deferred, включно зі
    збагаченими days_to_award/supplier_age_days - центруються, масштабуються і стискаються
    soft-knee стелею: тотожність при |z| <= k=_SCALED_KNEE, далі f(z) = sign(z)*(b - (b-k)/(1+u)),
    де u = (|z|-k)/(b-k), b=_SCALED_BOUND (виродженому scale=1.0 у скейлері інакше нема стелі -
    див. коментар констант). Гілки зшиті по значенню (обидві дають k при |z|=k) і по похідній
    (1 у тотожності, (1+u)⁻² = 1 при u=0), тому зламу в коліні немає. Перетворення строго
    монотонне при будь-якому z: похідна ніде не обертається на нуль, тож два різні сирі значення
    лишаються різними й у хвості (SCR-1c). Наближення до стелі поліноміальне, ~(b-k)²/|z|, а не
    експоненційне, тому округлення до рівно ±b у float64 на реальних ознаках недосяжне - на
    відміну від b*tanh(z/b), де точні зв'язки починаються вже при z≈94 (хвіст series_length,
    SCR-1). Пропуск після цього замінюється на 0.0 (центр навчального вікна - нейтральне
    значення). Бінарні ознаки поза скейлером отримують пропуск як 0 (відсутність зафіксованої
    ознаки). Медіана вхідного frame тут не рахується: статистика для заповнення пропуску завжди
    йде з train-фітованого скейлера, ніколи з популяції виклику.
    """
    scaled_names = set(scaler.feature_names)
    exprs: list[pl.Expr] = []
    for name in feature_names:
        col = pl.col(name).cast(pl.Float64)
        if name in scaled_names:
            center, scale = scaler.centers[name], scaler.scales[name]
            scaled = (col - center) / scale
            magnitude = scaled.abs()
            # clip(0) лишає другу гілку визначеною і всередині коліна, де вона не використовується:
            # інакше при |z| = k - (b-k) знаменник 1+u обертається на нуль і дає inf у відкинутій гілці
            excess = (magnitude - _SCALED_KNEE).clip(lower_bound=0.0) / (_SCALED_BOUND - _SCALED_KNEE)
            saturated = _SCALED_BOUND - (_SCALED_BOUND - _SCALED_KNEE) / (1.0 + excess)
            expr = pl.when(magnitude <= _SCALED_KNEE).then(scaled).otherwise(scaled.sign() * saturated).fill_null(0.0)
        elif FEATURES[name].dtype is FeatureDtype.BINARY:
            expr = col.fill_null(0.0)
        elif FEATURES[name].dtype is FeatureDtype.CATEGORICAL:
            # Код - ідентифікатор, а не величина: шкалювання змішало б відстані між кодами зі змістом.
            # Порожній код читається як невідоме значення.
            expr = col.fill_null(float(_UNKNOWN_CATEGORY_CODE))
        else:
            raise ScoringError(
                f"scoring: ознака '{name}' поза скейлером і не бінарна - простір ознак розійшовся з _SCALED_FEATURES"
            )
        exprs.append(expr.alias(name))
    return frame.select(exprs).to_numpy()


_UNKNOWN_CATEGORY_CODE: Final = RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN]
# Категорійні й бінарні ознаки нормалізації не підлягають
_UNSCALED_DTYPES: Final = (FeatureDtype.BINARY, FeatureDtype.CATEGORICAL)


def _baseline_feature_names(feature_names: Sequence[str]) -> tuple[str, ...]:
    """Підмножина простору, доступна індексній моделі й лісу: ознаки, випущені з першою версією набору."""
    return tuple(name for name in feature_names if FEATURES[name].since is FeatureSetVersion.V1)


def missingness_matrix(frame: pl.DataFrame, feature_names: Sequence[str]) -> npt.NDArray[np.float64]:
    """Матриця маркерів заповненості для базової моделі лише за пропусками: 1.0 - значення є, 0.0 - його немає.

    Модель на такій матриці не бачить самих значень, тож її якість вимірює, скільки сигналу несе сама
    структура пропусків (хто збагачений, у кого є історія). Для категорійної ознаки код станів
    (невідоме, не збагачено, порожньо) - теж відсутність значення, бо у словнику він не стоїть.
    """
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
    """Train-фітоване перетворення адитивної моделі без порядкової семантики кодів категорій."""

    source_feature_names: tuple[str, ...]
    numeric_feature_names: tuple[str, ...]
    categorical_feature_names: tuple[str, ...]
    category_levels: Mapping[str, tuple[int, ...]]
    scaler: RobustScalerParams

    @property
    def output_feature_names(self) -> tuple[str, ...]:
        """Імена фактичних колонок моделі: числа, one-hot категорії та прапорці заповненості."""
        categories = tuple(
            category_column_name(name, code)
            for name in self.categorical_feature_names
            for code in self.category_levels[name]
        )
        presence = tuple(presence_column_name(name) for name in self.source_feature_names)
        return (*self.numeric_feature_names, *categories, *presence)

    def transform(self, frame: pl.DataFrame) -> npt.NDArray[np.float64]:
        """Застосовує статистики train і зводить небачені категорії до зарезервованого UNKNOWN."""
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
    """Підбирає scaler і словник категорій тільки на переданій навчальній частині фолду."""
    names = tuple(feature_names)
    categorical = tuple(name for name in names if FEATURES[name].dtype is FeatureDtype.CATEGORICAL)
    numeric = tuple(name for name in names if name not in set(categorical))
    scaler = _fit_block_scaler(train, numeric, block_id=block_id)
    raw = _raw_matrix(train, names)
    seen = fold_seen_category_codes(raw, feature_names=names, categorical_features=categorical)
    reserved = frozenset(RESERVED_CATEGORY_CODES.values())
    levels = {name: tuple(sorted(seen[name] | reserved)) for name in categorical}
    return LogisticPreprocessor(names, numeric, categorical, levels, scaler)


def preprocessor_from_artifact(artifact: ScorerArtifact) -> LogisticPreprocessor:
    """Препроцесор, зібраний з артефакту: відтворення бере статистики вікна навчання, а не поточних даних.

    Підбір тут неможливий за побудовою - жодне поле не рахується з переданої сукупності, тому
    скорування нової популяції не може непомітно перенести її медіану чи склад категорій у модель.
    """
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
    """Записує артефакт скорера як JSON; той самий артефакт дає той самий файл побайтово."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(serialize_artifact(artifact), handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def load_scorer_artifact(path: Path) -> ScorerArtifact:
    """Читає заморожений скорер із диска; відсутній файл - зупинка, а не скорування без моделі."""
    if not path.exists():
        raise IngestError(f"Scoring: не знайдено артефакт скорера - {path}")
    return deserialize_artifact(json.loads(path.read_text(encoding="utf-8")))


def feature_set_fingerprint(feature_names: Sequence[str], version: FeatureSetVersion) -> str:
    """sha256 від упорядкованих імен, шкал і версій випуску ознак та версії набору.

    Імена поза реєстром входять із позначкою, а не відкидаються: відбиток має відрізняти набори, навіть
    коли реєстр ще не знає нової колонки.
    """
    lines = [f"version={version.value}"]
    for name in feature_names:
        spec = FEATURES.get(name)
        lines.append(f"{name}|{spec.dtype.value}|{spec.since.value}" if spec else f"{name}|unregistered|-")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _null_share(frame: pl.DataFrame, feature_names: Sequence[str]) -> dict[str, float]:
    """Частка пропуску по кожній ознаці в межах переданої популяції; на порожній популяції - 0.0."""
    counts = frame.select(feature_names).null_count().row(0, named=True)
    height = frame.height
    return {name: (float(counts[name]) / height if height else 0.0) for name in feature_names}


def _score_stats(scores: npt.NDArray[np.float64]) -> dict[str, float]:
    """Описова статистика розподілу балів: min/q25/median/q75/max."""
    values = np.quantile(np.asarray(scores, dtype=np.float64), _QUANTILES)
    return {
        "score_min": float(values[0]),
        "score_q25": float(values[1]),
        "score_median": float(values[2]),
        "score_q75": float(values[3]),
        "score_max": float(values[4]),
    }


def _rank_order(scores: npt.NDArray[np.float64], tender_ids: Sequence[str]) -> npt.NDArray[np.intp]:
    """Єдиний tie-break протоколу SCR-1e: бал спадає, за рівних балів tender_id зростає.

    np.argsort(-scores) - нестабільний quicksort, тож за однакових балів склад топ-k залежав від
    порядку читання parquet (на реальних даних: 604 унікальні бали на 666 мічених рядків, 62 у
    зв'язках). Порівнювати моделі можна лише за рангом, який не змінюється між прогонами.
    """
    if len(tender_ids) != len(scores):
        raise ScoringError(f"scoring: {len(tender_ids)} ідентифікаторів на {len(scores)} балів - ранг не визначений")
    return np.array(sorted(range(len(scores)), key=lambda i: (-scores[i], tender_ids[i])), dtype=np.intp)


def _precision_at_k(
    y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64], tender_ids: Sequence[str], ks: Sequence[int]
) -> dict[str, float]:
    """Точність у топ-k за рангом протоколу; k, що перевищує розмір міченої тестової вибірки, пропускається."""
    sorted_labels = y_true[_rank_order(scores, tender_ids)]
    n = len(y_true)
    return {str(k): float(sorted_labels[:k].sum()) / k for k in ks if k <= n}


def _auc_roc(y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64]) -> float | None:
    """AUC-ROC або None, якщо мічена тестова вибірка містить лише один клас (метрика невизначена).

    Клас перевіряється до виклику: залежно від версії scikit-learn однокласовий y_true або валить
    ValueError, або лише попереджає й повертає NaN - обидва мають давати None, а не NaN у JSON-звіті.
    """
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, scores))
    except ValueError:
        return None


def _average_precision(y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64]) -> float | None:
    """AUC-PR або None на однокласовій вибірці; при дисбалансі 81/19 чесніший показник за AUC-ROC.

    Базова лінія AUC-PR дорівнює частці позитивного класу, тому метрика прямо порівнюється
    з positive_rate_test, тоді як 0,5 для AUC-ROC такого зв'язку не має.
    """
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(average_precision_score(y_true, scores))
    except ValueError:
        return None


def _bootstrap_auc_ci(
    y_true: npt.NDArray[np.int8],
    scores: npt.NDArray[np.float64],
    *,
    random_state: int,
    repeats: int = _BOOTSTRAP_REPEATS,
) -> dict[str, float | int] | None:
    """Перцентильний бутстреп-інтервал AUC-ROC по парах (мітка, бал) міченої тестової вибірки.

    Однокласові ресемпли пропускаються: AUC на них не визначений, і підстановка 0,5 звузила б
    інтервал штучно. Якщо двокласових ресемплів не трапилося взагалі - інтервалу не існує.
    n_bootstrap у звіті - кількість ресемплів, на яких перцентиль справді порахований, а не
    запитані _BOOTSTRAP_REPEATS: на малій міченій вибірці відкидається помітна частка (рев'ю SCR-1c).
    repeats параметризовано з продакшн-дефолтом: протокол SCR-1e рахує інтервал для трьох моделей
    у кожному блоці й двома схемами ресемплу, тож фікстура тесту інакше платила б десятки секунд.
    """
    if len(np.unique(y_true)) < 2:
        return None
    values: list[float] = []
    for index in _bootstrap_indices(len(y_true), random_state=random_state, repeats=repeats):
        resampled = y_true[index]
        if len(np.unique(resampled)) < 2:
            continue
        values.append(float(roc_auc_score(resampled, scores[index])))
    if not values:
        return None
    low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
    return {"low": float(low), "high": float(high), "n_bootstrap": len(values)}


def _bootstrap_indices(n_rows: int, *, random_state: int, repeats: int) -> Iterator[npt.NDArray[np.int64]]:
    """Позиції рядкового бутстрепу: один seed - одна послідовність ресемплів для кожної метрики.

    Інтервали AUC і P@k генерують її кожен сам із того самого seed, тож i-й ресемпл у них спільний,
    а жоден не витрачає потік генератора іншого - додавання метрики не зсуває межі вже наявних.
    """
    rng = np.random.default_rng(random_state)
    for _ in range(repeats):
        yield rng.integers(0, n_rows, n_rows)


def _bootstrap_precision_ci(
    y_true: npt.NDArray[np.int8],
    scores: npt.NDArray[np.float64],
    tender_ids: Sequence[str],
    ks: Sequence[int],
    *,
    random_state: int,
    repeats: int = _BOOTSTRAP_REPEATS,
) -> dict[str, dict[str, float | int]]:
    """Перцентильний бутстреп-інтервал P@k на тих самих ресемплах рядків, що й інтервал AUC.

    Кожен ресемпл рахує сам _precision_at_k, тож tie-break (бал спадає, tender_id зростає) той самий,
    що й у точковій оцінці. Ресемпл має обсяг вибірки, тому набір визначених k збігається з точковою
    оцінкою: k понад обсяг відсутній і тут. Однокласовий ресемпл не відкидається - P@k на ньому
    визначена, на відміну від AUC, тож n_bootstrap дорівнює запитаній кількості повторів.
    """
    if len(y_true) == 0:
        return {}
    samples: dict[str, list[float]] = {}
    for index in _bootstrap_indices(len(y_true), random_state=random_state, repeats=repeats):
        replicate = _precision_at_k(y_true[index], scores[index], [tender_ids[i] for i in index], ks)
        for k, value in replicate.items():
            samples.setdefault(k, []).append(value)
    intervals: dict[str, dict[str, float | int]] = {}
    for k, values in samples.items():
        low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
        intervals[k] = {"low": float(low), "high": float(high), "n_bootstrap": len(values)}
    return intervals


def _monotone_constraints(feature_names: Sequence[str], signed_weights: Mapping[str, float]) -> tuple[int, ...]:
    """Напрям ознаки з підписаної ваги довідника -> вектор обмежень LightGBM у порядку колонок матриці.

    Напрям - апріорне доменне знання (вище значення ознаки не може знижувати ризик), а не параметр
    підбору: на 2126 мічених рядках обмеження працює як регуляризація й виключає підгонку під шум
    у зворотний бік. Нульова вага означає невизначений напрям, тобто відсутність обмеження.
    """
    # Ознаки пізніших версій довідник ваг не покриває: для них напряму немає, тож вони без обмеження.
    missing = [
        name
        for name in feature_names
        if name not in signed_weights and (name not in FEATURES or FEATURES[name].since is FeatureSetVersion.V1)
    ]
    if missing:
        raise ScoringError(f"scoring: у довіднику ваг немає напряму для ознак: {', '.join(missing)}")
    return tuple(int(np.sign(signed_weights.get(name, 0.0))) for name in feature_names)


def _forward_block_splits(
    dates: Sequence[date], *, n_splits: int
) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    """Inner forward-фолди: рядки подані в порядку дати, навчальна частина строго раніша за валідаційну.

    Попередня блокована CV брала в навчання й блоки ПІСЛЯ валідаційного, тобто оцінювала модель,
    яка бачила майбутнє відносно вікна, що його й прогнозує (§14.2 п.4). Тут навчання - суцільний
    префікс, що розширюється з кожним фолдом, тому мітка процедури, пізнішої за навчальне вікно
    фолду, вплинути на вибір гіперпараметрів цього фолду не може.

    Блоки лишаються суцільними відрізками поданого порядку, без стратифікації за класом. Ознаки
    простору - віконні агрегати, майже тотожні для сусідніх рядків того самого замовника чи серії
    (series_length спільна для всієї серії, buyer_hhi_window - ковзне 365-денне вікно портфеля);
    перемішування розкидало б такі рядки-побратими між навчальною і валідаційною частинами й
    завищило б CV. StratifiedKFold(shuffle=False) при дрейфі частки позитивного класу різав би
    кожен клас окремо й склеював уривки різних календарних періодів, тобто сам фрагментував би час.
    Ціна відмови: валідаційна частина буває однокласовою - тоді AUC невизначений і фолд випадає
    з усереднення (_search_gbm_params).

    Рядки тієї самої дати, що й початок валідаційного блоку, у навчальну частину не входять: інакше
    max(train) == min(validation), а порядок усередині доби береться з порядку читання parquet, тож
    межа фолду перестає бути часовою. Фолд без навчальної частини не повертається.
    """
    blocks = np.array_split(np.arange(len(dates), dtype=np.intp), n_splits)
    splits: list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]] = []
    for block in blocks[1:]:
        if block.size == 0:
            continue
        boundary = dates[int(block[0])]
        train_index = np.array([i for i in range(int(block[0])) if dates[i] < boundary], dtype=np.intp)
        if train_index.size > 0:
            splits.append((train_index, block))
    return splits


def _fold_local_categories(
    X_train: npt.NDArray[np.float64],  # noqa: N803 - X: усталена назва матриці ознак
    X_other: npt.NDArray[np.float64],  # noqa: N803 - X: усталена назва матриці ознак
    *,
    feature_names: Sequence[str],
    categorical_features: Sequence[str],
) -> npt.NDArray[np.float64]:
    """Копія другої матриці, у якій коди, не бачені в train цього фолду, зведені до UNKNOWN.

    Словник категорій підібраний на всьому development-вікні, тому код, уперше вжитий пізніше за
    навчальне вікно фолду, приніс би в його оцінювання майбутнє. Без категорійних колонок матриця
    повертається без копіювання - жодної роботи тут немає.
    """
    if not categorical_features:
        return X_other
    seen = fold_seen_category_codes(X_train, feature_names=feature_names, categorical_features=categorical_features)
    return map_unseen_categories_to_unknown(X_other, feature_names=feature_names, seen_codes=seen)


def _skipped_search(
    reason: str,
    *,
    grid_version: str,
    n_iter: int | None,
    n_splits: int | None,
    scoring: str | None,
    duration_s: float,
    config_fingerprint: str | None = None,
    n_configurations: int = 0,
    categorical_features: Sequence[str] = (),
    class_weight: ClassWeight = ClassWeight.BALANCED,
    collect_trials: bool = False,
) -> dict[str, Any]:
    """Запис звіту для випадку, коли підбір не дав результату; гіперпараметри при цьому все одно відомі.

    Пропуск підбору не означає невідомих гіперпараметрів: фінальний фіт усе одно робиться з
    дефолтами GBMScorer, і звіт має називати їх, а не лишати порожній словник. Склад ключів той
    самий, що й в успішного запису, інакше звіт довелося б читати двома різними способами.
    """
    return {
        "categorical_features": list(categorical_features),
        "class_weight": class_weight.value,
        **({"trials": []} if collect_trials else {}),
        "skipped": True,
        "reason": reason,
        "grid_version": grid_version,
        "config_fingerprint": config_fingerprint,
        "n_iter": n_iter,
        "n_configurations": n_configurations,
        "n_splits": n_splits,
        "n_folds": 0,
        "n_folds_scored": 0,
        "scoring": scoring,
        "early_stopping_rounds": None,
        "n_estimators_cap": None,
        "selected": dict(GBM_DEFAULT_PARAMS),
        "best_in_time_cv_auc_roc": None,
        "duration_s": duration_s,
    }


def _sample_configurations(grid: TuningGrid, *, n_iter: int, random_state: int) -> tuple[dict[str, Any], ...]:
    """Фактичний перелік кандидатів; ParameterSampler сам обрізає вибірку до розміру сітки, тож їх ≤ n_iter."""
    sampler = ParameterSampler(dict(grid.params), n_iter=n_iter, random_state=random_state)
    return tuple(dict(candidate) for candidate in sampler)


def _search_gbm_params(
    X: npt.NDArray[np.float64],  # noqa: N803 - X: усталена назва матриці ознак у контракті sklearn
    y: npt.NDArray[np.int8],
    dates: Sequence[date],
    *,
    available_at: Sequence[datetime] | None = None,
    feature_names: Sequence[str],
    random_state: int,
    monotone_constraints: Sequence[int],
    grid: TuningGrid,
    n_splits: int = _SEARCH_N_SPLITS,
    n_iter: int = _SEARCH_N_ITER,
    max_estimators: int = _SEARCH_MAX_ESTIMATORS,
    early_stopping_rounds: int = _EARLY_STOPPING_ROUNDS,
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    categorical_features: Sequence[str] = (),
    class_weight: ClassWeight = ClassWeight.BALANCED,
    collect_trials: bool = False,
) -> dict[str, Any]:
    """Підбір гіперпараметрів на inner forward-фолдах **лише навчальної вибірки**; запис для звіту.

    Тестове вікно у сигнатуру не входить навмисно: вибір гіперпараметрів за результатом на 666
    мічених рядках тестового року сам був би підгонкою, а не оцінюванням. Outer-валідація
    маніфесту для early stopping теж не використовується (§14.5): зупинка й підбір живуть
    усередині навчального вікна. monotone_constraints у сітку не входить - напрям ознаки
    застосовується завжди як вбудований пріор. scale_pos_weight не приходить ззовні: глобальне
    значення, пораховане на всій навчальній вибірці, занесло б у вагу фолду баланс класів його ж
    валідаційної частини, тому вага рахується на навчальній частині кожного фолду окремо.

    Кількість дерев не підбирається: кожен кандидат навчається до стелі max_estimators із зупинкою
    за AUC валідаційної частини свого фолду, а у звіт іде медіана фактичних зупинок по фолдах -
    одне число замість чотирьох, стійке до фолду, що зупинився надто рано. Фолд, чия валідаційна
    або навчальна частина однокласова, не оцінюється взагалі: AUC на ньому невизначений, а зупиняти
    бустинг нема за чим.

    grid/n_splits/n_iter/max_estimators параметризовані з дефолтами, рівними продакшн-константам:
    інакше єдина фікстура, на якій CV взагалі можна перевірити тестом, змушена була б проходити
    крізь сітку з min_child_samples=40, де жоден вузол не ділиться, усі кандидати дають константну
    модель і mean_auc == 0,5 тотожно - тобто тест перевіряв би вироджений артефакт замість
    поведінки (рев'ю SCR-1c, другий раунд).

    Отриманий best_in_time_cv_auc_roc - **in-time CV на навчальному вікні**. З out-of-time auc_roc
    тестового року він не порівнюється напряму: різні популяції, різні режими, а сусідні рядки
    віконних ознак лишаються по різні боки стиків блоків.

    categorical_features називає номінальні колонки: коди, не бачені в навчальній частині фолду,
    зводяться у його валідації до UNKNOWN, бо глобальний словник підібраний на всьому development і
    сам по собі train-only для раннього фолду не є. class_weight=balanced відтворює вагу класу,
    пораховану на навчальній частині кожного фолду; none лишає вибірку незваженою. collect_trials
    додає в запис кожен оцінений кандидат - без цього у звіті лишався б тільки переможець.
    """
    if _N_ESTIMATORS_PARAM in grid.params:
        raise ScoringError(
            f"scoring: сітка {grid.version} містить {_N_ESTIMATORS_PARAM} - кількість дерев визначає "
            f"early stopping на inner-фолді, двох джерел одного числа бути не може"
        )

    smallest_class = int(np.bincount(y.astype(np.int64), minlength=2).min())
    if smallest_class < n_splits:
        return _skipped_search(
            f"менший клас навчальної вибірки має {smallest_class} рядків, "
            f"CV на {n_splits} часових блоках потребує щонайменше {n_splits}",
            grid_version=grid.version,
            n_iter=None,
            n_splits=None,
            scoring=None,
            duration_s=0.0,
            categorical_features=categorical_features,
            class_weight=class_weight,
            collect_trials=collect_trials,
        )

    started = time.perf_counter()
    # Сортування тут, а не тільки у виклику: блок фолду - відрізок ПОДАНОГО порядку рядків, тож
    # календарним він буває лише за впорядкованого входу. Інакше дрейф частки позитивного класу
    # розмазується по всіх блоках і CV дає інше число (виміряно на фікстурі: 0,9266 проти 0,9396).
    if available_at is not None and len(available_at) != len(y):
        raise ScoringError(f"scoring: дат доступності міток {len(available_at)} на {len(y)} навчальних рядків")
    order = sorted(range(len(y)), key=lambda i: dates[i])
    X_sorted, y_sorted = X[order], y[order]  # noqa: N806 - X: усталена назва матриці ознак
    dates_sorted = [dates[i] for i in order]
    availability_sorted = None if available_at is None else [available_at[i] for i in order]

    splits = _forward_block_splits(dates_sorted, n_splits=n_splits)
    candidates = _sample_configurations(grid, n_iter=n_iter, random_state=random_state)
    fingerprint = tuning_fingerprint(grid.source, seed=random_state, configurations=candidates)
    if not splits:
        return _skipped_search(
            f"жоден із {n_splits} часових блоків не має навчальної частини, строго ранішої за валідаційну",
            grid_version=grid.version,
            n_iter=n_iter,
            n_splits=n_splits,
            scoring=_SEARCH_SCORING,
            duration_s=time.perf_counter() - started,
            config_fingerprint=fingerprint,
            n_configurations=len(candidates),
            categorical_features=categorical_features,
            class_weight=class_weight,
            collect_trials=collect_trials,
        )

    best_params: dict[str, Any] = {}
    best_score: float | None = None
    best_iterations: list[int] = []
    n_folds_scored = 0
    trials: list[dict[str, Any]] = []
    categorical = tuple(categorical_features)
    for candidate in candidates:
        fold_scores: list[float] = []
        fold_iterations: list[int] = []
        for original_train_index, valid_index in splits:
            train_index = original_train_index
            if availability_sorted is not None:
                # У внутрішньому train доступні лише висновки, опубліковані до його власної межі.
                cutoff = _fit_cutoff(dates_sorted[int(train_index[-1])])
                train_index = np.array([i for i in train_index if availability_sorted[int(i)] < cutoff], dtype=np.intp)
            if train_index.size == 0:
                continue
            y_train, y_valid = y_sorted[train_index], y_sorted[valid_index]
            # Однокласова частина фолду - очікуваний наслідок дрейфу частки позитивного класу, а не
            # помилка даних: AUC на ній невизначений, зупиняти бустинг нема за чим, а однокласове
            # навчання дало б модель без другого стовпця ймовірності. Такий фолд випадає з усереднення.
            if len(np.unique(y_valid)) < 2 or len(np.unique(y_train)) < 2:
                continue
            X_train = X_sorted[train_index]  # noqa: N806 - X: усталена назва матриці ознак
            X_valid = _fold_local_categories(  # noqa: N806 - X: усталена назва матриці ознак
                X_train, X_sorted[valid_index], feature_names=feature_names, categorical_features=categorical
            )
            scorer = GBMScorer(
                feature_names,
                random_state=random_state,
                n_estimators=max_estimators,
                scale_pos_weight=(balanced_scale_pos_weight(y_train) if class_weight is ClassWeight.BALANCED else None),
                monotone_constraints=monotone_constraints,
                categorical_features=categorical,
                feature_set_version=feature_set_version,
                **candidate,
            )
            scorer.fit(
                X_train,
                y_train,
                dates=[dates_sorted[i] for i in train_index],
                eval_X=X_valid,
                eval_y=y_valid,
                eval_dates=[dates_sorted[i] for i in valid_index],
                early_stopping_rounds=early_stopping_rounds,
            )
            fold_scores.append(float(roc_auc_score(y_valid, scorer.score(X_valid))))
            fold_iterations.append(scorer.best_iteration_ or max_estimators)
        if collect_trials:
            trials.append(
                {
                    "params": dict(candidate),
                    "mean_inner_forward_roc_auc": float(np.mean(fold_scores)) if fold_scores else None,
                    "fold_roc_auc": list(fold_scores),
                    "n_folds_scored": len(fold_scores),
                    "best_iterations": list(fold_iterations),
                }
            )
        if not fold_scores:
            continue
        mean_auc = float(np.mean(fold_scores))
        if best_score is None or mean_auc > best_score:
            best_score, best_params, best_iterations = mean_auc, dict(candidate), fold_iterations
            n_folds_scored = len(fold_scores)

    if best_score is None:
        # Класи розділені в часі повністю: жоден фолд не дав визначеного AUC, тому порівнювати
        # кандидатів нема за чим. Середнє по порожньому списку дало б NaN у звіті замість причини.
        return _skipped_search(
            f"жоден із {len(splits)} forward-фолдів не дав визначеного AUC: частина кожного однокласова",
            grid_version=grid.version,
            n_iter=n_iter,
            n_splits=n_splits,
            scoring=_SEARCH_SCORING,
            duration_s=time.perf_counter() - started,
            config_fingerprint=fingerprint,
            n_configurations=len(candidates),
            categorical_features=categorical,
            class_weight=class_weight,
            collect_trials=collect_trials,
        )

    selected = dict(best_params)
    selected[_N_ESTIMATORS_PARAM] = max(1, int(np.median(best_iterations)))
    return {
        "skipped": False,
        "reason": None,
        "grid_version": grid.version,
        # Відбиток {сітка, seed, фактичні кандидати}: без нього звіт не звіряється з довідником,
        # яким прогін насправді користувався (§14.5, артефакт "fingerprint конфігурації")
        "config_fingerprint": fingerprint,
        "n_iter": n_iter,
        "n_configurations": len(candidates),
        "n_splits": n_splits,
        # Форвард-фолдів на один менше за блоки; скільки з них дали визначений AUC - окремо, інакше
        # середнє по двох фолдах у звіті не відрізнити від середнього по чотирьох
        "n_folds": len(splits),
        "n_folds_scored": n_folds_scored,
        "scoring": _SEARCH_SCORING,
        "early_stopping_rounds": early_stopping_rounds,
        "n_estimators_cap": max_estimators,
        "selected": selected,
        # Перелік колонок, поданих LightGBM як номінальні, іде у звіт прогону: без нього не видно,
        # чи код словника ділився як множина, чи за числовим порогом
        "categorical_features": list(categorical),
        "class_weight": class_weight.value,
        # Назва фіксує, що це in-time CV навчального вікна, а не out-of-time результат тестового року
        "best_in_time_cv_auc_roc": best_score,
        # Ціна підбору (n_iter*n_folds фітів) окремо від fit_duration_s фінальної моделі: інакше
        # у звіті лишається лише час одного фіту, і вартість прогону в журналі занижена.
        "duration_s": time.perf_counter() - started,
        **({"trials": trials} if collect_trials else {}),
    }


@dataclass(slots=True, frozen=True)
class ModelMetrics:
    """Метрики одного скорера на out-of-time спліті; extra несе поля, специфічні лише для GBM."""

    fit_duration_s: float
    n_train_rows: int
    n_test_rows: int
    score_min: float
    score_q25: float
    score_median: float
    score_q75: float
    score_max: float
    extra: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Плоский словник метрик моделі для JSON-звіту."""
        base: dict[str, Any] = {
            "fit_duration_s": self.fit_duration_s,
            "n_train_rows": self.n_train_rows,
            "n_test_rows": self.n_test_rows,
            "score_min": self.score_min,
            "score_q25": self.score_q25,
            "score_median": self.score_median,
            "score_q75": self.score_q75,
            "score_max": self.score_max,
        }
        base.update(self.extra)
        return base


@dataclass(slots=True, frozen=True)
class ScoringReport:
    """Підсумок SCR-1: три скорери на out-of-time спліті неконкурентної популяції."""

    weights_version: str
    feature_names: tuple[str, ...]
    train_start: date
    train_end: date
    test_year: int
    join_mismatches: int
    noncompetitive_test_population: int
    # Частка пропуску по кожній ознаці на скорованій (тестовій) популяції: без цього поля вага
    # групи "counterparty" (config/scoring_weights_v1.csv) виглядає задіяною на кожному рядку,
    # хоча days_to_award/supplier_age_days відсутні майже завжди (ярус збагачення) - рев'ю SCR-1.
    feature_null_share: Mapping[str, float]
    # Те саме на навчальному вікні. Ваги config/scoring_weights_v2.csv обґрунтовуються саме цим
    # числом: обґрунтування покриттям тестового року було б підбором ваг за тією популяцією, на
    # якій модель потім оцінюється (рев'ю SCR-1c). Тестова частка лишається діагностикою прогону.
    feature_null_share_train: Mapping[str, float]
    models: Mapping[str, ModelMetrics]
    input_sha256: Mapping[str, str] = field(default_factory=dict)
    scores_sha256: str | None = None

    @property
    def config_version(self) -> str:
        """Версія довідника ваг під ключем, якого вимагає артефакт SCR-1c; джерело те саме, розійтися не може."""
        return self.weights_version

    def as_metrics(self) -> dict[str, Any]:
        """Метрики у форматі reports/metrics/scoring_models.json."""
        return {
            "config_version": self.config_version,
            "weights_version": self.weights_version,
            "feature_names": list(self.feature_names),
            "train_window": {"train_start": self.train_start.isoformat(), "train_end": self.train_end.isoformat()},
            "test_year": self.test_year,
            "join_mismatches": self.join_mismatches,
            "noncompetitive_test_population": self.noncompetitive_test_population,
            "feature_null_share": dict(self.feature_null_share),
            "feature_null_share_train": dict(self.feature_null_share_train),
            "models": {name: metrics.as_dict() for name, metrics in self.models.items()},
            "input_sha256": dict(self.input_sha256),
            "scores_sha256": self.scores_sha256,
        }


def _build_scores_frame(
    test_population: pl.DataFrame,
    artifact: ScorerArtifact,
    scorer_matrix: npt.NDArray[np.float64],
    scorer_scores: npt.NDArray[np.float64],
    weighted_scores: npt.NDArray[np.float64],
    forest_scores: npt.NDArray[np.float64],
    gbm_scores: npt.NDArray[np.float64],
) -> pl.DataFrame:
    """Порядковий зріз скорингу тестової популяції для gold/scores.parquet: бал вітрини й розкладка за ним.

    score_final несе бал замороженого скорера, а indicators - його ж розкладку в шкалі log-odds.
    Інші три моделі лишаються окремими колонками порівняння: вони не ансамбль, і усереднення
    знищило б саме порівняння. Кожен рядок проходить ворота інваріанта перед записом - розкладка,
    що не сходиться з балом, у вітрину не потрапляє, бо пояснювала б не той бал, який показано.
    """
    explainer = artifact_explainer(artifact)
    indicators: list[str] = []
    for row, score in zip(scorer_matrix.tolist(), scorer_scores.tolist(), strict=True):
        explanation = explainer.explain(dict(zip(artifact.output_feature_names, row, strict=True)))
        verify_explanation(explanation, feature_names=artifact.feature_names, score=score)
        indicators.append(json.dumps(explanation_to_dict(explanation), sort_keys=True, ensure_ascii=False))
    return pl.DataFrame(
        [
            test_population.get_column("tender_id"),
            pl.Series("score_final", scorer_scores, dtype=pl.Float64),
            pl.Series("score_weighted_index", weighted_scores, dtype=pl.Float64),
            pl.Series("score_isolation", forest_scores, dtype=pl.Float64),
            pl.Series("score_gbm", gbm_scores, dtype=pl.Float64),
            pl.Series("indicators", indicators, dtype=pl.String),
        ]
    )


def _prepare_frozen_population(
    population: pl.DataFrame, artifact: ScorerArtifact, audit_conclusions: pl.DataFrame | None
) -> pl.DataFrame:
    """Додає runtime-ознаки audit-history лише до поточного пакета скорування."""
    required = set(artifact.feature_names) & set(AUDIT_HISTORY_FEATURES)
    if not required:
        return population
    if audit_conclusions is None:
        raise ScoringError("scoring: артефакт вимагає audit-history, але висновки ДАСУ не передано")
    features = build_audit_history_features(
        population.select("tender_id", "buyer_id", "regime_date"), audit_conclusions
    )
    return population.join(features, on="tender_id", how="left")


def _score_frozen_in_batches(
    test_population: pl.DataFrame,
    artifact: ScorerArtifact,
    *,
    audit_conclusions: pl.DataFrame | None = None,
    batch_rows: int = _SCORE_BATCH_ROWS,
) -> tuple[npt.NDArray[np.float64], float]:
    """Скорує замороженою моделлю пакетами, не матеріалізуючи повну one-hot матрицю."""
    preprocessor = preprocessor_from_artifact(artifact)
    scores = np.empty(test_population.height, dtype=np.float64)
    scoring_duration_s = 0.0
    for offset in range(0, test_population.height, batch_rows):
        length = min(batch_rows, test_population.height - offset)
        started = time.perf_counter()
        population_chunk = _prepare_frozen_population(
            test_population.slice(offset, length), artifact, audit_conclusions
        )
        matrix = preprocessor.transform(population_chunk)
        scores[offset : offset + length] = replay_scores(artifact, matrix)
        scoring_duration_s += time.perf_counter() - started
    return scores, scoring_duration_s


def _write_scores_frame_batched(
    output_path: Path,
    test_population: pl.DataFrame,
    artifact: ScorerArtifact,
    weighted_scores: npt.NDArray[np.float64],
    forest_scores: npt.NDArray[np.float64],
    gbm_scores: npt.NDArray[np.float64],
    *,
    audit_conclusions: pl.DataFrame | None = None,
    batch_rows: int = _SCORE_BATCH_ROWS,
) -> tuple[npt.NDArray[np.float64], float]:
    """Записує вітрину пакетами й атомарно замінює готовий Parquet.

    Розмір пакета обмежує одночасно і one-hot матрицю скорера, і список JSON-пояснень.
    Тимчасові частини об'єднуються потоково, тому кількість процедур не збільшує пік ОЗП.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preprocessor = preprocessor_from_artifact(artifact)
    scorer_scores = np.empty(test_population.height, dtype=np.float64)
    scoring_duration_s = 0.0

    with tempfile.TemporaryDirectory(prefix=".scores-", dir=output_path.parent) as temporary_dir:
        temporary_path = Path(temporary_dir)
        chunk_paths: list[Path] = []
        for chunk_number, offset in enumerate(range(0, test_population.height, batch_rows)):
            length = min(batch_rows, test_population.height - offset)
            output_chunk = test_population.slice(offset, length)
            population_chunk = _prepare_frozen_population(output_chunk, artifact, audit_conclusions)
            started = time.perf_counter()
            scorer_matrix = preprocessor.transform(population_chunk)
            scores_chunk = replay_scores(artifact, scorer_matrix)
            scoring_duration_s += time.perf_counter() - started
            scorer_scores[offset : offset + length] = scores_chunk

            chunk_path = temporary_path / f"chunk_{chunk_number:08d}.parquet"
            _build_scores_frame(
                output_chunk,
                artifact,
                scorer_matrix,
                scores_chunk,
                weighted_scores[offset : offset + length],
                forest_scores[offset : offset + length],
                gbm_scores[offset : offset + length],
            ).write_parquet(chunk_path, compression="zstd")
            chunk_paths.append(chunk_path)

        staged_path = temporary_path / "scores.parquet"
        pl.concat([pl.scan_parquet(path) for path in chunk_paths]).sink_parquet(
            staged_path, compression="zstd", maintain_order=True
        )
        staged_path.replace(output_path)

    return scorer_scores, scoring_duration_s


def _check_category_vocabulary(artifact: ScorerArtifact, path: Path) -> None:
    """Словник, яким закодовано номінальні ознаки входу, має бути тим самим, на якому заморожено скорер.

    Рівні артефакта - це Int32-коди ind_tender (колонка "<ознака>==<код>"), а не самі значення
    категорій. Перерахунок словника зсуває коди (нове значення, що стало лексикографічно раніше,
    зсуває всі наступні на одиницю), і та сама колонка починає важити інший CPV. Ні ширина матриці,
    ні межі [0;1] бала цього не виявляють, тому єдиний спосіб помітити підміну - звірити відбиток
    вмісту: рядок версії в імені файлу при зміні вмісту можна помилково лишити тим самим.
    """
    actual = _file_sha256(path)
    if actual != artifact.category_vocabulary_sha256:
        raise ScoringError(
            f"scoring: словник категорій {path.name} має відбиток {actual[:16]}, а скорер заморожено на "
            f"{artifact.category_vocabulary_sha256[:16]} - коди номінальних ознак могли зсунутися; "
            "перезаморозь скорер на цьому словнику або скоруй ind_tender, побудований тим самим"
        )


def _check_scored_window(artifact: ScorerArtifact, test_year: int, *, confirm_reused_test: bool) -> None:
    """Скорований рік має лежати поза вікном навчання артефакта й поза одноразовим фінальним тестом.

    Перша перевірка безумовна: якщо вікно навчання дотягується до 1 січня тестового року, частина
    скорованих рядків уже брала участь у фіті, і бал став би in-sample непомітно - жодного режиму
    обходу для цього немає. Друга вимагає явного жесту: вікно оцінювання фолду reused_test уже
    переглядалося, тож кожен прогін на ньому витрачає одноразовий фінальний benchmark.
    """
    test_start = date(test_year, 1, 1)
    if artifact.train_end >= test_start:
        raise ScoringError(
            f"scoring: вікно навчання скорера закінчується {artifact.train_end.isoformat()} і не передує "
            f"{test_start.isoformat()} - бал {test_year} року був би in-sample"
        )
    fold = next(
        (
            item
            for item in _planned_folds()
            if item.cohort_status == _REUSED_TEST_STATUS
            and item.eval_start <= date(test_year, 12, 31)
            and test_start <= item.eval_end
        ),
        None,
    )
    if fold is not None and not confirm_reused_test:
        raise ScoringError(
            f"scoring: {test_year} рік лежить у вікні оцінювання фолду {fold.fold_id} - одноразовий "
            "фінальний benchmark лишається за SCR-7 (ADR-029); передавай --confirm-reused-test "
            "лише в тій задачі"
        )


def compute_scoring(
    indicators_path: Path,
    silver_path: Path,
    monitoring_index_path: Path,
    weights_path: Path,
    scaler_path: Path,
    scorer_artifact_path: Path,
    category_vocabulary_path: Path,
    *,
    train_start: date,
    train_end: date,
    test_year: int,
    random_state: int,
    confirm_reused_test: bool = False,
    scores_output_path: Path | None = None,
    tuning_grid_path: Path | None = None,
    audit_details_path: Path | None = None,
    audit_violation_mapping_path: Path | None = None,
) -> ScoringReport:
    """ind_tender + мітка ДАСУ -> бал замороженого скорера у вітрину й три моделі порівняння поруч."""
    inputs = {
        "indicators": indicators_path,
        "silver": silver_path,
        "monitoring_index": monitoring_index_path,
        "weights": weights_path,
        "scaler": scaler_path,
        "scorer_artifact": scorer_artifact_path,
        "category_vocabulary": category_vocabulary_path,
    }
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"Scoring: не знайдено вхідних файлів: {', '.join(missing)}")

    weights_version, signed_weights = load_scoring_weights(weights_path)
    scaler = robust_scaler_from_dict(json.loads(scaler_path.read_text(encoding="utf-8")))
    artifact = load_scorer_artifact(scorer_artifact_path)
    audit_feature_names = set(artifact.feature_names) & set(AUDIT_HISTORY_FEATURES)
    audit_conclusions: pl.DataFrame | None = None
    if audit_feature_names:
        if audit_details_path is None or audit_violation_mapping_path is None:
            raise IngestError("Scoring: audit-history скорер вимагає details і mapping висновків ДАСУ")
        audit_inputs = {
            "audit_history_details": audit_details_path,
            "audit_violation_mapping": audit_violation_mapping_path,
        }
        missing_audit = [f"{name}={path}" for name, path in audit_inputs.items() if not path.exists()]
        if missing_audit:
            raise IngestError(f"Scoring: не знайдено audit-history входів: {', '.join(missing_audit)}")
        inputs.update(audit_inputs)
        audit_conclusions = read_audit_history_conclusions(
            audit_details_path, silver_path, audit_violation_mapping_path
        )
    # Ворота стоять до будь-яких обчислень: прогін, який спалює одноразовий тест або скорує in-sample,
    # не має дійти до запису балів, а тим паче до звіту з метриками.
    _check_scored_window(artifact, test_year, confirm_reused_test=confirm_reused_test)
    _check_category_vocabulary(artifact, category_vocabulary_path)
    feature_names = feature_space(LabelProvenance.EXTERNAL, registry=FEATURES)
    # Простір моделей порівняння і простір замороженого скорера різні: перший заморожений версією
    # набору V1, другий - контекстним блоком V2. Читається об'єднання, бо обидва рахуються на тих
    # самих рядках; колонок скорера в indicators.parquet версії V1 просто немає, і читання впаде
    # зрозумілою помилкою схеми, а не мовчазним пропуском ознаки.
    population_features = (
        *feature_names,
        *(
            name
            for name in artifact.feature_names
            if name not in set(feature_names) and name not in set(AUDIT_HISTORY_FEATURES)
        ),
    )

    train_population, test_population, join_mismatches = _scoring_populations(
        indicators_path,
        silver_path,
        population_features,
        train_start=train_start,
        train_end=train_end,
        test_year=test_year,
        extra_columns=("buyer_id",) if audit_feature_names else (),
    )

    if test_population.height == 0:
        raise ScoringError(f"scoring: неконкурентна тестова популяція {test_year} року порожня")

    label_scan = pl.scan_parquet(monitoring_index_path)
    label_columns = set(label_scan.collect_schema().names())
    selected_label_columns = (
        ("tender_id", "primary_label", "label_available_at")
        if "primary_label" in label_columns
        else ("tender_id", "status")
    )
    monitoring = label_scan.select(selected_label_columns).collect()
    labels = binary_labels_from_monitoring(monitoring)
    train_labels = (
        binary_labels_from_audit(monitoring, available_by=_fit_cutoff(train_end) - _CUTOFF_EPSILON)
        if "primary_label" in label_columns
        else labels
    )
    label_expr = pl.col("tender_id").replace_strict(labels, default=None, return_dtype=pl.Int8).alias("label")
    train_labeled = train_population.with_columns(
        pl.col("tender_id").replace_strict(train_labels, default=None, return_dtype=pl.Int8).alias("label")
    ).filter(pl.col("label").is_not_null())
    if "label_available_at" in monitoring.columns:
        train_labeled = train_labeled.join(monitoring.select("tender_id", "label_available_at"), on="tender_id")
    test_labeled = (
        test_population.with_row_index("_score_row").with_columns(label_expr).filter(pl.col("label").is_not_null())
    )

    if train_labeled.height == 0:
        raise ScoringError("scoring: у навчальному вікні немає жодного рядка з визначеною зовнішньою міткою")

    train_scaled = _impute_and_scale(train_population, feature_names, scaler)
    test_scaled = _impute_and_scale(test_population, feature_names, scaler)
    feature_null_share = _null_share(test_population, feature_names)
    feature_null_share_train = _null_share(train_population, feature_names)
    del train_population

    train_gbm = _raw_matrix(train_labeled, feature_names)
    train_gbm_labels = train_labeled.get_column("label").to_numpy().astype(np.int8)
    train_gbm_dates = train_labeled.get_column("regime_date").to_list()

    test_gbm = _raw_matrix(test_labeled, feature_names)
    test_gbm_labels = test_labeled.get_column("label").to_numpy().astype(np.int8)

    models: dict[str, ModelMetrics] = {}

    started = time.perf_counter()
    # WeightedIndexScorer.fit() нічого не підбирає (детермінована формула) - n_train_rows=0, а не
    # test_scaled.shape[0]: рівність із n_test_rows раніше читалася як "навчено на тестовому вікні",
    # хоча навчання для цієї моделі не існує (рев'ю SCR-1).
    weighted_scores = WeightedIndexScorer(feature_names, signed_weights).fit(test_scaled).score(test_scaled)
    models["weighted_index"] = ModelMetrics(
        fit_duration_s=time.perf_counter() - started,
        n_train_rows=0,
        n_test_rows=test_scaled.shape[0],
        **_score_stats(weighted_scores),
        extra={},
    )

    started = time.perf_counter()
    forest_scores = IsolationForestScorer(feature_names, random_state=random_state).fit(train_scaled).score(test_scaled)
    models["isolation_forest"] = ModelMetrics(
        fit_duration_s=time.perf_counter() - started,
        n_train_rows=train_scaled.shape[0],
        n_test_rows=test_scaled.shape[0],
        **_score_stats(forest_scores),
        extra={},
    )
    del train_scaled, test_scaled

    # Пріори моделі: напрям кожної ознаки з довідника ваг і вага класу з навчальних міток. Напрям
    # у сітку пошуку не входить і застосовується в кожному кандидаті. Глобальна вага класу коректна
    # лише для фінального фіту на всьому train; усередині CV кожен фолд рахує свою (_search_gbm_params).
    monotone_constraints = _monotone_constraints(feature_names, signed_weights)
    scale_pos_weight = balanced_scale_pos_weight(train_gbm_labels)
    search = _search_gbm_params(
        train_gbm,
        train_gbm_labels,
        train_gbm_dates,
        available_at=(
            train_labeled.get_column("label_available_at").to_list()
            if "label_available_at" in train_labeled.columns
            else None
        ),
        feature_names=feature_names,
        random_state=random_state,
        monotone_constraints=monotone_constraints,
        grid=load_tuning_grid(tuning_grid_path if tuning_grid_path is not None else _TUNING_GRID_PATH),
    )

    test_raw = _raw_matrix(test_population, feature_names)
    started = time.perf_counter()
    gbm = GBMScorer(
        feature_names,
        random_state=random_state,
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=monotone_constraints,
        **search["selected"],
    ).fit(train_gbm, train_gbm_labels, dates=train_gbm_dates)
    gbm_fit_duration = time.perf_counter() - started
    gbm_scores_on_population = gbm.score(test_raw)
    # Мічена тестова вибірка може бути порожньою (моніторинг не встиг охопити тестовий рік) -
    # це відсутність даних для AUC/precision_at_k, а не помилка виклику score() на порожній матриці.
    if test_gbm.shape[0] > 0:
        gbm_scores_on_labeled = gbm.score(test_gbm)
        auc_roc = _auc_roc(test_gbm_labels, gbm_scores_on_labeled)
        auc_roc_ci = _bootstrap_auc_ci(test_gbm_labels, gbm_scores_on_labeled, random_state=random_state)
        average_precision = _average_precision(test_gbm_labels, gbm_scores_on_labeled)
        precision_at_k = _precision_at_k(
            test_gbm_labels, gbm_scores_on_labeled, test_labeled.get_column("tender_id").to_list(), _PRECISION_KS
        )
        # Базова частка позитивного класу в тій самій міченій тестовій вибірці: без неї precision_at_k
        # читається як якість відбору, хоча на розрідженому зовнішньому критерії (SCR-1, 2126/666
        # рядків) вона може бути близькою до самого precision_at_k і не свідчити про ліфт (рев'ю SCR-1)
        positive_rate_test: float | None = float(test_gbm_labels.mean())
    else:
        auc_roc = None
        auc_roc_ci = None
        average_precision = None
        precision_at_k = {}
        positive_rate_test = None
    models["gbm"] = ModelMetrics(
        fit_duration_s=gbm_fit_duration,
        n_train_rows=train_gbm.shape[0],
        n_test_rows=test_raw.shape[0],
        **_score_stats(gbm_scores_on_population),
        extra={
            "feature_scope": "V1_external_baseline",
            "feature_names": list(feature_names),
            "label_available_before": _fit_cutoff(train_end).isoformat(),
            "label_policy": "primary_label" if "primary_label" in label_columns else "status_compat",
            "n_labeled_train": int(train_gbm.shape[0]),
            "n_labeled_test": int(test_gbm.shape[0]),
            "positive_rate_test": positive_rate_test,
            "auc_roc": auc_roc,
            "auc_roc_ci": auc_roc_ci,
            "average_precision": average_precision,
            "precision_at_k": precision_at_k,
            "scale_pos_weight": scale_pos_weight,
            "monotone_constraints": list(monotone_constraints),
            "hyperparameter_search": search,
        },
    )

    del test_raw
    scores_sha256: str | None = None
    if scores_output_path is not None:
        scorer_scores, scorer_duration_s = _write_scores_frame_batched(
            scores_output_path,
            test_population,
            artifact,
            weighted_scores,
            forest_scores,
            gbm_scores_on_population,
            audit_conclusions=audit_conclusions,
        )
        scores_sha256 = _file_sha256(scores_output_path)
    else:
        scorer_scores, scorer_duration_s = _score_frozen_in_batches(
            test_population, artifact, audit_conclusions=audit_conclusions
        )

    scorer_labeled_scores = scorer_scores[test_labeled.get_column("_score_row").to_numpy()]
    scorer_labeled_ids = test_labeled.get_column("tender_id").to_list()
    scorer_precision_at_k = _precision_at_k(test_gbm_labels, scorer_labeled_scores, scorer_labeled_ids, _PRECISION_KS)
    scorer_positive_rate = float(test_gbm_labels.mean()) if test_gbm_labels.size else None
    additive_metrics = ModelMetrics(
        fit_duration_s=scorer_duration_s,
        n_train_rows=0,
        n_test_rows=test_population.height,
        **_score_stats(scorer_scores),
        extra={
            "artifact_version": artifact.version,
            "feature_fingerprint": artifact.feature_fingerprint,
            "fitted_at": artifact.fitted_at.isoformat(),
            "training_window": {"start": artifact.train_start.isoformat(), "end": artifact.train_end.isoformat()},
            "n_labeled_test": int(test_gbm_labels.size),
            "positive_rate_test": scorer_positive_rate,
            "auc_roc": _auc_roc(test_gbm_labels, scorer_labeled_scores),
            "auc_roc_ci": _bootstrap_auc_ci(test_gbm_labels, scorer_labeled_scores, random_state=random_state),
            "average_precision": _average_precision(test_gbm_labels, scorer_labeled_scores),
            "precision_at_k": scorer_precision_at_k,
            "lift_at_k": (
                {k: value / scorer_positive_rate for k, value in scorer_precision_at_k.items()}
                if scorer_positive_rate
                else {}
            ),
        },
    )
    models = {artifact.model_id: additive_metrics, **models}

    return ScoringReport(
        weights_version=weights_version,
        feature_names=feature_names,
        train_start=train_start,
        train_end=train_end,
        test_year=test_year,
        join_mismatches=join_mismatches,
        noncompetitive_test_population=test_population.height,
        feature_null_share=feature_null_share,
        feature_null_share_train=feature_null_share_train,
        models=models,
        input_sha256={name: _file_sha256(path) for name, path in inputs.items()},
        scores_sha256=scores_sha256,
    )


# ── заморожений протокол розвитку та оцінки моделей (SCR-1e, §14.5) ──────────

# Робочий поріг практичної користі різниці AUC між двома кандидатами, зафіксований ДО прогону.
# 0,02 - найменша різниця, що на development-вибірці порядку двох тисяч мічених рядків ще змінює
# склад топ-k відбору для ручного аудиту; менша - це перестановка кількох десятків сусідніх рангів,
# яку однаково поглинає ширина довірчого інтервалу. Поріг НЕ є статистичним критерієм: він не
# контролює помилку першого роду, не виводиться з інтервалу й не робить різницю 0,021 "значущою".
# Він лише фіксує наперед, яку перевагу ми погодилися вважати вартою зміни моделі, щоб межа не
# обиралася після того, як числа вже побачені. Інтервали й парні дельти звітуються поруч і
# читаються окремо від цього прапорця (§14.5, "робочий поріг користі, а не статистична гарантія").
PRACTICAL_DEV_DELTA_AUC: Final = 0.02

BlockKind = Literal["chronological_fold", "buyer_disjoint"]

# Продуктовий скорер вітрини входить у протокол четвертим кандидатом. Заморожений артефакт сюди не
# читається: його коефіцієнти підібрані на всьому development-вікні й на forward-фолді були б
# витоком, тож у кожному блоці модель тієї самої форми навчається наново лише на train блоку.
_ADDITIVE_MODEL: Final = "additive_context"
# Дві опорні лінії. Випадковий ранг показує рівень 0,5 на цій самій вибірці й тому самому tie-break,
# а не в теорії; ранг за однією ознакою відношення суми до порога показує, скільки з відриву моделі
# дає одне число без навчання взагалі. Назва amount_threshold_rank, а не threshold_only: останню вже
# носить кандидат реєстру абляції (GBM над блоком FeatureGroup.THRESHOLD), і два різні числа під
# однією назвою в двох таблицях дисертації читалися б як одна модель.
_RANDOM_BASELINE: Final = "random_baseline"
_AMOUNT_RANK_BASELINE: Final = "amount_threshold_rank"
_AMOUNT_RANK_FEATURE: Final = "amount_to_threshold_ratio"

_PROTOCOL_MODELS: Final[tuple[str, ...]] = (
    _ADDITIVE_MODEL,
    "weighted_index",
    "isolation_forest",
    "gbm",
    _RANDOM_BASELINE,
    _AMOUNT_RANK_BASELINE,
)
_PROTOCOL_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    (_ADDITIVE_MODEL, "gbm"),
    (_ADDITIVE_MODEL, "weighted_index"),
    (_ADDITIVE_MODEL, "isolation_forest"),
    (_ADDITIVE_MODEL, _RANDOM_BASELINE),
    (_ADDITIVE_MODEL, _AMOUNT_RANK_BASELINE),
    ("gbm", "weighted_index"),
    ("gbm", "isolation_forest"),
    ("isolation_forest", "weighted_index"),
)
_PROTOCOL_POPULATION_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "regime_date", "buyer_id")
# Вікно оцінювання користується фінальними мітками незалежно від дати їх появи: це ретроспективна
# оцінка впорядкування, а не симуляція прогнозу в реальному часі (§14.3). Позначка йде в звіт, щоб
# результат не читався як prospective backtest.
_EVALUATION_LABEL_BASIS: Final = "retrospective_final"
_GROUP_BLOCK_ID: Final = "dev_buyer_disjoint"
# Частка рядків development-вікна, що йде у вікно оцінювання buyer-disjoint перевірки. Неподільна
# одиниця - замовник, тому частка приблизна: 0,3 лишає навчанню більшість рядків і водночас дає
# вікну оцінювання кількох замовників, а не одного.
_GROUP_EVAL_SHARE: Final = 0.3
# _fit_cutoff повертає ПОЧАТОК наступної київської доби (маніфест порівнює з ним строго <), а фільтр
# доступності міток порівнює <=. Мікросекунда - роздільність Datetime("us"), тож після віднімання
# обидві межі приймають той самий набір міток і guard фолду не розходиться з навчальною вибіркою.
_CUTOFF_EPSILON: Final = timedelta(microseconds=1)


def _additive_feature_names(feature_names: Sequence[str]) -> tuple[str, ...]:
    """Обсяг продуктового скорера - контекстний блок (feature_scope=context довідника), а не весь простір."""
    return tuple(name for name in feature_names if FEATURES[name].group is FeatureGroup.CONTEXT)


def _protocol_models(feature_names: Sequence[str], *, cohort_status: CohortStatus) -> tuple[str, ...]:
    """Склад кандидатів конкретного блоку: не кожен кандидат визначений у кожному просторі й когорті.

    У V1-просторі немає ані контекстного блоку, на якому визначений продуктовий скорер, ані
    відношення суми до порога. Обчислити їх там нема з чого, і мовчазна підстановка порожньої
    матриці дала б у звіті рядок моделі, якої не існує, тому кандидат зникає зі складу блоку.

    На когорті повторно використаного тесту продуктовий скорер не рахується зовсім: 2025 рік
    лишається закритим до окремої конфірмаційної задачі, і навіть одне його число в таблиці вже
    було б відкриттям цієї когорти. Виключення стоїть саме на складі кандидатів блоку, а не на
    фільтрі виводу: інакше бал усе одно був би порахований і потрапив би в парні різниці. Решта
    кандидатів на цьому блоці лишаються - їхня оцінка там уже прийнята як report_only (§14.3).
    """
    skipped = set()
    if not _additive_feature_names(feature_names) or cohort_status == _REUSED_TEST_STATUS:
        skipped.add(_ADDITIVE_MODEL)
    if _AMOUNT_RANK_FEATURE not in set(feature_names):
        skipped.add(_AMOUNT_RANK_BASELINE)
    return tuple(name for name in _PROTOCOL_MODELS if name not in skipped)


def _protocol_pairs(models: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Парні різниці лише між кандидатами, що справді пораховані в цьому блоці."""
    present = set(models)
    return tuple((a, b) for a, b in _PROTOCOL_PAIRS if a in present and b in present)


def _random_baseline_scores(n_rows: int, *, random_state: int, block_id: str) -> npt.NDArray[np.float64]:
    """Рівномірний бал опорної лінії: seed залежить від pipeline_seed і назви блоку, але не від даних.

    Спільний на всі блоки ряд давав би однакове впорядкування там, де рядки вікон оцінювання
    збігаються, і різниця між блоками читалася б як властивість даних. Від самих рядків seed не
    залежить за побудовою, тож витоку мітки в опорну лінію не існує.
    """
    digest = hashlib.sha256(f"{random_state}|{block_id}".encode()).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.asarray(np.random.default_rng(seed).random(n_rows), dtype=np.float64)


def _amount_threshold_rank_scores(evaluation: pl.DataFrame) -> npt.NDArray[np.float64]:
    """Бал опорної лінії - сама ознака відношення суми до застосовного порога, без навчання."""
    values = evaluation.get_column(_AMOUNT_RANK_FEATURE).cast(pl.Float64).to_numpy().astype(np.float64)
    # Порожнє відношення означає, що поріг не застосовний: такий рядок стає низом рангу, а не
    # випадає з міченого перетину - інакше він зник би з оцінювання ВСІХ кандидатів разом.
    return np.where(np.isfinite(values), values, 0.0)


def _additive_block_scores(
    train_labeled: pl.DataFrame,
    y_train: npt.NDArray[np.int8],
    evaluation: pl.DataFrame,
    *,
    feature_names: Sequence[str],
    block_id: str,
    c: float,
    balanced: bool,
) -> npt.NDArray[np.float64]:
    """Продуктовий скорер, навчений на train блоку тим самим шляхом, що й заморожений артефакт.

    Скейлер і словник рівнів підбираються лише на мічених навчальних рядках блоку - рівно так, як
    у фінальному фіті артефакту. Сила регуляризації не підбирається тут наново: вона приходить
    із довідника замороженого скорера, інакше кандидат отримав би перевагу за рахунок підбору,
    якого решта моделей у цьому блоці не має.
    """
    names = _additive_feature_names(feature_names)
    preprocessor = fit_logistic_preprocessor(train_labeled, names, block_id=f"additive_{block_id}")
    scorer = LearnedAdditiveIndexScorer(preprocessor.output_feature_names, c=c, balanced=balanced).fit(
        preprocessor.transform(train_labeled), y_train
    )
    return scorer.score(preprocessor.transform(evaluation))


def _fold_training_cutoff(fold: FoldSpec) -> datetime:
    """Останній момент, на який мітка ще вважається відомою для навчання фолду (кінець доби train_end у Києві)."""
    return _fit_cutoff(fold.train_end) - _CUTOFF_EPSILON


def training_labels_for_fold(
    labels: pl.DataFrame, fold: FoldSpec, *, label_column: str = "primary_label"
) -> dict[str, int]:
    """Мітки, доступні для навчання цього фолду: лише опубліковані до кінця доби train_end за Києвом.

    Процедура, чий висновок з'явився пізніше, з навчальної вибірки зникає цілком, а не отримує 0.
    Нуль означав би "порушень не знайдено", тоді як насправді висновку ще не існувало, і модель
    навчилася б відрізняти швидкі моніторинги від повільних - тобто швидкості роботи ДАСУ, а не
    ризику процедури. Вікно оцінювання, навпаки, бере фінальні мітки (_EVALUATION_LABEL_BASIS).
    """
    return binary_labels_from_audit(labels, label_column=label_column, available_by=_fold_training_cutoff(fold))


@dataclass(slots=True, frozen=True)
class UnifiedMetrics:
    """Однаковий для всіх кандидатів набір метрик на міченому перетині одного блоку.

    Набір фіксований протоколом: порівнювати моделі можна лише за числами, порахованими однаково й
    на тих самих рядках. prevalence подається поруч, бо без неї precision_at_k не відрізнити від
    базової частки позитивного класу, а lift_at_k - це саме їх відношення.
    """

    n_labeled: int
    n_positive: int
    positive_rate: float
    auc_roc: float | None
    auc_roc_ci: Mapping[str, float | int] | None
    average_precision: float | None
    precision_at_k: Mapping[str, float]
    lift_at_k: Mapping[str, float]
    # Ключі ті самі, що й у precision_at_k; інтервал тієї ж форми, що auc_roc_ci
    precision_at_k_ci: Mapping[str, Mapping[str, float | int]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Плоский словник метрик для JSON/markdown-звіту протоколу."""
        return {
            "n_labeled": self.n_labeled,
            "n_positive": self.n_positive,
            "positive_rate": self.positive_rate,
            "auc_roc": self.auc_roc,
            "auc_roc_ci": None if self.auc_roc_ci is None else dict(self.auc_roc_ci),
            "average_precision": self.average_precision,
            "precision_at_k": dict(self.precision_at_k),
            "precision_at_k_ci": {k: dict(interval) for k, interval in self.precision_at_k_ci.items()},
            "lift_at_k": dict(self.lift_at_k),
        }


def _unified_metrics(
    y_true: npt.NDArray[np.int8],
    scores: npt.NDArray[np.float64],
    tender_ids: Sequence[str],
    *,
    random_state: int,
    bootstrap_repeats: int,
    ks: Sequence[int] = _PRECISION_KS,
) -> UnifiedMetrics:
    """Повний набір метрик одного кандидата; k понад розмір міченого перетину пропускається."""
    n_labeled = len(y_true)
    n_positive = int(np.count_nonzero(y_true == 1))
    positive_rate = n_positive / n_labeled if n_labeled else 0.0
    precision_at_k = _precision_at_k(y_true, scores, tender_ids, ks)
    return UnifiedMetrics(
        n_labeled=n_labeled,
        n_positive=n_positive,
        positive_rate=positive_rate,
        auc_roc=_auc_roc(y_true, scores),
        auc_roc_ci=_bootstrap_auc_ci(y_true, scores, random_state=random_state, repeats=bootstrap_repeats),
        average_precision=_average_precision(y_true, scores),
        precision_at_k=precision_at_k,
        precision_at_k_ci=_bootstrap_precision_ci(
            y_true, scores, tender_ids, ks, random_state=random_state, repeats=bootstrap_repeats
        ),
        # Ліфт відносно базової частки: precision_at_k сам по собі на розрідженому критерії може
        # дорівнювати prevalence і не свідчити про жоден виграш відбору.
        lift_at_k={k: value / positive_rate for k, value in precision_at_k.items()} if positive_rate > 0 else {},
    )


def _labeled_intersection(
    labels: Sequence[int | None], scores: Mapping[str, npt.NDArray[np.float64]]
) -> npt.NDArray[np.intp]:
    """Позиції рядків, де мітка відома і кожна з моделей дала визначений бал.

    Перетин спільний для всіх кандидатів навмисно: AUC, пораховані на різних підмножинах рядків,
    порівнювати не можна - частина різниці тоді пояснюється складом вибірки, а не якістю моделі.
    """
    n_rows = len(labels)
    wrong = [name for name, values in scores.items() if len(values) != n_rows]
    if wrong:
        raise ScoringError(f"scoring protocol: бали моделей {', '.join(sorted(wrong))} не на {n_rows} рядків")
    finite = np.ones(n_rows, dtype=bool)
    for values in scores.values():
        finite &= np.isfinite(values)
    return np.array([i for i, label in enumerate(labels) if label is not None and finite[i]], dtype=np.intp)


def _bootstrap_auc_ci_by_buyer(
    y_true: npt.NDArray[np.int8],
    scores: npt.NDArray[np.float64],
    buyer_ids: Sequence[str],
    *,
    random_state: int,
    repeats: int = _BOOTSTRAP_REPEATS,
) -> dict[str, float | int] | None:
    """Той самий перцентильний інтервал AUC, але одиниця ресемплу - замовник, а не рядок.

    Процедури одного замовника корельовані: спільні віконні агрегати портфеля, та сама закупівельна
    практика, часто той самий постачальник. Рядковий ресемпл трактує їх як незалежні спостереження,
    і що більше рядків дає один замовник, то сильніше звужується інтервал - типова причина завищеної
    впевненості. Кластерний варіант бере замовника цілком; він ширший і є sensitivity поруч із
    рядковим інтервалом, а не заміною йому. buyer_id - код організації, не персональні дані.
    """
    if len(buyer_ids) != len(y_true):
        raise ScoringError(f"scoring protocol: {len(buyer_ids)} замовників на {len(y_true)} мічених рядків")
    if len(np.unique(y_true)) < 2:
        return None
    clusters: dict[str, list[int]] = {}
    for position, buyer in enumerate(buyer_ids):
        clusters.setdefault(buyer, []).append(position)
    # Ключі впорядковані: інакше склад ресемплу залежав би від порядку читання рядків, а не від seed.
    blocks = [np.array(clusters[buyer], dtype=np.intp) for buyer in sorted(clusters)]
    rng = np.random.default_rng(random_state)
    values: list[float] = []
    for _ in range(repeats):
        chosen = rng.integers(0, len(blocks), len(blocks))
        index = np.concatenate([blocks[int(i)] for i in chosen])
        resampled = y_true[index]
        if len(np.unique(resampled)) < 2:
            continue
        values.append(float(roc_auc_score(resampled, scores[index])))
    if not values:
        return None
    low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
    return {"low": float(low), "high": float(high), "n_bootstrap": len(values), "n_clusters": len(blocks)}


def _buyer_disjoint_split(
    buyer_ids: Sequence[str], *, random_state: int, eval_share: float = _GROUP_EVAL_SHARE
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Розбиття сукупності за замовниками: жоден buyer_id не потрапляє в обидві частини.

    Відповідає на інше питання, ніж хронологічний фолд: чи переноситься модель на замовників, яких
    вона не бачила. За спільних замовників частина якості пояснюється запам'ятовуванням їхнього
    рівня ризику, а не узагальненням. Хронологічний тест цим не підміняється - там ділиться час,
    тут сукупність (§14.5). Замовники перемішуються від заданого seed і додаються до вікна
    оцінювання, доки воно не набере eval_share рядків, тому частка рядків приблизна.
    """
    unique = sorted(set(buyer_ids))
    if len(unique) < 2:
        raise ScoringError(
            f"scoring protocol: розбиття за замовниками потребує щонайменше двох buyer_id, отримано {len(unique)}"
        )
    positions: dict[str, list[int]] = {buyer: [] for buyer in unique}
    for position, buyer in enumerate(buyer_ids):
        positions[buyer].append(position)
    rng = np.random.default_rng(random_state)
    target = max(1, int(round(eval_share * len(buyer_ids))))
    selected: set[str] = set()
    taken = 0
    for index in rng.permutation(len(unique)):
        if taken >= target:
            break
        buyer = unique[int(index)]
        selected.add(buyer)
        taken += len(positions[buyer])
    train_index = np.array([i for i, buyer in enumerate(buyer_ids) if buyer not in selected], dtype=np.intp)
    eval_index = np.array([i for i, buyer in enumerate(buyer_ids) if buyer in selected], dtype=np.intp)
    if train_index.size == 0 or eval_index.size == 0:
        raise ScoringError(
            f"scoring protocol: розбиття за замовниками лишило порожню частину "
            f"({train_index.size} навчальних і {eval_index.size} оцінюваних рядків)"
        )
    return train_index, eval_index


@dataclass(slots=True, frozen=True)
class PairedDelta:
    """Парна різниця AUC двох кандидатів на тому самому міченому перетині."""

    model_a: str
    model_b: str
    n_labeled: int
    auc_a: float | None
    auc_b: float | None
    delta_auc: float | None
    exceeds_practical_threshold: bool
    delta_precision_at_k: Mapping[str, float]

    def as_dict(self) -> dict[str, Any]:
        """Рядок парного порівняння для звіту протоколу."""
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "n_labeled": self.n_labeled,
            "auc_a": self.auc_a,
            "auc_b": self.auc_b,
            "delta_auc": self.delta_auc,
            "practical_threshold": PRACTICAL_DEV_DELTA_AUC,
            "exceeds_practical_threshold": self.exceeds_practical_threshold,
            "delta_precision_at_k": dict(self.delta_precision_at_k),
        }


def paired_delta(
    y_true: npt.NDArray[np.int8],
    scores_a: npt.NDArray[np.float64],
    scores_b: npt.NDArray[np.float64],
    tender_ids: Sequence[str],
    *,
    model_a: str,
    model_b: str,
    ks: Sequence[int] = _PRECISION_KS,
) -> PairedDelta:
    """Різниця AUC (A - B) на спільних рядках разом із прапорцем практичної користі.

    Обидва бали приходять уже звуженими до міченого перетину, тому різниця не змішується з різницею
    складу вибірки. Прапорець порівнює модуль різниці з PRACTICAL_DEV_DELTA_AUC: перевага в будь-який
    бік однаково варта уваги. Він не є твердженням про статистичну значущість і не замінює довірчого
    інтервалу - той подається окремо для кожної моделі. P@k рахується тим самим tie-break _rank_order,
    інакше різниця в топ-k залежала б від порядку читання рядків, а не від моделей.
    """
    auc_a, auc_b = _auc_roc(y_true, scores_a), _auc_roc(y_true, scores_b)
    delta = None if auc_a is None or auc_b is None else auc_a - auc_b
    precision_a = _precision_at_k(y_true, scores_a, tender_ids, ks)
    precision_b = _precision_at_k(y_true, scores_b, tender_ids, ks)
    return PairedDelta(
        model_a=model_a,
        model_b=model_b,
        n_labeled=len(y_true),
        auc_a=auc_a,
        auc_b=auc_b,
        delta_auc=delta,
        exceeds_practical_threshold=delta is not None and abs(delta) >= PRACTICAL_DEV_DELTA_AUC,
        delta_precision_at_k={k: precision_a[k] - precision_b[k] for k in precision_a},
    )


@dataclass(slots=True, frozen=True)
class ModelEvaluation:
    """Один кандидат у межах блоку: уніфіковані метрики плюс кластерний інтервал як sensitivity."""

    model: str
    metrics: UnifiedMetrics
    buyer_cluster_auc_ci: Mapping[str, float | int] | None

    def as_dict(self) -> dict[str, Any]:
        """Метрики кандидата разом із кластерним інтервалом для звіту."""
        payload = self.metrics.as_dict()
        payload["buyer_cluster_auc_ci"] = None if self.buyer_cluster_auc_ci is None else dict(self.buyer_cluster_auc_ci)
        return payload


@dataclass(slots=True, frozen=True)
class EvaluationBlock:
    """Результат одного розбиття протоколу: хронологічного фолду або sensitivity за замовниками.

    cohort_status переноситься з FoldSpec і визначає, чи можна на цьому блоці ще приймати рішення;
    train_label_cutoff показує, якою межею доступності обрізані навчальні мітки (None - блок не
    хронологічний, і часової межі в ньому немає).
    """

    block_id: str
    block_kind: BlockKind
    cohort_status: CohortStatus
    train_label_cutoff: datetime | None
    n_train_rows: int
    n_train_labeled: int
    n_train_buyers: int
    n_evaluation_rows: int
    n_evaluation_buyers: int
    n_labeled_intersection: int
    models: Mapping[str, ModelEvaluation]
    paired_deltas: tuple[PairedDelta, ...]
    # Заповнено лише на блоці reused_test, прогнаному з confirm_reused_test=True: продуктовий скорер
    # там - заморожений артефакт, а не перенавчена модель, і різниця з гіпотетичним перенавчанням -
    # діагностика поруч, а не кандидат (§14.3: рішення на цій когорті не ухвалюються).
    frozen_scorer_diagnostic: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """Блок метрик для JSON/markdown-звіту протоколу."""
        return {
            "block_id": self.block_id,
            "block_kind": self.block_kind,
            "cohort_status": self.cohort_status,
            "train_label_cutoff": None if self.train_label_cutoff is None else self.train_label_cutoff.isoformat(),
            "n_train_rows": self.n_train_rows,
            "n_train_labeled": self.n_train_labeled,
            "n_train_buyers": self.n_train_buyers,
            "n_evaluation_rows": self.n_evaluation_rows,
            "n_evaluation_buyers": self.n_evaluation_buyers,
            "n_labeled_intersection": self.n_labeled_intersection,
            "models": {name: evaluation.as_dict() for name, evaluation in self.models.items()},
            "paired_deltas": [delta.as_dict() for delta in self.paired_deltas],
            "frozen_scorer_diagnostic": (
                None if self.frozen_scorer_diagnostic is None else dict(self.frozen_scorer_diagnostic)
            ),
        }


@dataclass(slots=True, frozen=True)
class ProtocolReport:
    """Підсумок замороженого протоколу: маніфест, блоки метрик і умови їх читання."""

    feature_names: tuple[str, ...]
    manifest: tuple[FoldSpec, ...]
    blocks: tuple[EvaluationBlock, ...]
    practical_delta_auc: float
    evaluation_label_basis: str
    additive_logistic_c: float
    additive_class_weight: str
    tuning_by_block: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    input_sha256: Mapping[str, str] = field(default_factory=dict)
    feature_set_version: str = DEFAULT_FEATURE_SET_VERSION.value

    @property
    def feature_fingerprint(self) -> str:
        """Відбиток складу простору ознак: імена, шкали, версії випуску й версія набору."""
        return feature_set_fingerprint(self.feature_names, FeatureSetVersion(self.feature_set_version))

    @property
    def models(self) -> tuple[str, ...]:
        """Кандидати, справді пораховані в цьому прогоні, у порядку протоколу.

        Склад береться з блоків, а не з константи: у V1-просторі продуктового скорера й порогової
        опорної лінії не існує, і звіт має називати те, що в ньому є.
        """
        present = {name for block in self.blocks for name in block.models}
        return (*tuple(name for name in _PROTOCOL_MODELS if name in present), *sorted(present - set(_PROTOCOL_MODELS)))

    def as_dict(self) -> dict[str, Any]:
        """Структура для reports/tables/model_evaluation_protocol.md і супутнього JSON."""
        return {
            "feature_set_version": self.feature_set_version,
            "feature_fingerprint": self.feature_fingerprint,
            "feature_names": list(self.feature_names),
            "models": list(self.models),
            "manifest": [fold.as_dict() for fold in self.manifest],
            "blocks": [block.as_dict() for block in self.blocks],
            "practical_delta_auc": self.practical_delta_auc,
            "evaluation_label_basis": self.evaluation_label_basis,
            "additive_logistic_c": self.additive_logistic_c,
            "additive_class_weight": self.additive_class_weight,
            "tuning_by_block": {name: dict(record) for name, record in self.tuning_by_block.items()},
            "input_sha256": dict(self.input_sha256),
        }


def _fit_block_scaler(train: pl.DataFrame, feature_names: Sequence[str], *, block_id: str) -> RobustScalerParams:
    """Робастний скейлер блоку, підібраний лише на його навчальному вікні (§14.5).

    Спільний на всю сукупність скейлер переніс би медіану й розмах вікна оцінювання в перетворення
    навчальних ознак - невеликий, але справжній витік. Бінарні ознаки в підбір не входять:
    _impute_and_scale обробляє їх окремо.
    """
    scaled = [name for name in feature_names if FEATURES[name].dtype not in _UNSCALED_DTYPES]
    return fit_robust_scaler(train.select(scaled).iter_rows(named=True), scaled, version=f"protocol_{block_id}")


def _evaluate_block(
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    *,
    block_id: str,
    block_kind: BlockKind,
    cohort_status: CohortStatus,
    train_label_cutoff: datetime | None,
    train_labels: Mapping[str, int],
    evaluation_labels: Mapping[str, int],
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    random_state: int,
    gbm_params: Mapping[str, Any],
    bootstrap_repeats: int,
    additive_c: float,
    additive_balanced: bool,
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    confirm_reused_test: bool = False,
    scorer_artifact: ScorerArtifact | None = None,
    audit_conclusions: pl.DataFrame | None = None,
) -> EvaluationBlock:
    """Усі кандидати протоколу на одному розбитті: навчання на train, однакові метрики на перетині.

    Непридатне розбиття зупиняє прогін типізованою помилкою з назвою блоку: однокласова навчальна
    або оцінювана частина не має визначеного AUC, і мовчазне 0,5 у звіті видавало б відсутність
    даних за результат моделі (§14.5).
    """
    if not train_labels:
        raise ScoringError(
            f"scoring protocol: блок {block_id} - на момент навчання не доступна жодна мітка, "
            f"навчати три кандидати нема на чому"
        )
    label_expr = pl.col("tender_id").replace_strict(dict(train_labels), default=None, return_dtype=pl.Int8)
    train_labeled = train.with_columns(label_expr.alias("label")).filter(pl.col("label").is_not_null())
    y_train = train_labeled.get_column("label").to_numpy().astype(np.int8)
    if len(np.unique(y_train)) < 2:
        raise ScoringError(
            f"scoring protocol: блок {block_id} - навчальна вибірка з {train.height} рядків дає "
            f"{train_labeled.height} зрілих мічених рядків без обох класів"
        )

    # Усі метрики протоколу визначені на спільному міченому перетині. Скорувати повне evaluation-вікно
    # для цього не потрібно: це створювало мільйонні матриці, які відразу відкидалися. Індекс повного
    # вікна зберігаємо, щоб random baseline отримав ті самі RNG-позиції, що й до оптимізації.
    evaluation_rows = evaluation.height
    evaluation_buyers = evaluation.get_column("buyer_id").n_unique()
    evaluation_label_expr = pl.col("tender_id").replace_strict(
        dict(evaluation_labels), default=None, return_dtype=pl.Int8
    )
    evaluation_labeled = (
        evaluation.with_row_index("_protocol_eval_row")
        .with_columns(evaluation_label_expr.alias("label"))
        .filter(pl.col("label").is_not_null())
    )

    # Індексна модель і ліс лишаються на V1-сумісному наборі: довідник ваг не має напряму для нових ознак,
    # а різниця між кандидатами має вимірювати лише GBM на розширеному наборі
    baseline_names = _baseline_feature_names(feature_names)
    scaler = _fit_block_scaler(train, baseline_names, block_id=block_id)
    train_scaled = _impute_and_scale(train, baseline_names, scaler)
    evaluation_scaled = _impute_and_scale(evaluation_labeled, baseline_names, scaler)
    evaluation_positions = evaluation_labeled.get_column("_protocol_eval_row").to_numpy().astype(np.intp)
    scores: dict[str, npt.NDArray[np.float64]] = {
        "weighted_index": WeightedIndexScorer(baseline_names, signed_weights)
        .fit(train_scaled)
        .score(evaluation_scaled),
        "isolation_forest": IsolationForestScorer(baseline_names, random_state=random_state)
        .fit(train_scaled)
        .score(evaluation_scaled),
        "gbm": GBMScorer(
            feature_names,
            random_state=random_state,
            scale_pos_weight=balanced_scale_pos_weight(y_train),
            monotone_constraints=_monotone_constraints(feature_names, signed_weights),
            feature_set_version=feature_set_version,
            **gbm_params,
        )
        .fit(
            _raw_matrix(train_labeled, feature_names), y_train, dates=train_labeled.get_column("regime_date").to_list()
        )
        .score(_raw_matrix(evaluation_labeled, feature_names)),
        _RANDOM_BASELINE: _random_baseline_scores(evaluation_rows, random_state=random_state, block_id=block_id)[
            evaluation_positions
        ],
    }
    block_models = _protocol_models(feature_names, cohort_status=cohort_status)
    # Діагностика "заморожений проти перенавченого" заповнюється лише на reused_test із явним жестом
    # підтвердження - решта блоків завжди перенавчають кандидат, і порівнювати там нема з чим.
    refit_scores_for_diagnostic: npt.NDArray[np.float64] | None = None
    if _ADDITIVE_MODEL in block_models:
        scores[_ADDITIVE_MODEL] = _additive_block_scores(
            train_labeled,
            y_train,
            evaluation_labeled,
            feature_names=feature_names,
            block_id=block_id,
            c=additive_c,
            balanced=additive_balanced,
        )
    elif cohort_status == _REUSED_TEST_STATUS and confirm_reused_test and scorer_artifact is not None:
        # Заморожений артефакт застосовується тим самим шляхом, що й compute_scoring: препроцесор і
        # реплей з domain/scoring/artifact.py, без жодного повторного навчання на цьому вікні.
        scores[_ADDITIVE_MODEL], _ = _score_frozen_in_batches(
            evaluation_labeled, scorer_artifact, audit_conclusions=audit_conclusions
        )
        block_models = (*block_models, _ADDITIVE_MODEL)
        # Діагностика повторного навчання має сенс лише для того самого простору ознак.
        # Audit-history обчислюється під час застосування замороженого скорера і не входить
        # до базового простору протоколу, тому порівнювати його з refit іншої моделі не можна.
        if set(scorer_artifact.feature_names).issubset(feature_names):
            refit_scores_for_diagnostic = _additive_block_scores(
                train_labeled,
                y_train,
                evaluation_labeled,
                feature_names=feature_names,
                block_id=block_id,
                c=additive_c,
                balanced=additive_balanced,
            )
    if _AMOUNT_RANK_BASELINE in block_models:
        scores[_AMOUNT_RANK_BASELINE] = _amount_threshold_rank_scores(evaluation_labeled)

    evaluation_ids = evaluation_labeled.get_column("tender_id").to_list()
    labeled_buyers = evaluation_labeled.get_column("buyer_id").to_list()
    keep = _labeled_intersection([evaluation_labels.get(tender_id) for tender_id in evaluation_ids], scores)
    y_eval = np.array([evaluation_labels[evaluation_ids[i]] for i in keep], dtype=np.int8)
    if len(np.unique(y_eval)) < 2:
        raise ScoringError(
            f"scoring protocol: блок {block_id} - мічений перетин вікна оцінювання ({len(keep)} рядків) "
            f"не містить обох класів, AUC на ньому невизначений"
        )
    kept_ids = [evaluation_ids[i] for i in keep]
    kept_buyers = [labeled_buyers[i] for i in keep]
    models = {
        name: ModelEvaluation(
            model=name,
            metrics=_unified_metrics(
                y_eval, scores[name][keep], kept_ids, random_state=random_state, bootstrap_repeats=bootstrap_repeats
            ),
            buyer_cluster_auc_ci=_bootstrap_auc_ci_by_buyer(
                y_eval, scores[name][keep], kept_buyers, random_state=random_state, repeats=bootstrap_repeats
            ),
        )
        for name in block_models
    }
    frozen_scorer_diagnostic: Mapping[str, Any] | None = None
    if refit_scores_for_diagnostic is not None:
        frozen = scores[_ADDITIVE_MODEL]
        frozen_scorer_diagnostic = {
            "frozen_vs_refit_max_abs_diff": float(np.max(np.abs(frozen - refit_scores_for_diagnostic))),
            "refit_auc": _auc_roc(y_eval, refit_scores_for_diagnostic[keep]),
        }
    # Слот сімейства не є назвою моделі: на тесті звітуємо фактичний frozen model_id.
    names = {name: name for name in block_models}
    if cohort_status == _REUSED_TEST_STATUS and confirm_reused_test and scorer_artifact is not None:
        names[_ADDITIVE_MODEL] = scorer_artifact.model_id
    models = {names[name]: replace(evaluation, model=names[name]) for name, evaluation in models.items()}
    return EvaluationBlock(
        block_id=block_id,
        block_kind=block_kind,
        cohort_status=cohort_status,
        train_label_cutoff=train_label_cutoff,
        n_train_rows=train.height,
        n_train_labeled=train_labeled.height,
        n_train_buyers=train.get_column("buyer_id").n_unique(),
        n_evaluation_rows=evaluation_rows,
        n_evaluation_buyers=evaluation_buyers,
        n_labeled_intersection=len(keep),
        models=models,
        paired_deltas=tuple(
            paired_delta(y_eval, scores[a][keep], scores[b][keep], kept_ids, model_a=names[a], model_b=names[b])
            for a, b in _protocol_pairs(block_models)
        ),
        frozen_scorer_diagnostic=frozen_scorer_diagnostic,
    )


def _check_frozen_scorer_for_reused_test(
    artifact: ScorerArtifact,
    fold: FoldSpec,
    population: pl.DataFrame,
    *,
    category_vocabulary_sha256: str | None,
    audit_conclusions: pl.DataFrame | None = None,
) -> None:
    """Ворота застосування замороженого скорера на reused_test.

    Вікно навчання артефакту, склад його ознак і словник категорій мають бути тими самими, на яких
    скорер заморожено - інакше конфірмаційний бал належав би іншій моделі, а не тій, що прийнята
    продуктовою (accepted_scorer_manifest.json).
    """
    if artifact.train_end != fold.train_end:
        raise ScoringError(
            f"scoring protocol: артефакт заморожено на вікні до {artifact.train_end.isoformat()}, а фолд "
            f"{fold.fold_id} навчається до {fold.train_end.isoformat()} - конфірмаційний бал належав би іншій моделі"
        )
    runtime_features = set(AUDIT_HISTORY_FEATURES) if audit_conclusions is not None else set()
    missing = [
        name for name in artifact.feature_names if name not in population.columns and name not in runtime_features
    ]
    if missing:
        raise ScoringError(f"scoring protocol: у сукупності бракує ознак замороженого скорера: {', '.join(missing)}")
    if category_vocabulary_sha256 is not None and category_vocabulary_sha256 != artifact.category_vocabulary_sha256:
        raise ScoringError(
            f"scoring protocol: словник категорій має відбиток {category_vocabulary_sha256[:16]}, а скорер "
            f"заморожено на {artifact.category_vocabulary_sha256[:16]} - коди номінальних ознак могли зсунутися"
        )


def run_evaluation_protocol(
    population: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    random_state: int,
    additive_c: float,
    additive_balanced: bool,
    label_column: str = "primary_label",
    gbm_params: Mapping[str, Any] | None = None,
    tuning_by_block: Mapping[str, Mapping[str, Any]] | None = None,
    input_sha256: Mapping[str, str] | None = None,
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    confirm_reused_test: bool = False,
    scorer_artifact: ScorerArtifact | None = None,
    category_vocabulary_sha256: str | None = None,
    audit_conclusions: pl.DataFrame | None = None,
    population_ordered: bool = False,
) -> ProtocolReport:
    """Єдиний прогін замороженого протоколу SCR-1e над уже відібраною сукупністю.

    population - неконкурентна сукупність із tender_id, regime_date, buyer_id і колонками простору
    ознак; читання файлів, фільтр сегмента й вибір версії ваг лишаються у викликача, тому функція
    детермінована й не залежить від стану диска. Кожен фолд маніфесту навчає кандидати на мітках,
    доступних на його train_end, і міряє їх однаковим набором метрик на міченому перетині вікна
    оцінювання. До хронологічних фолдів додається один sensitivity-блок - розбиття
    development-вікна за замовниками; він не замінює хронологічного тесту, а перевіряє перенос на
    замовників, яких модель не бачила. Кластерний бутстреп-інтервал іде поруч із рядковим у кожному
    блоці. Скейлер підбирається всередині блоку на його навчальній частині.

    additive_c і additive_balanced описують продуктовий скорер і приходять із довідника
    замороженого вибору, а не з коду: підбір сили регуляризації всередині протоколу дав би цьому
    кандидату перевагу, якої решта моделей блоку не має.

    confirm_reused_test і scorer_artifact - одноразовий жест фінального підтвердження: без нього
    поведінка байт-у-байт така сама, як і раніше (продуктовий скорер відсутній на reused_test). З
    ним на цьому блоці скорер застосовується як заморожений артефакт (той самий шлях, що й
    compute_scoring), а не перенавчається - різниця з гіпотетичним перенавчанням лишається
    діагностикою поруч, не кандидатом.
    """
    if confirm_reused_test and scorer_artifact is None:
        raise ScoringError("scoring protocol: confirm_reused_test потребує замороженого артефакту продуктового скорера")
    missing = [name for name in (*_PROTOCOL_POPULATION_COLUMNS, *feature_names) if name not in population.columns]
    if missing:
        raise SchemaError(f"scoring protocol: у сукупності бракує колонок {', '.join(missing)}")

    manifest = build_split_manifest(population, labels, label_column=label_column)
    if confirm_reused_test and scorer_artifact is not None:
        reused_fold = next((fold for fold in manifest if fold.cohort_status == _REUSED_TEST_STATUS), None)
        if reused_fold is None:
            raise ScoringError(
                "scoring protocol: confirm_reused_test передано, але в маніфесті немає фолду reused_test"
            )
        _check_frozen_scorer_for_reused_test(
            scorer_artifact,
            reused_fold,
            population,
            category_vocabulary_sha256=category_vocabulary_sha256,
            audit_conclusions=audit_conclusions,
        )
    # Повне впорядкування (дата, потім tender_id): IsolationForestScorer семплить позиції рядків,
    # тож той самий набір у різному порядку дав би інші дерева й інші бали (див. compute_scoring).
    ordered = population if population_ordered else population.sort(["regime_date", "tender_id"])
    final_labels = binary_labels_from_audit(labels, label_column=label_column)
    if tuning_by_block is not None and any(fold.fold_id not in tuning_by_block for fold in manifest):
        raise ScoringError("scoring protocol: бракує запису підбору для хронологічного фолду")
    if tuning_by_block is not None and _GROUP_BLOCK_ID not in tuning_by_block:
        raise ScoringError("scoring protocol: бракує запису підбору для розбиття за замовниками")
    shared: dict[str, Any] = {
        "evaluation_labels": final_labels,
        "feature_names": feature_names,
        "signed_weights": signed_weights,
        "random_state": random_state,
        "bootstrap_repeats": bootstrap_repeats,
        "additive_c": additive_c,
        "additive_balanced": additive_balanced,
        "feature_set_version": feature_set_version,
        "confirm_reused_test": confirm_reused_test,
        "scorer_artifact": scorer_artifact,
        "audit_conclusions": audit_conclusions,
    }

    blocks = [
        _evaluate_block(
            ordered.filter(pl.col("regime_date").is_between(fold.train_start, fold.train_end)),
            ordered.filter(pl.col("regime_date").is_between(fold.eval_start, fold.eval_end)),
            block_id=fold.fold_id,
            block_kind="chronological_fold",
            cohort_status=fold.cohort_status,
            train_label_cutoff=_fold_training_cutoff(fold),
            train_labels=training_labels_for_fold(labels, fold, label_column=label_column),
            gbm_params=dict(tuning_by_block[fold.fold_id]["selected"] if tuning_by_block else gbm_params or {}),
            **shared,
        )
        for fold in manifest
    ]

    development = ordered.filter(pl.col("regime_date").is_between(_ADR_010_TRAIN_FLOOR, _DEVELOPMENT_END))
    _, eval_index = _buyer_disjoint_split(development.get_column("buyer_id").to_list(), random_state=random_state)
    # Маска, а не індексація полярса позиціями: доповнення до вікна оцінювання - рівно навчальна
    # частина того самого розбиття, тож два зрізи не можуть розійтися.
    in_evaluation = np.zeros(development.height, dtype=bool)
    in_evaluation[eval_index] = True
    group_cutoff = _fit_cutoff(_DEVELOPMENT_END) - _CUTOFF_EPSILON
    blocks.append(
        _evaluate_block(
            development.filter(pl.Series(~in_evaluation)),
            development.filter(pl.Series(in_evaluation)),
            block_id=_GROUP_BLOCK_ID,
            block_kind="buyer_disjoint",
            cohort_status="development",
            # Розбиття за замовниками перевіряє перенос, але навчання все одно обмежене
            # висновками, доступними на кінець development-вікна.
            train_label_cutoff=group_cutoff,
            train_labels=binary_labels_from_audit(labels, label_column=label_column, available_by=group_cutoff),
            gbm_params=dict(tuning_by_block[_GROUP_BLOCK_ID]["selected"] if tuning_by_block else gbm_params or {}),
            **shared,
        )
    )
    return ProtocolReport(
        feature_names=tuple(feature_names),
        manifest=manifest,
        blocks=tuple(blocks),
        practical_delta_auc=PRACTICAL_DEV_DELTA_AUC,
        evaluation_label_basis=_EVALUATION_LABEL_BASIS,
        additive_logistic_c=additive_c,
        additive_class_weight=ClassWeight.BALANCED.value if additive_balanced else ClassWeight.NONE.value,
        tuning_by_block=dict(tuning_by_block or {}),
        input_sha256=dict(input_sha256 or {}),
        feature_set_version=feature_set_version.value,
    )


def _read_protocol_labels(path: Path, label_column: str) -> pl.DataFrame:
    """Мітки версійованого accepted-шару: без label_available_at часової межі навчання не існує."""
    scan = pl.scan_parquet(path)
    present = set(scan.collect_schema().names())
    missing = [name for name in ("tender_id", label_column, _LABEL_AVAILABILITY_COLUMN) if name not in present]
    if missing:
        raise SchemaError(f"scoring protocol: у мітках бракує колонок {', '.join(missing)}")
    return scan.select("tender_id", label_column, _LABEL_AVAILABILITY_COLUMN).collect()


def _select_protocol_gbm_params(
    population: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    grid: TuningGrid,
    random_state: int,
    train_end: date = _DEVELOPMENT_END,
    label_column: str = "primary_label",
    n_iter: int = _SEARCH_N_ITER,
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
) -> dict[str, Any]:
    """Підбір гіперпараметрів GBM на development-вікні протоколу; запис пошуку для артефакту.

    Вікно обрізане з обох боків: знизу - порогом ADR-010, зверху - кінцем development-вікна, тому
    2025 рік у вибір конфігурації не входить взагалі (§14.5: на повторно використаному тесті не
    робиться жоден вибір). Мітки беруться зрілими на кінець того самого вікна - висновок,
    опублікований пізніше, обрав би гіперпараметри за інформацією, якої на момент вибору не було.
    n_iter параметризований із продакшн-дефолтом: ParameterSampler попереджає, коли бюджет
    перевищує простір сітки, тож фікстура з однією комбінацією інакше непридатна.
    """
    development = population.filter(pl.col("regime_date").is_between(_ADR_010_TRAIN_FLOOR, train_end)).sort(
        ["regime_date", "tender_id"]
    )
    mature = binary_labels_from_audit(
        labels, label_column=label_column, available_by=_fit_cutoff(train_end) - _CUTOFF_EPSILON
    )
    labeled = (
        development.with_columns(
            pl.col("tender_id").replace_strict(mature, default=None, return_dtype=pl.Int8).alias("label")
        )
        .filter(pl.col("label").is_not_null())
        .join(labels.select("tender_id", _LABEL_AVAILABILITY_COLUMN), on="tender_id", how="left")
    )
    if labeled.height == 0:
        raise ScoringError(
            f"scoring protocol: у development-вікні ({development.height} процедур) немає жодної мітки, "
            f"зрілої на {train_end.isoformat()} - підбирати гіперпараметри нема на чому"
        )
    return _search_gbm_params(
        _raw_matrix(labeled, feature_names),
        labeled.get_column("label").to_numpy().astype(np.int8),
        labeled.get_column("regime_date").to_list(),
        available_at=labeled.get_column(_LABEL_AVAILABILITY_COLUMN).to_list(),
        feature_names=feature_names,
        random_state=random_state,
        monotone_constraints=_monotone_constraints(feature_names, signed_weights),
        grid=grid,
        n_iter=n_iter,
        feature_set_version=feature_set_version,
    )


def _file_sha256(path: Path) -> str:
    """Відбиток фактичних байтів входу, щоб маніфест однозначно називав використаний snapshot."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _validate_protocol_spec(path: Path) -> None:
    """Зупиняє прогін, якщо версійований опис протоколу розійшовся з реалізацією."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "version": "v1",
        "label_target": "dasu_conclusion_v1.primary_label",
        "evaluation_label_basis": _EVALUATION_LABEL_BASIS,
        "development_window": [_ADR_010_TRAIN_FLOOR.isoformat(), _DEVELOPMENT_END.isoformat()],
        "folds": [fold.as_dict() for fold in _planned_folds()],
        "group_sensitivity": "buyer_disjoint_development",
        "tuning_max_configurations": _SEARCH_N_ITER,
        "tuning_seed": "pipeline_seed",
        "selection_metric": "mean_inner_forward_roc_auc",
        "practical_delta_auc": PRACTICAL_DEV_DELTA_AUC,
        "ranking_tie_break": ["score_desc", "tender_id_asc"],
        "tuning_scope": "separate_train_of_each_evaluation_block",
        "inner_train_label_cutoff": "end_of_own_kyiv_day",
        "reused_test_decision_policy": "report_only",
    }
    mismatched = [name for name, value in expected.items() if spec.get(name) != value]
    if mismatched:
        raise ScoringError(f"scoring protocol: {path.name} не збігається з кодом: {', '.join(mismatched)}")


def build_evaluation_protocol_report(
    indicators_path: Path,
    silver_path: Path,
    monitoring_index_path: Path,
    weights_path: Path,
    tuning_grid_path: Path,
    *,
    random_state: int,
    additive_c: float,
    additive_balanced: bool,
    label_column: str = "primary_label",
    bootstrap_repeats: int = _BOOTSTRAP_REPEATS,
    tuning_n_iter: int = _SEARCH_N_ITER,
    feature_set_version: FeatureSetVersion = DEFAULT_FEATURE_SET_VERSION,
    confirm_reused_test: bool = False,
    scorer_artifact: ScorerArtifact | None = None,
    category_vocabulary_sha256: str | None = None,
    audit_details_path: Path | None = None,
    audit_violation_mapping_path: Path | None = None,
) -> ProtocolReport:
    """Вхід протоколу SCR-1e з диска: сукупність, мітки й сітка підбору -> звіт порівняння кандидатів.

    Увесь I/O зібраний тут, щоб run_evaluation_protocol лишався детермінованою функцією над даними.
    Правило підбору й бюджет однакові, але кожен блок підбирає GBM лише на власному train.
    Параметри, обрані на пізнішому development-вікні, не можуть впливати на попередній фолд.

    confirm_reused_test і scorer_artifact прокидаються без змін у run_evaluation_protocol - завантаження
    артефакту й відбитка словника категорій лишається у викликача (CLI), як і решта I/O цієї функції.
    """
    inputs = {
        "indicators": indicators_path,
        "silver": silver_path,
        "monitoring_index": monitoring_index_path,
        "weights": weights_path,
        "tuning_grid": tuning_grid_path,
        "protocol_spec": _PROTOCOL_SPEC_PATH,
    }
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"Scoring protocol: не знайдено вхідних файлів: {', '.join(missing)}")
    audit_conclusions: pl.DataFrame | None = None
    if confirm_reused_test and scorer_artifact is not None:
        audit_feature_names = set(scorer_artifact.feature_names) & set(AUDIT_HISTORY_FEATURES)
        if audit_feature_names:
            if audit_details_path is None or audit_violation_mapping_path is None:
                raise IngestError("Scoring protocol: audit-history скорер вимагає details і mapping висновків ДАСУ")
            audit_inputs = {
                "audit_history_details": audit_details_path,
                "audit_violation_mapping": audit_violation_mapping_path,
            }
            missing_audit = [f"{name}={path}" for name, path in audit_inputs.items() if not path.exists()]
            if missing_audit:
                raise IngestError(f"Scoring protocol: не знайдено audit-history входів: {', '.join(missing_audit)}")
            inputs.update(audit_inputs)
            audit_conclusions = read_audit_history_conclusions(
                audit_details_path, silver_path, audit_violation_mapping_path
            )
    _validate_protocol_spec(_PROTOCOL_SPEC_PATH)
    if label_column != "primary_label":
        raise ScoringError("scoring protocol v1: заморожена ціль — primary_label; іншу ціль версіонуйте окремо")
    if not 1 <= tuning_n_iter <= _SEARCH_N_ITER:
        raise ScoringError(f"scoring protocol v1: бюджет підбору має бути в межах 1…{_SEARCH_N_ITER}")

    _, signed_weights = load_scoring_weights(weights_path)
    feature_names = feature_space(LabelProvenance.EXTERNAL, version=feature_set_version, registry=FEATURES)
    population, _ = _noncompetitive_population(indicators_path, silver_path, feature_names, extra_columns=("buyer_id",))
    labels = _read_protocol_labels(monitoring_index_path, label_column)
    build_split_manifest(population, labels, label_column=label_column)
    grid = load_tuning_grid(tuning_grid_path)
    ordered = population
    search_args: dict[str, Any] = {
        "feature_names": feature_names,
        "signed_weights": signed_weights,
        "grid": grid,
        "random_state": random_state,
        "label_column": label_column,
        "n_iter": tuning_n_iter,
        "feature_set_version": feature_set_version,
    }
    tuning_by_block = {
        fold.fold_id: _select_protocol_gbm_params(
            ordered.filter(pl.col("regime_date").is_between(fold.train_start, fold.train_end)),
            labels,
            train_end=fold.train_end,
            **search_args,
        )
        for fold in _planned_folds()
    }
    development = ordered.filter(pl.col("regime_date").is_between(_ADR_010_TRAIN_FLOOR, _DEVELOPMENT_END))
    train_index, _ = _buyer_disjoint_split(development.get_column("buyer_id").to_list(), random_state=random_state)
    in_group_train = np.zeros(development.height, dtype=bool)
    in_group_train[train_index] = True
    tuning_by_block[_GROUP_BLOCK_ID] = _select_protocol_gbm_params(
        development.filter(pl.Series(in_group_train)), labels, train_end=_DEVELOPMENT_END, **search_args
    )
    del development, in_group_train, train_index
    # _noncompetitive_population уже повертає стабільно впорядкований кадр. Передаємо саме його,
    # не створюючи ще одну повну копію на кілька гігабайтів усередині run_evaluation_protocol.
    input_hashes = {name: _file_sha256(path) for name, path in inputs.items()}
    if scorer_artifact is not None:
        encoded = json.dumps(serialize_artifact(scorer_artifact), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        input_hashes["scorer_artifact"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return run_evaluation_protocol(
        ordered,
        labels,
        feature_names=feature_names,
        signed_weights=signed_weights,
        random_state=random_state,
        additive_c=additive_c,
        additive_balanced=additive_balanced,
        label_column=label_column,
        tuning_by_block=tuning_by_block,
        input_sha256=input_hashes,
        bootstrap_repeats=bootstrap_repeats,
        feature_set_version=feature_set_version,
        confirm_reused_test=confirm_reused_test,
        scorer_artifact=scorer_artifact,
        category_vocabulary_sha256=category_vocabulary_sha256,
        audit_conclusions=audit_conclusions,
        population_ordered=True,
    )


# ── артефакти протоколу: markdown-таблиця, маніфест і відбиток конфігурації ──

_BLOCK_KIND_LABELS: Final[Mapping[str, str]] = {
    "chronological_fold": "хронологічний фолд",
    "buyer_disjoint": "розбиття за замовниками",
}
_COHORT_LABELS: Final[Mapping[str, str]] = {
    "development": "розробка",
    "reused_test": "повторно використаний тест",
    "confirmatory": "конфірмаційна когорта",
}
_THRESHOLD_NOTE: Final = (
    "Межу узгоджено до прогону, і вона фіксує лише те, яку різницю визнано вартою зміни моделі. "
    "Це не критерій статистичної значущості: поріг не контролює помилку першого роду й не робить "
    "різницю значущою. Довірчі інтервали читаються окремо від цього прапорця."
)
_REUSED_COHORT_NOTE: Final = (
    "Вікно вже переглядалося, тому воно лишається контрольною точкою: жоден вибір ваг, ознак, "
    "підтипів чи порогів на ньому не робиться. Без окремої, жодного разу не переглянутої когорти "
    "сила висновку обмежена."
)
_REUSED_BLOCK_NOTE: Final = (
    "Когорта повторно використаного тесту: рішення на цьому блоці не ухвалюються, він лишається контрольною точкою."
)
_FROZEN_SCORER_BLOCK_NOTE: Final = (
    "Одноразове фінальне конфірмаційне оцінювання замороженого продуктового скорера: бал застосовано "
    "з артефакту без перенавчання. Різниця з гіпотетичним перенавчанням наведена як діагностика, а не як "
    "кандидат протоколу."
)
_METRIC_HEADER: Final = (
    "| Модель | Мічених | Позитивних | Частка | AUC-ROC | ДІ 95 % (рядки) | ДІ 95 % (замовники) "
    "| AUC-PR | P@k | Ліфт@k |"
)
_METRIC_DIVIDER: Final = "|---|---:|---:|---:|---:|---|---|---:|---|---|"
_DELTA_HEADER: Final = "| Порівняння | Мічених | AUC A | AUC B | ΔAUC | Робочий поріг | ΔP@k |"
_DELTA_DIVIDER: Final = "|---|---:|---:|---:|---:|---|---|"
_EMPTY_CELL: Final = "—"


def _md_number(value: float | None) -> str:
    """Число метрики у фіксованому форматі; відсутнє значення не підмінюється нулем."""
    return _EMPTY_CELL if value is None else f"{value:.4f}"


def _md_interval(interval: Mapping[str, float | int] | None) -> str:
    """Довірчий інтервал із кількістю ресемплів; для кластерної схеми - ще й кількістю замовників."""
    if interval is None:
        return _EMPTY_CELL
    text = f"[{float(interval['low']):.4f}; {float(interval['high']):.4f}] n={int(interval['n_bootstrap'])}"
    clusters = interval.get("n_clusters")
    return text if clusters is None else f"{text}, кластерів {int(clusters)}"


def _md_at_k(
    values: Mapping[str, float],
    *,
    signed: bool = False,
    intervals: Mapping[str, Mapping[str, float | int]] | None = None,
) -> str:
    """Метрики топ-k одним осередком; k впорядковані числом, інтервал - поруч із точкою, якщо він є."""
    if not values:
        return _EMPTY_CELL
    pattern = "{0}: {1:+.4f}" if signed else "{0}: {1:.4f}"
    bounds = intervals or {}
    return "; ".join(
        pattern.format(k, values[k])
        + (f" [{float(bounds[k]['low']):.4f}; {float(bounds[k]['high']):.4f}]" if k in bounds else "")
        for k in sorted(values, key=int)
    )


def _render_block(block: EvaluationBlock) -> list[str]:
    """Розділ markdown-звіту для одного блоку: обсяги, таблиця кандидатів і парні різниці."""
    cutoff = (
        "немає (розбиття ділить сукупність, а не час)"
        if block.train_label_cutoff is None
        else block.train_label_cutoff.isoformat()
    )
    lines = [
        "",
        f"## Блок `{block.block_id}` ({_BLOCK_KIND_LABELS[block.block_kind]}, {_COHORT_LABELS[block.cohort_status]})",
        "",
        f"- Навчання: {block.n_train_rows} рядків, мічених {block.n_train_labeled}, замовників {block.n_train_buyers}",
        f"- Оцінювання: {block.n_evaluation_rows} рядків, замовників {block.n_evaluation_buyers}; "
        f"мічений перетин {block.n_labeled_intersection} рядків",
        f"- Межа доступності навчальних міток: {cutoff}",
    ]
    if block.cohort_status == "reused_test":
        lines.extend(["", _REUSED_BLOCK_NOTE])
    if block.frozen_scorer_diagnostic is not None:
        diagnostic = block.frozen_scorer_diagnostic
        refit_auc = diagnostic.get("refit_auc")
        lines.extend(
            [
                "",
                _FROZEN_SCORER_BLOCK_NOTE,
                f"- Максимальна абсолютна різниця бала заморожений/перенавчений: "
                f"{float(diagnostic['frozen_vs_refit_max_abs_diff']):.6f}",
                f"- AUC-ROC перенавченої діагностичної версії: "
                f"{_md_number(None if refit_auc is None else float(refit_auc))}",
            ]
        )
    lines.extend(["", _METRIC_HEADER, _METRIC_DIVIDER])
    for name, evaluation in block.models.items():
        metrics = evaluation.metrics
        lines.append(
            f"| `{name}` | {metrics.n_labeled} | {metrics.n_positive} | {metrics.positive_rate:.4f} "
            f"| {_md_number(metrics.auc_roc)} | {_md_interval(metrics.auc_roc_ci)} "
            f"| {_md_interval(evaluation.buyer_cluster_auc_ci)} | {_md_number(metrics.average_precision)} "
            f"| {_md_at_k(metrics.precision_at_k, intervals=metrics.precision_at_k_ci)} "
            f"| {_md_at_k(metrics.lift_at_k)} |"
        )
    lines.extend(["", "### Парні різниці AUC", "", _DELTA_HEADER, _DELTA_DIVIDER])
    for delta in block.paired_deltas:
        verdict = (
            _EMPTY_CELL
            if delta.delta_auc is None
            else ("перевищено" if delta.exceeds_practical_threshold else "не перевищено")
        )
        signed_delta = _EMPTY_CELL if delta.delta_auc is None else f"{delta.delta_auc:+.4f}"
        lines.append(
            f"| `{delta.model_a}` проти `{delta.model_b}` | {delta.n_labeled} | {_md_number(delta.auc_a)} "
            f"| {_md_number(delta.auc_b)} | {signed_delta} | {verdict} "
            f"| {_md_at_k(delta.delta_precision_at_k, signed=True)} |"
        )
    return lines


def render_evaluation_protocol_markdown(report: ProtocolReport) -> str:
    """Звіт протоколу для reports/tables/model_evaluation_protocol.md; чиста функція без I/O.

    Вивід детермінований: порядок фолдів, блоків і кандидатів береться зі звіту, а метрики топ-k
    упорядковуються числом k. Повторно використаний тест позначається двічі - у маніфесті й у
    власному блоці, бо саме звідти читаються числа, які інакше сприймаються як незалежна перевірка.
    """
    features = ", ".join(f"`{name}`" for name in report.feature_names)
    candidates = ", ".join(f"`{name}`" for name in report.models)
    # Застереження про повторно використаний тест з'являється лише там, де така когорта справді є:
    # постійний рядок шаблону нічого не позначав би.
    reused_clause = (
        f" і на когорту «{_COHORT_LABELS[_REUSED_TEST_STATUS]}» не виходить"
        if any(block.cohort_status == _REUSED_TEST_STATUS for block in report.blocks)
        else ""
    )
    lines = [
        "# Протокол розвитку та оцінки моделей (SCR-1e)",
        "",
        "Протокол зафіксовано до порівняння кандидатів: межі фолдів, склад метрик і робочий поріг "
        "користі не переглядаються за результатами прогону.",
        "",
        f"- Простір ознак ({len(report.feature_names)}): {features}",
        f"- Кандидати ({len(report.models)}): {candidates}. Контекстний baseline `{_ADDITIVE_MODEL}` "
        f"перенавчається на train кожного блоку (C = {report.additive_logistic_c:.3f}, вага класу "
        f"`{report.additive_class_weight}`){reused_clause}; опорні лінії - випадковий ранг від "
        f"pipeline_seed і назви блоку та ранг за єдиною ознакою `{_AMOUNT_RANK_FEATURE}`",
        *(
            [
                "- На підтвердженому reused_test заморожений скорер має власний model_id; "
                "його development-метрики з історією аудитів наведено в auc_ceiling_diagnostic_v1.json. "
                "Метрики контекстного baseline не є development-метриками моделі з історією аудитів."
            ]
            if any(block.frozen_scorer_diagnostic is not None for block in report.blocks)
            else []
        ),
        "- GBM цього протоколу навчається на повному зазначеному feature space; "
        "GBM у scoring_models.json є окремим V1-сумісним baseline. Їх не об'єднувати в одну серію.",
        f"- Мітки вікна оцінювання: `{report.evaluation_label_basis}` - фінальні висновки незалежно "
        "від дати появи; навчальні мітки кожного блоку обрізані його межею доступності",
        "- GBM підбирається окремо на train кожного блоку; inner train містить лише мітки, "
        "доступні на кінець його власного часового вікна",
        f"- Робочий поріг практичної користі: ΔAUC = {report.practical_delta_auc:.3f}. {_THRESHOLD_NOTE}",
        "",
        "## Маніфест фолдів",
        "",
        "| Фолд | Навчання | Оцінювання | Статус когорти |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| `{fold.fold_id}` | {fold.train_start.isoformat()} - {fold.train_end.isoformat()} "
        f"| {fold.eval_start.isoformat()} - {fold.eval_end.isoformat()} "
        f"| {_COHORT_LABELS[fold.cohort_status]} (`{fold.cohort_status}`) |"
        for fold in report.manifest
    )
    reused = [fold.fold_id for fold in report.manifest if fold.cohort_status == "reused_test"]
    if reused:
        folds = ", ".join(f"`{fold_id}`" for fold_id in reused)
        lines.extend(["", f"Фолди зі статусом `reused_test`: {folds}. {_REUSED_COHORT_NOTE}"])
    for block in report.blocks:
        lines.extend(_render_block(block))
        search = report.tuning_by_block.get(block.block_id)
        if search is not None:
            lines.extend(
                [
                    "",
                    f"Підбір GBM: selected=`{json.dumps(search['selected'], sort_keys=True)}`; "
                    f"inner-фолдів з AUC {search['n_folds_scored']}/{search['n_folds']}; "
                    f"fingerprint=`{search['config_fingerprint']}`.",
                ]
            )
    return "\n".join(lines) + "\n"


def render_split_manifest_json(report: ProtocolReport) -> str:
    """Артефакт split/cohort-маніфесту: межі фолдів і фактичні обсяги блоків, без метрик.

    Метрики лишаються в markdown-звіті навмисно: два подання тих самих чисел розходяться при першій
    же зміні, а маніфест потрібен саме для звірки того, на яких рядках рахувалося порівняння.
    """
    payload = {
        "practical_delta_auc": report.practical_delta_auc,
        "evaluation_label_basis": report.evaluation_label_basis,
        "feature_set_version": report.feature_set_version,
        "feature_fingerprint": report.feature_fingerprint,
        "feature_names": list(report.feature_names),
        "input_sha256": dict(report.input_sha256),
        "tuning_by_block": {name: dict(record) for name, record in report.tuning_by_block.items()},
        "folds": [fold.as_dict() for fold in report.manifest],
        "blocks": [
            {
                "block_id": block.block_id,
                "block_kind": block.block_kind,
                "cohort_status": block.cohort_status,
                "train_label_cutoff": (
                    None if block.train_label_cutoff is None else block.train_label_cutoff.isoformat()
                ),
                "n_train_rows": block.n_train_rows,
                "n_train_labeled": block.n_train_labeled,
                "n_train_buyers": block.n_train_buyers,
                "n_evaluation_rows": block.n_evaluation_rows,
                "n_evaluation_buyers": block.n_evaluation_buyers,
                "n_labeled_intersection": block.n_labeled_intersection,
            }
            for block in report.blocks
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def render_tuning_fingerprint_json(
    grid: TuningGrid, *, seed: int, n_iter: int = _SEARCH_N_ITER, report: ProtocolReport | None = None
) -> str:
    """Артефакт відбитка конфігурації: версія сітки, seed, бюджет і фактичні кандидати підбору.

    Кандидати відтворюються тим самим семплером із тим самим seed, що й у _search_gbm_params, тому
    відбиток артефакту дорівнює записаному самим підбором; звіряння цієї рівності - окремий тест.
    """
    configurations = _sample_configurations(grid, n_iter=n_iter, random_state=seed)
    payload = {
        "grid_version": grid.version,
        "seed": seed,
        "n_iter": n_iter,
        "n_configurations": len(configurations),
        "config_fingerprint": tuning_fingerprint(grid.source, seed=seed, configurations=configurations),
        "params": {name: list(values) for name, values in grid.params.items()},
    }
    if report is not None:
        payload["input_sha256"] = dict(report.input_sha256)
        payload["tuning_by_block"] = {name: dict(record) for name, record in report.tuning_by_block.items()}
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
