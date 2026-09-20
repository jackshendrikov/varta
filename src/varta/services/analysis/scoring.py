import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterSampler

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    LabelProvenance,
    RobustScalerParams,
    feature_space,
    robust_scaler_from_dict,
)
from varta.domain.scoring.gbm import GBM_DEFAULT_PARAMS, GBMScorer
from varta.domain.scoring.isolation import IsolationForestScorer
from varta.domain.scoring.weighted_index import WeightedIndexScorer
from varta.domain.segments import Segment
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

# Підбір гіперпараметрів LightGBM (SCR-1c): випадкова вибірка комбінацій із блокованою часовою CV
# лише на навчальному вікні. На 2126 мічених рядках повний перебір 729 комбінацій невиправданий,
# а вибір за результатом на тестовому році сам став би підгонкою під 666 рядків.
_SEARCH_GRID: Final[Mapping[str, Sequence[float | int]]] = {
    "learning_rate": (0.03, 0.05, 0.1),
    "num_leaves": (15, 31, 63),
    "min_child_samples": (10, 20, 40),
    "n_estimators": (100, 200, 400),
    "reg_alpha": (0.0, 0.1, 1.0),
    "reg_lambda": (0.0, 0.1, 1.0),
}
_SEARCH_N_ITER: Final = 25
_SEARCH_N_SPLITS: Final = 5
_SEARCH_SCORING: Final = "roc_auc"

# Перцентильний бутстреп довірчого інтервалу AUC: 666 мічених тестових рядків - вибірка, на якій
# точкове 0,571 без інтервалу не показує, чи відрізняється воно від 0,5 (рев'ю SCR-1).
_BOOTSTRAP_REPEATS: Final = 2000
_BOOTSTRAP_PERCENTILES: Final = (2.5, 97.5)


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


def _read_silver(path: Path) -> pl.DataFrame:
    """Читає з silver лише сегмент і дату процедури, потрібні для фільтра і out-of-time спліту."""
    scan = pl.scan_parquet(path)
    present = set(scan.collect_schema().names())
    missing = [name for name in _SILVER_COLUMNS if name not in present]
    if missing:
        raise SchemaError(f"silver/tenders.parquet: бракує колонок {', '.join(missing)}")
    return scan.select(_SILVER_COLUMNS).rename({"id": "tender_id"}).collect()


def _raw_matrix(frame: pl.DataFrame, feature_names: Sequence[str]) -> npt.NDArray[np.float64]:
    """Матриця у сирій шкалі: None -> NaN, без імпутації. Придатна лише для GBM (LightGBM трактує NaN нативно)."""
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
        else:
            raise ScoringError(
                f"scoring: ознака '{name}' поза скейлером і не бінарна - простір ознак розійшовся з _SCALED_FEATURES"
            )
        exprs.append(expr.alias(name))
    return frame.select(exprs).to_numpy()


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


def _precision_at_k(
    y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64], ks: Sequence[int]
) -> dict[str, float]:
    """Точність у топ-k за спаданням балу; k, що перевищує розмір міченої тестової вибірки, пропускається."""
    order = np.argsort(-scores)
    sorted_labels = y_true[order]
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
    y_true: npt.NDArray[np.int8], scores: npt.NDArray[np.float64], *, random_state: int
) -> dict[str, float | int] | None:
    """Перцентильний бутстреп-інтервал AUC-ROC по парах (мітка, бал) міченої тестової вибірки.

    Однокласові ресемпли пропускаються: AUC на них не визначений, і підстановка 0,5 звузила б
    інтервал штучно. Якщо двокласових ресемплів не трапилося взагалі - інтервалу не існує.
    n_bootstrap у звіті - кількість ресемплів, на яких перцентиль справді порахований, а не
    запитані _BOOTSTRAP_REPEATS: на малій міченій вибірці відкидається помітна частка (рев'ю SCR-1c).
    """
    if len(np.unique(y_true)) < 2:
        return None
    rng = np.random.default_rng(random_state)
    n_rows = len(y_true)
    values: list[float] = []
    for _ in range(_BOOTSTRAP_REPEATS):
        index = rng.integers(0, n_rows, n_rows)
        resampled = y_true[index]
        if len(np.unique(resampled)) < 2:
            continue
        values.append(float(roc_auc_score(resampled, scores[index])))
    if not values:
        return None
    low, high = np.percentile(np.asarray(values, dtype=np.float64), _BOOTSTRAP_PERCENTILES)
    return {"low": float(low), "high": float(high), "n_bootstrap": len(values)}


def _monotone_constraints(feature_names: Sequence[str], signed_weights: Mapping[str, float]) -> tuple[int, ...]:
    """Напрям ознаки з підписаної ваги довідника -> вектор обмежень LightGBM у порядку колонок матриці.

    Напрям - апріорне доменне знання (вище значення ознаки не може знижувати ризик), а не параметр
    підбору: на 2126 мічених рядках обмеження працює як регуляризація й виключає підгонку під шум
    у зворотний бік. Нульова вага означає невизначений напрям, тобто відсутність обмеження.
    """
    missing = [name for name in feature_names if name not in signed_weights]
    if missing:
        raise ScoringError(f"scoring: у довіднику ваг немає напряму для ознак: {', '.join(missing)}")
    return tuple(int(np.sign(signed_weights[name])) for name in feature_names)


def _scale_pos_weight(y: npt.NDArray[np.int8]) -> float:
    """Відношення негативних до позитивних міток; на однокласовій вибірці - нейтральна 1.0.

    Дисбаланс зовнішньої мітки (SCR-1: 81 % позитивного класу в тестовій вибірці) інакше зміщує
    бустинг у бік більшості. Однокласову вибірку зупиняє fit моделі, тут вона лише не ділиться на нуль.
    """
    n_positive = int(np.count_nonzero(y == 1))
    n_negative = int(len(y) - n_positive)
    if n_positive == 0 or n_negative == 0:
        return 1.0
    return n_negative / n_positive


def _time_block_splits(n_rows: int, *, n_splits: int) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    """Блокований часовий CV: рядки подані в порядку дати, валідація фолду - суцільний відрізок індексів.

    Ознаки простору - віконні агрегати, майже тотожні для сусідніх рядків того самого замовника чи
    серії (series_length спільна для всієї серії, buyer_hhi_window - ковзне 365-денне вікно портфеля).
    Перемішування розкидало б такі рядки-побратими між навчальною і валідаційною частинами одного
    фолду, і модель, що запам'ятала рівень серії, вигравала б CV нечесно (рев'ю SCR-1c).

    Стратифікації за класом тут немає навмисно. StratifiedKFold(shuffle=False) ріже кожен клас
    окремо на послідовні відрізки й склеює їх, тому при дрейфі частки позитивного класу в часі
    (а вона дрейфує: SCR-1, positive_rate_test = 0,8123 на 2025 році) валідаційна частина фолду
    складається з двох різних календарних уривків, а вікна різних фолдів перекриваються в часі -
    тобто стратифікація сама фрагментує час і повертає ту втечу, заради усунення якої фолди й
    робилися часовими (рев'ю SCR-1c, другий раунд). Суцільні відрізки дають рівно n_splits-1
    календарних стиків за побудовою, а не за випадковим збігом рівномірного чергування класів.
    Ціна відмови: блок може виявитися однокласовим - тоді AUC на ньому невизначений, і такий блок
    випадає з усереднення (_search_gbm_params).
    """
    blocks = np.array_split(np.arange(n_rows, dtype=np.intp), n_splits)
    return [
        (np.concatenate([other for j, other in enumerate(blocks) if j != fold]), block)
        for fold, block in enumerate(blocks)
    ]


def _skipped_search(
    reason: str, *, n_iter: int | None, n_splits: int | None, scoring: str | None, duration_s: float
) -> dict[str, Any]:
    """Запис звіту для випадку, коли підбір не дав результату; гіперпараметри при цьому все одно відомі.

    Пропуск підбору не означає невідомих гіперпараметрів: фінальний фіт усе одно робиться з
    дефолтами GBMScorer, і звіт має називати їх, а не лишати порожній словник.
    """
    return {
        "skipped": True,
        "reason": reason,
        "n_iter": n_iter,
        "n_splits": n_splits,
        "scoring": scoring,
        "selected": dict(GBM_DEFAULT_PARAMS),
        "best_in_time_cv_auc_roc": None,
        "n_blocks_scored": 0,
        "duration_s": duration_s,
    }


def _search_gbm_params(
    X: npt.NDArray[np.float64],  # noqa: N803 - X: усталена назва матриці ознак у контракті sklearn
    y: npt.NDArray[np.int8],
    dates: Sequence[date],
    *,
    feature_names: Sequence[str],
    random_state: int,
    monotone_constraints: Sequence[int],
    param_grid: Mapping[str, Sequence[float | int]] = _SEARCH_GRID,
    n_splits: int = _SEARCH_N_SPLITS,
    n_iter: int = _SEARCH_N_ITER,
) -> dict[str, Any]:
    """Підбір гіперпараметрів блокованою часовою CV **лише на навчальній вибірці**; запис для звіту.

    Тестове вікно у сигнатуру не входить навмисно: вибір гіперпараметрів за результатом на 666
    мічених рядках тестового року сам був би підгонкою, а не оцінюванням. monotone_constraints у
    сітку не входить - напрям ознаки застосовується завжди як вбудований пріор. scale_pos_weight
    теж не приходить ззовні: глобальне значення, пораховане на всій навчальній вибірці, занесло б
    у вагу фолду баланс класів його ж валідаційної частини, тому вага рахується на навчальній
    частині кожного фолду окремо (рев'ю SCR-1c).

    param_grid/n_splits/n_iter параметризовані з дефолтами, рівними продакшн-константам: інакше
    єдина фікстура, на якій CV взагалі можна перевірити тестом, змушена була б проходити крізь
    сітку з min_child_samples=40, де жоден вузол не ділиться, усі кандидати дають константну
    модель і mean_auc == 0,5 тотожно - тобто тест перевіряв би вироджений артефакт замість
    поведінки (рев'ю SCR-1c, другий раунд).

    Отриманий best_in_time_cv_auc_roc - **in-time CV на навчальному вікні**. З out-of-time auc_roc
    тестового року він не порівнюється напряму: різні популяції, різні режими, а сусідні рядки
    віконних ознак лишаються по різні боки стиків блоків.
    """
    smallest_class = int(np.bincount(y.astype(np.int64), minlength=2).min())
    if smallest_class < n_splits:
        return _skipped_search(
            f"менший клас навчальної вибірки має {smallest_class} рядків, "
            f"CV на {n_splits} часових блоках потребує щонайменше {n_splits}",
            n_iter=None,
            n_splits=None,
            scoring=None,
            duration_s=0.0,
        )

    started = time.perf_counter()
    # Сортування тут, а не тільки у виклику: блок фолду - відрізок ПОДАНОГО порядку рядків, тож
    # календарним він буває лише за впорядкованого входу. Інакше дрейф частки позитивного класу
    # розмазується по всіх блоках і CV дає інше число (виміряно на фікстурі: 0,9266 проти 0,9396).
    order = sorted(range(len(y)), key=lambda i: dates[i])
    X_sorted, y_sorted = X[order], y[order]  # noqa: N806 - X: усталена назва матриці ознак
    dates_sorted = [dates[i] for i in order]

    splits = _time_block_splits(len(y_sorted), n_splits=n_splits)
    best_params: dict[str, Any] = {}
    best_score: float | None = None
    n_blocks_scored = 0
    for candidate in ParameterSampler(dict(param_grid), n_iter=n_iter, random_state=random_state):
        fold_scores: list[float] = []
        for train_index, valid_index in splits:
            scorer = GBMScorer(
                feature_names,
                random_state=random_state,
                scale_pos_weight=_scale_pos_weight(y_sorted[train_index]),
                monotone_constraints=monotone_constraints,
                **candidate,
            )
            scorer.fit(X_sorted[train_index], y_sorted[train_index], dates=[dates_sorted[i] for i in train_index])
            fold_auc = _auc_roc(y_sorted[valid_index], scorer.score(X_sorted[valid_index]))
            # Однокласовий часовий блок - очікуваний наслідок дрейфу частки позитивного класу, а не
            # помилка даних: AUC на ньому невизначений, тож блок випадає з усереднення
            if fold_auc is not None:
                fold_scores.append(fold_auc)
        if not fold_scores:
            continue
        n_blocks_scored = len(fold_scores)
        mean_auc = float(np.mean(fold_scores))
        if best_score is None or mean_auc > best_score:
            best_score, best_params = mean_auc, dict(candidate)

    if best_score is None:
        # Класи розділені в часі повністю: жоден блок не дав визначеного AUC, тому порівнювати
        # кандидатів нема за чим. Середнє по порожньому списку дало б NaN у звіті замість причини.
        return _skipped_search(
            f"жоден із {n_splits} часових блоків не дав визначеного AUC: валідаційна частина кожного однокласова",
            n_iter=n_iter,
            n_splits=n_splits,
            scoring=_SEARCH_SCORING,
            duration_s=time.perf_counter() - started,
        )

    return {
        "skipped": False,
        "reason": None,
        "n_iter": n_iter,
        "n_splits": n_splits,
        "scoring": _SEARCH_SCORING,
        "selected": best_params,
        # Назва фіксує, що це in-time CV навчального вікна, а не out-of-time результат тестового року
        "best_in_time_cv_auc_roc": best_score,
        # Скільки блоків із n_splits дали визначений AUC: без цього числа середнє по трьох блоках
        # у звіті не відрізнити від середнього по п'ятьох (рев'ю SCR-1c, другий раунд)
        "n_blocks_scored": n_blocks_scored,
        # Ціна підбору (n_iter*n_splits фітів) окремо від fit_duration_s фінальної моделі: інакше
        # у звіті лишається лише час одного фіту, і вартість прогону в журналі занижена.
        "duration_s": time.perf_counter() - started,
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
        }


def _build_scores_frame(
    test_population: pl.DataFrame,
    test_scaled: npt.NDArray[np.float64],
    feature_names: Sequence[str],
    signed_weights: Mapping[str, float],
    weighted_scores: npt.NDArray[np.float64],
    forest_scores: npt.NDArray[np.float64],
    gbm_scores: npt.NDArray[np.float64],
) -> pl.DataFrame:
    """Порядковий зріз скорингу тестової популяції для gold/scores.parquet: бал кожної моделі й розкладка ваг.

    score_final несе лише зважений індекс: три моделі - порівнювані альтернативи, а не ансамбль,
    тож усереднення знищило б саме порівняння. Бали лісу й GBM лишаються окремими колонками.
    """
    weights = [float(signed_weights[name]) for name in feature_names]
    # Розкладка в тому ж форматі, що й JSONB fact_tender.indicators: сума contribution дорівнює score_final,
    # бо WeightedIndexScorer.score() - та сама зважена сума тих самих колонок
    indicators = [
        json.dumps(
            {
                name: {"value": value, "weight": weight, "contribution": value * weight}
                for name, weight, value in zip(feature_names, weights, row, strict=True)
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        for row in test_scaled.tolist()
    ]
    return pl.DataFrame(
        [
            test_population.get_column("tender_id"),
            pl.Series("score_final", weighted_scores, dtype=pl.Float64),
            pl.Series("score_isolation", forest_scores, dtype=pl.Float64),
            pl.Series("score_gbm", gbm_scores, dtype=pl.Float64),
            pl.Series("indicators", indicators, dtype=pl.String),
        ]
    )


def compute_scoring(
    indicators_path: Path,
    silver_path: Path,
    monitoring_index_path: Path,
    weights_path: Path,
    scaler_path: Path,
    *,
    train_start: date,
    train_end: date,
    test_year: int,
    random_state: int,
    scores_output_path: Path | None = None,
) -> ScoringReport:
    """ind_tender + мітка ДАСУ -> WeightedIndexScorer, IsolationForestScorer, GBMScorer на out-of-time спліті."""
    inputs = {
        "indicators": indicators_path,
        "silver": silver_path,
        "monitoring_index": monitoring_index_path,
        "weights": weights_path,
        "scaler": scaler_path,
    }
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"Scoring: не знайдено вхідних файлів: {', '.join(missing)}")

    weights_version, signed_weights = load_scoring_weights(weights_path)
    scaler = robust_scaler_from_dict(json.loads(scaler_path.read_text(encoding="utf-8")))
    feature_names = feature_space(LabelProvenance.EXTERNAL, registry=FEATURES)

    indicators = _read_indicators(indicators_path, feature_names)
    silver = _read_silver(silver_path)
    joined = indicators.join(silver, on="tender_id", how="inner")
    join_mismatches = indicators.height - joined.height

    noncompetitive = joined.filter(pl.col("segment") == _NONCOMPETITIVE_SEGMENT, pl.col("regime_date").is_not_null())
    # Тестова популяція впорядковується тим самим повним ключем, але з іншої причини: score() всіх
    # трьох моделей порядково незалежний (інференс порядковий), а _bootstrap_auc_ci ресемплить
    # ПОЗИЦІЇ міченої вибірки, тож межі інтервалу без цього сортування залежали від порядку читання
    # parquet при незмінному точковому AUC (рев'ю SCR-1c: 0,5806858 проти 0,5795881 на фікстурі).
    test_population = noncompetitive.filter(pl.col("regime_date").dt.year() == test_year).sort(
        ["regime_date", "tender_id"]
    )
    # Повне впорядкування навчальної популяції (дата, потім tender_id) - умова відтворюваності
    # IsolationForestScorer: він фітиться з max_samples="auto" = min(256, n), тож при n > 256 кожне
    # дерево семплить ПОЗИЦІЇ рядків, і той самий набір рядків у різному порядку дає різні дерева
    # й різні бали (n <= 256 - тотожно, n = 257 - розбіжність уже в третьому знаку бала:
    # test_scoring_isolation.py). GBMScorer (n_jobs=1, deterministic=True) і WeightedIndexScorer,
    # навпаки, порядково незалежні побітово, тому сортування потрібне саме лісу, а не їм.
    # Ключ не може бути самою датою: сортування стабільне, а дат у вікні ~800 на мільйони рядків,
    # тож усередині дати лишився б порядок читання parquet. train_labeled успадковує цей порядок
    # (filter його зберігає); блоки CV від нього не залежать - _search_gbm_params сортує сам.
    train_population = noncompetitive.filter(pl.col("regime_date").is_between(train_start, train_end)).sort(
        ["regime_date", "tender_id"]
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

    label_expr = pl.col("tender_id").replace_strict(labels, default=None, return_dtype=pl.Int8).alias("label")
    train_labeled = train_population.with_columns(label_expr).filter(pl.col("label").is_not_null())
    test_labeled = test_population.with_columns(label_expr).filter(pl.col("label").is_not_null())

    if train_labeled.height == 0:
        raise ScoringError("scoring: у навчальному вікні немає жодного рядка з визначеною зовнішньою міткою")

    train_scaled = _impute_and_scale(train_population, feature_names, scaler)
    test_scaled = _impute_and_scale(test_population, feature_names, scaler)
    test_raw = _raw_matrix(test_population, feature_names)
    feature_null_share = _null_share(test_population, feature_names)
    feature_null_share_train = _null_share(train_population, feature_names)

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

    # Пріори моделі: напрям кожної ознаки з довідника ваг і вага класу з навчальних міток. Напрям
    # у сітку пошуку не входить і застосовується в кожному кандидаті. Глобальна вага класу коректна
    # лише для фінального фіту на всьому train; усередині CV кожен фолд рахує свою (_search_gbm_params).
    monotone_constraints = _monotone_constraints(feature_names, signed_weights)
    scale_pos_weight = _scale_pos_weight(train_gbm_labels)
    search = _search_gbm_params(
        train_gbm,
        train_gbm_labels,
        train_gbm_dates,
        feature_names=feature_names,
        random_state=random_state,
        monotone_constraints=monotone_constraints,
    )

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
        precision_at_k = _precision_at_k(test_gbm_labels, gbm_scores_on_labeled, _PRECISION_KS)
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

    if scores_output_path is not None:
        _build_scores_frame(
            test_population,
            test_scaled,
            feature_names,
            signed_weights,
            weighted_scores,
            forest_scores,
            gbm_scores_on_population,
        ).write_parquet(scores_output_path)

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
    )
