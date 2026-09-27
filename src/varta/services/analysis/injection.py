import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import numpy as np
import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import RESOLVABLE_CATEGORIES, ThresholdResolver
from varta.services.analysis.bunching import compute_bunching
from varta.services.analysis.scope import _scan
from varta.services.analysis.splitting import compute_splitting
from varta.services.etl.external import PlaceholderRule

# Рівні інтенсивності кожного патерну; крива повноти будується саме по них.
SPLIT_PARTS: Final[tuple[int, ...]] = (2, 3, 4, 5, 6)
# 100 і 101 б.п. оточують саму межу смуги [0,99T, T): без них прогін лише затискає її в (0,9 %; 1,5 %)
SHIFT_DELTAS_BP: Final[tuple[int, ...]] = (10, 50, 90, 100, 101, 150, 300, 500, 1_000)
PRICE_MARKUPS_PCT: Final[tuple[int, ...]] = (5, 10, 20, 50, 100)

SEEDS: Final[tuple[int, ...]] = (1, 2, 3, 4, 5)
CASES_PER_LEVEL: Final = 200
CARRIER_ROWS: Final = 50_000

MIN_GROUP_ITEMS: Final = 10
Z_MAD_LIMIT: Final = 3.0
MAD_SCALE: Final = 0.6745
MAX_GAP_DAYS: Final = 14
# Договір, заради якого дроблять, лежить трохи вище за поріг: 101-130 % порога
OVERSHOOT_PCT: Final[tuple[int, int]] = (101, 131)

_BASIS_POINTS: Final = 10_000
_PERCENT: Final = 100
_DEFERRED: Final = "deferred"
_MANDATORY: Final = "mandatory"
_UAH: Final = "UAH"
_SILVER_SOURCE: Final = "silver/tenders.parquet"
_ITEMS_SOURCE: Final = "позиції ярусу 1"
_ITEM_COLUMNS: Final = ("classification_id", "quantity", "unit_value_amount_kop")
_CPV5_LENGTH: Final = 5

# Коди-заповнювачі синтетичних рядків: префікс 9/8 не зустрічається в ЄДРПОУ носія, а
# збіг ключа групи з реальним однаково перевіряється перед кожним прогоном.
_BUYER_PREFIX: Final = "9"
_SUPPLIER_PREFIX: Final = "8"
_INJECTED_CPV5: Final = "45000"
_INJECTED_CPV2: Final = "45"

_CARRIER_SCHEMA: Final[dict[str, pl.DataType]] = {
    "id": pl.String(),
    "buyer_id": pl.String(),
    "supplier_id": pl.String(),
    "cpv5": pl.String(),
    "cpv2": pl.String(),
    "currency": pl.String(),
    "regime_date": pl.Date(),
    "category": pl.String(),
    "tender_value_kop": pl.Int64(),
    "year": pl.Int64(),
    "value_source": pl.String(),
    "n_lots": pl.Int64(),
    "value_vat_included": pl.Boolean(),
    "threshold_ambiguous": pl.Boolean(),
}
_CARRIER_COLUMNS: Final[tuple[str, ...]] = tuple(_CARRIER_SCHEMA)
_GROUP_KEY: Final[tuple[str, ...]] = ("buyer_id", "supplier_id", "cpv5", "currency")

_SPLITTING_NOTE: Final = (
    "Один договір вартістю 101-130 % порога ділиться на N рівних підпорогових частин; інтервал між "
    "сусідніми частинами - ціле число днів з рівномірного розподілу 1-14. Зведене число рівня - "
    "зважене середнє по порогах, а не властивість індикатора: повнота залежить і від N, і від того, "
    "скільки порогів драбини лежить між окремою частиною і сумою вікна. Там, де над частиною є "
    "проміжний поріг (напр. 100 тис. над частиною 200-тисячного договору), серія виявляється навіть "
    "за короткого вікна; там, де наступний поріг удесятеро вищий (1,5 млн), 30-денне вікно не встигає "
    "накопичити суму, і повнота падає. Порівнювати рівні N між собою коректно лише в межах одного "
    "порога - для цього наведено розбивку by_threshold. Склад драбини, доступної для ін'єкції, сам "
    "залежить від N: чим більше частин, тим вищим має бути поріг, щоб кожна частина лишилася у смузі "
    "обов'язкового розкриття, тому при N = 6 у розіграші лишається лише найвищий поріг."
)
_SHIFT_NOTE: Final = (
    "Сума зсувається на δ нижче порога, чинного для її категорії на цю дату. Смуга скупчення "
    "індикатора - піввідкритий інтервал [0,99T, T), тому повнота є східчастою функцією δ за "
    "побудовою, а розкид по seed нульовий: критерій детермінований щодо δ. Сітка містить обидві точки "
    "навколо самої межі: при δ = 1,00 % (нижній кінець смуги замкнений) виявлено всі випадки, при "
    "δ = 1,01 % - жодного. Отже межа збігається з означенням із точністю до одного базисного пункту, "
    "і округлення до цілих копійок її не зсуває."
)
_PRICE_NOTE: Final = (
    "Одинична ціна позиції завищується на k % над медіаною своєї групи cpv5; статистики групи "
    "перераховуються з цією однією ціною всередині - так, як це відбувалося б у продуктивному прогоні, "
    "де аномалія вже присутня в даних. Кілька копій однієї аномалії в тому самому батчі не "
    "допускаються: вони тягнули б медіану до себе й маскували одна одну. Низька повнота на всіх k - "
    "властивість сукупності, а не детектора: щоб націнка 100 % дала |z_MAD| > 3, MAD логарифма "
    "одиничної ціни в групі має не перевищувати detectable_dispersion_at_max_markup, тоді як "
    "median_group_dispersion у кілька разів більший (обидва числа - у блоці price_pool)."
)
_DISCLOSURE_NOTE: Final = (
    "Синтетичні суми розігруються лише в смугах з disclosure = mandatory: смуга до 50 тис. з "
    "19.10.2022 розкривається добровільно (ADR-006, CLAUDE.md), тож випадок, що в неї потрапив, у "
    "реальних даних міг би просто не з'явитися, і повнота вимірювала б самовідбір, а не детектор. Для "
    "дроблення умова перевіряється на кожній окремій частині, а не на сумі договору."
)
_CARRIER_NOTE: Final = (
    "Носій - систематична вибірка кожного k-го рядка silver, у яку додаються синтетичні рядки. Ключі "
    "ін'єкції (buyer_id, supplier_id, cpv5, currency) не перетинаються з ключами носія, а обидва "
    "агрегати адитивні за групами, тому виміряна повнота не залежить від обсягу носія; його роль - "
    "перевірити, що синтетичні рядки проходять фільтри сервісного шару в реальному оточенні."
)
_DETECTION_NOTE: Final = (
    "Виявлення рахується як приріст агрегату між прогоном з ін'єкцією і прогоном без неї на тому "
    "самому носії, а не власним спрощеним критерієм: для дроблення це groups_crossing_threshold "
    "compute_splitting, для зсуву - in_band_1pct_rows compute_bunching."
)
_CPV_NOTE: Final = (
    "Синтетичні рядки несуть сталий код cpv5 = 45000: індикатори не читають CPV поза ключем групи, "
    "тому код не впливає на вимір. Категорія й поріг натомість розігруються спільно - рівномірно серед "
    "пар, де поріг справді належить драбині своєї категорії на цю дату; інакше рядок був би "
    "неузгодженим для категорійних клітинок того самого звіту."
)
_MEDIAN_NOTE: Final = (
    "Медіана групи береться як нижня порядкова статистика: центр групи лишається реально спостереженою "
    "ціною в цілих копійках, тому націнка k % не вносить дробових грошових величин."
)


@dataclass(slots=True, frozen=True)
class PriceGroup:
    """Товарна група cpv5, придатна для ін'єкції: логарифми одиничних цін і ціла медіана в копійках."""

    cpv5: str
    log_prices: tuple[float, ...]
    median_kop: int
    dispersion: float


@dataclass(slots=True, frozen=True)
class PricePool:
    """Придатні групи цін разом з обліком відкинутих: без нього частка охопленої сукупності невідома."""

    groups: tuple[PriceGroup, ...]
    items_total: int
    items_with_unit_price: int
    groups_total: int
    groups_zero_dispersion: int

    @property
    def median_dispersion(self) -> float:
        """Типовий MAD логарифма одиничної ціни в групі - саме з ним порівнюється зсув від націнки."""
        return robust_center([group.dispersion for group in self.groups])

    def as_dict(self) -> dict[str, Any]:
        """Пул цін у форматі метрик."""
        max_markup = max(PRICE_MARKUPS_PCT)
        return {
            "source": _ITEMS_SOURCE,
            "items_total": self.items_total,
            "items_with_unit_price": self.items_with_unit_price,
            "groups_total": self.groups_total,
            "groups_eligible": len(self.groups),
            "groups_zero_dispersion": self.groups_zero_dispersion,
            "min_group_items": MIN_GROUP_ITEMS,
            "median_group_dispersion": self.median_dispersion,
            "max_markup_pct": max_markup,
            "max_markup_log_shift": _log_shift(max_markup),
            "detectable_dispersion_at_max_markup": detectable_dispersion(max_markup),
            "groups_detectable_at_max_markup": sum(
                1 for group in self.groups if group.dispersion < detectable_dispersion(max_markup)
            ),
            "median_note": _MEDIAN_NOTE,
        }


@dataclass(slots=True, frozen=True)
class ThresholdRecall:
    """Повнота на одному порозі драбини в межах рівня інтенсивності, складена по всіх повторах."""

    threshold_kop: int
    n_cases: int
    detected: int

    @property
    def recall(self) -> float:
        """Частка виявлених серед введених на цьому порозі; порожній страт дає 0.0."""
        return self.detected / self.n_cases if self.n_cases else 0.0

    def as_dict(self) -> dict[str, Any]:
        """Розбивка за порогом у форматі метрик."""
        return {
            "threshold_kop": self.threshold_kop,
            "n_cases": self.n_cases,
            "detected": self.detected,
            "recall": self.recall,
        }


@dataclass(slots=True, frozen=True)
class RecallPoint:
    """Повнота виявлення на одному рівні інтенсивності: по одному числу виявлених на кожен seed."""

    intensity: float
    n_cases: int
    detected_by_seed: tuple[int, ...]
    by_threshold: tuple[ThresholdRecall, ...] = ()

    @property
    def recall_by_seed(self) -> tuple[float, ...]:
        """Частка виявлених серед введених, окремо на кожному seed."""
        if not self.n_cases:
            return ()
        return tuple(detected / self.n_cases for detected in self.detected_by_seed)

    @property
    def recall_mean(self) -> float:
        """Середня повнота по повторах; порожній набір дає 0.0, а не ділення на нуль."""
        values = self.recall_by_seed
        return sum(values) / len(values) if values else 0.0

    @property
    def recall_std(self) -> float:
        """Розкид повноти по повторах (стандартне відхилення сукупності з len(seeds) значень)."""
        values = self.recall_by_seed
        if not values:
            return 0.0
        return float(np.std(np.asarray(values, dtype=np.float64)))

    def as_dict(self) -> dict[str, Any]:
        """Точка кривої у форматі метрик."""
        recalls = self.recall_by_seed
        return {
            "intensity": self.intensity,
            "n_cases": self.n_cases,
            "detected_by_seed": list(self.detected_by_seed),
            "recall_by_seed": list(recalls),
            "recall_mean": self.recall_mean,
            "recall_std": self.recall_std,
            "recall_min": min(recalls, default=0.0),
            "recall_max": max(recalls, default=0.0),
            "by_threshold": [item.as_dict() for item in self.by_threshold],
        }


@dataclass(slots=True, frozen=True)
class PatternCurve:
    """Крива повноти одного патерну: точки за зростанням інтенсивності."""

    pattern: str
    intensity_unit: str
    detector: str
    note: str
    points: tuple[RecallPoint, ...]

    def as_dict(self) -> dict[str, Any]:
        """Крива у форматі метрик."""
        return {
            "pattern": self.pattern,
            "intensity_unit": self.intensity_unit,
            "detector": self.detector,
            "note": self.note,
            "points": [point.as_dict() for point in self.points],
        }


@dataclass(slots=True, frozen=True)
class InjectionArtifact:
    """Результат синтетичної ін'єкції: криві повноти трьох патернів на спільному носії."""

    carrier_source: str
    carrier_rows: int
    window: tuple[date, date]
    cases_per_level: int
    seeds: tuple[int, ...]
    pool: PricePool
    curves: tuple[PatternCurve, ...]

    @property
    def total_cases(self) -> int:
        """Скільки синтетичних випадків введено за весь прогін по всіх патернах і повторах."""
        levels = sum(len(curve.points) for curve in self.curves)
        return levels * self.cases_per_level * len(self.seeds)

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI."""
        return {
            "carrier": {
                "source": self.carrier_source,
                "rows": self.carrier_rows,
                "window": [self.window[0].isoformat(), self.window[1].isoformat()],
                "note": _CARRIER_NOTE,
            },
            "design": {
                "cases_per_level": self.cases_per_level,
                "seeds": list(self.seeds),
                "total_cases": self.total_cases,
                "max_gap_days": MAX_GAP_DAYS,
                "overshoot_pct": [OVERSHOOT_PCT[0], OVERSHOOT_PCT[1] - 1],
                "z_mad_limit": Z_MAD_LIMIT,
                "mad_scale": MAD_SCALE,
                "disclosure": _MANDATORY,
                "disclosure_note": _DISCLOSURE_NOTE,
                "cpv_note": _CPV_NOTE,
                "detection_note": _DETECTION_NOTE,
            },
            "price_pool": self.pool.as_dict(),
            "patterns": [curve.as_dict() for curve in self.curves],
        }


def split_amount(total_kop: int, n_parts: int) -> tuple[int, ...]:
    """Ділить суму договору на n рівних цілих частин; залишок копійок дістає остання."""
    if total_kop <= 0:
        raise SchemaError(f"injection: сума договору має бути додатною, отримано {total_kop}")
    if n_parts < 2:
        raise SchemaError(f"injection: дроблення потребує щонайменше двох частин, отримано {n_parts}")
    base = total_kop // n_parts
    parts = [base] * n_parts
    parts[-1] += total_kop - base * n_parts
    return tuple(parts)


def shifted_amount(threshold_kop: int, delta_bp: int) -> int:
    """Сума на delta_bp базисних пунктів нижча за поріг, у цілих копійках."""
    if threshold_kop <= 0:
        raise SchemaError(f"injection: поріг має бути додатним, отримано {threshold_kop}")
    if not 0 < delta_bp < _BASIS_POINTS:
        raise SchemaError(f"injection: зсув у базисних пунктах має лежати в (0, {_BASIS_POINTS}), отримано {delta_bp}")
    return threshold_kop - threshold_kop * delta_bp // _BASIS_POINTS


def marked_up_amount(price_kop: int, markup_pct: int) -> int:
    """Ціна, завищена на markup_pct відсотків, у цілих копійках."""
    if price_kop <= 0:
        raise SchemaError(f"injection: ціна має бути додатною, отримано {price_kop}")
    if markup_pct <= 0:
        raise SchemaError(f"injection: націнка у відсотках має бути додатною, отримано {markup_pct}")
    return price_kop * (_PERCENT + markup_pct) // _PERCENT


def robust_center(values: Sequence[float]) -> float:
    """Нижня медіана вибірки: за парного обсягу береться менше з двох центральних значень."""
    if not values:
        raise SchemaError("injection: медіана порожньої вибірки не визначена")
    ordered = sorted(values)
    return ordered[(len(ordered) - 1) // 2]


def robust_dispersion(values: Sequence[float]) -> float:
    """Медіана абсолютних відхилень (MAD) навколо нижньої медіани вибірки."""
    center = robust_center(values)
    return robust_center([abs(value - center) for value in values])


def modified_z_score(value: float, center: float, dispersion: float) -> float | None:
    """Модифікований z-показник 0,6745·(x − med)/MAD; нульовий MAD лишає його невизначеним."""
    if dispersion <= 0.0:
        return None
    return MAD_SCALE * (value - center) / dispersion


def detectable_dispersion(markup_pct: int) -> float:
    """Найбільший MAD логарифма ціни, за якого націнка markup_pct ще дає |z_MAD| > 3."""
    return MAD_SCALE * _log_shift(markup_pct) / Z_MAD_LIMIT


def _log_shift(markup_pct: int) -> float:
    """Зсув логарифма ціни від націнки markup_pct відсотків."""
    return math.log(1.0 + markup_pct / _PERCENT)


@dataclass(slots=True, frozen=True)
class _Stratum:
    """Синтетичні випадки одного порога драбини: прогін по стратах дає і розбивку, і загальне число."""

    threshold_kop: int
    n_cases: int
    frame: pl.DataFrame


class _Carrier:
    """Копія silver, у яку вводяться синтетичні рядки; тримає базові числа обох індикаторів."""

    def __init__(
        self,
        frame: pl.DataFrame,
        work_dir: Path,
        resolver: ThresholdResolver,
        sql_path: Path,
        placeholders: Sequence[PlaceholderRule],
    ) -> None:
        self._frame = frame.select(_CARRIER_COLUMNS)
        self._dir = work_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._resolver = resolver
        self._sql_path = sql_path
        self._placeholders = tuple(placeholders)
        self._keys = set(self._frame.select(_GROUP_KEY).iter_rows())
        self._window = _injection_window(resolver, *_date_span(self._frame))

        base_path = self._materialise(self._frame, "carrier.parquet")
        self._base_groups = compute_splitting(
            base_path, resolver, sql_path, self._placeholders
        ).report.groups_crossing_threshold
        self._base_in_band = compute_bunching(base_path, resolver).report.in_band_1pct_rows

    @property
    def rows(self) -> int:
        """Скільки рядків шару становлять носій."""
        return self._frame.height

    @property
    def window(self) -> tuple[date, date]:
        """Однорідне вікно режиму порогів, у якому розігруються дати синтетичних випадків."""
        return self._window

    def splitting_detected(self, injected: pl.DataFrame) -> int:
        """Скільки введених серій індикатор дроблення зарахував як такі, що перетнули поріг."""
        path = self._merge(injected, "splitting.parquet")
        report = compute_splitting(path, self._resolver, self._sql_path, self._placeholders).report
        return report.groups_crossing_threshold - self._base_groups

    def shift_detected(self, injected: pl.DataFrame) -> int:
        """Скільки введених сум індикатор скупчення зарахував у смугу 1 % під порогом."""
        path = self._merge(injected, "shift.parquet")
        return compute_bunching(path, self._resolver).report.in_band_1pct_rows - self._base_in_band

    def _merge(self, injected: pl.DataFrame, name: str) -> Path:
        """Матеріалізує носій разом з ін'єкцією, попередньо переконавшись у диз'юнктності ключів."""
        rows = injected.select(_CARRIER_COLUMNS)
        collisions = self._keys & set(rows.select(_GROUP_KEY).iter_rows())
        # Дельта агрегату дорівнює кількості виявлених випадків лише за диз'юнктних груп
        if collisions:
            raise SchemaError(f"injection: ключ синтетичної групи збігся з носієм - {sorted(collisions)[0]}")
        return self._materialise(pl.concat([self._frame, rows]), name)

    def _materialise(self, frame: pl.DataFrame, name: str) -> Path:
        """Записує кадр у робочий Parquet: DuckDB-крок індикатора читає саме файл, а не кадр у пам'яті."""
        path = self._dir / name
        frame.write_parquet(path)
        return path


def compute_injection(
    silver_path: Path,
    items_path: Path,
    resolver: ThresholdResolver,
    sql_path: Path,
    placeholders: Sequence[PlaceholderRule],
    *,
    carrier_rows: int = CARRIER_ROWS,
    cases_per_level: int = CASES_PER_LEVEL,
    seeds: Sequence[int] = SEEDS,
) -> InjectionArtifact:
    """Вводить три патерни керованої інтенсивності в копію silver і міряє повноту виявлення кожного."""
    pool = _price_pool(items_path)
    frame = _carrier_rows(silver_path, carrier_rows)
    with TemporaryDirectory() as tmp_dir:
        carrier = _Carrier(frame, Path(tmp_dir), resolver, sql_path, placeholders)
        curves = (
            _splitting_curve(carrier, resolver, cases_per_level, seeds),
            _shift_curve(carrier, resolver, cases_per_level, seeds),
            _price_curve(pool, cases_per_level, seeds),
        )
        window = carrier.window
        rows = carrier.rows
    return InjectionArtifact(
        carrier_source=str(silver_path),
        carrier_rows=rows,
        window=window,
        cases_per_level=cases_per_level,
        seeds=tuple(seeds),
        pool=pool,
        curves=curves,
    )


def _splitting_curve(carrier: _Carrier, resolver: ThresholdResolver, cases: int, seeds: Sequence[int]) -> PatternCurve:
    """Крива повноти індикатора дроблення за кількістю частин, на які поділено один договір."""
    points = tuple(_splitting_point(carrier, resolver, n_parts, cases, seeds) for n_parts in SPLIT_PARTS)
    return PatternCurve(
        pattern="splitting",
        intensity_unit="кількість частин серії",
        detector="groups_crossing_threshold (compute_splitting)",
        note=_SPLITTING_NOTE,
        points=points,
    )


def _splitting_point(
    carrier: _Carrier, resolver: ThresholdResolver, n_parts: int, cases: int, seeds: Sequence[int]
) -> RecallPoint:
    """Одна точка кривої дроблення: прогін іде окремо по кожному порогу, бо агрегат адитивний по групах."""
    detected_by_seed: list[int] = []
    cases_by_threshold: dict[int, int] = {}
    hits_by_threshold: dict[int, int] = {}
    for seed in seeds:
        found = 0
        for stratum in _split_strata(np.random.default_rng(seed), resolver, carrier.window, n_parts, cases):
            hits = carrier.splitting_detected(stratum.frame)
            found += hits
            cases_by_threshold[stratum.threshold_kop] = (
                cases_by_threshold.get(stratum.threshold_kop, 0) + stratum.n_cases
            )
            hits_by_threshold[stratum.threshold_kop] = hits_by_threshold.get(stratum.threshold_kop, 0) + hits
        detected_by_seed.append(found)
    return RecallPoint(
        intensity=float(n_parts),
        n_cases=cases,
        detected_by_seed=tuple(detected_by_seed),
        by_threshold=tuple(
            ThresholdRecall(threshold_kop=threshold, n_cases=count, detected=hits_by_threshold[threshold])
            for threshold, count in sorted(cases_by_threshold.items())
        ),
    )


def _shift_curve(carrier: _Carrier, resolver: ThresholdResolver, cases: int, seeds: Sequence[int]) -> PatternCurve:
    """Крива повноти індикатора скупчення за глибиною зсуву суми під поріг."""
    points = tuple(
        RecallPoint(
            intensity=delta_bp / _PERCENT,
            n_cases=cases,
            detected_by_seed=tuple(
                carrier.shift_detected(
                    _shift_frame(np.random.default_rng(seed), resolver, carrier.window, delta_bp, cases)
                )
                for seed in seeds
            ),
        )
        for delta_bp in SHIFT_DELTAS_BP
    )
    return PatternCurve(
        pattern="threshold_shift",
        intensity_unit="зсув під поріг, %",
        detector="in_band_1pct_rows (compute_bunching)",
        note=_SHIFT_NOTE,
        points=points,
    )


def _price_curve(pool: PricePool, cases: int, seeds: Sequence[int]) -> PatternCurve:
    """Крива повноти MAD-детектора одиничної ціни за величиною завищення."""
    points = tuple(
        RecallPoint(
            intensity=float(markup_pct),
            n_cases=cases,
            detected_by_seed=tuple(
                _price_detected(pool.groups, np.random.default_rng(seed), markup_pct, cases) for seed in seeds
            ),
        )
        for markup_pct in PRICE_MARKUPS_PCT
    )
    return PatternCurve(
        pattern="price_markup",
        intensity_unit="завищення ціни, %",
        detector=f"|z_MAD| > {Z_MAD_LIMIT:g} на логарифмі одиничної ціни в межах cpv5",
        note=_PRICE_NOTE,
        points=points,
    )


def _carrier_rows(silver_path: Path, rows: int, columns: Sequence[str] = _CARRIER_COLUMNS) -> pl.DataFrame:
    """Систематична вибірка кожного k-го рядка шару: детермінована й рівномірна за порядком файлу.

    Склад колонок на позиції рядків не впливає, тож ширший набір дає той самий носій.
    """
    if rows <= 0:
        raise SchemaError(f"injection: обсяг носія має бути додатним, отримано {rows}")
    scan = _scan(silver_path, columns, _SILVER_SOURCE)
    total = int(scan.select(pl.len()).collect().item())
    return scan.gather_every(max(1, total // rows)).head(rows).collect()


def _date_span(frame: pl.DataFrame) -> tuple[date, date]:
    """Крайні дати режиму серед рядків носія; шар без жодної дати непридатний як носій."""
    column = frame.get_column("regime_date").drop_nulls()
    if column.is_empty():
        raise SchemaError(f"{_SILVER_SOURCE}: у носії немає жодної визначеної regime_date")
    first, last = column.min(), column.max()
    if not isinstance(first, date) or not isinstance(last, date):
        raise SchemaError(f"{_SILVER_SOURCE}: regime_date носія не є датою")
    return first, last


def _injection_window(resolver: ThresholdResolver, first: date, last: date) -> tuple[date, date]:
    """Найпізніший однорідний режим порогів, покритий даними; межі беруться з довідника, а не з коду.

    Серія, що перетинає межу режиму, виключається індикатором як regime_split, а вікно відкладеного
    розкриття взагалі не має порогів за законом. Тому синтетичні випадки розігруються лише всередині
    одного режиму, і його межі визначає resolver, а не константи в коді.
    """
    boundaries = resolver.regime_boundaries()
    start = max([day for day in boundaries if day <= last], default=first)
    start = max(start, first)
    end = min([day - timedelta(days=1) for day in boundaries if day > last], default=last)
    end = min(end, last)
    if start > end:
        raise SchemaError(f"injection: однорідне вікно режиму порожнє ({start} > {end})")
    if resolver.floor_disclosure(start) == _DEFERRED:
        raise SchemaError(f"injection: режим з {start} має disclosure = deferred, порогів у ньому немає за законом")
    return start, end


def _split_strata(
    rng: np.random.Generator, resolver: ThresholdResolver, window: tuple[date, date], n_parts: int, cases: int
) -> tuple[_Stratum, ...]:
    """Випадки патерну дроблення, розкладені за порогом поділеного договору.

    Розкладка потрібна не для краси звіту: повнота індикатора визначається тим, скільки порогів лежить
    між окремою частиною і сумою вікна, тому зведене число рівня без неї описує розподіл розіграшу, а
    не чутливість індикатора.
    """
    ladders: dict[date, dict[str, tuple[int, ...]]] = {}
    limit = (window[1] - window[0]).days
    rows: dict[int, list[dict[str, Any]]] = {}
    counts: dict[int, int] = {}
    for index in range(cases):
        gaps = [int(rng.integers(1, MAX_GAP_DAYS + 1)) for _ in range(n_parts - 1)]
        span = sum(gaps)
        if span > limit:
            raise SchemaError(
                f"injection: вікно режиму {window[0]}..{window[1]} коротше за серію з {n_parts} частин ({span} днів)"
            )
        day = window[0] + timedelta(days=int(rng.integers(0, limit - span + 1)))
        overshoot = int(rng.integers(*OVERSHOOT_PCT))
        category, threshold = _pick_split_threshold(rng, resolver, day, ladders, overshoot=overshoot, n_parts=n_parts)
        counts[threshold] = counts.get(threshold, 0) + 1
        stratum = rows.setdefault(threshold, [])
        for order, value in enumerate(split_amount(threshold * overshoot // _PERCENT, n_parts)):
            stratum.append(_injected_row(index, order, day, category, value))
            day += timedelta(days=gaps[order]) if order < len(gaps) else timedelta()
    return tuple(
        _Stratum(threshold_kop=threshold, n_cases=counts[threshold], frame=pl.DataFrame(items, schema=_CARRIER_SCHEMA))
        for threshold, items in sorted(rows.items())
    )


def _shift_frame(
    rng: np.random.Generator, resolver: ThresholdResolver, window: tuple[date, date], delta_bp: int, cases: int
) -> pl.DataFrame:
    """Рядки патерну зсуву: одна процедура на delta_bp базисних пунктів нижча за чинний поріг."""
    ladders: dict[date, dict[str, tuple[int, ...]]] = {}
    limit = (window[1] - window[0]).days
    rows: list[dict[str, Any]] = []
    for index in range(cases):
        day = window[0] + timedelta(days=int(rng.integers(0, limit + 1)))
        category, threshold = _pick_shift_threshold(rng, resolver, day, ladders, delta_bp=delta_bp)
        rows.append(_injected_row(index, 0, day, category, shifted_amount(threshold, delta_bp)))
    return pl.DataFrame(rows, schema=_CARRIER_SCHEMA)


def _pick_split_threshold(
    rng: np.random.Generator,
    resolver: ThresholdResolver,
    day: date,
    cache: dict[date, dict[str, tuple[int, ...]]],
    *,
    overshoot: int,
    n_parts: int,
) -> tuple[str, int]:
    """Пара (категорія, поріг), за якої кожна частина серії лишається у смузі обов'язкового розкриття."""
    candidates = [
        (category, threshold)
        for category, ladder in _cached_ladders(resolver, day, cache).items()
        for threshold in ladder
        if _is_mandatory(resolver, day, category, split_amount(threshold * overshoot // _PERCENT, n_parts)[0])
    ]
    return _draw(rng, candidates, f"injection: на {day} немає порога, за якого {n_parts} частин лишаються mandatory")


def _pick_shift_threshold(
    rng: np.random.Generator,
    resolver: ThresholdResolver,
    day: date,
    cache: dict[date, dict[str, tuple[int, ...]]],
    *,
    delta_bp: int,
) -> tuple[str, int]:
    """Пара (категорія, поріг), за якої зсунута сума лишається у смузі обов'язкового розкриття."""
    candidates = [
        (category, threshold)
        for category, ladder in _cached_ladders(resolver, day, cache).items()
        for threshold in ladder
        if _is_mandatory(resolver, day, category, shifted_amount(threshold, delta_bp))
    ]
    return _draw(rng, candidates, f"injection: на {day} немає порога, під яким сума лишається mandatory")


def _draw(rng: np.random.Generator, candidates: Sequence[tuple[str, int]], message: str) -> tuple[str, int]:
    """Рівномірний розіграш серед придатних пар; порожній набір - помилка даних, а не мовчазний пропуск."""
    if not candidates:
        raise SchemaError(message)
    return candidates[int(rng.integers(0, len(candidates)))]


def _is_mandatory(resolver: ThresholdResolver, day: date, category: str, amount_kop: int) -> bool:
    """Смуга, у яку падає сума, розкривається обов'язково - отже, така процедура є в даних."""
    return resolver.band_disclosure(day, category, amount_kop) == _MANDATORY


def _cached_ladders(
    resolver: ThresholdResolver, day: date, cache: dict[date, dict[str, tuple[int, ...]]]
) -> dict[str, tuple[int, ...]]:
    """Драбини категорій на дату; кешуються, бо дати в розіграші повторюються."""
    ladders = cache.get(day)
    if ladders is None:
        ladders = _category_ladders(resolver, day)
        cache[day] = ladders
    if not ladders:
        raise SchemaError(f"injection: на {day} жодна категорія не має досяжного порога")
    return ladders


def _category_ladders(resolver: ThresholdResolver, day: date) -> dict[str, tuple[int, ...]]:
    """Досяжні на дату пороги кожної розв'язної категорії; нульова смуга-підлога порогом не є."""
    ladders: dict[str, tuple[int, ...]] = {}
    for category in sorted(RESOLVABLE_CATEGORIES):
        reachable = {
            band.amount_kop
            for amount in (0, *resolver.salient_thresholds(day))
            if (band := resolver.resolve(day, category, amount)) is not None and band.amount_kop > 0
        }
        if reachable:
            ladders[category] = tuple(sorted(reachable))
    return ladders


def _injected_row(index: int, order: int, day: date, category: str, value_kop: int) -> dict[str, Any]:
    """Синтетичний рядок silver: колонки збагачення лишаються порожніми, як у більшості сукупності."""
    return {
        "id": f"inj-{index:06d}-{order:02d}",
        "buyer_id": f"{_BUYER_PREFIX}{index:07d}",
        "supplier_id": f"{_SUPPLIER_PREFIX}{index:07d}",
        "cpv5": _INJECTED_CPV5,
        "cpv2": _INJECTED_CPV2,
        "currency": _UAH,
        "regime_date": day,
        "category": category,
        "tender_value_kop": value_kop,
        "year": day.year,
        "value_source": None,
        "n_lots": None,
        "value_vat_included": None,
        "threshold_ambiguous": False,
    }


def _price_pool(items_path: Path) -> PricePool:
    """Групи cpv5 з достатньою кількістю одиничних цін і ненульовим розкидом логарифма."""
    frame = _scan(items_path, _ITEM_COLUMNS, _ITEMS_SOURCE).collect()
    priced = frame.filter(
        pl.col("classification_id").is_not_null()
        & pl.col("unit_value_amount_kop").is_not_null()
        & (pl.col("unit_value_amount_kop") > 0)
        # Кількість тут лише фільтр області обчислення: ціна за одиницю вже прийшла з unit.value.amount
        & (pl.col("quantity").cast(pl.Float64, strict=False) > 0)
    ).with_columns(pl.col("classification_id").str.slice(0, _CPV5_LENGTH).alias("cpv5"))

    grouped = priced.group_by("cpv5").agg(pl.col("unit_value_amount_kop").sort().alias("prices")).sort("cpv5")
    groups: list[PriceGroup] = []
    zero_dispersion = 0
    for row in grouped.iter_rows(named=True):
        prices = [int(value) for value in row["prices"]]
        if len(prices) < MIN_GROUP_ITEMS:
            continue
        logs = tuple(math.log(value) for value in prices)
        dispersion = robust_dispersion(logs)
        # Нульовий MAD робить модифікований z-показник невизначеним, тому група не може бути носієм ін'єкції
        if dispersion <= 0.0:
            zero_dispersion += 1
            continue
        groups.append(
            PriceGroup(
                cpv5=str(row["cpv5"]), log_prices=logs, median_kop=prices[(len(prices) - 1) // 2], dispersion=dispersion
            )
        )

    if not groups:
        raise SchemaError(
            f"{_ITEMS_SOURCE}: жодна група cpv5 не має {MIN_GROUP_ITEMS}+ одиничних цін із ненульовим розкидом"
        )
    return PricePool(
        groups=tuple(groups),
        items_total=frame.height,
        items_with_unit_price=priced.height,
        groups_total=grouped.height,
        groups_zero_dispersion=zero_dispersion,
    )


def _price_detected(groups: Sequence[PriceGroup], rng: np.random.Generator, markup_pct: int, cases: int) -> int:
    """Скільки завищених на markup_pct цін MAD-детектор бачить як аномалію.

    Кожен випадок оцінюється проти своєї групи, забрудненої лише ним самим. Заливати всі випадки
    рівня в пул одночасно не можна: група, витягнута m разів, дістала б m тотожних копій тієї самої
    аномалії, вони перетягнули б медіану на себе й замаскували б одна одну - вимірювалася б стійкість
    MAD до масової однакової підміни, а не повнота виявлення поодинокої аномалії.
    """
    detected = 0
    for _ in range(cases):
        group = groups[int(rng.integers(0, len(groups)))]
        value = math.log(marked_up_amount(group.median_kop, markup_pct))
        contaminated = [*group.log_prices, value]
        score = modified_z_score(value, robust_center(contaminated), robust_dispersion(contaminated))
        detected += int(score is not None and abs(score) > Z_MAD_LIMIT)
    return detected
