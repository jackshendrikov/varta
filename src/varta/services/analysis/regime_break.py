from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from math import log, sqrt
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import RegimeBreakError, SchemaError
from varta.domain.indicators.bunching import (
    CONTROL_VALUES_KOP,
    Z_95,
    DensityCell,
    band_bounds,
    is_above_band,
    is_below_band,
)
from varta.domain.thresholds import ThresholdResolver

_SILVER_SOURCE: Final = "silver/tenders.parquet"
_SILVER_COLUMNS: Final = ("regime_date", "tender_value_kop", "currency", "category")

_UAH: Final = "UAH"
_MANDATORY: Final = "mandatory"
_DEFERRED: Final = "deferred"

# Поріг 100 тис. чинний саме для цих категорій (постанова № 1178, п. 10); у works і current_repair
# власні пороги, тому їхні рядки в сукупність розриву не входять.
_ANCHOR_CATEGORIES: Final[tuple[str, ...]] = ("goods", "services")


@dataclass(slots=True, frozen=True)
class Period:
    """Іменований діапазон дат публікації, у межах якого рахується щільність смуг."""

    name: str
    start: date
    end: date


ANCHOR_KOP: Final = 10_000_000
REFORM_DATE: Final = date(2022, 10, 19)

# Контрольні якорі: 75 і 300 тис. беруться з доменного набору негативного контролю, 125 і 150 тис.
# потрібні саме тут - вони оточують справжній якір зблизька, лишаючись у смузі від 50 тис.
_EXTRA_CONTROL_KOP: Final[tuple[int, ...]] = (12_500_000, 15_000_000)
PLACEBO_ANCHORS_KOP: Final[tuple[int, ...]] = tuple(
    sorted({value for value in CONTROL_VALUES_KOP if 7_500_000 <= value <= 30_000_000} | set(_EXTRA_CONTROL_KOP))
)

BEFORE_PRIMARY: Final = Period("before_primary", date(2022, 1, 1), date(2022, 2, 27))
BEFORE_ROBUST: Final = Period("before_robust", date(2022, 1, 1), date(2022, 2, 23))
IMPACT_PERIODS: Final[tuple[Period, ...]] = (
    Period("impact_2023", date(2023, 1, 1), date(2023, 2, 27)),
    Period("impact_2024", date(2024, 1, 1), date(2024, 2, 27)),
    Period("impact_2025", date(2025, 1, 1), date(2025, 2, 27)),
)
_ANALYSIS_PERIODS: Final[tuple[Period, ...]] = (BEFORE_PRIMARY, BEFORE_ROBUST, *IMPACT_PERIODS)


class ContrastKind(StrEnum):
    """Вид пари періодів: справжня або одне з двох плацебо."""

    PRIMARY = "primary"
    PLACEBO_ANCHOR = "placebo_anchor"
    PLACEBO_DATE = "placebo_date"


_NOTES: Final[dict[str, str]] = {
    "design": (
        "Порога 100 тис. грн не існувало до 19.10.2022 (постанова № 1178, п. 10). Дата задана ззовні, "
        "відома точно й не обиралася дослідником, тому порівняння щільності смуг [0,9T, T) і [T, 1,1T) "
        "до неї та після неї - природний експеримент, а не поперечний негативний контроль."
    ),
    "anchor": (
        "Якір 100 тис. грн фіксований. Поріг 50 тис. з аналізу розриву виключено: 19.10.2022 на ньому "
        "змінилися одночасно вимога до процедури і правило оприлюднення (звіт до 50 тис. став "
        "добровільним), тому розділити ефекти неможливо. Це обмеження методу, а не пропуск."
    ),
    "disclosure_guard": (
        "Обидва порівнювані періоди мають бути в режимі disclosure = mandatory на всій смузі якоря, "
        "інакше обчислення відхиляється винятком RegimeBreakError. Вікно 28.02-18.10.2022 виключене "
        "повністю: звіти про прямі договори відкладено законом, тому сукупність там неповна."
    ),
    "seasonality": (
        "Період «до» - січень-лютий, тому періодами «після» взято ті самі календарні місяці 2023, 2024 "
        "і 2025 років, обрізані до 27 лютого включно - як і період «до». Порівняння з повним роком "
        "некоректне через сезонність бюджетного циклу."
    ),
    "before_robust": (
        "Клітинка before_robust - той самий період «до», обрізаний по 23.02.2022: тиждень вторгнення "
        "виключено. Це перевірка стійкості базового рівня, а не окремий контраст."
    ),
    "placebo": (
        "Плацебо-якорі не є сумами з незмінним регулюванням: постанова № 1178 від 19.10.2022 одночасно "
        "перебудувала всю смугу від 50 тис. для goods/services (раніше суцільно simplified, тепер report "
        "50-100 тис. і open_tender від 100 тис.), тому кожен якір цієї смуги отримав власну зміну "
        "процедурного обов'язку в ту саму дату. Якорі контролюють інше: чи демонструє довільне кругле "
        "число, що не є вивченим порогом 100 тис., порівнянний за величиною зсув щільності. Значущий зсув "
        "на такому якорі не доводить відсутність регуляторного впливу на нього самого - лише те, що якір "
        "не є предметом дослідження. Друге плацебо - довільна дата: пара 2024 ↔ 2025 на справжньому "
        "якорі, обидва періоди після реформи, тому різниця має накривати нуль."
    ),
    "placebo_independence": (
        "Смуги якорів 125 і 150 тис. грн перекриваються на ділянці [135 000; 137 500): рядок із цього "
        "діапазону підпадає одночасно під верхню смугу першого якоря і нижню другого. Ці два "
        "плацебо-контрасти тому не є статистично незалежними перевірками; лічильник placebo_significant "
        "не слід читати як кількість незалежних негативних контролів."
    ),
    "verdict": (
        "natural_experiment_supported - попередньо зафіксоване правило: сигнал є на всіх справжніх парах "
        "і жоден плацебо-інтервал не минає нуля. Правило чутливе до обсягу смуги: за великого n "
        "статистичної значущості досягає й дрібний дрейф скупчення до круглих сум, тому критерій «нуль "
        "поза інтервалом» на таких обсягах відрізняє наявність ефекту від його величини погано. Поле "
        "лишається таким, як зафіксоване, і не перевизначається за результатом прогону."
    ),
    "magnitude": (
        "natural_experiment_supported_magnitude - правило, додане після прогону і позначене як додане: "
        "нижня межа інтервалу найслабшої справжньої пари (primary_contrast_floor) має перевищувати "
        "найбільшу за модулем межу інтервалу серед плацебо, що статистично значущі й спрямовані в бік "
        "справжнього ефекту (placebo_contrast_ceiling). Незначущі плацебо в стелю не входять: широкий "
        "інтервал за малого n означає брак потужності, а не ефект; значущі плацебо протилежного знаку - "
        "теж, бо зменшення щільності на контролі ефекту на справжньому порозі не пояснює. Якщо таких "
        "плацебо немає, правило зводиться до попередньо зафіксованого. placebo_magnitude_ratio - "
        "відношення цих двох величин, узятих за межами інтервалів, а не за точковими оцінками. "
        "contrast_drift_corrected - найслабший справжній контраст мінус найбільший контраст плацебо з "
        "тієї самої підмножини: оцінка ефекту на справжньому порозі, очищена від дрейфу до круглих сум. "
        "Обмеження, що зберігається й після фільтра за напрямом: перетин межі значущості лишається "
        "різким перемиканням стелі - властивість будь-якого порогового правила на статистичній "
        "значущості, а не дефект цього конкретного фільтра."
    ),
    "round_number_drift": (
        "Значущий плацебо-контраст на якорі, що сам є круглим числом, має щонайменше три пояснення, не "
        "розрізнювані цими даними: (1) генеральне округлення сум до круглих значень; (2) поведінковий "
        "ліміт замовника, не пов'язаний із конкретною нормою; (3) власна зміна процедурного обов'язку "
        "якоря тією самою постановою № 1178 (розділ «placebo» вище) - наприклад, перехід із simplified у "
        "режим report. Дані, які відрізнили б ці пояснення, у сукупності відсутні."
    ),
    "population": (
        "Сукупність фіксована для всіх якорів: гривневі процедури категорій goods і services. Категорія "
        "works має власний поріг і в сукупність не входить. Категорію current_repair (поріг 200 тис., "
        "не 100 тис.) шар silver окремо не присвоює - її процедури осідають у services, тому дрібна їх "
        "домішка потрапляє у смуги якоря. Напрям зміщення консервативний: домішка розмиває скупчення, "
        "а не створює його. Це обмеження методу."
    ),
    "power": (
        "Період «до» - вісім тижнів, тому ширина інтервалів визначається саме ним. n_below і n_above "
        "клітинки before_primary - єдиний надійний показник потужності порівняння; висновок про "
        "відсутність ефекту при вузькому n від висновку про його наявність не відрізняється."
    ),
}


@dataclass(slots=True)
class _Tally:
    """Накопичувач однієї клітинки; мутабельний, бо заповнюється в одному проході по рядках."""

    n_total: int = 0
    n_below: int = 0
    n_above: int = 0


@dataclass(slots=True, frozen=True)
class _PairSpec:
    """Пара періодів, що порівнюються на одному якорі."""

    kind: ContrastKind
    anchor_kop: int
    before: Period
    after: Period


@dataclass(slots=True, frozen=True)
class PeriodDensity:
    """Щільність смуг одного якоря в одному періоді разом із режимом розкриття."""

    period: Period
    anchor_kop: int
    disclosure: str
    cell: DensityCell

    def as_dict(self) -> dict[str, Any]:
        """Клітинка у форматі метрик."""
        interval = self.cell.confidence_interval
        return {
            "period": self.period.name,
            "start": self.period.start.isoformat(),
            "end": self.period.end.isoformat(),
            "anchor_kop": self.anchor_kop,
            "disclosure": self.disclosure,
            "n_total": self.cell.n_total,
            "n_below": self.cell.n_below,
            "n_above": self.cell.n_above,
            "density_ratio": self.cell.density_ratio,
            "ci_low": interval[0] if interval is not None else None,
            "ci_high": interval[1] if interval is not None else None,
        }


@dataclass(slots=True, frozen=True)
class Contrast:
    """Різниця логарифмів щільностей між двома періодами на одному якорі."""

    kind: ContrastKind
    anchor_kop: int
    before: PeriodDensity
    after: PeriodDensity

    @property
    def value(self) -> float | None:
        """ln(відношення після) - ln(відношення до); порожня смуга робить різницю невизначеною."""
        before, after = self.before.cell.density_ratio, self.after.cell.density_ratio
        if before is None or after is None:
            return None
        return log(after) - log(before)

    @property
    def standard_error(self) -> float | None:
        """Об'єднана похибка різниці: періоди незалежні, тому дисперсії додаються."""
        before, after = self.before.cell.se_ln, self.after.cell.se_ln
        if before is None or after is None:
            return None
        return sqrt(before**2 + after**2)

    @property
    def confidence_interval(self) -> tuple[float, float] | None:
        """95 % інтервал різниці логарифмів."""
        value, error = self.value, self.standard_error
        if value is None or error is None:
            return None
        return value - Z_95 * error, value + Z_95 * error

    @property
    def is_significant(self) -> bool:
        """Інтервал не накриває нуль - різниця відмінна від нуля в будь-який бік."""
        interval = self.confidence_interval
        return interval is not None and (interval[0] > 0 or interval[1] < 0)

    @property
    def is_signal(self) -> bool:
        """Сигнал - додатна різниця, чий інтервал не накриває нуль."""
        interval = self.confidence_interval
        return interval is not None and interval[0] > 0

    def as_dict(self) -> dict[str, Any]:
        """Пара у форматі метрик: щільність до, після, різниця, інтервал і режими розкриття."""
        interval = self.confidence_interval
        return {
            "kind": str(self.kind),
            "anchor_kop": self.anchor_kop,
            "period_before": self.before.period.name,
            "period_after": self.after.period.name,
            "disclosure_before": self.before.disclosure,
            "disclosure_after": self.after.disclosure,
            "density_ratio_before": self.before.cell.density_ratio,
            "density_ratio_after": self.after.cell.density_ratio,
            "n_below_before": self.before.cell.n_below,
            "n_above_before": self.before.cell.n_above,
            "n_below_after": self.after.cell.n_below,
            "n_above_after": self.after.cell.n_above,
            "contrast": self.value,
            "standard_error": self.standard_error,
            "ci_low": interval[0] if interval is not None else None,
            "ci_high": interval[1] if interval is not None else None,
            "is_signal": self.is_signal,
            "is_significant": self.is_significant,
        }


@dataclass(slots=True, frozen=True)
class RegimeBreakArtifact:
    """Результат аналізу розриву: клітинки щільності, контрасти пар і присуд."""

    input_rows: int
    retained_rows: int
    densities: tuple[PeriodDensity, ...]
    contrasts: tuple[Contrast, ...]

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI."""
        return {
            "anchor_kop": ANCHOR_KOP,
            "reform_date": REFORM_DATE.isoformat(),
            "placebo_anchors_kop": list(PLACEBO_ANCHORS_KOP),
            "categories": list(_ANCHOR_CATEGORIES),
            "input_rows": self.input_rows,
            "retained_rows": self.retained_rows,
            "density": [item.as_dict() for item in self.densities],
            "contrasts": [item.as_dict() for item in self.contrasts],
            "verdict": self.verdict,
            "notes": _NOTES,
        }

    @property
    def verdict(self) -> dict[str, Any]:
        """Присуд за двома правилами: попередньо зафіксованим (natural_experiment_supported) і доданим
        після прогону (natural_experiment_supported_magnitude).

        Перше вимагає відсутності будь-яких значущих плацебо - критерій наявності ефекту, чутливий до
        обсягу смуги. Друге порівнює величину: нижня межа інтервалу найслабшої справжньої пари має
        перевищувати найбільшу за модулем межу інтервалу серед значущих плацебо. Друге позначене окремо
        саме тому, що зафіксоване вже після того, як результат першого був відомий.
        """
        primary = [item for item in self.contrasts if item.kind == ContrastKind.PRIMARY]
        placebo = [item for item in self.contrasts if item.kind != ContrastKind.PRIMARY]

        # Стелю й поправку на дрейф задає одна й та сама підмножина: плацебо статистично значущі й
        # спрямовані в бік справжнього ефекту. Незначущий плацебо з малим n має широкий інтервал через
        # брак потужності, а не через ефект; значущий плацебо протилежного знаку ефекту на справжньому
        # порозі не пояснює - його ловить попередньо зафіксоване правило через placebo_significant.
        drifting_placebo = [
            item for item in placebo if item.is_significant and item.value is not None and item.value > 0
        ]
        primary_floor = _min_ci_low(primary)
        placebo_ceiling = _max_ci_abs(drifting_placebo)
        magnitude_ratio = (
            primary_floor / placebo_ceiling
            if primary_floor is not None and placebo_ceiling not in (None, 0.0)
            else None
        )
        drift_corrected = _drift_corrected_contrast(primary, drifting_placebo)
        return {
            "primary_pairs": len(primary),
            "primary_signals": sum(item.is_signal for item in primary),
            "placebo_pairs": len(placebo),
            "placebo_significant": sum(item.is_significant for item in placebo),
            "natural_experiment_supported": bool(primary)
            and all(item.is_signal for item in primary)
            and not any(item.is_significant for item in placebo),
            "primary_contrast_floor": primary_floor,
            "placebo_contrast_ceiling": placebo_ceiling,
            "placebo_magnitude_ratio": magnitude_ratio,
            "contrast_drift_corrected": drift_corrected,
            "natural_experiment_supported_magnitude": bool(primary)
            and all(item.is_signal for item in primary)
            and (placebo_ceiling is None or (magnitude_ratio is not None and magnitude_ratio > 1.0)),
        }


def guard_period(resolver: ThresholdResolver, period: Period, anchor_kop: int) -> str:
    """Режим розкриття смуг якоря в періоді; відмовляє, щойно він десь відрізняється від mandatory.

    Перевіряються краї діапазону дат і кожна дата зміни режиму строго всередині нього. На кожній такій
    даті беруться обидві категорії якоря і кожна сума, на якій режим розкриття може змінитися: краї
    смуг [0,9T, T) і [T, 1,1T), сам поріг і кожен чинний на дату поріг усередині цих смуг. Режим
    сталий між сусідніми порогами й між сусідніми межами довідника, тому цей перелік вичерпний.
    """
    low, high = band_bounds(anchor_kop)
    inner = tuple(day for day in resolver.regime_boundaries() if period.start < day < period.end)
    for day in (period.start, period.end, *inner):
        # Вікно 28.02-18.10.2022 виключене з усіх часових порівнянь: звіти про прямі договори
        # відкладено законом, тому сукупність періоду неповна незалежно від смуги якоря.
        if resolver.floor_disclosure(day) == _DEFERRED:
            raise RegimeBreakError(
                f"regime_break: період {period.name} захоплює {day}, коли розкриття відкладене (deferred)"
            )
        amounts = sorted(
            {low, anchor_kop, high} | {value for value in resolver.salient_thresholds(day) if low <= value <= high}
        )
        for category in _ANCHOR_CATEGORIES:
            for amount in amounts:
                disclosure = resolver.band_disclosure(day, category, amount)
                if disclosure != _MANDATORY:
                    raise RegimeBreakError(
                        f"regime_break: смуга {amount} копійок ({category}) на {day} має режим розкриття "
                        f"{disclosure}, а не {_MANDATORY} - період {period.name} рахувати не можна"
                    )
    return _MANDATORY


def compute_regime_break(silver_path: Path, resolver: ThresholdResolver) -> RegimeBreakArtifact:
    """Розрив у регулюванні на порозі 100 тис.: щільності смуг до й після 19.10.2022 з двома плацебо."""
    frame = _scan(silver_path).collect()
    retained = _retained(frame)

    keys = _cell_keys()
    # Вартовий проходить першим: непридатний режим розкриття зупиняє обчислення, а не псує його результат.
    disclosures = {(period.name, anchor): guard_period(resolver, period, anchor) for period, anchor in keys}
    tallies = _tally(retained, keys)
    densities = tuple(
        PeriodDensity(
            period=period,
            anchor_kop=anchor,
            disclosure=disclosures[(period.name, anchor)],
            cell=_cell(tallies[(period.name, anchor)], anchor),
        )
        for period, anchor in keys
    )

    index = {(item.period.name, item.anchor_kop): item for item in densities}
    contrasts = tuple(
        Contrast(
            kind=pair.kind,
            anchor_kop=pair.anchor_kop,
            before=index[(pair.before.name, pair.anchor_kop)],
            after=index[(pair.after.name, pair.anchor_kop)],
        )
        for pair in _pairs()
    )
    return RegimeBreakArtifact(
        input_rows=frame.height, retained_rows=retained.height, densities=densities, contrasts=contrasts
    )


def _scan(path: Path) -> pl.LazyFrame:
    """Відкриває silver з перевіркою наявності потрібних колонок."""
    if not path.exists():
        raise SchemaError(f"{_SILVER_SOURCE}: файл не знайдено - {path}")
    try:
        scan = pl.scan_parquet(path)
        present = set(scan.collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc
    missing = [name for name in _SILVER_COLUMNS if name not in present]
    if missing:
        raise SchemaError(f"{_SILVER_SOURCE}: бракує колонок {', '.join(missing)}")
    return scan.select(_SILVER_COLUMNS)


def _retained(frame: pl.DataFrame) -> pl.DataFrame:
    """Сукупність розриву: гривня, категорії з чинним якорем, невід'ємна сума й дата в одному з вікон аналізу.

    Вікна входять саме об'єднанням, а не сумою: before_robust вкладений у before_primary, тому рядок,
    що потрапив в обидва, лишається одним рядком сукупності.
    """
    windows = pl.any_horizontal(
        *(pl.col("regime_date").is_between(period.start, period.end) for period in _ANALYSIS_PERIODS)
    )
    return frame.filter(
        pl.col("currency") == _UAH,
        pl.col("category").is_in(_ANCHOR_CATEGORIES),
        pl.col("regime_date").is_not_null(),
        pl.col("tender_value_kop").is_not_null(),
        pl.col("tender_value_kop") >= 0,
        windows,
    ).select("regime_date", "tender_value_kop")


def _cell_keys() -> tuple[tuple[Period, int], ...]:
    """Пари період-якір, які треба порахувати: справжній якір у всіх періодах, контрольні - лише 2022 ↔ 2023."""
    real = tuple((period, ANCHOR_KOP) for period in _ANALYSIS_PERIODS)
    placebo = tuple(
        (period, anchor) for anchor in PLACEBO_ANCHORS_KOP for period in (BEFORE_PRIMARY, IMPACT_PERIODS[0])
    )
    return real + placebo


def _pairs() -> tuple[_PairSpec, ...]:
    """Порівнювані пари: три справжні (2022 ↔ 2023/2024/2025) і п'ять плацебо - чотири за якорем, одне за датою."""
    primary = tuple(_PairSpec(ContrastKind.PRIMARY, ANCHOR_KOP, BEFORE_PRIMARY, period) for period in IMPACT_PERIODS)
    by_anchor = tuple(
        _PairSpec(ContrastKind.PLACEBO_ANCHOR, anchor, BEFORE_PRIMARY, IMPACT_PERIODS[0])
        for anchor in PLACEBO_ANCHORS_KOP
    )
    by_date = (_PairSpec(ContrastKind.PLACEBO_DATE, ANCHOR_KOP, IMPACT_PERIODS[1], IMPACT_PERIODS[2]),)
    return primary + by_anchor + by_date


def _tally(frame: pl.DataFrame, keys: Sequence[tuple[Period, int]]) -> dict[tuple[str, int], _Tally]:
    """Один прохід по утриманій сукупності: кожен рядок розкладається у смуги всіх потрібних клітинок.

    Вхід уже звужений до вікон аналізу в _retained, тому додаткового відсіювання за датою тут немає.
    """
    tallies = {(period.name, anchor): _Tally() for period, anchor in keys}
    for day, value in frame.iter_rows():
        for period, anchor in keys:
            if not period.start <= day <= period.end:
                continue
            tally = tallies[(period.name, anchor)]
            tally.n_total += 1
            if is_below_band(value, anchor):
                tally.n_below += 1
            elif is_above_band(value, anchor):
                tally.n_above += 1
    return tallies


def _cell(tally: _Tally, anchor_kop: int) -> DensityCell:
    """Доменна клітинка щільності; лічильники добровільного розкриття тут нульові за побудовою сукупності."""
    return DensityCell(
        threshold_kop=anchor_kop,
        n_total=tally.n_total,
        n_below=tally.n_below,
        n_above=tally.n_above,
        n_below_voluntary=0,
        n_above_voluntary=0,
        floor_disclosures=(),
    )


def _min_ci_low(contrasts: Sequence[Contrast]) -> float | None:
    """Найнижча нижня межа інтервалу серед пар - консервативна оцінка найслабшого ефекту."""
    lows = [item.confidence_interval[0] for item in contrasts if item.confidence_interval is not None]
    return min(lows) if lows else None


def _max_ci_abs(contrasts: Sequence[Contrast]) -> float | None:
    """Найбільша за модулем межа інтервалу серед пар - консервативна стеля можливого плацебо-ефекту."""
    bounds = [
        max(abs(item.confidence_interval[0]), abs(item.confidence_interval[1]))
        for item in contrasts
        if item.confidence_interval is not None
    ]
    return max(bounds) if bounds else None


def _drift_corrected_contrast(primary: Sequence[Contrast], placebo: Sequence[Contrast]) -> float | None:
    """Найслабший справжній контраст мінус найбільший плацебо-контраст; вхід уже звужений до дрейфу в бік ефекту."""
    real = [item.value for item in primary if item.value is not None]
    drift = [item.value for item in placebo if item.value is not None]
    if not real:
        return None
    return min(real) - max(drift, default=0.0)
