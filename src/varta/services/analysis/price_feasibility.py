from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis.scope import _scan
from varta.services.analysis.verification import wilson_interval

GATE_MIN_PROCEDURES: Final = 3000

FOCUS_SEGMENT: Final = "C"
FOCUS_CPV_PREFIX: Final = "0913"

COMPARABILITY_GRADES: Final = frozenset({"dimensional", "countable", "none"})

_DIMENSIONAL: Final = "dimensional"
_COMPARABLE: Final = ("dimensional", "countable")
_GATE_BASIS: Final = "extrapolated_lower_bound"
_DIRECT_BASIS: Final = "direct_count"

_REFERENCE_COLUMNS: Final = ("unit_code", "comparability", "title_uk", "note")
_SILVER_COLUMNS: Final = ("id", "cpv5", "segment")
_ITEM_COLUMNS: Final = ("id", "unit_code", "quantity")

_SILVER_SOURCE: Final = "silver/tenders.parquet"
_ITEMS_SOURCE: Final = "позиції ярусу 1"
_REFERENCE_SOURCE: Final = "unit_comparability.csv"

_ALL_GROUP: Final = "all"
_FOCUS_GROUP: Final = "focus"
_ALL_RULE_SAMPLE: Final = "уся верифікаційна вибірка ярусу 1"
# Пряма вибірка (ING-5c) несе весь кошик CPV сегмента C, а не лише префікс 0913, - група (a) тут ширша за (b)
_ALL_RULE_BENCHMARK: Final = "увесь суцільний збір сегмента C у кошику CPV (ярус 2, ING-5c)"
_FOCUS_RULE: Final = f"segment = {FOCUS_SEGMENT} і cpv5 з префіксом {FOCUS_CPV_PREFIX}"

_SCOPE_NOTE: Final = (
    "Область обчислення - однопозиційні процедури (рівно одна позиція за `items.parquet`) з `quantity` "
    "не порожньою і більшою за нуль. Багатопозиційне зважування одиничної ціни належить ML-1 і сюди не входить, "
    "тому числа ML-0 - нижня оцінка бази цінового шару."
)

_DEGENERATE_NOTE: Final = (
    "Вироджені рядки (`quantity` = 1) виключено з `n_dimensional` і `n_countable`: одинична ціна там дорівнює "
    "всій сумі процедури й змісту не має. У `n_all` вони лишаються, тому різниця `n_all - n_countable` - "
    "саме кількість вироджених."
)

_BASE_NOTE_SAMPLE: Final = (
    "База часток - `tenders_with_items`, тобто процедури групи, для яких у вибірці ярусу 1 є хоча б одна позиція, "
    "а не вся сукупність: одинична ціна визначена лише там, де позиції зібрані. Інтервали - Вілсона, 95 %."
)

_BASE_NOTE_BENCHMARK: Final = (
    "База часток - `tenders_with_items`, тобто процедури групи, для яких у суцільному зборі ING-5c є хоча б одна "
    "позиція, а не вся сукупність клітинки: одинична ціна визначена лише там, де позиції зібрані. Інтервали - "
    "Вілсона, 95 %."
)

_COMPARABILITY_NOTE: Final = (
    "Градація порівнянності береться з `data/external/unit_comparability.csv` (ADR-022): `dimensional` - квант "
    "задає сам код, `countable` - квант задає товар, `none` - квант задає фасування або одиниця не є одиницею "
    "товару. Поріг рішення застосовується лише до `n_dimensional`."
)

_BASIS_NOTE: Final = (
    "База рішення - нижня межа 95 % інтервалу Вілсона, екстрапольована на генеральну сукупність клітинки "
    "(ADR-023). Вибірка ярусу 1 дає в клітинці «сегмент C ∩ CPV 0913» щонайбільше ~0,32 % сукупності, тому "
    "сирий рахунок вимірює спроможність вибірки, а не здійсненність цінового еталона. Сирі числа лишаються "
    "поруч як прозорість обчислення й у рішенні участі не беруть."
)

_DIRECT_BASIS_NOTE: Final = (
    "База рішення - прямий рахунок `n_dimensional` на суцільному зборі сегмента C у CPV 0913 (ING-5c), не "
    "екстраполяція. Поле `population_estimate` тут пораховане за тією самою формулою (ADR-023), але на цих же "
    "(майже повних) даних - це НЕ число ML-0: воно окремо лежить у `reports/metrics/price_feasibility.json` "
    "(план 'verification') і в `docs/journal/ML-0.md`. Поріг застосовується лише до `n_dimensional`."
)

_PROVISIONAL_NOTE: Final = (
    "Рішення попереднє: воно спирається на екстрапольовану, а не пряму оцінку. Дані сегмента C у CPV 0913 ще "
    "не зібрані (ING-5c); прямий рахунок `n_dimensional` на них замінює екстраполяцію, а не доповнює її. Якщо "
    "прямий рахунок виявиться нижчим за поріг, епік E4 скасовується попри пройдені ворота ML-0."
)

_FINAL_NOTE: Final = "Рішення остаточне: пряма вибірка сегмента C ∩ CPV 0913 (ING-5c), а не екстраполяція ML-0."


@dataclass(slots=True, frozen=True)
class UnitCodeCount:
    """Один код одиниці виміру в розподілі позицій області обчислення."""

    unit_code: str | None
    comparability: str | None
    n_items: int
    share: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "unit_code": self.unit_code,
            "comparability": self.comparability,
            "n_items": self.n_items,
            "share": self.share,
        }


@dataclass(slots=True, frozen=True)
class GroupCounts:
    """Три числа воріт і контекст до них в одній підсукупності."""

    group: str
    rule: str
    tenders_with_items: int
    single_item_tenders: int
    items_in_scope: int
    n_dimensional: int
    n_countable: int
    n_all: int
    degenerate_excluded: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "rule": self.rule,
            "tenders_with_items": self.tenders_with_items,
            "single_item_tenders": self.single_item_tenders,
            "items_in_scope": self.items_in_scope,
            "n_dimensional": self.n_dimensional,
            "n_countable": self.n_countable,
            "n_all": self.n_all,
            "degenerate_excluded": self.degenerate_excluded,
            "share_dimensional": _proportion(self.n_dimensional, self.tenders_with_items),
            "share_countable": _proportion(self.n_countable, self.tenders_with_items),
            "share_all": _proportion(self.n_all, self.tenders_with_items),
        }


@dataclass(slots=True, frozen=True)
class PopulationEstimate:
    """Екстраполяція виміряної частки групи (b) на генеральну сукупність тієї самої клітинки (ADR-023)."""

    numerator: str
    population_total: int
    observed: int
    n_max_possible: int
    share: float
    ci_low: float
    ci_high: float

    @property
    def extrapolated_point(self) -> float:
        """Точкова оцінка кількості процедур сукупності з обчислюваною одиничною ціною."""
        return self.population_total * self.share

    @property
    def extrapolated_low(self) -> float:
        """Нижня межа оцінки - саме вона порівнюється з порогом воріт."""
        return self.population_total * self.ci_low

    @property
    def extrapolated_high(self) -> float:
        return self.population_total * self.ci_high

    def as_dict(self) -> dict[str, Any]:
        return {
            "numerator": self.numerator,
            "population_total": self.population_total,
            "observed": self.observed,
            "n_max_possible": self.n_max_possible,
            "share": self.share,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "extrapolated_point": self.extrapolated_point,
            "extrapolated_low": self.extrapolated_low,
            "extrapolated_high": self.extrapolated_high,
        }


@dataclass(slots=True, frozen=True)
class GateDecision:
    """Рішення воріт епіку E4 із зазначенням числа, що дало підставу."""

    min_procedures: int
    basis: str
    observed: float
    raw_n_dimensional: int
    epic_e4_continues: bool
    holds_on_countable_only: bool
    provisional: bool
    note: str
    provisional_note: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "min_procedures": self.min_procedures,
            "basis": self.basis,
            "observed": self.observed,
            "raw_n_dimensional": self.raw_n_dimensional,
            "epic_e4_continues": self.epic_e4_continues,
            "holds_on_countable_only": self.holds_on_countable_only,
            "provisional": self.provisional,
            "note": self.note,
            "provisional_note": self.provisional_note,
        }


@dataclass(slots=True, frozen=True)
class PriceFeasibilityArtifact:
    """Результат воріт цінового шару: числа по обох групах, розподіл одиниць і рішення."""

    input_rows: int
    joined_rows: int
    overall: GroupCounts
    focus: GroupCounts
    focus_unit_codes: tuple[UnitCodeCount, ...]
    estimate: PopulationEstimate
    countable_estimate: PopulationEstimate
    gate: GateDecision

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI."""
        return {
            "joined_rows": self.joined_rows,
            "scope_note": _SCOPE_NOTE,
            "degenerate_note": _DEGENERATE_NOTE,
            "comparability_note": _COMPARABILITY_NOTE,
            # Обидва тексти йдуть за тим числом, що дало рішення, інакше JSON суперечив би полю `gate.basis`
            "base_note": _BASE_NOTE_BENCHMARK if self.gate.basis == _DIRECT_BASIS else _BASE_NOTE_SAMPLE,
            "basis_note": _DIRECT_BASIS_NOTE if self.gate.basis == _DIRECT_BASIS else _BASIS_NOTE,
            "groups": [self.overall.as_dict(), self.focus.as_dict()],
            "focus_unit_codes": [row.as_dict() for row in self.focus_unit_codes],
            "population_estimate": self.estimate.as_dict(),
            "countable_estimate": self.countable_estimate.as_dict(),
            "gate": self.gate.as_dict(),
        }


def load_unit_comparability(path: Path) -> dict[str, str]:
    """Читає unit_comparability.csv у відображення коду одиниці виміру на градацію порівнянності."""
    if not path.exists():
        raise SchemaError(f"Довідник не знайдено: {path}")
    try:
        frame = pl.read_csv(path, schema_overrides={"unit_code": pl.String, "comparability": pl.String})
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{_REFERENCE_SOURCE}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc

    missing = [name for name in _REFERENCE_COLUMNS if name not in frame.columns]
    if missing:
        raise SchemaError(f"{_REFERENCE_SOURCE}: бракує колонок {', '.join(missing)}")
    if not frame.height:
        raise SchemaError(f"{_REFERENCE_SOURCE}: довідник порожній, класифікувати одиниці нічим")

    codes = frame.get_column("unit_code")
    if codes.is_null().any() or bool((codes.str.strip_chars() == "").any()):
        raise SchemaError(f"{_REFERENCE_SOURCE}: 'unit_code' порожній принаймні в одному рядку")

    invalid = _invalid_grades(frame)
    if invalid:
        raise SchemaError(
            f"{_REFERENCE_SOURCE}: 'comparability' поза переліком {sorted(COMPARABILITY_GRADES)} - {', '.join(invalid)}"
        )

    duplicates = sorted(set(codes.filter(codes.is_duplicated())))
    if duplicates:
        raise SchemaError(f"{_REFERENCE_SOURCE}: код повторюється - {', '.join(duplicates)}")

    return {str(row["unit_code"]): str(row["comparability"]) for row in frame.to_dicts()}


def _invalid_grades(frame: pl.DataFrame) -> list[str]:
    """Рядки довідника з градацією поза словником: `is_in` на null дає null, тому порожнє ловиться явно."""
    # Без fill_null рядок із порожньою градацією пройшов би фільтр і став у відображенні літералом 'None' (ADR-022)
    valid = pl.col("comparability").is_in(COMPARABILITY_GRADES).fill_null(value=False)
    rows = frame.filter(~valid).select("unit_code", "comparability").sort("unit_code")
    return [f"{row['unit_code']}={_shown_grade(row['comparability'])}" for row in rows.iter_rows(named=True)]


def _shown_grade(value: str | None) -> str:
    """Фактичне значення градації для повідомлення; відсутнє показується словом, а не порожнім місцем."""
    return "<порожньо>" if value is None else f"'{value}'"


def compute_price_feasibility(
    silver_path: Path, items_path: Path, comparability: Mapping[str, str], *, direct: bool = False
) -> PriceFeasibilityArtifact:
    """Ворота цінового шару: скільки процедур мають обчислювану одиничну ціну при порівнянній одиниці виміру."""
    if not comparability:
        raise SchemaError(f"{_REFERENCE_SOURCE}: довідник порожній, класифікувати одиниці нічим")

    items = _scan(items_path, _ITEM_COLUMNS, _ITEMS_SOURCE).collect()
    silver = _scan(silver_path, _SILVER_COLUMNS, _SILVER_SOURCE)
    _reject_unknown_units(items, comparability)

    classified = _classify(items, silver, comparability)
    focus = classified.filter(_focus_scope())
    focus_counts = _counts(focus, _FOCUS_GROUP, _FOCUS_RULE)
    # Сукупність клітинки рахується прямо по каркасу silver, а не по вибірці: саме вона - база рішення
    population_total = int(silver.filter(_focus_scope()).select(pl.len()).collect().item())
    estimate = _estimate("n_dimensional", focus_counts.n_dimensional, focus_counts, population_total)
    countable = _estimate("n_countable", focus_counts.n_countable, focus_counts, population_total)

    all_rule = _ALL_RULE_BENCHMARK if direct else _ALL_RULE_SAMPLE
    return PriceFeasibilityArtifact(
        input_rows=items.height,
        joined_rows=classified.height,
        overall=_counts(classified, _ALL_GROUP, all_rule),
        focus=focus_counts,
        focus_unit_codes=_unit_codes(focus),
        estimate=estimate,
        countable_estimate=countable,
        gate=_gate(estimate, countable, direct=direct),
    )


def _normalized_code() -> pl.Expr:
    """Код одиниці без країв і з порожнім рядком як відсутнім значенням - у даних це те саме."""
    return pl.col("unit_code").cast(pl.String).str.strip_chars().replace("", None)


def _reject_unknown_units(items: pl.DataFrame, comparability: Mapping[str, str]) -> None:
    """Невідомий код зупиняє крок із повним переліком: типового значення немає, інакше код мовчки став би 'none'."""
    unknown = (
        items.select(_normalized_code().alias("unit_code"))
        .drop_nulls()
        .unique()
        .filter(~pl.col("unit_code").is_in(list(comparability)))
        .get_column("unit_code")
        .sort()
        .to_list()
    )
    if unknown:
        codes = ", ".join(str(code) for code in unknown)
        raise SchemaError(f"{_REFERENCE_SOURCE}: у позиціях трапилися коди поза довідником - {codes}")


def _classify(items: pl.DataFrame, silver: pl.LazyFrame, comparability: Mapping[str, str]) -> pl.DataFrame:
    """Позиції з градацією порівнянності, кількістю позицій у процедурі та cpv5/сегментом із silver."""
    per_tender = items.lazy().group_by("id").agg(pl.len().alias("n_items"))
    return (
        items.lazy()
        .with_columns(_normalized_code().alias("unit_code"))
        .with_columns(
            pl.col("unit_code")
            .replace_strict(dict(comparability), default=None, return_dtype=pl.String)
            .alias("comparability"),
            # Кількість у даних - Decimal(38,10); для порівнянь із 0 і 1 достатньо Float64, це не гроші
            pl.col("quantity").cast(pl.Float64, strict=False).alias("quantity"),
        )
        .join(per_tender, on="id", how="left")
        .join(silver, on="id", how="inner")
        .collect()
    )


def _focus_scope() -> pl.Expr:
    """Група (b): конкурентний сегмент у товарній групі CPV 0913."""
    return (pl.col("segment") == FOCUS_SEGMENT) & pl.col("cpv5").fill_null("").str.starts_with(FOCUS_CPV_PREFIX)


def _in_scope() -> pl.Expr:
    """Позиція в області обчислення: процедура однопозиційна й кількість придатна як знаменник."""
    return (pl.col("n_items") == 1) & pl.col("quantity").is_not_null() & (pl.col("quantity") > 0)


def _computable() -> pl.Expr:
    """Одинична ціна обчислювана: область обчислення й одиниця, порівнянна хоча б емпірично."""
    return _in_scope() & pl.col("comparability").is_in(_COMPARABLE)


def _degenerate() -> pl.Expr:
    """Вироджений рядок: `quantity` = 1, тому одинична ціна дорівнює сумі процедури."""
    return _computable() & (pl.col("quantity") == 1)


def _counts(frame: pl.DataFrame, group: str, rule: str) -> GroupCounts:
    """Три числа воріт і контекст до них по одній підсукупності класифікованих позицій."""
    row = frame.select(
        pl.col("id").n_unique().alias("tenders"),
        pl.col("id").filter(pl.col("n_items") == 1).n_unique().alias("single"),
        _in_scope().sum().alias("in_scope"),
        (_computable() & (pl.col("comparability") == _DIMENSIONAL) & ~_degenerate()).sum().alias("dimensional"),
        (_computable() & ~_degenerate()).sum().alias("countable"),
        _computable().sum().alias("all"),
        _degenerate().sum().alias("degenerate"),
    ).row(0, named=True)
    return GroupCounts(
        group=group,
        rule=rule,
        tenders_with_items=int(row["tenders"]),
        single_item_tenders=int(row["single"]),
        items_in_scope=int(row["in_scope"]),
        n_dimensional=int(row["dimensional"]),
        n_countable=int(row["countable"]),
        n_all=int(row["all"]),
        degenerate_excluded=int(row["degenerate"]),
    )


def _unit_codes(focus: pl.DataFrame) -> tuple[UnitCodeCount, ...]:
    """Розподіл кодів одиниці серед позицій області обчислення групи (b) - разом із градацією 'none'."""
    scope = focus.filter(_in_scope())
    total = scope.height
    if not total:
        return ()
    # За рівної кількості перемагає лексикографічно менший код, інакше звіт не був би відтворюваним
    grouped = (
        scope.group_by("unit_code", "comparability")
        .agg(pl.len().alias("n_items"))
        .sort(["n_items", "unit_code"], descending=[True, False], nulls_last=True)
    )
    return tuple(
        UnitCodeCount(
            unit_code=None if row["unit_code"] is None else str(row["unit_code"]),
            comparability=None if row["comparability"] is None else str(row["comparability"]),
            n_items=int(row["n_items"]),
            share=int(row["n_items"]) / total,
        )
        for row in grouped.iter_rows(named=True)
    )


def _estimate(numerator: str, observed: int, focus: GroupCounts, population_total: int) -> PopulationEstimate:
    """Частка клітинки з інтервалом Вілсона, перенесена на її генеральну сукупність."""
    base = focus.tenders_with_items
    low, high = wilson_interval(observed, base)
    return PopulationEstimate(
        numerator=numerator,
        population_total=population_total,
        observed=observed,
        n_max_possible=base,
        share=observed / base if base else 0.0,
        ci_low=low,
        ci_high=high,
    )


def _gate(estimate: PopulationEstimate, countable: PopulationEstimate, *, direct: bool = False) -> GateDecision:
    """Рішення воріт за нижньою межею екстрапольованої оцінки `n_dimensional` (ADR-023) або прямим рахунком."""
    if direct:
        return _gate_direct(estimate, countable)
    continues = estimate.extrapolated_low >= GATE_MIN_PROCEDURES
    # Прапорець рахується на тій самій базі, що й рішення: інакше він порівнював би різні величини
    countable_only = not continues and countable.extrapolated_low >= GATE_MIN_PROCEDURES
    return GateDecision(
        min_procedures=GATE_MIN_PROCEDURES,
        basis=_GATE_BASIS,
        observed=estimate.extrapolated_low,
        raw_n_dimensional=estimate.observed,
        epic_e4_continues=continues,
        holds_on_countable_only=countable_only,
        provisional=True,
        note=_gate_note(estimate, countable, continues=continues, countable_only=countable_only),
        provisional_note=_PROVISIONAL_NOTE,
    )


def _gate_direct(estimate: PopulationEstimate, countable: PopulationEstimate) -> GateDecision:
    """Рішення воріт на прямій вибірці ING-5c: поріг застосовується до сирого `n_dimensional`."""
    continues = estimate.observed >= GATE_MIN_PROCEDURES
    countable_only = not continues and countable.observed >= GATE_MIN_PROCEDURES
    return GateDecision(
        min_procedures=GATE_MIN_PROCEDURES,
        basis=_DIRECT_BASIS,
        # `observed` - сирий рахунок, а не екстраполяція: саме він дав рішення, тому дублює raw_n_dimensional
        observed=float(estimate.observed),
        raw_n_dimensional=estimate.observed,
        epic_e4_continues=continues,
        holds_on_countable_only=countable_only,
        provisional=False,
        note=_gate_note_direct(estimate, countable, continues=continues, countable_only=countable_only),
        provisional_note=_FINAL_NOTE,
    )


def _gate_note(
    estimate: PopulationEstimate, countable: PopulationEstimate, *, continues: bool, countable_only: bool
) -> str:
    """Формулювання рішення разом із числом, що дало підставу, - для тексту дисертації."""
    observed = (
        f"нижня межа екстрапольованої оцінки n_dimensional = {estimate.extrapolated_low:.0f} проти порогу "
        f"{GATE_MIN_PROCEDURES} (точкова оцінка {estimate.extrapolated_point:.0f}, верхня межа "
        f"{estimate.extrapolated_high:.0f}; сукупність клітинки {estimate.population_total}, "
        f"сира частка вибірки {estimate.observed} із {estimate.n_max_possible})"
    )
    if continues:
        return (
            f"{observed}: поріг пройдено на числі, до якого він і сформульований - кількості процедур "
            "сукупності з обчислюваною одиничною ціною при вимірній одиниці, тому епік E4 продовжується."
        )
    if countable_only:
        return (
            f"{observed}: поріг не пройдено. Нижня межа для n_countable = {countable.extrapolated_low:.0f} його "
            "перетинає, але це одиниці, чия порівнянність не гарантована самим кодом (ADR-022) і перевіряється "
            "лише виміром однорідності всередині cpv5; розширювати критерій після заміру не можна, тому епік "
            "E4 скасовано."
        )
    return (
        f"{observed}: ціновий еталон не має статистичної бази, епік E4 скасовано. Ширше число порогу теж не "
        f"перетинає: нижня межа для n_countable = {countable.extrapolated_low:.0f}."
    )


def _gate_note_direct(
    estimate: PopulationEstimate, countable: PopulationEstimate, *, continues: bool, countable_only: bool
) -> str:
    """Формулювання рішення на прямій вибірці разом із покриттям збору - для тексту дисертації."""
    observed = (
        f"прямий рахунок n_dimensional = {estimate.observed} проти порогу {GATE_MIN_PROCEDURES} "
        f"(покриття збору {estimate.n_max_possible} процедур із {estimate.population_total} у сукупності "
        f"клітинки, {_coverage(estimate):.2f} %)"
    )
    replaces = "Це остаточне число ING-5c: воно замінює екстрапольовану оцінку ML-0 в рішенні, а не доповнює її."
    if continues:
        return (
            f"{observed}: поріг пройдено на кількості процедур із обчислюваною одиничною ціною при вимірній "
            f"одиниці, тому епік E4 продовжується. {replaces}"
        )
    if countable_only:
        return (
            f"{observed}: поріг не пройдено. Прямий рахунок n_countable = {countable.observed} його перетинає, "
            "але це одиниці, чия порівнянність не гарантована самим кодом (ADR-022) і перевіряється лише виміром "
            f"однорідності всередині cpv5; розширювати критерій після заміру не можна, тому епік E4 скасовано. "
            f"{replaces}"
        )
    return (
        f"{observed}: ціновий еталон не має статистичної бази, епік E4 скасовано попри пройдені ворота ML-0. "
        f"Ширше число порогу теж не перетинає: прямий рахунок n_countable = {countable.observed}. {replaces}"
    )


def _coverage(estimate: PopulationEstimate) -> float:
    """Частка сукупності клітинки, для якої зібрано позиції, у відсотках; порожня сукупність дає 0."""
    total = estimate.population_total
    return 100.0 * estimate.n_max_possible / total if total else 0.0


def _proportion(successes: int, total: int) -> dict[str, Any]:
    """Частка з інтервалом Вілсона: нормальне наближення на малих частках дає межі поза [0, 1]."""
    low, high = wilson_interval(successes, total)
    return {"point": successes / total if total else 0.0, "ci_low": low, "ci_high": high, "base": total}
