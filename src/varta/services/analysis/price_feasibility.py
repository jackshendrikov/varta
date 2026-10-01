from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis.scope import _scan
from varta.services.analysis.verification import wilson_interval

GATE_MIN_PROCEDURES: Final[int] = 3000

FOCUS_SEGMENT: Final[str] = "C"
FOCUS_CPV_PREFIX: Final[str] = "0913"

COMPARABILITY_GRADES: Final[frozenset[str]] = frozenset({"dimensional", "countable", "none"})

_DIMENSIONAL: Final[str] = "dimensional"
_COMPARABLE: Final[frozenset[str]] = frozenset({"dimensional", "countable"})
_GATE_BASIS: Final[str] = "extrapolated_lower_bound"
_DIRECT_BASIS: Final[str] = "direct_count"

_REFERENCE_COLUMNS: Final[tuple[str, ...]] = ("unit_code", "comparability", "title_uk", "note")
_SILVER_COLUMNS: Final[tuple[str, ...]] = ("id", "cpv5", "segment")
_ITEM_COLUMNS: Final[tuple[str, ...]] = ("id", "unit_code", "quantity")

_SILVER_SOURCE: Final[str] = "silver/tenders.parquet"
_ITEMS_SOURCE: Final[str] = "позиції ярусу 1"
_REFERENCE_SOURCE: Final[str] = "unit_comparability.csv"

_ALL_GROUP: Final[str] = "all"
_FOCUS_GROUP: Final[str] = "focus"
_ALL_RULE_SAMPLE: Final[str] = "уся верифікаційна вибірка ярусу 1"
_ALL_RULE_BENCHMARK: Final[str] = (
    "увесь суцільний збір сегмента C у кошику CPV (ярус 2, пряма вибірка суцільного збору)"
)
_FOCUS_RULE: Final[str] = f"segment = {FOCUS_SEGMENT} і cpv5 з префіксом {FOCUS_CPV_PREFIX}"

_SCOPE_NOTE: Final[str] = (
    "Область обчислення - однопозиційні процедури (рівно одна позиція за `items.parquet`) з `quantity` "
    "не порожньою і більшою за нуль. Багатопозиційне зважування одиничної ціни не входить сюди, "
    "тому числа попередньої оцінки - нижня оцінка бази цінового шару."
)
_DEGENERATE_NOTE: Final[str] = (
    "Вироджені рядки (`quantity` = 1) виключено з `n_dimensional` і `n_countable`: одинична ціна там дорівнює "
    "всій сумі процедури й змісту не має. У `n_all` вони лишаються, тому різниця `n_all - n_countable` - "
    "саме кількість вироджених."
)
_BASE_NOTE_SAMPLE: Final[str] = (
    "База часток - `tenders_with_items`, тобто процедури групи, для яких у вибірці ярусу 1 є хоча б одна позиція, "
    "а не вся сукупність: одинична ціна визначена лише там, де позиції зібрані. Інтервали - Вілсона, 95 %."
)
_BASE_NOTE_BENCHMARK: Final[str] = (
    "База часток - `tenders_with_items`, тобто процедури групи, для яких у прямій вибірці суцільного збору є "
    "хоча б одна позиція, а не вся сукупність клітинки: одинична ціна визначена лише там, де позиції зібрані. "
    "Інтервали - Вілсона, 95 %."
)
_COMPARABILITY_NOTE: Final[str] = (
    "Градація порівнянності береться з `data/external/unit_comparability.csv` (правило градації "
    "порівнянності одиниць): `dimensional` - квант задає сам код, `countable` - квант задає товар, "
    "`none` - квант задає фасування або одиниця не є одиницею "
    "товару. Поріг рішення застосовується лише до `n_dimensional`."
)
_BASIS_NOTE: Final[str] = (
    "База рішення - нижня межа 95 % інтервалу Вілсона, екстрапольована на генеральну сукупність клітинки "
    "(правило екстраполяції на популяцію). Вибірка ярусу 1 дає в клітинці «сегмент C ∩ CPV 0913» "
    "щонайбільше ~0,32 % сукупності, тому "
    "сирий рахунок вимірює спроможність вибірки, а не здійсненність цінового еталона. Сирі числа лишаються "
    "поруч як прозорість обчислення й у рішенні участі не беруть."
)
_DIRECT_BASIS_NOTE: Final[str] = (
    "База рішення - прямий рахунок `n_dimensional` на суцільному зборі сегмента C у CPV 0913 (пряма вибірка "
    "суцільного збору), не екстраполяція. Поле `population_estimate` тут пораховане за тією самою формулою "
    "(правило екстраполяції на популяцію), але на цих же (майже повних) даних - це НЕ попередня оцінка: вона "
    "окремо лежить у `reports/metrics/price_feasibility.json` (план 'verification') і в "
    "`docs/journal/price_feasibility_prelim.md`. Поріг застосовується лише до `n_dimensional`."
)
_PROVISIONAL_NOTE: Final[str] = (
    "Рішення попереднє: воно спирається на екстрапольовану, а не пряму оцінку. Дані сегмента C у CPV 0913 ще "
    "не зібрані прямою вибіркою суцільного збору; прямий рахунок `n_dimensional` на них замінює екстраполяцію, "
    "а не доповнює її. Якщо прямий рахунок виявиться нижчим за поріг, аналіз цінової здійсненності "
    "скасовується попри пройдені ворота попередньої оцінки."
)
_FINAL_NOTE: Final[str] = (
    "Рішення остаточне: пряма вибірка сегмента C ∩ CPV 0913 (суцільний збір), а не екстраполяція попередньої оцінки."
)


@dataclass(slots=True, frozen=True)
class UnitCodeCount:
    """Зберігає кількість позицій та частку для коду одиниці виміру."""

    unit_code: str | None
    comparability: str | None
    n_items: int
    share: float

    def as_dict(self) -> dict[str, Any]:
        """Конвертує параметри одиниці виміру у словник."""
        return {
            "unit_code": self.unit_code,
            "comparability": self.comparability,
            "n_items": self.n_items,
            "share": self.share,
        }


@dataclass(slots=True, frozen=True)
class GroupCounts:
    """Зберігає кількісні показники обчислюваності для аналітичної групи."""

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
        """Конвертує лічильники групи та частки з довірчими інтервалами у словник."""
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
    """Зберігає екстрапольовану оцінку процедур цінового еталона на генеральну сукупність."""

    numerator: str
    population_total: int
    observed: int
    n_max_possible: int
    share: float
    ci_low: float
    ci_high: float

    @property
    def extrapolated_point(self) -> float:
        """Повертає точкову оцінку кількості процедур сукупності з обчислюваною ціною."""
        return self.population_total * self.share

    @property
    def extrapolated_low(self) -> float:
        """Повертає нижню межу оцінки кількості процедур за інтервалом Вілсона."""
        return self.population_total * self.ci_low

    @property
    def extrapolated_high(self) -> float:
        """Повертає верхню межу оцінки кількості процедур за інтервалом Вілсона."""
        return self.population_total * self.ci_high

    def as_dict(self) -> dict[str, Any]:
        """Конвертує параметри екстраполяції на популяцію у словник."""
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
    """Зберігає результат проходження критерію достатності процедур для побудови еталона."""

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
        """Конвертує параметри рішення валідаційних воріт у словник."""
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
    """Зберігає результати аналізу здійсненності побудови цінового шару та рішення воріт."""

    input_rows: int
    joined_rows: int
    overall: GroupCounts
    focus: GroupCounts
    focus_unit_codes: tuple[UnitCodeCount, ...]
    estimate: PopulationEstimate
    countable_estimate: PopulationEstimate
    gate: GateDecision

    def as_metrics(self) -> dict[str, Any]:
        """Формує фінальний словник метрик аналізу цінової здійсненності."""
        return {
            "joined_rows": self.joined_rows,
            "scope_note": _SCOPE_NOTE,
            "degenerate_note": _DEGENERATE_NOTE,
            "comparability_note": _COMPARABILITY_NOTE,
            "base_note": _BASE_NOTE_BENCHMARK if self.gate.basis == _DIRECT_BASIS else _BASE_NOTE_SAMPLE,
            "basis_note": _DIRECT_BASIS_NOTE if self.gate.basis == _DIRECT_BASIS else _BASIS_NOTE,
            "groups": [self.overall.as_dict(), self.focus.as_dict()],
            "focus_unit_codes": [row.as_dict() for row in self.focus_unit_codes],
            "population_estimate": self.estimate.as_dict(),
            "countable_estimate": self.countable_estimate.as_dict(),
            "gate": self.gate.as_dict(),
        }


def _shown_grade(value: str | None) -> str:
    """Повертає форматовану назву градації для діагностичних повідомлень про помилки."""
    return "<порожньо>" if value is None else f"'{value}'"


def _invalid_grades(frame: pl.DataFrame) -> list[str]:
    """Знаходить рядки довідника з невідомою або незаповненою градацією порівнянності."""
    valid = pl.col("comparability").is_in(COMPARABILITY_GRADES).fill_null(value=False)
    rows = frame.filter(~valid).select("unit_code", "comparability").sort("unit_code")
    return [f"{row['unit_code']}={_shown_grade(row['comparability'])}" for row in rows.iter_rows(named=True)]


def load_unit_comparability(path: Path) -> dict[str, str]:
    """Завантажує класифікатор одиниць виміру та перевіряє цілісність градацій порівнянності."""
    if not path.exists():
        raise SchemaError(f"Довідник не знайдено: {path}")
    try:
        frame = pl.read_csv(path, schema_overrides={"unit_code": pl.String, "comparability": pl.String})
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{_REFERENCE_SOURCE}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc

    present = set(frame.columns)
    missing = [name for name in _REFERENCE_COLUMNS if name not in present]
    if missing:
        raise SchemaError(f"{_REFERENCE_SOURCE}: бракує колонок {', '.join(missing)}")
    if not frame.height:
        raise SchemaError(f"{_REFERENCE_SOURCE}: довідник порожній, класифікувати одиниці нічим")

    codes = frame.get_column("unit_code")
    if codes.is_null().any() or bool((codes.str.strip_chars() == "").any()):
        raise SchemaError(f"{_REFERENCE_SOURCE}: 'unit_code' порожній принаймні в одному рядку")

    invalid = _invalid_grades(frame)
    if invalid:
        grades_list = ", ".join(sorted(COMPARABILITY_GRADES))
        raise SchemaError(f"{_REFERENCE_SOURCE}: 'comparability' поза переліком [{grades_list}] - {', '.join(invalid)}")

    duplicates = sorted(set(codes.filter(codes.is_duplicated())))
    if duplicates:
        raise SchemaError(f"{_REFERENCE_SOURCE}: код повторюється - {', '.join(duplicates)}")

    return {str(row["unit_code"]): str(row["comparability"]) for row in frame.iter_rows(named=True)}


def _normalized_code() -> pl.Expr:
    """Нормалізує код одиниці виміру, видаляючи пробіли та зводячи порожні рядки до null."""
    return pl.col("unit_code").cast(pl.String).str.strip_chars().replace("", None)


def _reject_unknown_units(items: pl.DataFrame, comparability: Mapping[str, str]) -> None:
    """Перевіряє відсутність невідомих кодів одиниць виміру серед зібраних позицій."""
    comparability_keys = frozenset(comparability.keys())
    unique_codes = (
        items.select(_normalized_code().alias("unit_code")).drop_nulls().get_column("unit_code").unique().to_list()
    )
    unknown = sorted(code for code in unique_codes if code not in comparability_keys)
    if unknown:
        codes = ", ".join(str(code) for code in unknown)
        raise SchemaError(f"{_REFERENCE_SOURCE}: у позиціях трапилися коди поза довідником - {codes}")


def _classify(items: pl.DataFrame, silver: pl.LazyFrame, comparability: Mapping[str, str]) -> pl.DataFrame:
    """Збагачує позиції градаціями порівнянності та з'єднує з атрибутами процедури із silver."""
    per_tender = items.lazy().group_by("id").agg(pl.len().alias("n_items"))
    return (
        items.lazy()
        .with_columns(_normalized_code().alias("unit_code"))
        .with_columns(
            pl.col("unit_code")
            .replace_strict(dict(comparability), default=None, return_dtype=pl.String)
            .alias("comparability"),
            pl.col("quantity").cast(pl.Float64, strict=False).alias("quantity"),
        )
        .join(per_tender, on="id", how="left")
        .join(silver, on="id", how="inner")
        .collect()
    )


def _focus_scope() -> pl.Expr:
    """Визначає предикат виділення фокусної групи конкурентних процедур палива."""
    return (pl.col("segment") == FOCUS_SEGMENT) & pl.col("cpv5").fill_null("").str.starts_with(FOCUS_CPV_PREFIX)


def _in_scope() -> pl.Expr:
    """Визначає критерій придатності однопозиційної закупівлі для розрахунку одиничної ціни."""
    return (pl.col("n_items") == 1) & pl.col("quantity").is_not_null() & (pl.col("quantity") > 0)


def _computable() -> pl.Expr:
    """Визначає процедури з потенційно обчислюваною ціною у порівнянних одиницях."""
    return _in_scope() & pl.col("comparability").is_in(_COMPARABLE)


def _degenerate() -> pl.Expr:
    """Виявляє вироджені записи з одиничним обсягом закупівлі."""
    return _computable() & (pl.col("quantity") == 1)


def _counts(frame: pl.DataFrame, group: str, rule: str) -> GroupCounts:
    """Обчислює агреговані лічильники процедур та позицій для аналітичної вибірки."""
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
    """Формує розподіл кодів одиниць виміру серед валідних позицій фокусної групи."""
    scope = focus.filter(_in_scope())
    total = scope.height
    if not total:
        return ()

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
    """Розраховує частку спостережень із довірчим інтервалом та проектує її на обсяг популяції."""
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


def _coverage(estimate: PopulationEstimate) -> float:
    """Обчислює відсоток покриття генеральної сукупності зібраними даними."""
    total = estimate.population_total
    return 100.0 * estimate.n_max_possible / total if total else 0.0


def _proportion(successes: int, total: int) -> dict[str, Any]:
    """Обчислює частку подій та межі її 95% довірчого інтервалу Вілсона."""
    low, high = wilson_interval(successes, total)
    return {"point": successes / total if total else 0.0, "ci_low": low, "ci_high": high, "base": total}


def _gate_note(
    estimate: PopulationEstimate, countable: PopulationEstimate, *, continues: bool, countable_only: bool
) -> str:
    """Формує текстовий висновок щодо проходження воріт за екстрапольованою оцінкою."""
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
            "перетинає, але це одиниці, чия порівнянність не гарантована самим кодом (правило градації "
            "порівнянності одиниць) і перевіряється "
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
    """Формує текстовий висновок щодо проходження воріт за результатами прямого підрахунку."""
    observed = (
        f"прямий рахунок n_dimensional = {estimate.observed} проти порогу {GATE_MIN_PROCEDURES} "
        f"(покриття збору {estimate.n_max_possible} процедур із {estimate.population_total} у сукупності "
        f"клітинки, {_coverage(estimate):.2f} %)"
    )
    replaces = (
        "Це остаточне число прямої вибірки суцільного збору: воно замінює екстрапольовану попередню оцінку "
        "в рішенні, а не доповнює її."
    )
    if continues:
        return (
            f"{observed}: поріг пройдено на кількості процедур із обчислюваною одиничною ціною при вимірній "
            f"одиниці, тому епік E4 продовжується. {replaces}"
        )
    if countable_only:
        return (
            f"{observed}: поріг не пройдено. Прямий рахунок n_countable = {countable.observed} його перетинає, "
            "але це одиниці, чия порівнянність не гарантована самим кодом (правило градації "
            "порівнянності одиниць) і перевіряється лише виміром "
            f"однорідності всередині cpv5; розширювати критерій після заміру не можна, тому епік E4 скасовано. "
            f"{replaces}"
        )
    return (
        f"{observed}: ціновий еталон не має статистичної бази, епік E4 скасовано попри пройдені ворота "
        f"попередньої оцінки. "
        f"Ширше число порогу теж не перетинає: прямий рахунок n_countable = {countable.observed}. {replaces}"
    )


def _gate_direct(estimate: PopulationEstimate, countable: PopulationEstimate) -> GateDecision:
    """Приймає остаточне рішення воріт на основі прямого підрахунку вимірних позицій."""
    continues = estimate.observed >= GATE_MIN_PROCEDURES
    countable_only = not continues and countable.observed >= GATE_MIN_PROCEDURES
    return GateDecision(
        min_procedures=GATE_MIN_PROCEDURES,
        basis=_DIRECT_BASIS,
        observed=float(estimate.observed),
        raw_n_dimensional=estimate.observed,
        epic_e4_continues=continues,
        holds_on_countable_only=countable_only,
        provisional=False,
        note=_gate_note_direct(estimate, countable, continues=continues, countable_only=countable_only),
        provisional_note=_FINAL_NOTE,
    )


def _gate(estimate: PopulationEstimate, countable: PopulationEstimate, *, direct: bool = False) -> GateDecision:
    """Визначає рішення валідаційних воріт за екстраполяцією або фактичним прямим спостереженням."""
    if direct:
        return _gate_direct(estimate, countable)
    continues = estimate.extrapolated_low >= GATE_MIN_PROCEDURES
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


def compute_price_feasibility(
    silver_path: Path, items_path: Path, comparability: Mapping[str, str], *, direct: bool = False
) -> PriceFeasibilityArtifact:
    """Оцінює статистичну спроможність та обчислюваність одиничних цін у закупівлях."""
    if not comparability:
        raise SchemaError(f"{_REFERENCE_SOURCE}: довідник порожній, класифікувати одиниці нічим")

    items = _scan(items_path, _ITEM_COLUMNS, _ITEMS_SOURCE).collect()
    silver = _scan(silver_path, _SILVER_COLUMNS, _SILVER_SOURCE)
    _reject_unknown_units(items, comparability)

    classified = _classify(items, silver, comparability)
    focus = classified.filter(_focus_scope())
    focus_counts = _counts(focus, _FOCUS_GROUP, _FOCUS_RULE)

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
