from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.prozorro.sampling import write_plan

# Тривалість збору без нагляду: дві ночі по 8 годин; довший прогін не вкладається в графік роботи.
NIGHT_BUDGET_HOURS: Final = 2 * 8.0

_SECONDS_PER_HOUR: Final = 3600
_NONCOMPETITIVE: Final = "A"
_COMPETITIVE: Final = "C"

_SILVER_COLUMNS: Final = ("id", "cpv5", "segment", "is_above_salient_threshold", "currency", "threshold_ambiguous")
_ITEM_COLUMNS: Final = ("id", "unit_code")

_SILVER_SOURCE: Final = "silver/tenders.parquet"
_ITEMS_SOURCE: Final = "позиції ярусу 1"
_UAH: Final = "UAH"

_START_PREFIX: Final = "0913"
_START_TITLE: Final = "Нафта і дистиляти"
_EXTENSIONS: Final = (
    ("09310", "Електроенергія"),
    ("09320", "Пара і гаряча вода"),
    ("15890", "Харчові продукти"),
    ("44110", "Конструкційні матеріали"),
)

_SCOPE_NOTE: Final = (
    "Аналітична сукупність ярусу 2 - процедури сегмента A вище чинного на дату порогу "
    "(`is_above_salient_threshold`), тобто зона обов'язкового розкриття. Смуга добровільного "
    "оприлюднення до 50 тис. у ярус 2 не входить, тому оцінка обсягу її не враховує."
)

_HOMOGENEITY_NOTE: Final = (
    "Однорідність одиниці виміру рахується по товарній групі, тобто по всіх процедурах вибірки "
    "ярусу 1 в цій групі, а не лише по неконкурентних: набір одиниць задає предмет закупівлі, "
    "а не тип процедури. Знаменник - позиції із заповненим `unit.code`."
)


@dataclass(slots=True, frozen=True)
class Cpv5Count:
    """Кількість неконкурентних процедур і скільки з них вище порогу в одній групі cpv5."""

    cpv5: str
    noncompetitive_total: int
    above_threshold: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "cpv5": self.cpv5,
            "noncompetitive_total": self.noncompetitive_total,
            "above_threshold": self.above_threshold,
        }


@dataclass(slots=True, frozen=True)
class UnitHomogeneity:
    """Частка позицій із домінантною одиницею виміру всередині групи - за вибіркою ярусу 1."""

    group: str
    items_with_unit: int
    dominant_unit_code: str | None
    dominant_share: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "items_with_unit": self.items_with_unit,
            "dominant_unit_code": self.dominant_unit_code,
            "dominant_share": self.dominant_share,
        }


@dataclass(slots=True, frozen=True)
class BasketCandidate:
    """Один кумулятивний крок кошика: що додано, скільки процедур, скільки годин, чи влазить у бюджет."""

    step: str
    added_cpv5_rule: str
    cumulative_count: int
    estimated_hours: float
    fits_budget: bool
    chosen: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "added_cpv5_rule": self.added_cpv5_rule,
            "cumulative_count": self.cumulative_count,
            "estimated_hours": self.estimated_hours,
            "fits_budget": self.fits_budget,
            "chosen": self.chosen,
        }


@dataclass(slots=True, frozen=True)
class PopulationSummary:
    """Загальні лічильники сегмента A: скільки поза застосовністю порогу і з якої причини."""

    noncompetitive_total: int
    above_threshold_total: int
    excluded_non_uah: int
    excluded_ambiguous_window: int

    @property
    def excluded_non_uah_share(self) -> float:
        """Частка неконкурентних процедур не в гривні - CLAUDE.md вимагає звітувати її явно."""
        return self.excluded_non_uah / self.noncompetitive_total if self.noncompetitive_total else 0.0

    @property
    def excluded_ambiguous_window_share(self) -> float:
        """Частка неконкурентних процедур у вікні 01.01-27.02.2022, де тип замовника не визначений."""
        return self.excluded_ambiguous_window / self.noncompetitive_total if self.noncompetitive_total else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "noncompetitive_total": self.noncompetitive_total,
            "above_threshold_total": self.above_threshold_total,
            "excluded_non_uah": self.excluded_non_uah,
            "excluded_non_uah_share": self.excluded_non_uah_share,
            "excluded_ambiguous_window": self.excluded_ambiguous_window,
            "excluded_ambiguous_window_share": self.excluded_ambiguous_window_share,
        }


@dataclass(slots=True, frozen=True)
class ScopeReport:
    """Повний результат воріт обсягу: розподіл по cpv5, кандидати кошика, однорідність, підсумкове рішення."""

    top_cpv5: tuple[Cpv5Count, ...]
    candidates: tuple[BasketCandidate, ...]
    homogeneity: tuple[UnitHomogeneity, ...]
    population: PopulationSummary
    actual_rps: float
    night_budget_hours: float
    chosen_cpv5: tuple[str, ...]

    def chosen_candidate(self) -> BasketCandidate:
        """Крок кошика, обраний за бюджетом збору."""
        return next(candidate for candidate in self.candidates if candidate.chosen)

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI."""
        chosen = self.chosen_candidate()
        return {
            "actual_rps": self.actual_rps,
            "night_budget_hours": self.night_budget_hours,
            "scope_note": _SCOPE_NOTE,
            "homogeneity_note": _HOMOGENEITY_NOTE,
            "population": self.population.as_dict(),
            "top_cpv5": [row.as_dict() for row in self.top_cpv5],
            "candidates": [candidate.as_dict() for candidate in self.candidates],
            "unit_homogeneity": [row.as_dict() for row in self.homogeneity],
            "chosen": {
                "step": chosen.step,
                "cpv5": list(self.chosen_cpv5),
                "procedures": chosen.cumulative_count,
                "estimated_hours": chosen.estimated_hours,
                "fits_budget": chosen.fits_budget,
            },
        }


@dataclass(slots=True, frozen=True)
class _Group:
    """Крок кошика до зіставлення з даними: мітка групи, підпис кроку, правило й фактичні коди cpv5."""

    label: str
    step: str
    rule: str
    codes: frozenset[str]


def compute_scope(silver_path: Path, items_path: Path, actual_rps: float, *, top_n: int = 20) -> ScopeReport:
    """Ворота обсягу ярусу 2: розподіл неконкурентних процедур по cpv5, кумулятивні кошики й оцінка часу.

    `actual_rps` очікується як темп в **успішних процедурах на секунду** (`fetched / duration_s`
    ярусу 1), а не темп HTTP-запитів - виклик відповідає за це перетворення до передачі сюди.
    """
    if actual_rps <= 0:
        raise SchemaError(f"actual_rps має бути додатним, отримано {actual_rps}")

    silver = _scan(silver_path, _SILVER_COLUMNS, _SILVER_SOURCE)
    items = _scan(items_path, _ITEM_COLUMNS, _ITEMS_SOURCE)
    _check_items_reference_silver(silver, items)

    counts = _counts(silver)
    # Кошик добирається лише кодами, що реально дають процедури до збору - код без жодної
    # такої процедури не має фігурувати в переліку "coded cpv5", навіть якщо він є в silver.
    contributing = counts.filter(pl.col("above_threshold") > 0).get_column("cpv5").to_list()
    groups = _groups(contributing)
    candidates = _candidates(groups, _above_by_code(counts), actual_rps)
    chosen = next(index for index, candidate in enumerate(candidates) if candidate.chosen)

    return ScopeReport(
        top_cpv5=_top(counts, top_n),
        candidates=candidates,
        homogeneity=_homogeneity(silver, items, groups),
        population=_population_summary(silver),
        actual_rps=actual_rps,
        night_budget_hours=NIGHT_BUDGET_HOURS,
        chosen_cpv5=tuple(sorted({code for group in groups[: chosen + 1] for code in group.codes})),
    )


def render_markdown(report: ScopeReport) -> str:
    """Рендерить артефакт reports/tables/enrichment_scope.md."""
    chosen = report.chosen_candidate()
    lines = [
        "# Ворота обсягу збагачення (ярус 2)",
        "",
        f"- Темп збору: {report.actual_rps:.2f} процедури/с - `fetched / duration_s` ярусу 1, "
        "а не ліміт `PROZORRO_RPS` і не `actual_rps` із `crawl_verification.json` "
        "(те поле - HTTP-запити/с разом з повторами tenacity, не процедури/с)",
        f"- Бюджет: {report.night_budget_hours:.0f} год - дві ночі по 8 год збору без нагляду",
        f"- {_SCOPE_NOTE}",
        "",
        "## Неконкурентні процедури поза застосовністю порогу",
        "",
        f"- Усього неконкурентних: {report.population.noncompetitive_total}, "
        f"вище порогу: {report.population.above_threshold_total}",
        f"- Не в гривні (виключено з аналізу порогів): {report.population.excluded_non_uah} "
        f"({report.population.excluded_non_uah_share * 100:.2f} %)",
        f"- Вікно 01.01-27.02.2022 (тип замовника не визначений): {report.population.excluded_ambiguous_window} "
        f"({report.population.excluded_ambiguous_window_share * 100:.2f} %)",
        "",
        "## Розподіл неконкурентних процедур за cpv5",
        "",
        f"Наведено {len(report.top_cpv5)} груп із найбільшою кількістю неконкурентних процедур.",
        "",
        *_markdown_table(
            ["cpv5", "Неконкурентних", "З них вище порогу"],
            [[f"`{row.cpv5}`", str(row.noncompetitive_total), str(row.above_threshold)] for row in report.top_cpv5],
        ),
        "",
        "## Кумулятивні варіанти кошика",
        "",
        "Порядок розширення зафіксовано наперед (`PROJECT_SUMMARY.md` §4.2.1), а не переобирається "
        "за результатом виміру; вимір (ADR-013) визначає лише межу розширення. Обрано останній крок, "
        "що вкладається в бюджет; якщо не вкладається жоден - стартовий, бо звужувати кошик нікуди.",
        "",
        *_markdown_table(
            ["Крок", "Правило", "Процедур", "Годин", "У бюджеті", "Обрано"],
            [
                [
                    f"`{candidate.step}`",
                    candidate.added_cpv5_rule,
                    str(candidate.cumulative_count),
                    f"{candidate.estimated_hours:.2f}",
                    "так" if candidate.fits_budget else "ні",
                    "так" if candidate.chosen else "",
                ]
                for candidate in report.candidates
            ],
        ),
        "",
        "## Однорідність одиниці виміру (вибірка ярусу 1)",
        "",
        _HOMOGENEITY_NOTE,
        "",
        *_markdown_table(
            ["Група", "Позицій з `unit.code`", "Домінантна одиниця", "Частка, %"],
            [
                [
                    f"`{row.group}`",
                    str(row.items_with_unit),
                    f"`{row.dominant_unit_code}`" if row.dominant_unit_code else "—",
                    f"{row.dominant_share * 100:.1f}" if row.dominant_share is not None else "—",
                ]
                for row in report.homogeneity
            ],
        ),
        "",
        "## Рішення",
        "",
        f"- Кошик: `{chosen.step}`, коди cpv5: {', '.join(report.chosen_cpv5) or '—'}",
        f"- Процедур до збору: {chosen.cumulative_count}; оцінка часу {chosen.estimated_hours:.2f} год",
    ]

    if not chosen.fits_budget:
        lines.append(
            f"- **Бюджет перевищено**: {chosen.estimated_hours:.2f} год проти {report.night_budget_hours:.0f} год. "
            "Це стартовий кандидат, звужувати кошик нікуди; рішення про додаткові ночі збору приймається окремо."
        )

    lines.append("")
    return "\n".join(lines)


def build_enrichment_plan(silver_path: Path, chosen_cpv5: Sequence[str], plan_path: Path) -> int:
    """Пише план ярусу 2: неконкурентні процедури вище порогу в кодах обраного кошика."""
    silver = _scan(silver_path, _SILVER_COLUMNS, _SILVER_SOURCE)
    codes = [str(code) for code in chosen_cpv5]
    # Порожній кошик - коректний результат воріт, а не помилка: план тоді теж порожній.
    selected = (
        silver.filter(_analytic_scope() & pl.col("cpv5").is_in(codes)).select("id").unique().sort("id").collect()
        if codes
        else pl.DataFrame({"id": []}, schema={"id": pl.String})
    )
    tender_ids = [str(value) for value in selected.get_column("id").to_list()]
    write_plan(plan_path, tender_ids)
    return len(tender_ids)


def build_full_enrichment_plan(silver_path: Path, plan_path: Path) -> int:
    """Пише план ярусу 2 без фільтра CPV - варіант "усі" з ADR-019, відхилений тоді через бюджет.

    Явний opt-in поза `compute_scope`/`NIGHT_BUDGET_HOURS`: людина свідомо приймає рішення про
    обсяг і час, а не автоматичний вибір кроку кошика. Наявний запис ADR-019 і `scope.json`
    лишаються як є - цей шлях пише в окремий план і окремі метрики, не перезаписує їх.
    """
    silver = _scan(silver_path, _SILVER_COLUMNS, _SILVER_SOURCE)
    selected = silver.filter(_analytic_scope()).select("id").unique().sort("id").collect()
    tender_ids = [str(value) for value in selected.get_column("id").to_list()]
    write_plan(plan_path, tender_ids)
    return len(tender_ids)


def build_benchmark_plan(silver_path: Path, chosen_cpv5: Sequence[str], plan_path: Path) -> int:
    """Пише план бенчмарку: конкурентні процедури в кодах обраного кошика."""
    silver = _scan(silver_path, _SILVER_COLUMNS, _SILVER_SOURCE)
    codes = [str(code) for code in chosen_cpv5]
    # Порожній кошик - коректний результат воріт, а не помилка: план тоді теж порожній.
    selected = (
        silver.filter(_benchmark_scope() & pl.col("cpv5").is_in(codes)).select("id").unique().sort("id").collect()
        if codes
        else pl.DataFrame({"id": []}, schema={"id": pl.String})
    )
    tender_ids = [str(value) for value in selected.get_column("id").to_list()]
    write_plan(plan_path, tender_ids)
    return len(tender_ids)


def _analytic_scope() -> pl.Expr:
    """Умова аналітичної сукупності: неконкурентна процедура вище чинного на дату порогу."""
    # null у is_above_salient_threshold означає, що поріг не застосовний - такі процедури в кошик не входять
    return (pl.col("segment") == _NONCOMPETITIVE) & pl.col("is_above_salient_threshold").fill_null(False)


def _benchmark_scope() -> pl.Expr:
    """Конкурентна процедура, без умови порога - тип процедури вже гарантує вихід за поріг."""
    return pl.col("segment") == _COMPETITIVE


def _scan(path: Path, columns: Sequence[str], source: str) -> pl.LazyFrame:
    """Відкриває Parquet із перевіркою наявності потрібних колонок."""
    if not path.exists():
        raise SchemaError(f"{source}: файл не знайдено - {path}")
    try:
        scan = pl.scan_parquet(path)
        present = set(scan.collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc
    missing = [name for name in columns if name not in present]
    if missing:
        raise SchemaError(f"{source}: бракує колонок {', '.join(missing)}")
    return scan.select(columns)


def _check_items_reference_silver(silver: pl.LazyFrame, items: pl.LazyFrame) -> None:
    """Позиція поза каркасом silver - ознака невідповідного items_path, а не подія для тихого ігнорування."""
    orphans = int(items.join(silver.select("id"), on="id", how="anti").select(pl.len()).collect().item())
    if orphans:
        raise SchemaError(f"{_ITEMS_SOURCE}: {orphans} позицій посилаються на процедури поза silver")


def _population_summary(silver: pl.LazyFrame) -> PopulationSummary:
    """Скільки неконкурентних процедур і чому частина з них поза застосовністю порогу."""
    row = (
        silver.filter(pl.col("segment") == _NONCOMPETITIVE)
        .select(
            pl.len().alias("total"),
            _analytic_scope().cast(pl.Int64).sum().alias("above"),
            (pl.col("currency") != _UAH).cast(pl.Int64).sum().alias("non_uah"),
            pl.col("threshold_ambiguous").fill_null(value=False).cast(pl.Int64).sum().alias("ambiguous"),
        )
        .collect()
        .row(0, named=True)
    )
    return PopulationSummary(
        noncompetitive_total=int(row["total"]),
        above_threshold_total=int(row["above"]),
        excluded_non_uah=int(row["non_uah"]),
        excluded_ambiguous_window=int(row["ambiguous"]),
    )


def _counts(silver: pl.LazyFrame) -> pl.DataFrame:
    """Розподіл процедур за cpv5: скільки неконкурентних і скільки з них вище порогу."""
    return (
        silver.filter(pl.col("cpv5").is_not_null())
        .group_by("cpv5")
        .agg(
            (pl.col("segment") == _NONCOMPETITIVE).cast(pl.Int64).sum().alias("noncompetitive_total"),
            _analytic_scope().cast(pl.Int64).sum().alias("above_threshold"),
        )
        .sort(["noncompetitive_total", "cpv5"], descending=[True, False])
        .collect()
    )


def _above_by_code(counts: pl.DataFrame) -> dict[str, int]:
    """Кількість процедур аналітичної сукупності в кожній групі cpv5."""
    return {str(row["cpv5"]): int(row["above_threshold"]) for row in counts.iter_rows(named=True)}


def _top(counts: pl.DataFrame, top_n: int) -> tuple[Cpv5Count, ...]:
    """Найбільші групи cpv5 за кількістю неконкурентних процедур."""
    rows = counts.filter(pl.col("noncompetitive_total") > 0).head(top_n)
    return tuple(
        Cpv5Count(
            cpv5=str(row["cpv5"]),
            noncompetitive_total=int(row["noncompetitive_total"]),
            above_threshold=int(row["above_threshold"]),
        )
        for row in rows.iter_rows(named=True)
    )


def _groups(codes: Sequence[str]) -> tuple[_Group, ...]:
    """Кроки кошика в зафіксованому порядку з кодами cpv5, які реально є в даних."""
    present = {str(code) for code in codes}
    groups = [
        _Group(
            label=f"{_START_PREFIX}*",
            step=f"{_START_PREFIX}*",
            rule=f"усі cpv5 з префіксом {_START_PREFIX} (група 09130 «{_START_TITLE}»)",
            codes=frozenset(code for code in present if code.startswith(_START_PREFIX)),
        )
    ]
    groups.extend(
        _Group(label=code, step=f"+{code}", rule=f"точний код cpv5 {code} «{title}»", codes=frozenset({code} & present))
        for code, title in _EXTENSIONS
    )
    return tuple(groups)


def _candidates(groups: Sequence[_Group], above: dict[str, int], actual_rps: float) -> tuple[BasketCandidate, ...]:
    """Кумулятивні варіанти кошика з оцінкою часу за виміряним темпом збору."""
    cumulative: set[str] = set()
    rows: list[BasketCandidate] = []
    for group in groups:
        cumulative |= group.codes
        count = sum(above.get(code, 0) for code in cumulative)
        hours = count / actual_rps / _SECONDS_PER_HOUR
        rows.append(
            BasketCandidate(
                step=group.step,
                added_cpv5_rule=group.rule,
                cumulative_count=count,
                estimated_hours=hours,
                fits_budget=hours <= NIGHT_BUDGET_HOURS,
                chosen=False,
            )
        )
    # Кумулятивна кількість не спадає, тож останній крок у бюджеті замикає найширший придатний кошик
    fitting = [index for index, row in enumerate(rows) if row.fits_budget]
    chosen = fitting[-1] if fitting else 0
    return tuple(replace(row, chosen=index == chosen) for index, row in enumerate(rows))


def _homogeneity(silver: pl.LazyFrame, items: pl.LazyFrame, groups: Sequence[_Group]) -> tuple[UnitHomogeneity, ...]:
    """Домінантна одиниця виміру в кожній групі кошика за позиціями вибірки ярусу 1."""
    per_unit = (
        items.filter(pl.col("unit_code").is_not_null())
        .join(silver.select("id", "cpv5"), on="id", how="inner")
        .group_by("cpv5", "unit_code")
        .agg(pl.len().alias("items"))
        .collect()
        .to_dicts()
    )

    result: list[UnitHomogeneity] = []
    for group in groups:
        tally: dict[str, int] = {}
        for row in per_unit:
            if str(row["cpv5"]) in group.codes:
                unit = str(row["unit_code"])
                tally[unit] = tally.get(unit, 0) + int(row["items"])
        total = sum(tally.values())
        if total == 0:
            result.append(
                UnitHomogeneity(group=group.label, items_with_unit=0, dominant_unit_code=None, dominant_share=None)
            )
            continue
        # За рівної кількості перемагає лексикографічно менший код, інакше звіт не був би відтворюваним
        unit, hits = min(tally.items(), key=lambda pair: (-pair[1], pair[0]))
        result.append(
            UnitHomogeneity(
                group=group.label, items_with_unit=total, dominant_unit_code=unit, dominant_share=hits / total
            )
        )
    return tuple(result)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Формує рядки Markdown-таблиці із заголовком, роздільником і рядками даних."""
    return [
        f"| {' | '.join(headers)} |",
        f"| {' | '.join(['---'] * len(headers))} |",
        *(f"| {' | '.join(row)} |" for row in rows),
    ]
