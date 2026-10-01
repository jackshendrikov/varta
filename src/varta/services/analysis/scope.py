from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis._schema import scan_parquet_with_columns
from varta.services.prozorro.sampling import write_plan

NIGHT_BUDGET_HOURS: Final[float] = 2 * 8.0

_SECONDS_PER_HOUR: Final[int] = 3600
_NONCOMPETITIVE: Final[str] = "A"
_COMPETITIVE: Final[str] = "C"

_SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "cpv5",
    "segment",
    "is_above_salient_threshold",
    "currency",
    "threshold_ambiguous",
)
_ITEM_COLUMNS: Final[tuple[str, ...]] = ("id", "unit_code")

_SILVER_SOURCE: Final[str] = "silver/tenders.parquet"
_ITEMS_SOURCE: Final[str] = "позиції ярусу 1"
_UAH: Final[str] = "UAH"

_START_PREFIX: Final[str] = "0913"
_START_TITLE: Final[str] = "Нафта і дистиляти"
_EXTENSIONS: Final[tuple[tuple[str, str], ...]] = (
    ("09310", "Електроенергія"),
    ("09320", "Пара і гаряча вода"),
    ("15890", "Харчові продукти"),
    ("44110", "Конструкційні матеріали"),
)

_SCOPE_NOTE: Final[str] = (
    "Аналітична сукупність ярусу 2 - процедури сегмента A вище чинного на дату порогу "
    "(`is_above_salient_threshold`), тобто зона обов'язкового розкриття. Смуга добровільного "
    "оприлюднення до 50 тис. у ярус 2 не входить, тому оцінка обсягу її не враховує."
)

_HOMOGENEITY_NOTE: Final[str] = (
    "Однорідність одиниці виміру рахується по товарній групі, тобто по всіх процедурах вибірки "
    "ярусу 1 в цій групі, а не лише по неконкурентних: набір одиниць задає предмет закупівлі, "
    "а не тип процедури. Знаменник - позиції із заповненим `unit.code`."
)


@dataclass(slots=True, frozen=True)
class Cpv5Count:
    """Зберігає кількісні показники неконкурентних процедур для коду CPV5."""

    cpv5: str
    noncompetitive_total: int
    above_threshold: int

    def as_dict(self) -> dict[str, Any]:
        """Конвертує атрибути розподілу CPV5 у словник."""
        return {
            "cpv5": self.cpv5,
            "noncompetitive_total": self.noncompetitive_total,
            "above_threshold": self.above_threshold,
        }


@dataclass(slots=True, frozen=True)
class UnitHomogeneity:
    """Зберігає частку домінуючої одиниці виміру для товарної групи."""

    group: str
    items_with_unit: int
    dominant_unit_code: str | None
    dominant_share: float | None

    def as_dict(self) -> dict[str, Any]:
        """Конвертує метрики однорідності одиниць у словник."""
        return {
            "group": self.group,
            "items_with_unit": self.items_with_unit,
            "dominant_unit_code": self.dominant_unit_code,
            "dominant_share": self.dominant_share,
        }


@dataclass(slots=True, frozen=True)
class BasketCandidate:
    """Зберігає кумулятивні параметри розширення кошика та часові оцінки збору."""

    step: str
    added_cpv5_rule: str
    cumulative_count: int
    estimated_hours: float
    fits_budget: bool
    chosen: bool

    def as_dict(self) -> dict[str, Any]:
        """Конвертує характеристики кандидата кошика у словник."""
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
    """Зберігає розподіл неконкурентної генеральної сукупності за критеріями виключення."""

    noncompetitive_total: int
    above_threshold_total: int
    excluded_non_uah: int
    excluded_ambiguous_window: int

    @property
    def excluded_non_uah_share(self) -> float:
        """Обчислює частку виключених валютних неконкурентних процедур."""
        return self.excluded_non_uah / self.noncompetitive_total if self.noncompetitive_total else 0.0

    @property
    def excluded_ambiguous_window_share(self) -> float:
        """Обчислює частку виключених процедур у періоді нормативної неоднозначності."""
        return self.excluded_ambiguous_window / self.noncompetitive_total if self.noncompetitive_total else 0.0

    def as_dict(self) -> dict[str, Any]:
        """Конвертує зведені показники сукупності у словник."""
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
    """Зберігає результати аналізу обсягу ярусу 2, параметри однорідності та фінальний кошик."""

    top_cpv5: tuple[Cpv5Count, ...]
    candidates: tuple[BasketCandidate, ...]
    homogeneity: tuple[UnitHomogeneity, ...]
    population: PopulationSummary
    actual_rps: float
    night_budget_hours: float
    chosen_cpv5: tuple[str, ...]

    def chosen_candidate(self) -> BasketCandidate:
        """Знаходить обраний за часовим бюджетом крок розширення кошика."""
        return next(candidate for candidate in self.candidates if candidate.chosen)

    def as_metrics(self) -> dict[str, Any]:
        """Формує фінальний словник метрик аналізу охоплення збагачення."""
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
    """Зберігає ідентифікатори, опис та множину кодів CPV5 аналітичної групи."""

    label: str
    step: str
    rule: str
    codes: frozenset[str]


def _scan(path: Path, columns: Sequence[str], source: str) -> pl.LazyFrame:
    """Відкриває Parquet-файл у режимі LazyFrame із валідацією обов'язкових атрибутів."""
    return scan_parquet_with_columns(path, columns, source)


def _check_items_reference_silver(silver: pl.LazyFrame, items: pl.LazyFrame) -> None:
    """Перевіряє відсутність ізольованих позицій без зв'язку з процедурами базового шару."""
    orphans = int(items.join(silver.select("id"), on="id", how="anti").select(pl.len()).collect().item())
    if orphans:
        raise SchemaError(f"{_ITEMS_SOURCE}: {orphans} позицій посилаються на процедури поза silver")


def _analytic_scope() -> pl.Expr:
    """Формує предикат виділення неконкурентних процедур вище чинного порогу."""
    return (pl.col("segment") == _NONCOMPETITIVE) & pl.col("is_above_salient_threshold").fill_null(False)


def _benchmark_scope() -> pl.Expr:
    """Формує предикат виділення процедур конкурентного сегмента."""
    return pl.col("segment") == _COMPETITIVE


def _population_summary(silver: pl.LazyFrame) -> PopulationSummary:
    """Обчислює агреговані лічильники неконкурентної генеральної сукупності."""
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
    """Обчислює розподіл неконкурентних процедур та процедур понад порогом за кодами CPV5."""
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
    """Формує словник кількості надпорогових процедур у розрізі кодів CPV5."""
    return {str(row["cpv5"]): int(row["above_threshold"]) for row in counts.iter_rows(named=True)}


def _top(counts: pl.DataFrame, top_n: int) -> tuple[Cpv5Count, ...]:
    """Вибирає перелік найбільш масових груп CPV5 за обсягом неконкурентних закупівель."""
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
    """Формує впорядковані кроки формування кошика на основі присутніх у даних кодів CPV5."""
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
    """Обчислює кумулятивні варіанти кошика з оцінкою тривалості збору та відповідності ліміту."""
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

    fitting = [index for index, row in enumerate(rows) if row.fits_budget]
    chosen = fitting[-1] if fitting else 0
    return tuple(replace(row, chosen=index == chosen) for index, row in enumerate(rows))


def _homogeneity(silver: pl.LazyFrame, items: pl.LazyFrame, groups: Sequence[_Group]) -> tuple[UnitHomogeneity, ...]:
    """Визначає домінуючі коди одиниць виміру та рівень їх однорідності у товарних групах."""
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

        unit, hits = min(tally.items(), key=lambda pair: (-pair[1], pair[0]))
        result.append(
            UnitHomogeneity(
                group=group.label, items_with_unit=total, dominant_unit_code=unit, dominant_share=hits / total
            )
        )
    return tuple(result)


def compute_scope(silver_path: Path, items_path: Path, actual_rps: float, *, top_n: int = 20) -> ScopeReport:
    """Оцінює обсяг та часові витрати поглибленого збагачення на основі емпіричного темпу збору."""
    if actual_rps <= 0:
        raise SchemaError(f"actual_rps має бути додатним, отримано {actual_rps}")

    silver = _scan(silver_path, _SILVER_COLUMNS, _SILVER_SOURCE)
    items = _scan(items_path, _ITEM_COLUMNS, _ITEMS_SOURCE)
    _check_items_reference_silver(silver, items)

    counts = _counts(silver)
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


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Формує форматовані рядки таблиці у синтаксисі Markdown."""
    return [
        f"| {' | '.join(headers)} |",
        f"| {' | '.join(['---'] * len(headers))} |",
        *(f"| {' | '.join(row)} |" for row in rows),
    ]


def render_markdown(report: ScopeReport) -> str:
    """Генерує фінальний звіт обґрунтування меж збагачення у форматі Markdown."""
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
        "за результатом виміру; вимір (правило порядку розширення вибірки) визначає лише межу "
        "розширення. Обрано останній крок, "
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
    """Генерує файл плану збору для неконкурентних процедур в межах обраного кошика CPV."""
    silver = _scan(silver_path, _SILVER_COLUMNS, _SILVER_SOURCE)
    codes = [str(code) for code in chosen_cpv5]

    selected = (
        silver.filter(_analytic_scope() & pl.col("cpv5").is_in(codes)).select("id").unique().sort("id").collect()
        if codes
        else pl.DataFrame({"id": []}, schema={"id": pl.String})
    )
    tender_ids = [str(value) for value in selected.get_column("id").to_list()]
    write_plan(plan_path, tender_ids)
    return len(tender_ids)


def build_full_enrichment_plan(silver_path: Path, plan_path: Path) -> int:
    """Генерує файл повного плану збору для всіх неконкурентних процедур без обмеження за CPV."""
    silver = _scan(silver_path, _SILVER_COLUMNS, _SILVER_SOURCE)
    selected = silver.filter(_analytic_scope()).select("id").unique().sort("id").collect()
    tender_ids = [str(value) for value in selected.get_column("id").to_list()]
    write_plan(plan_path, tender_ids)
    return len(tender_ids)


def build_benchmark_plan(silver_path: Path, chosen_cpv5: Sequence[str], plan_path: Path) -> int:
    """Генерує файл плану збору для конкурентних процедур порівняння в межах обраного кошика CPV."""
    silver = _scan(silver_path, _SILVER_COLUMNS, _SILVER_SOURCE)
    codes = [str(code) for code in chosen_cpv5]

    selected = (
        silver.filter(_benchmark_scope() & pl.col("cpv5").is_in(codes)).select("id").unique().sort("id").collect()
        if codes
        else pl.DataFrame({"id": []}, schema={"id": pl.String})
    )
    tender_ids = [str(value) for value in selected.get_column("id").to_list()]
    write_plan(plan_path, tender_ids)
    return len(tender_ids)
