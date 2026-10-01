import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Final

import polars as pl

from varta.core.config import PipelineSettings
from varta.core.error_text import brief_exception as _brief
from varta.core.exceptions import IngestError, SchemaError
from varta.core.math_utils import safe_share
from varta.domain.constants import KOPIYKAS_PER_UAH, Z_95_ROUNDED

Z_95: Final = Z_95_ROUNDED
PRIOR_NONCOMPETITIVE_SHARE: Final = 0.91
WORST_CASE_SHARE: Final = 0.5
MIN_STRATUM_SIZE: Final = 30

_VALUE_SCALE: Final = 6

_FRAME_COLUMNS: Final[tuple[str, ...]] = (
    "tender_id",
    "year",
    "procurement_method",
    "tender_value",
    "currency",
    "published_date",
)
_FRAME_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "tender_id": pl.Utf8,
    "year": pl.Int32,
    "procurement_method": pl.Utf8,
    # Читання Decimal захищає від похибок округлення float при розбитті на цінові кошики
    "tender_value": pl.Decimal(precision=None, scale=_VALUE_SCALE),
    "currency": pl.Utf8,
    "published_date": pl.Utf8,
}
STRATUM_KEYS: Final[list[str]] = ["year", "procurement_method", "price_bin_floor", "price_bin"]
_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({"tender_id", "year", "procurement_method"})

_FRAME_CURRENCY: Final = "UAH"
_KOPIYKAS_PER_UAH: Final = KOPIYKAS_PER_UAH

_THRESHOLD_COLUMNS: Final[tuple[str, ...]] = ("valid_from", "valid_to", "buyer_kind", "threshold_uah")
_THRESHOLD_SCHEMA: Final[dict[str, pl.DataType | type[pl.DataType]]] = {
    "valid_from": pl.Date,
    "valid_to": pl.Date,
    "buyer_kind": pl.Utf8,
    "threshold_uah": pl.Int64,
}
_GENERAL_BUYER_KIND: Final = "general"
_NO_THRESHOLDS_LABEL: Final = "без порогів"
_ONE_DAY: Final = timedelta(days=1)

_U64_MASK: Final = 0xFFFF_FFFF_FFFF_FFFF

type _ThresholdRow = tuple[date, date | None, int]


@dataclass(slots=True, frozen=True)
class Regime:
    """Зберігає межі періоду дії регуляторних порогів та відповідні цінові інтервали."""

    start: date
    end: date | None
    thresholds_uah: tuple[int, ...]

    @property
    def bins(self) -> tuple[tuple[int, str], ...]:
        """Обчислює нижні межі в копійках і текстові підписи цінових інтервалів."""
        if not self.thresholds_uah:
            return ((0, _NO_THRESHOLDS_LABEL),)
        marks = [_format_uah(value) for value in self.thresholds_uah]
        edges = [value * _KOPIYKAS_PER_UAH for value in self.thresholds_uah]
        middle = [(edges[index], f"{marks[index]}–{marks[index + 1]}") for index in range(len(edges) - 1)]
        return (0, f"<{marks[0]}"), *middle, (edges[-1], f"≥{marks[-1]}")

    @property
    def period(self) -> str:
        """Формує текстове представлення діапазону дат дії режиму."""
        return f"{self.start.isoformat()} – {self.end.isoformat()}" if self.end else f"з {self.start.isoformat()}"


@dataclass(slots=True, frozen=True)
class _FrameCounts:
    """Фіксує лічильники оброблених та виключених рядків вибіркового каркаса."""

    source_rows: int
    duplicate_id: int
    non_uah: int
    invalid_value: int
    unknown_period: int


@dataclass(slots=True, frozen=True)
class Stratum:
    """Містить параметри страти, генеральну сукупність та обсяг алокованої вибірки."""

    year: int
    procurement_method: str
    price_bin: str
    population: int
    allocated: int


@dataclass(slots=True, frozen=True)
class SamplingPlan:
    """Зберігає сформований план вибірки процедур та детальну статистику фільтрації."""

    strata: tuple[Stratum, ...]
    tender_ids: tuple[str, ...]
    source_rows: int
    frame_rows: int
    excluded_duplicate_id: int
    excluded_non_uah: int
    excluded_invalid_value: int
    excluded_unknown_period: int
    requested_size: int

    @property
    def non_uah_share(self) -> float:
        """Обчислює відсоток процедур з негривневою валютою від загального обсягу джерела."""
        return _share(self.excluded_non_uah, self.source_rows)

    @property
    def invalid_value_share(self) -> float:
        """Обчислює відсоток процедур із некоректною сумою від загального обсягу джерела."""
        return _share(self.excluded_invalid_value, self.source_rows)


def required_sample_size(e: float, z: float, p: float) -> int:
    """Розраховує мінімально необхідний обсяг вибірки за формулою Кокрана."""
    if e <= 0 or z <= 0 or not 0.0 <= p <= 1.0:
        raise ValueError("required_sample_size: очікується e > 0, z > 0 і p у межах [0, 1]")
    return math.ceil(z**2 * p * (1.0 - p) / e**2)


def build_verification_plan(
    frame_paths: Sequence[Path],
    thresholds_path: Path,
    settings: PipelineSettings,
    plan_path: Path,
    design_report_path: Path,
) -> SamplingPlan:
    """Будує план стратифікованої вибірки, зберігає plan.jsonl і звіт про дизайн."""
    regimes = read_regimes(thresholds_path)
    frame, counts = _read_frame(frame_paths, regimes)
    if frame.height == 0:
        raise IngestError(
            f"Каркас вибірки порожній після виключень: повторні {counts.duplicate_id}, "
            f"не в гривні {counts.non_uah}, з невизначеною вартістю {counts.invalid_value}, "
            f"поза довідником порогів {counts.unknown_period}"
        )

    target = min(settings.verification_sample_size, frame.height)
    sizes = frame.group_by(STRATUM_KEYS).len(name="population").sort(STRATUM_KEYS)
    populations: list[int] = sizes["population"].to_list()
    allocation = _allocate(populations, target, MIN_STRATUM_SIZE)
    sizes = sizes.with_columns(pl.Series("allocated", allocation, dtype=pl.Int64))

    plan = SamplingPlan(
        strata=_strata(sizes),
        tender_ids=_select(frame, sizes, settings.pipeline_seed),
        source_rows=counts.source_rows,
        frame_rows=frame.height,
        excluded_duplicate_id=counts.duplicate_id,
        excluded_non_uah=counts.non_uah,
        excluded_invalid_value=counts.invalid_value,
        excluded_unknown_period=counts.unknown_period,
        requested_size=settings.verification_sample_size,
    )
    write_plan(plan_path, plan.tender_ids)
    _write_design_report(design_report_path, frame_paths, thresholds_path, regimes, settings, plan)
    return plan


def _read_thresholds(thresholds_path: Path) -> tuple[_ThresholdRow, ...]:
    """Зчитує та валідує періоди порогів для загальної категорії замовників із CSV-файлу."""
    if not thresholds_path.exists():
        raise IngestError(f"Довідник порогів не знайдено: {thresholds_path}")

    try:
        table = (
            pl.read_csv(thresholds_path, schema_overrides=_THRESHOLD_SCHEMA, infer_schema_length=0)
            .select(_THRESHOLD_COLUMNS)
            .filter(pl.col("buyer_kind") == _GENERAL_BUYER_KIND)
        )
    except pl.exceptions.ColumnNotFoundError as exc:
        raise SchemaError(f"Довідник порогів: бракує потрібної колонки ({exc})") from exc
    except pl.exceptions.NoDataError as exc:
        raise SchemaError(f"Довідник порогів порожній: {thresholds_path}") from exc
    except pl.exceptions.ComputeError as exc:
        raise SchemaError(f"Довідник порогів: комірка не читається як очікуваний тип ({_brief(exc)})") from exc

    if table.height == 0:
        raise SchemaError(f"Довідник порогів: немає жодного рядка з buyer_kind = {_GENERAL_BUYER_KIND}")
    if table["valid_from"].null_count() or table["threshold_uah"].null_count():
        raise SchemaError("Довідник порогів: порожні valid_from або threshold_uah")

    return tuple((row["valid_from"], row["valid_to"], int(row["threshold_uah"])) for row in table.iter_rows(named=True))


def read_regimes(thresholds_path: Path) -> tuple[Regime, ...]:
    """Формує послідовність регуляторних режимів із незмінним набором порогових значень."""
    rows = _read_thresholds(thresholds_path)
    changes = sorted({row[0] for row in rows} | {row[1] + _ONE_DAY for row in rows if row[1] is not None})

    regimes: list[Regime] = []
    for index, start in enumerate(changes):
        end = changes[index + 1] - _ONE_DAY if index + 1 < len(changes) else None
        covering = [row for row in rows if row[0] <= start and (row[1] is None or start <= row[1])]
        if not covering:
            continue
        thresholds = tuple(sorted({row[2] for row in covering if row[2] > 0}))
        regimes.append(Regime(start=start, end=end, thresholds_uah=thresholds))
    return tuple(regimes)


def _read_frame(frame_paths: Sequence[Path], regimes: Sequence[Regime]) -> tuple[pl.DataFrame, _FrameCounts]:
    """Завантажує каркас вибірки із CSV, валідує колонки та відфільтровує непридатні процедури."""
    if not frame_paths:
        raise IngestError("Каркас вибірки: не задано жодного файлу")
    missing = [path for path in frame_paths if not path.exists()]
    if missing:
        raise IngestError(f"Каркас вибірки не знайдено: {', '.join(str(path) for path in missing)}")

    try:
        source = (
            pl.scan_csv(list(frame_paths), schema_overrides=_FRAME_SCHEMA, infer_schema_length=0)
            .select(_FRAME_COLUMNS)
            .collect()
        )
    except pl.exceptions.ColumnNotFoundError as exc:
        raise SchemaError(f"Каркас вибірки: бракує потрібної колонки ({exc})") from exc
    except pl.exceptions.NoDataError as exc:
        raise IngestError("Каркас вибірки порожній: у джерелі немає жодного рядка") from exc
    except pl.exceptions.ComputeError as exc:
        raise SchemaError(f"Каркас вибірки: комірка не читається як очікуваний тип ({_brief(exc)})") from exc

    if source.height == 0:
        raise IngestError("Каркас вибірки порожній: у джерелі немає жодного рядка")

    unique_rows = source.unique(subset=["tender_id"], keep="first", maintain_order=True)
    published_day = pl.col("published_date").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False)

    try:
        in_uah = unique_rows.filter(pl.col("currency") == _FRAME_CURRENCY).with_columns(
            _value_kopiykas(), published_day.alias("published_day")
        )
    except (pl.exceptions.ComputeError, pl.exceptions.InvalidOperationError) as exc:
        raise SchemaError(f"Каркас вибірки: вартість не переводиться в копійки ({_brief(exc)})") from exc

    valued = in_uah.filter(pl.col("value_kop").is_not_null() & (pl.col("value_kop") > 0))
    binned = valued.with_columns(price_bin_columns(regimes)).filter(pl.col("price_bin").is_not_null())

    frame = binned.select("tender_id", *STRATUM_KEYS)
    _require_complete_keys(frame)
    counts = _FrameCounts(
        source_rows=source.height,
        duplicate_id=source.height - unique_rows.height,
        non_uah=unique_rows.height - in_uah.height,
        invalid_value=in_uah.height - valued.height,
        unknown_period=valued.height - binned.height,
    )
    return frame, counts


def _value_kopiykas() -> pl.Expr:
    """Генерує вираз переведення гривень у цілі копійки через точне десяткове округлення."""
    return (pl.col("tender_value") * _KOPIYKAS_PER_UAH).round(0).cast(pl.Int64).alias("value_kop")


def price_bin_columns(regimes: Sequence[Regime]) -> tuple[pl.Expr, pl.Expr]:
    """Формує вирази визначення цінового інтервалу та його нижньої межі за датою публікації."""
    value = pl.col("value_kop")
    published = pl.col("published_day")
    label = pl.lit(None, dtype=pl.Utf8)
    floor = pl.lit(None, dtype=pl.Int64)

    for regime in regimes:
        in_regime = published >= pl.lit(regime.start)
        if regime.end is not None:
            in_regime = in_regime & (published <= pl.lit(regime.end))
        for lower, text in regime.bins:
            matched = in_regime & (value >= lower)
            label = pl.when(matched).then(pl.lit(text)).otherwise(label)
            floor = pl.when(matched).then(pl.lit(lower, dtype=pl.Int64)).otherwise(floor)
    return label.alias("price_bin"), floor.alias("price_bin_floor")


def _require_complete_keys(frame: pl.DataFrame) -> None:
    """Перевіряє відсутність пропусків в обов'язкових полях стратифікації."""
    counts = frame.select(pl.col(column).null_count().alias(column) for column in _REQUIRED_KEYS).row(0, named=True)
    empty = {column: int(value) for column, value in counts.items() if value}
    if empty:
        details = ", ".join(f"{column}: {number}" for column, number in empty.items())
        raise SchemaError(f"Каркас вибірки: порожні обов'язкові поля - {details}")


def _format_uah(amount: int) -> str:
    """Форматує ціле число гривень у компактний текстовий суфіксний вигляд."""
    for unit, suffix in ((1_000_000, "M"), (1_000, "k")):
        if amount >= unit:
            whole, rest = divmod(amount, unit)
            fraction = str(rest).zfill(len(str(unit)) - 1).rstrip("0")
            return f"{whole}.{fraction}{suffix}" if fraction else f"{whole}{suffix}"
    return str(amount)


def _allocate(populations: Sequence[int], target: int, minimum: int) -> list[int]:
    """Розподіляє цільовий розмір вибірки за стратами з урахуванням базового ліміту."""
    if target >= sum(populations):
        return list(populations)

    base = [min(minimum, population) for population in populations]
    if sum(base) > target:
        base = [0] * len(populations)

    capacity = [population - reserved for population, reserved in zip(populations, base, strict=True)]
    extra = _largest_remainder(capacity, target - sum(base))
    return [reserved + added for reserved, added in zip(base, extra, strict=True)]


def _largest_remainder(weights: Sequence[int], total: int) -> list[int]:
    """Пропорційно розподіляє цілочисельний ліміт за методом найбільших залишків Гамільтона."""
    pool = sum(weights)
    if total <= 0 or pool == 0:
        return [0] * len(weights)
    if total >= pool:
        return list(weights)

    quotas = [total * weight / pool for weight in weights]
    counts = [int(quota) for quota in quotas]
    order = sorted(range(len(weights)), key=lambda index: (-(quotas[index] - counts[index]), index))

    remainder = total - sum(counts)
    while remainder > 0:
        progressed = False
        for index in order:
            if remainder == 0:
                break
            if counts[index] < weights[index]:
                counts[index] += 1
                remainder -= 1
                progressed = True
        if not progressed:
            break
    return counts


def _strata(sizes: pl.DataFrame) -> tuple[Stratum, ...]:
    """Конвертує агреговані розміри страт у кортеж об'єктів `Stratum`."""
    return tuple(
        Stratum(
            year=int(row["year"]),
            procurement_method=str(row["procurement_method"]),
            price_bin=str(row["price_bin"]),
            population=int(row["population"]),
            allocated=int(row["allocated"]),
        )
        for row in sizes.iter_rows(named=True)
    )


def _select(frame: pl.DataFrame, sizes: pl.DataFrame, seed: int) -> tuple[str, ...]:
    """Виконує детермінований псевдовипадковий відбір ідентифікаторів у межах кожної страти."""
    draw_rank = pl.col("tender_id").hash(seed=seed & _U64_MASK).rank("ordinal").over(STRATUM_KEYS)
    selected = (
        frame.with_columns(draw_rank.alias("draw_rank"))
        .join(sizes.select([*STRATUM_KEYS, "allocated"]), on=STRATUM_KEYS, how="inner")
        .filter(pl.col("draw_rank") <= pl.col("allocated"))
        .select("tender_id")
        .sort("tender_id")
    )
    return tuple(selected["tender_id"].to_list())


def write_plan(plan_path: Path, tender_ids: Sequence[str]) -> None:
    """Атомарно зберігає список відібраних ідентифікаторів у JSONL-файл плану."""
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = plan_path.with_name(plan_path.name + ".tmp")
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
            for tender_id in tender_ids:
                handle.write(f"{json.dumps({'tender_id': tender_id}, ensure_ascii=False)}\n")
        temp_path.replace(plan_path)
    finally:
        temp_path.unlink(missing_ok=True)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Формує список рядків розмітки Markdown-таблиці з заголовком та даними."""
    return [
        f"| {' | '.join(headers)} |",
        f"| {' | '.join(['---'] * len(headers))} |",
        *(f"| {' | '.join(row)} |" for row in rows),
    ]


def _write_design_report(
    report_path: Path,
    frame_paths: Sequence[Path],
    thresholds_path: Path,
    regimes: Sequence[Regime],
    settings: PipelineSettings,
    plan: SamplingPlan,
) -> None:
    """Генерує та записує аналітичний звіт щодо параметрів дизайну вибірки у файл Markdown."""
    margin = settings.verification_margin_of_error
    prior = required_sample_size(margin, Z_95, PRIOR_NONCOMPETITIVE_SHARE)
    worst_case = required_sample_size(margin, Z_95, WORST_CASE_SHARE)
    selected = len(plan.tender_ids)
    sources = ", ".join(f"`{path.as_posix()}`" for path in frame_paths)

    def of_source(part: int) -> str:
        return f"{_share(part, plan.source_rows):.2f} %"

    header = [
        "# Дизайн верифікаційної вибірки",
        "",
        f"- Каркас: {sources}",
        f"- Довідник порогів: `{thresholds_path.as_posix()}`",
        f"- Seed: `{settings.pipeline_seed}`",
        f"- Заявлений обсяг (`VERIFICATION_SAMPLE_SIZE`): {plan.requested_size}",
        f"- Гранична похибка `e`: {margin}, `z` = {Z_95}, довірча імовірність 95 %",
        f"- Мінімум спостережень на страту: {MIN_STRATUM_SIZE}",
        "",
        "## Розрахунковий обсяг `n = z²·p(1−p)/e²`",
        "",
        *_markdown_table(
            ["`p`", "Походження `p`", "`n`"],
            [
                [
                    str(PRIOR_NONCOMPETITIVE_SHARE),
                    "попередня оцінка частки неконкурентних процедур з діагностичного прогону",
                    str(prior),
                ],
                [str(WORST_CASE_SHARE), "найгірший випадок", str(worst_case)],
            ],
        ),
        "",
        f"Таблиця довідкова: обидва `n` пораховано при поточній `e` = {margin}. Заявлений обсяг "
        f"`VERIFICATION_SAMPLE_SIZE` = {plan.requested_size} задається конфігурацією і жодному з них "
        "не дорівнює за побудовою; при фактичній частці, ближчій до 0.5, гранична похибка при "
        "незмінному обсязі більша.",
        "",
        "## Каркас",
        "",
        *_markdown_table(
            ["Показник", "Процедур", "Частка джерела"],
            [
                ["Рядків у джерелі", str(plan.source_rows), of_source(plan.source_rows)],
                [
                    "Виключено: повторний tender_id",
                    str(plan.excluded_duplicate_id),
                    of_source(plan.excluded_duplicate_id),
                ],
                [
                    f"Виключено: валюта не {_FRAME_CURRENCY}",
                    str(plan.excluded_non_uah),
                    of_source(plan.excluded_non_uah),
                ],
                [
                    "Виключено: вартість відсутня або не додатна",
                    str(plan.excluded_invalid_value),
                    of_source(plan.excluded_invalid_value),
                ],
                [
                    "Виключено: дата поза довідником порогів",
                    str(plan.excluded_unknown_period),
                    of_source(plan.excluded_unknown_period),
                ],
                ["Каркас після виключень", str(plan.frame_rows), of_source(plan.frame_rows)],
                ["Відібрано у вибірку", str(selected), of_source(selected)],
            ],
        ),
        "",
        "## Цінові інтервали",
        "",
        f"Межі не фіксовані: на кожну дату беруться `DISTINCT threshold_uah > 0` серед чинних рядків "
        f"`{thresholds_path.as_posix()}` із `buyer_kind = general`. Тому в межах одного року "
        "діють різні шкали.",
        "",
        "Страта визначається межею й підписом інтервалу, тому одна страта може містити процедури з різних "
        "режимів розкриття (`disclosure`), якщо межа й підпис збігаються. Для аналізу розриву в регулюванні "
        "`disclosure` резолвується окремо за записом із довідника, а не через страту вибірки.",
        "",
        *_markdown_table(
            ["Період", "Значущі пороги, грн", "Цінові інтервали"],
            [
                [
                    regime.period,
                    " · ".join(str(value) for value in regime.thresholds_uah) or "немає",
                    " · ".join(f"`{text}`" for _, text in regime.bins),
                ]
                for regime in regimes
            ],
        ),
        "",
        "## Страти",
        "",
        *_markdown_table(
            ["Рік", "Процедура", "Ціновий інтервал", "Обсяг", "Частка каркаса", "Відібрано"],
            [
                [
                    str(stratum.year),
                    stratum.procurement_method,
                    stratum.price_bin,
                    str(stratum.population),
                    f"{_share(stratum.population, plan.frame_rows):.2f} %",
                    str(stratum.allocated),
                ]
                for stratum in plan.strata
            ]
            + [["Разом", "", "", str(plan.frame_rows), "100.00 %", str(selected)]],
        ),
        "",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(header), encoding="utf-8", newline="\n")


def _share(part: int, whole: int) -> float:
    """Обчислює відсоткову частку безпечно до нульового знаменника."""
    return 100.0 * safe_share(part, whole)
