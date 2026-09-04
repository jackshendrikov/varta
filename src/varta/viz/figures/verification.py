import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter

BAR_COLOR: Final = "#3D6A9E"
ERROR_COLOR: Final = "#000000"
GRID_COLOR: Final = "#B0B0B0"

_HASH_SALT: Final = "varta"
_LABEL_SIZE: Final = 10
_TICK_SIZE: Final = 9
_ANNOTATION_SIZE: Final = 8
_BAR_HEIGHT: Final = 0.62
_CAP_SIZE: Final = 2.5
_VALUE_DIGITS: Final = 3
_MAX_DECIMALS: Final = 6
_AGREEMENT_X_MAX: Final = 1.48
_CENSUS_X_MAX: Final = 3.0

_FIELD_LABELS: Final[dict[str, str]] = {
    "tender_value": "Очікувана вартість",
    "award_value": "Сума договору",
    "supplier_id": "Код постачальника",
    "buyer_id": "Код замовника",
    "main_cpv_code": "Код CPV, повний",
    "main_cpv_4_digit": "Код CPV, група",
    "published_date_vs_api_date": "Дата публікації vs дата в API",
    "published_date_vs_date_created": "Дата публікації vs дата створення",
    "number_of_tenderers": "Кількість учасників",
    "number_of_bids": "Кількість пропозицій",
    "procurement_method": "Вид закупівлі",
    "main_procurement_category": "Категорія предмета",
}


@dataclass(slots=True, frozen=True)
class _Bar:
    """Стовпчик вибіркової оцінки: підпис, точкова оцінка, межі інтервалу Вілсона й примітка до анотації."""

    label: str
    point: float
    ci_low: float
    ci_high: float
    note: str | None = None


@dataclass(slots=True, frozen=True)
class _CensusBar:
    """Стовпчик суцільного перепису: підпис і точна частка, для якої похибки вибірки не існує."""

    label: str
    share: float


@dataclass(slots=True, frozen=True)
class _CensusSeries:
    """Частки типів процедур за переписом разом із періодом, за який перепис побудовано."""

    bars: list[_CensusBar]
    period: str


def plot_field_agreement(metrics_path: Path, out_dir: Path, dpi: int = 300) -> tuple[Path, Path]:
    """Рисунок 3.1: частка збігу каркаса з первинним джерелом за полями, з інтервалами Вілсона."""
    bars = _read_field_agreement(metrics_path)
    fig = Figure(figsize=(9.0, 0.46 * len(bars) + 1.6), layout="constrained")
    ax = fig.add_subplot()
    positions = list(range(len(bars)))

    ax.barh(
        positions,
        [bar.point for bar in bars],
        height=_BAR_HEIGHT,
        color=BAR_COLOR,
        xerr=_error_bounds(bars),
        ecolor=ERROR_COLOR,
        capsize=_CAP_SIZE,
        error_kw={"elinewidth": 0.9},
    )
    for position, bar in zip(positions, bars, strict=True):
        ax.annotate(
            _annotation(bar),
            (bar.ci_high, position),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=_ANNOTATION_SIZE,
        )

    ax.set_yticks(positions, [bar.label for bar in bars], fontsize=_TICK_SIZE)
    ax.set_xlim(0.0, _AGREEMENT_X_MAX)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.set_major_formatter(FuncFormatter(_percent_tick))
    ax.set_xlabel("Частка збігу з даними API, %", fontsize=_LABEL_SIZE)
    ax.set_ylabel("Поле вибіркового каркаса", fontsize=_LABEL_SIZE)
    _style_axes(ax)

    return _save(fig, out_dir, "рисунок_3_1_uzhodzhenist", dpi)


def plot_method_type_distribution(metrics_path: Path, out_dir: Path, dpi: int = 300) -> tuple[Path, Path]:
    """Рисунок 3.2: частки типів процедур за суцільним переписом стрічки на логарифмічній шкалі."""
    series = _read_method_types(metrics_path)
    bars = series.bars
    # Розкид часток від 87 % до тисячних часток відсотка: на лінійній шкалі малі типи зливаються з віссю
    x_min = _decade_floor(min((bar.share for bar in bars), default=1.0))

    fig = Figure(figsize=(9.0, 0.46 * len(bars) + 1.6), layout="constrained")
    ax = fig.add_subplot()
    positions = list(range(len(bars)))

    ax.barh(positions, [bar.share - x_min for bar in bars], left=x_min, height=_BAR_HEIGHT, color=BAR_COLOR)
    for position, bar in zip(positions, bars, strict=True):
        ax.annotate(
            _percent(bar.share),
            (bar.share, position),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=_ANNOTATION_SIZE,
        )

    ax.set_xscale("log")
    ax.set_xlim(x_min, _CENSUS_X_MAX)
    ax.set_yticks(positions, [bar.label for bar in bars], fontsize=_TICK_SIZE)
    ax.xaxis.set_major_formatter(FuncFormatter(_percent_tick))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(f"Частка процедур у сукупності, % (перепис {series.period}, лог. шкала)", fontsize=_LABEL_SIZE)
    ax.set_ylabel("Тип процедури (procurementMethodType)", fontsize=_LABEL_SIZE)
    _style_axes(ax)

    return _save(fig, out_dir, "рисунок_3_2_rozpodil_procedur", dpi)


def _read_field_agreement(metrics_path: Path) -> list[_Bar]:
    """Читає частки збігу полів із reports/metrics/verification.json."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    bars = [
        _Bar(
            label=_field_label(item["field"]),
            point=float(item["agreement"]["share"]),
            ci_low=float(item["agreement"]["ci_low"]),
            ci_high=float(item["agreement"]["ci_high"]),
            note=_incomparable_note(int(item["counts"]["incomparable"]), int(item["total"])),
        )
        for item in payload["fields"]
    ]
    return _ascending(bars, lambda bar: bar.point)


def _read_method_types(metrics_path: Path) -> _CensusSeries:
    """Читає частки типів процедур із reports/metrics/population_estimates.json."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    distribution = payload["method_type_distribution"]
    # Блок містить і вибіркові оцінки, але їхня роль - звірка з переписом, тому на рисунок іде census_share
    bars = [_CensusBar(label=item["method_type"], share=float(item["census_share"])) for item in distribution["types"]]
    return _CensusSeries(bars=_ascending(bars, lambda bar: bar.share), period=_period(distribution["census_years"]))


def _field_label(field: str) -> str:
    """Український підпис поля; англійський ідентифікатор API у друкованому рисунку неприпустимий."""
    if field not in _FIELD_LABELS:
        raise KeyError(f"немає українського підпису для поля '{field}'")
    return _FIELD_LABELS[field]


def _incomparable_note(incomparable: int, total: int) -> str | None:
    """Приписка про непорівнянні записи: вони в знаменнику частки збігу, але розбіжністю не є."""
    if incomparable <= 0:
        return None
    return f"непорівнянно {_percent(incomparable / total, decimals=2)}"


def _annotation(bar: _Bar) -> str:
    """Текст біля стовпчика: частка збігу і, за наявності, частка непорівнянних записів."""
    value = _percent(bar.point, decimals=2)
    return value if bar.note is None else f"{value} ({bar.note})"


def _period(years: Sequence[int]) -> str:
    """Період перепису як діапазон років; перепис за один рік подається одним числом."""
    first, last = min(years), max(years)
    return str(first) if first == last else f"{first}–{last}"


def _ascending[BarT: (_Bar, _CensusBar)](bars: list[BarT], value: Callable[[BarT], float]) -> list[BarT]:
    """Впорядковує стовпчики за зростанням частки: у barh нульова позиція знизу, тож найбільша частка згори."""
    return sorted(bars, key=lambda bar: (-value(bar), bar.label))[::-1]


def _error_bounds(bars: list[_Bar]) -> list[list[float]]:
    """Несиметричні відрізки похибки (низ, верх) відносно точкової оцінки."""
    return [[max(0.0, bar.point - bar.ci_low) for bar in bars], [max(0.0, bar.ci_high - bar.point) for bar in bars]]


def _decade_floor(value: float) -> float:
    """Найближча знизу степінь десяти - ліва межа логарифмічної шкали."""
    return float(10 ** math.floor(math.log10(value)))


def _percent(share: float, decimals: int | None = None) -> str:
    """Форматує частку як відсоток за українською типографікою (десяткова кома)."""
    percent = share * 100.0
    # Частки різняться на чотири порядки, тому кількість знаків задається значущими цифрами, а не константою
    digits = decimals if decimals is not None else _significant_decimals(percent, _VALUE_DIGITS)
    return f"{percent:.{digits}f}".replace(".", ",") + " %"


def _percent_tick(value: float, _position: float) -> str:
    """Формат поділки осі часток: поділки логарифмічної шкали - степені десяти, тож вистачає однієї цифри."""
    return _percent(value, _significant_decimals(value * 100.0, 1))


def _significant_decimals(percent: float, digits: int) -> int:
    """Кількість знаків після коми, щоб лишилося задане число значущих цифр."""
    if percent <= 0.0:
        return 0
    exponent = math.floor(round(math.log10(percent), 9))
    return min(_MAX_DECIMALS, max(0, digits - 1 - exponent))


def _style_axes(ax: Axes) -> None:
    """Спільне оформлення: сітка лише за віссю часток, без верхньої та правої рамки."""
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.5, linestyle=":")
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=_TICK_SIZE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig: Figure, out_dir: Path, stem: str, dpi: int) -> tuple[Path, Path]:
    """Зберігає растровий PNG і векторний SVG; dpi стосується лише PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    with matplotlib.rc_context({"svg.hashsalt": _HASH_SALT}):
        fig.savefig(png_path, format="png", dpi=dpi)
        fig.savefig(svg_path, format="svg", metadata={"Date": None})
    return png_path, svg_path
