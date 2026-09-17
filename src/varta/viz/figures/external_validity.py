import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from varta.viz.figures.verification import BAR_COLOR, GRID_COLOR, _percent_tick, _save

_LABEL_SIZE: Final = 10
_TICK_SIZE: Final = 9
_CURVE_WIDTH: Final = 1.6
_BASELINE_WIDTH: Final = 1.0
_AXIS_TICKS: Final = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


@dataclass(slots=True, frozen=True)
class _CurvePoint:
    """Точка кривої накопичення: переглянута частка рангу і зібрана в ній частка встановлених порушень."""

    population_share: float
    capture_share: float


def plot_cumulative_capture(metrics_path: Path, out_dir: Path, dpi: int = 300) -> tuple[Path, Path]:
    """Рисунок 3.х: накопичена частка встановлених ДАСУ порушень за спаданням нашого рангу.

    Вісь X - частка МІЧЕНОЇ підмножини (промоніторених процедур зі скорованої популяції), не всієї
    скорованої популяції: ground truth існує лише для мічених рядків, тож "перші k %" тут означає
    k % найвищих за рангом серед промоніторених, а не k % усього масиву. Підпис несе n явно - без
    нього число з рисунка, перенесене в текст, читалося б як частка генеральної сукупності.
    """
    points = _read_cumulative_curve(metrics_path)
    n_labeled = _read_n_labeled(metrics_path)
    fig = Figure(figsize=(7.2, 5.4), layout="constrained")
    ax = fig.add_subplot()

    # Початок (0, 0) додається явно: без нього лінія стартує з першого міченого рядка і на лівому краю
    # показує захоплення там, де ще не переглянуто жодної процедури
    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        color=GRID_COLOR,
        linewidth=_BASELINE_WIDTH,
        linestyle="--",
        label="Випадковий порядок перегляду",
    )
    ax.plot(
        [0.0, *(point.population_share for point in points)],
        [0.0, *(point.capture_share for point in points)],
        color=BAR_COLOR,
        linewidth=_CURVE_WIDTH,
        label="Порядок за спаданням композитного балу",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(list(_AXIS_TICKS))
    ax.set_yticks(list(_AXIS_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(_percent_tick))
    ax.yaxis.set_major_formatter(FuncFormatter(_percent_tick))
    ax.set_xlabel(_x_label(n_labeled), fontsize=_LABEL_SIZE)
    ax.set_ylabel("Накопичена частка виявлених порушень, %", fontsize=_LABEL_SIZE)
    ax.legend(loc="lower right", fontsize=_TICK_SIZE, frameon=False)
    _style_axes(ax)

    return _save(fig, out_dir, "рисунок_3_х_kryva_nakopychenoi_chastky", dpi)


def _x_label(n_labeled: int) -> str:
    """Підпис осі X із явним обсягом міченої підмножини - population_share тут не про генеральну сукупність."""
    return f"Частка мічених процедур за спаданням рангу (n = {n_labeled}), %"


def _read_n_labeled(metrics_path: Path) -> int:
    """Обсяг міченої підмножини з reports/metrics/external_validity.json - для підпису осі X."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    return int(payload["n_labeled"])


def _read_cumulative_curve(metrics_path: Path) -> list[_CurvePoint]:
    """Читає криву накопичення з reports/metrics/external_validity.json.

    Порожня крива - не порожній рисунок: у перетині міток ДАСУ зі скорованою популяцією немає жодного
    addressed, тому знаменник накопиченої частки нульовий і кривої не існує.
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    curve = payload["cumulative_curve"]
    if not curve:
        raise ValueError(
            f"{metrics_path.name}: cumulative_curve порожня - у міченій підмножині немає жодного addressed, "
            "крива накопиченої частки не будується"
        )
    return [
        _CurvePoint(population_share=float(point["population_share"]), capture_share=float(point["capture_share"]))
        for point in curve
    ]


def _style_axes(ax: Axes) -> None:
    """Сітка за обома осями (обидві - частки) і без верхньої та правої рамки."""
    ax.grid(color=GRID_COLOR, linewidth=0.5, linestyle=":")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=_TICK_SIZE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
