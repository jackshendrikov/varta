import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from varta.viz.figures.verification import BAR_COLOR, ERROR_COLOR, GRID_COLOR, _percent_tick, _save

_LABEL_SIZE: Final = 10
_TICK_SIZE: Final = 9
_MARKER_SIZE: Final = 5
_CAP_SIZE: Final = 3.0
_BASELINE_WIDTH: Final = 1.0
_AXIS_TICKS: Final = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


@dataclass(slots=True, frozen=True)
class _PrecisionPoint:
    """P@k на одному k разом із межами бутстреп-інтервалу."""

    k: int
    precision: float
    low: float
    high: float


@dataclass(slots=True, frozen=True)
class _PrecisionSeries:
    """Точки P@k і база порівняння: частка позитивних у тому самому міченому перетині."""

    points: tuple[_PrecisionPoint, ...]
    positive_rate: float
    n_labeled: int
    test_year: int


def plot_precision_stability(metrics_path: Path, out_dir: Path, dpi: int = 300) -> tuple[Path, Path]:
    """Рисунок 3.х: точність на перших k балу вітрини з бутстреп-інтервалом проти базової частки перетину.

    База порівняння - частка позитивних у тому самому міченому перетині: без неї точність на перших k
    читається як якість відбору навіть тоді, коли вона лише повторює поширеність позитивного класу.
    """
    series = _read_precision(metrics_path)
    fig = Figure(figsize=(6.4, 4.6), layout="constrained")
    ax = fig.add_subplot()
    positions = list(range(len(series.points)))

    ax.axhline(
        series.positive_rate,
        color=GRID_COLOR,
        linewidth=_BASELINE_WIDTH,
        linestyle="--",
        label="Базова частка позитивних у міченому перетині",
    )
    # Рівні k нерівномірні (100, 500, 1000), тому вісь категорійна, а справжні значення - у поділках
    ax.errorbar(
        positions,
        [point.precision for point in series.points],
        yerr=[
            [max(0.0, point.precision - point.low) for point in series.points],
            [max(0.0, point.high - point.precision) for point in series.points],
        ],
        fmt="o",
        color=BAR_COLOR,
        ecolor=ERROR_COLOR,
        markersize=_MARKER_SIZE,
        capsize=_CAP_SIZE,
        elinewidth=0.9,
        label="Точність на перших k, 95 % бутстреп-інтервал",
    )

    ax.set_xticks(positions, [str(point.k) for point in series.points], fontsize=_TICK_SIZE)
    ax.set_xlim(-0.5, len(positions) - 0.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(list(_AXIS_TICKS))
    ax.yaxis.set_major_formatter(FuncFormatter(_percent_tick))
    ax.set_xlabel(_x_label(series.n_labeled, series.test_year), fontsize=_LABEL_SIZE)
    ax.set_ylabel("Точність на перших k, %", fontsize=_LABEL_SIZE)
    ax.legend(loc="upper right", fontsize=_TICK_SIZE, frameon=False)
    _style_axes(ax)

    return _save(fig, out_dir, "рисунок_3_х_stabilnist", dpi)


def _x_label(n_labeled: int, test_year: int) -> str:
    """Підпис осі X з явним обсягом міченого перетину: точність стосується його, а не всієї сукупності."""
    return f"Кількість перших процедур рангу k (мічений перетин {test_year} року, n = {n_labeled})"


def _read_precision(metrics_path: Path) -> _PrecisionSeries:
    """Читає блок precision_at_k з reports/metrics/robustness.json; без жодної точки рисунка немає."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    block = payload["precision_at_k"]
    points = tuple(
        _PrecisionPoint(
            k=int(point["k"]),
            precision=float(point["precision"]),
            low=float(point["ci95"]["low"]),
            high=float(point["ci95"]["high"]),
        )
        for point in block["points"]
    )
    if not points:
        raise ValueError(
            f"{metrics_path.name}: precision_at_k.points порожній - жодне k не вміщується в мічений перетин"
        )
    return _PrecisionSeries(
        points=points,
        positive_rate=float(block["positive_rate"]),
        n_labeled=int(block["n_labeled"]),
        test_year=int(block["test_year"]),
    )


def _style_axes(ax: Axes) -> None:
    """Сітка лише за віссю точності, без верхньої та правої рамки."""
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.5, linestyle=":")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=_TICK_SIZE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
