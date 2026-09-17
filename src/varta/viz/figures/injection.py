import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

LINE_COLOR: Final = "#3D6A9E"
SPREAD_COLOR: Final = "#9DB8D6"
GRID_COLOR: Final = "#B0B0B0"

_HASH_SALT: Final = "varta"
_LABEL_SIZE: Final = 9
_TICK_SIZE: Final = 8
_TITLE_SIZE: Final = 10
_MARKER_SIZE: Final = 4
_LINE_WIDTH: Final = 1.4
_SPREAD_ALPHA: Final = 0.35
_Y_MAX: Final = 1.06
_PANEL_WIDTH: Final = 3.1
_PANEL_HEIGHT: Final = 3.0
_MAX_DECIMALS: Final = 2

_PATTERN_TITLES: Final[dict[str, str]] = {
    "splitting": "Дроблення договору",
    "threshold_shift": "Зсув суми під поріг",
    "price_markup": "Завищення одиничної ціни",
}


@dataclass(slots=True, frozen=True)
class _Point:
    """Точка кривої: інтенсивність, середня повнота по seed і крайні значення розкиду."""

    intensity: float
    recall_mean: float
    recall_min: float
    recall_max: float


@dataclass(slots=True, frozen=True)
class _Curve:
    """Крива одного патерну разом із підписом осі інтенсивності."""

    title: str
    intensity_unit: str
    points: tuple[_Point, ...]


def plot_injection_curve(metrics_path: Path, out_dir: Path, dpi: int = 300) -> tuple[Path, Path]:
    """Рисунок 3.3: повнота виявлення як функція інтенсивності патерну, по одній панелі на патерн."""
    curves = _read_curves(metrics_path)
    fig = Figure(figsize=(_PANEL_WIDTH * len(curves), _PANEL_HEIGHT), layout="constrained")
    axes = fig.subplots(1, len(curves), squeeze=False)[0]

    for ax, curve in zip(axes, curves, strict=True):
        _draw(ax, curve)
        # Частка виявлених читається лише на крайній лівій панелі: підпис на кожній дублював би вісь
        ax.set_ylabel("Повнота виявлення, %" if curve is curves[0] else "", fontsize=_LABEL_SIZE)

    return _save(fig, out_dir, "рисунок_3_3_kryva_povnoty", dpi)


def _draw(ax: Axes, curve: _Curve) -> None:
    """Малює одну панель: середня повнота лінією, розкид по seed - смугою між мінімумом і максимумом."""
    positions = list(range(len(curve.points)))
    # Рівні інтенсивності нерівномірні (0,1 % ... 10 %), тому вісь категорійна, а справжні значення - у поділках
    ax.fill_between(
        positions,
        [point.recall_min for point in curve.points],
        [point.recall_max for point in curve.points],
        color=SPREAD_COLOR,
        alpha=_SPREAD_ALPHA,
        linewidth=0.0,
    )
    ax.plot(
        positions,
        [point.recall_mean for point in curve.points],
        color=LINE_COLOR,
        linewidth=_LINE_WIDTH,
        marker="o",
        markersize=_MARKER_SIZE,
    )

    ax.set_xticks(positions, [_number(point.intensity) for point in curve.points], fontsize=_TICK_SIZE)
    ax.set_ylim(0.0, _Y_MAX)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(FuncFormatter(_percent_tick))
    ax.set_xlabel(curve.intensity_unit, fontsize=_LABEL_SIZE)
    ax.set_title(curve.title, fontsize=_TITLE_SIZE)
    _style_axes(ax)


def _read_curves(metrics_path: Path) -> tuple[_Curve, ...]:
    """Читає криві повноти з reports/metrics/injection.json."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    return tuple(
        _Curve(
            title=_pattern_title(item["pattern"]),
            intensity_unit=str(item["intensity_unit"]),
            points=tuple(
                _Point(
                    intensity=float(point["intensity"]),
                    recall_mean=float(point["recall_mean"]),
                    recall_min=float(point["recall_min"]),
                    recall_max=float(point["recall_max"]),
                )
                for point in item["points"]
            ),
        )
        for item in payload["patterns"]
    )


def _pattern_title(pattern: str) -> str:
    """Український підпис панелі; англійський ідентифікатор патерну в друкованому рисунку неприпустимий."""
    if pattern not in _PATTERN_TITLES:
        raise KeyError(f"немає українського підпису для патерну '{pattern}'")
    return _PATTERN_TITLES[pattern]


def _number(value: float) -> str:
    """Значення інтенсивності українською типографікою, без зайвих нулів після коми."""
    text = f"{value:.{_MAX_DECIMALS}f}".rstrip("0").rstrip(".")
    return (text or "0").replace(".", ",")


def _percent_tick(value: float, _position: float) -> str:
    """Формат поділки осі повноти: частка подається відсотком без дробової частини."""
    return f"{value * 100:.0f} %"


def _style_axes(ax: Axes) -> None:
    """Спільне оформлення: сітка лише за віссю повноти, без верхньої та правої рамки."""
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.5, linestyle=":")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=_TICK_SIZE)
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
