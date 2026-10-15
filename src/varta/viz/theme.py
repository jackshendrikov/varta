from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.patheffects as pe

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.text import Text

INK = "#14262e"
TEAL = "#087f79"
TEAL_DEEP = "#0a4f52"
TEAL_MID = "#4aa89f"
TEAL_LIGHT = "#a7d6cc"
TEAL_PALE = "#e4f2ef"
SLATE = "#587087"
SLATE_LIGHT = "#c9d4dc"
GRID = "#e3eaec"
BAND = "#f4f8f8"

_NBSP = " "
_FONTS = ["Segoe UI", "DejaVu Sans"]


def fmt(value: float, digits: int = 0) -> str:
    """Форматує число з десятковою комою та нерозривним пробілом між тисячами."""
    text = f"{value:,.{digits}f}".replace(",", _NBSP).replace(".", ",")
    return text.replace("-", "−")


@contextmanager
def figure_style() -> Iterator[None]:
    """Застосовує єдиний стиль рисунків лише на час їх побудови."""
    params = {
        "font.family": _FONTS,
        "font.size": 14.5,
        "axes.labelsize": 15,
        "axes.labelcolor": INK,
        "axes.labelpad": 12,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "xtick.color": SLATE,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "xtick.major.pad": 9,
        "ytick.major.pad": 10,
        "text.color": INK,
        "axes.edgecolor": SLATE_LIGHT,
        "axes.linewidth": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "axes.axisbelow": True,
        "legend.fontsize": 14,
        "legend.frameon": False,
        "hatch.linewidth": 1.0,
        "axes.unicode_minus": True,
    }
    with mpl.rc_context(params):  # type: ignore[arg-type]  # ключі rcParams типізовано Literal-ами
        yield


def save_png(fig: Figure, out_dir: Path, stem: str) -> Path:
    """Зберігає рисунок у PNG 300 dpi з рівними полями навколо вмісту."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    return path


def halo(text: Text, color: str = "white", width: float = 3.5) -> None:
    """Обводить підпис кольором тла, щоб лінії під ним не заважали читанню."""
    text.set_path_effects([pe.withStroke(linewidth=width, foreground=color)])


def dot_ci(
    ax: Axes,
    x: float,
    y: float,
    lo: float,
    hi: float,
    *,
    color: str,
    marker: str,
    size: float = 11,
    horizontal: bool = True,
    lw: float = 3.2,
) -> None:
    """Малює точку з товстим довірчим інтервалом і капами на кінцях."""
    if horizontal:
        ax.plot([lo, hi], [y, y], color=color, lw=lw, alpha=0.38, solid_capstyle="round", zorder=2)
        for edge in (lo, hi):
            ax.plot([edge, edge], [y - 0.07, y + 0.07], color=color, lw=1.8, zorder=2)
    else:
        ax.plot([x, x], [lo, hi], color=color, lw=lw, alpha=0.38, solid_capstyle="round", zorder=2)
        for edge in (lo, hi):
            ax.plot([x - 0.045, x + 0.045], [edge, edge], color=color, lw=1.8, zorder=3)
    ax.plot(x, y, marker=marker, ms=size, mfc=color, mec="white", mew=1.8, color=color, zorder=4)


def panel_title(ax: Axes, text: str) -> None:
    """Підписує панель над її лівим краєм."""
    ax.text(0.0, 1.06, text, transform=ax.transAxes, fontsize=15.5, fontweight="semibold", va="bottom")
