from pathlib import Path
from typing import Any

from matplotlib.figure import Figure


def plot_engine_benchmark(report: dict[str, Any], output: Path, dpi: int = 180) -> Path:
    """Показує медіану часу та діапазон мін-макс трьох рушіїв."""
    engines = report["engines"]
    names = list(engines)
    medians = [float(engines[name]["median_seconds"]) for name in names]
    lower = [median - float(engines[name]["min_seconds"]) for name, median in zip(names, medians, strict=True)]
    upper = [float(engines[name]["max_seconds"]) - median for name, median in zip(names, medians, strict=True)]
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.add_subplot()
    ax.barh(names, medians, xerr=[lower, upper], color="#18778a", error_kw={"ecolor": "#242a35", "capsize": 3})
    ax.set_xlabel("Час, с; риска - мін-макс повторів")
    ax.set_title(f"Порівняння рушіїв · {report['n_rows']:,} рядків · {report['repeats']} повтори")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi)
    return output
