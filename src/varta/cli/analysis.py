from typing import Annotated

import typer

from varta.cli._common import not_implemented

app = typer.Typer(no_args_is_help=True, help="Аналіз і артефакти дисертації")


@app.command()
def profile() -> None:
    """Профілювання зрізу даних."""
    not_implemented("analysis profile")


@app.command()
def verify() -> None:
    """Звірка вибіркових оцінок із первинним джерелом."""
    not_implemented("analysis verify")


@app.command()
def benchmark(rows: Annotated[int, typer.Option("--rows", help="Кількість рядків для заміру")]) -> None:
    """Порівняння продуктивності обробників."""
    not_implemented(f"analysis benchmark --rows {rows}")


@app.command()
def metrics() -> None:
    """Перерахувати reports/metrics/*.json."""
    not_implemented("analysis metrics")
