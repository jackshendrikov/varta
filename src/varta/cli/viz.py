from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from varta.cli._common import not_implemented
from varta.core.exceptions import VartaError
from varta.core.pipeline import pipeline_step
from varta.viz.figures import FIGURES, FigureInputs, generate_figures

if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Рисунки й таблиці дисертації")


@pipeline_step("figures")
def _figures(reports_dir: Path, models_dir: Path, only: frozenset[str] | None) -> tuple[Path, ...]:
    """Будує рисунки розділу з готових метрик без нових обчислень."""
    return tuple(generate_figures(FigureInputs(reports_dir, models_dir), reports_dir / "figures", only))


@app.command()
def figures(
    ctx: typer.Context,
    only: Annotated[list[str] | None, typer.Option("--only", help=f"Рисунки: {', '.join(FIGURES)}")] = None,
) -> None:
    """Генерує PNG 300 dpi для розділу результатів із reports/metrics і models."""
    settings: Settings = ctx.obj
    reports_dir = settings.paths.reports_dir
    try:
        written = _figures(reports_dir, reports_dir.parent / "models", frozenset(only) if only else None)
    except (VartaError, KeyError) as exc:
        typer.echo(f"Figures: не вдалося побудувати рисунки: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo("Figures: записано " + ", ".join(str(path) for path in written))


@app.command()
def tables() -> None:
    """Генерує підсумкові Markdown-таблиці для розділу результатів."""
    not_implemented("viz tables")
