from typing import TYPE_CHECKING, Annotated

import typer

from varta.cli._common import not_implemented
from varta.db.base import Base
from varta.db.er import render_mermaid

if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Обслуговування бази даних")


@app.command()
def dump() -> None:
    """Створює резервну копію бази даних після успішного завантаження."""
    not_implemented("db dump")


@app.command(name="er-diagram")
def er_diagram(
    ctx: typer.Context,
    check: Annotated[bool, typer.Option("--check", help="Звірити наявний файл, не перезаписувати")] = False,
) -> None:
    """Генерує або валідує ER-діаграму у форматі Mermaid зі схеми ORM."""
    settings: Settings = ctx.obj
    target = settings.paths.reports_dir / "figures" / "er_diagram.mmd"
    rendered = render_mermaid(Base.metadata)

    if check:
        if not target.exists() or target.read_text(encoding="utf-8") != rendered:
            typer.echo(f"ER-діаграма застаріла або відсутня: {target}", err=True)
            raise typer.Exit(1)
        typer.echo(f"ER-діаграма актуальна: {target}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8", newline="\n")
    typer.echo(f"ER-діаграма записана: {target}")
