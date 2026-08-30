from typing import Annotated

import typer

from varta.cli._common import not_implemented

app = typer.Typer(no_args_is_help=True, help="Рисунки й таблиці дисертації")


@app.command()
def figures(dpi: Annotated[int, typer.Option("--dpi", help="Роздільність рисунків")] = 300) -> None:
    """Згенерувати reports/figures/*.png."""
    not_implemented(f"viz figures --dpi {dpi}")


@app.command()
def tables() -> None:
    """Згенерувати reports/tables/*.md."""
    not_implemented("viz tables")
