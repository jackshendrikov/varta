import typer

from varta.cli._common import not_implemented

app = typer.Typer(no_args_is_help=True, help="Вхідні дані та довідники")


@app.command("check-external")
def check_external() -> None:
    """Перевірка схеми й повноти довідників data/external/."""
    not_implemented("data check-external")
