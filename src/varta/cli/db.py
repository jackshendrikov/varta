import typer

from varta.cli._common import not_implemented

app = typer.Typer(no_args_is_help=True, help="Обслуговування бази даних")


@app.command()
def dump() -> None:
    """Бекап бази після успішного завантаження."""
    not_implemented("db dump")
