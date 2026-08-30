from typing import NoReturn

import typer


def not_implemented(name: str) -> NoReturn:
    typer.echo(f"не реалізовано: {name}", err=True)
    raise typer.Exit(1)
