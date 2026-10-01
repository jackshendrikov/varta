from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NoReturn

import typer

from varta.core.exceptions import VartaError


def not_implemented(name: str) -> NoReturn:
    typer.echo(f"не реалізовано: {name}", err=True)
    raise typer.Exit(1)


def require_files(*paths: Path) -> None:
    """Перевіряє наявність файлів; у разі відсутності виводить їх у stderr і завершує команду."""
    missing = [path for path in paths if not path.exists()]
    if missing:
        files = ", ".join(str(path) for path in missing)
        typer.echo(f"Не знайдено вхідних файлів: {files}", err=True)
        raise typer.Exit(1)


@contextmanager
def catch_varta_error() -> Iterator[None]:
    """Перехоплює доменні винятки VartaError, друкує їх у stderr та виходить із кодом 1."""
    try:
        yield
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
