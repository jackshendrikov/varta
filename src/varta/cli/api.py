import typer

from varta.cli._common import not_implemented

app = typer.Typer(no_args_is_help=True, help="Застосунок FastAPI")


@app.command("export-openapi")
def export_openapi() -> None:
    """Вивантажити openapi.json для генерації клієнта."""
    not_implemented("api export-openapi")
