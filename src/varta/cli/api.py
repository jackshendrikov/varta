import json
from pathlib import Path
from typing import Annotated

import typer

from varta.api.app import create_app

app = typer.Typer(no_args_is_help=True, help="Застосунок FastAPI")


@app.command("export-openapi")
def export_openapi(output: Annotated[Path, typer.Option(help="Шлях до JSON-схеми")] = Path("openapi.json")) -> None:
    """Вивантажити openapi.json для генерації клієнта."""
    schema = create_app().openapi()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(schema, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
