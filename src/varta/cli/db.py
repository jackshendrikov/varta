import asyncio
import json
import secrets
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from varta.api.pagination import HmacCursorCodec
from varta.cli._common import catch_varta_error, not_implemented
from varta.db.base import Base
from varta.db.bulk_copy import build_conninfo
from varta.db.er import render_mermaid
from varta.db.read_plans import collect_query_plans

if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Обслуговування бази даних")


@app.command()
def dump() -> None:
    """Створює резервну копію бази даних після успішного завантаження."""
    not_implemented("db dump")


@app.command("read-plans")
def read_plans(
    ctx: typer.Context,
    output: Annotated[Path, typer.Option(help="Шлях до JSON-звіту планів")] = Path(
        "reports/metrics/read_query_plans.json"
    ),
    analyze: Annotated[bool, typer.Option(help="Виконати запити й виміряти час та читання буферів")] = False,
) -> None:
    """Зберігає плани читання активної публікації без міграцій чи завантаження даних."""
    settings: Settings = ctx.obj
    codec = HmacCursorCodec(secrets.token_bytes(32))
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    with catch_varta_error(), asyncio.Runner(loop_factory=loop_factory) as runner:
        report = runner.run(collect_query_plans(build_conninfo(settings.db), codec, analyze=analyze))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    typer.echo(f"Плани запитів записано: {output}")
    failed = [item for item in report["plans"] if "error" in item]
    for item in failed:
        typer.echo(f"Запит {item['name']} не завершено: {item['error']['type']}: {item['error']['message']}", err=True)
    if failed:
        raise typer.Exit(1)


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
