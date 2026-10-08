import typer

from varta.cli import analysis, api, crawl, data, db, etl, model, viz
from varta.core.config import get_settings
from varta.core.exceptions import ConfigError
from varta.core.logger import configure_logging

app = typer.Typer(no_args_is_help=True, help="Varta: оцінювання ризиків неконкурентних закупівель")

app.add_typer(data.app, name="data")
app.add_typer(crawl.app, name="crawl")
app.add_typer(etl.app, name="etl")
app.add_typer(analysis.app, name="analysis")
app.add_typer(model.app, name="model")
app.add_typer(viz.app, name="viz")
app.add_typer(db.app, name="db")
app.add_typer(api.app, name="api")


@app.callback()
def main(ctx: typer.Context) -> None:
    """Ініціалізує глобальну конфігурацію, налаштовує логування та передає контекст застосунку."""
    if ctx.invoked_subcommand == "api":
        return
    try:
        settings = get_settings()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    configure_logging()
    ctx.obj = settings
