import json
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from varta.cli._common import catch_varta_error
from varta.core.pipeline import pipeline_step
from varta.services.etl.external import ExternalReport, load_external_references

if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Вхідні дані та довідники")


@pipeline_step("external")
def _check_external(external_dir: Path, out_dir: Path) -> ExternalReport:
    """Валідує довідники з директорії external та зберігає їх у форматі Parquet."""
    return load_external_references(external_dir, out_dir)


@app.command("check-external")
def check_external(ctx: typer.Context) -> None:
    """Перевіряє схему й повноту зовнішніх довідників та зберігає метрики."""
    settings: Settings = ctx.obj
    external_dir = settings.paths.data_dir / "external"
    out_dir = settings.paths.data_dir / "external_parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "external.json"

    with catch_varta_error():
        report = _check_external(external_dir, out_dir)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report.as_metrics(), handle, ensure_ascii=False, indent=2)

    for ref in report.references:
        typer.echo(f"{ref.name}: {ref.rows} рядків")
