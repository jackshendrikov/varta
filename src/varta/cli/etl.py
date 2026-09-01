import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from varta.cli._common import not_implemented
from varta.core.exceptions import VartaError
from varta.core.pipeline import pipeline_step
from varta.services.etl.bronze import BronzeReport, build_bronze

if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Конвеєр оброблення даних")


@pipeline_step("bronze")
def _bronze(frame_paths: list[Path], out_path: Path) -> BronzeReport:
    """Крок конвеєра: сирі CSV каркаса -> типізований Parquet bronze."""
    return build_bronze(frame_paths, out_path)


@app.command()
def bronze(
    ctx: typer.Context,
    frame_dir: Annotated[
        Path | None, typer.Option("--frame-dir", help="каталог із tenders_*.csv замість data/raw/kaggle")
    ] = None,
) -> None:
    """raw -> bronze: нормалізація сирих CSV у типізований Parquet."""
    settings: Settings = ctx.obj
    source_dir = frame_dir if frame_dir is not None else settings.paths.kaggle_dir
    frame_paths = sorted(source_dir.glob("tenders_*.csv"))
    out_path = settings.paths.bronze_dir / "tenders.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "bronze.json"

    if not frame_paths:
        typer.echo(f"Каркас не знайдено: {source_dir}/tenders_*.csv", err=True)
        raise typer.Exit(1)

    try:
        report = _bronze(frame_paths, out_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report.as_metrics(), handle, ensure_ascii=False, indent=2)

    mismatch = "; ".join(
        f"{name}: очікувано {expected}, фактично {actual}"
        for name, (expected, actual) in report.expected_mismatch.items()
    )
    if mismatch:
        if frame_dir is None:
            typer.echo(f"Bronze: недобір рядків відносно очікуваного - {mismatch}", err=True)
            raise typer.Exit(1)
        typer.echo(f"Bronze: попередження - розбіжність із очікуваним (--frame-dir): {mismatch}", err=True)

    typer.echo(
        f"Bronze: {report.total_rows} рядків {report.rows_by_year}, "
        f"пікова пам'ять {report.peak_memory_bytes / 1024 / 1024:.0f} МБ, "
        f"Parquet {report.parquet_bytes / 1024 / 1024:.1f} МБ проти CSV {report.csv_bytes / 1024 / 1024:.1f} МБ"
    )


@app.command()
def silver() -> None:
    """bronze -> silver: очищення, типізація, дедуплікація."""
    not_implemented("etl silver")


@app.command()
def indicators() -> None:
    """silver -> індикатори ризику."""
    not_implemented("etl indicators")


@app.command()
def score() -> None:
    """індикатори -> підсумковий скоринг."""
    not_implemented("etl score")


@app.command()
def load() -> None:
    """gold -> PostgreSQL (COPY)."""
    not_implemented("etl load")
