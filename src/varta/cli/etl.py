import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import polars as pl
import typer

from varta.cli._common import not_implemented
from varta.core.exceptions import VartaError
from varta.core.pipeline import pipeline_step
from varta.services.etl.bronze import BronzeReport, build_bronze
from varta.services.etl.contracts import BRONZE_CONTRACT, ContractReport, LayerContract, validate_layer
from varta.services.prozorro.parser import ParseReport, TenderParser, write_cause_details

_LAYER_CONTRACTS: dict[str, LayerContract] = {"bronze": BRONZE_CONTRACT}
_LAYER_PATHS: dict[str, str] = {"bronze": "tenders.parquet"}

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


@pipeline_step("parse")
def _parse(raw_root: Path, out_tenders: Path, out_items: Path, out_cause_details: Path) -> ParseReport:
    """Крок конвеєра: сирі відповіді API -> api_tenders/api_items + емпіричний довідник підстав."""
    parser = TenderParser(raw_root)
    report = parser.run(out_tenders, out_items)
    write_cause_details(parser.tender_rows, out_cause_details)
    return report


@app.command()
def parse(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/raw/api")] = "verification",
) -> None:
    """raw -> bronze: розбір сирих відповідей API у таблиці процедур і позицій."""
    settings: Settings = ctx.obj
    raw_root = settings.paths.raw_api_dir / plan
    out_dir = settings.paths.bronze_dir / "api" / plan
    out_tenders = out_dir / "tenders.parquet"
    out_items = out_dir / "items.parquet"
    metrics_dir = settings.paths.reports_dir / "metrics"
    metrics_path = metrics_dir / f"parse_{plan}.json"
    cause_path = metrics_dir / f"cause_details_{plan}.json"

    if not raw_root.is_dir():
        typer.echo(f"Сирі відповіді плану '{plan}' не знайдено: {raw_root}", err=True)
        raise typer.Exit(1)

    try:
        report = _parse(raw_root, out_tenders, out_items, cause_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report.as_metrics(), handle, ensure_ascii=False, indent=2)

    unknown = "; ".join(f"{field}: {', '.join(values)}" for field, values in report.unknown_enums.items() if values)
    typer.echo(
        f"Parse [{plan}]: {report.tenders} процедур і {report.items} позицій із {report.files} файлів "
        f"за {report.duration_s:.1f} с у {out_dir}; підстава відома у {report.tenders_with_cause}; "
        f"значення поза переліком - {unknown or 'немає'}"
    )


@pipeline_step("contracts")
def _validate_layer(layer: str, layer_path: Path) -> ContractReport:
    """Крок конвеєра: перевірка Parquet шару за контрактом даних."""
    return validate_layer(_LAYER_CONTRACTS[layer], pl.read_parquet(layer_path))


@app.command()
def contracts(
    ctx: typer.Context,
    layer: Annotated[str, typer.Option("--layer", help="назва шару: " + ", ".join(_LAYER_CONTRACTS))] = "bronze",
) -> None:
    """Перевіряє Parquet шару за контрактом даних; зіпсовані рядки понад допуск валять крок."""
    settings: Settings = ctx.obj
    if layer not in _LAYER_CONTRACTS:
        typer.echo(f"Невідомий шар: {layer} (доступні: {', '.join(_LAYER_CONTRACTS)})", err=True)
        raise typer.Exit(1)

    layer_path = settings.paths.bronze_dir / _LAYER_PATHS[layer]
    if not layer_path.exists():
        typer.echo(f"Не знайдено Parquet шару: {layer_path}", err=True)
        raise typer.Exit(1)

    metrics_path = settings.paths.reports_dir / "metrics" / f"contracts_{layer}.json"

    try:
        report = _validate_layer(layer, layer_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report.as_metrics(), handle, ensure_ascii=False, indent=2)

    typer.echo(f"Контракт {layer}: {report.total_rows} рядків, порушень - {len(report.violations)}")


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
