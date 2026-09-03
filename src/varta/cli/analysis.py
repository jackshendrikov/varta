import json
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import polars as pl
import typer

from varta.cli._common import not_implemented
from varta.core.exceptions import SchemaError, VartaError
from varta.core.pipeline import git_state, pipeline_step
from varta.services.analysis.population import (
    PopulationReport,
    estimate_population,
    load_census_counts,
    load_disclosure_bands,
    load_segment_map,
)
from varta.services.analysis.population import render_markdown as render_population_markdown
from varta.services.analysis.verification import VerificationReport, compare, render_latex, render_markdown
from varta.services.prozorro.sampling import read_regimes

if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Аналіз і артефакти дисертації")


@app.command()
def profile() -> None:
    """Профілювання зрізу даних."""
    not_implemented("analysis profile")


def _decree1178_start(thresholds_path: Path) -> date:
    """Читає дату постанови № 1178 із довідника порогів."""
    try:
        starts = (
            pl.read_csv(thresholds_path, schema_overrides={"valid_from": pl.Date})
            .filter(pl.col("legal_source").str.contains("1178"))
            .get_column("valid_from")
        )
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"thresholds.csv: не вдалося прочитати колонки valid_from/legal_source ({exc})") from exc
    earliest = starts.min()
    if not isinstance(earliest, date):
        raise SchemaError("thresholds.csv: немає жодного рядка постанови № 1178")
    return earliest


@pipeline_step("verify")
def _verify(
    frame_path: Path, api_path: Path, items_path: Path, cpv_map_path: Path, thresholds_path: Path
) -> tuple[VerificationReport, int]:
    """Зіставляє вибірковий каркас із первинним джерелом за id."""
    api = pl.read_parquet(api_path)
    items = pl.read_parquet(items_path)
    cpv_map = pl.read_csv(cpv_map_path, schema_overrides={"cpv_division": pl.String})
    scan = pl.scan_parquet(frame_path)
    frame_rows = int(scan.select(pl.len()).collect().item())
    frame = scan.join(api.select("id").lazy(), on="id", how="semi").collect()
    return compare(frame, api, items, cpv_map, _decree1178_start(thresholds_path)), frame_rows


@app.command()
def verify(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/bronze/api")] = "verification",
) -> None:
    """Виконує перевірку та записує JSON, Markdown, CSV і LaTeX."""
    settings: Settings = ctx.obj
    frame_path = settings.paths.bronze_dir / "tenders.parquet"
    api_dir = settings.paths.bronze_dir / "api" / plan
    api_path = api_dir / "tenders.parquet"
    items_path = api_dir / "items.parquet"
    cpv_map_path = settings.paths.data_dir / "external" / "cpv_category_map.csv"
    thresholds_path = settings.paths.data_dir / "external" / "thresholds.csv"
    metrics_path = settings.paths.reports_dir / "metrics" / "verification.json"
    table_path = settings.paths.reports_dir / "tables" / "verification_agreement"

    inputs = (frame_path, api_path, items_path, cpv_map_path, thresholds_path)
    missing = [path for path in inputs if not path.exists()]
    if missing:
        typer.echo("Не знайдено вхідних файлів: " + ", ".join(str(path) for path in missing), err=True)
        raise typer.Exit(1)

    started = time.perf_counter()
    try:
        report, frame_rows = _verify(frame_path, api_path, items_path, cpv_map_path, thresholds_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    if report.matched_rows == 0:
        typer.echo("Verify: перетин ключа порожній, звіряти нічого", err=True)
        raise typer.Exit(1)
    if report.unmatched_api_rows:
        typer.echo(
            f"Verify [{plan}]: у каркасі немає {report.unmatched_api_rows} із {report.api_rows} процедур API - "
            f"перетин ключа неповний",
            err=True,
        )

    params = {
        "plan": plan,
        "frame": str(frame_path),
        "api": str(api_path),
        "items": str(items_path),
        "cpv_map": str(cpv_map_path),
        "thresholds": str(thresholds_path),
    }
    _write_metrics(metrics_path, report, params, frame_rows, time.perf_counter() - started)
    _write_tables(table_path, report)

    values = next(item for item in report.fields if item.field == "tender_value")
    typer.echo(
        f"Verify [{plan}]: зіставлено {report.matched_rows} із {report.api_rows} процедур, "
        f"tender_value збігається у {values.agreed}, "
        f"метрики у {metrics_path}, таблиця у {table_path.with_suffix('.md')}"
    )


def _write_metrics(
    path: Path, report: VerificationReport, params: dict[str, Any], input_rows: int, duration_s: float
) -> None:
    """Записує метрики, параметри запуску та стан Git."""
    sha, dirty = git_state()
    payload: dict[str, Any] = {
        "step": "verify",
        "git_sha": sha,
        "git_dirty": dirty,
        "generated_at": datetime.now(UTC).isoformat(),
        "params": params,
        "input_rows": input_rows,
        "output_rows": report.matched_rows,
        "duration_s": duration_s,
        **report.as_metrics(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _write_tables(base_path: Path, report: VerificationReport) -> None:
    """Експортує таблицю відповідності у Markdown, CSV і LaTeX."""
    table = report.as_agreement_table()
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.with_suffix(".md").write_text(render_markdown(table), encoding="utf-8")
    table.write_csv(base_path.with_suffix(".csv"))
    base_path.with_suffix(".tex").write_text(render_latex(table), encoding="utf-8")


@pipeline_step("population")
def _population(
    frame_path: Path, api_path: Path, items_path: Path, segments_path: Path, thresholds_path: Path, census_path: Path
) -> tuple[PopulationReport, int]:
    """Рахує стратифіковані популяційні оцінки з вагами страт каркаса."""
    frame = pl.scan_parquet(frame_path)
    report = estimate_population(
        frame=frame,
        api=pl.read_parquet(api_path),
        items=pl.read_parquet(items_path),
        segment_map=load_segment_map(segments_path),
        regimes=read_regimes(thresholds_path),
        bands=load_disclosure_bands(thresholds_path),
        census=load_census_counts(census_path),
    )
    return report, int(frame.select(pl.len()).collect().item())


@app.command()
def population(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/bronze/api")] = "verification",
) -> None:
    """Рахує популяційні оцінки з довірчими інтервалами й записує JSON, Markdown, CSV і LaTeX."""
    settings: Settings = ctx.obj
    frame_path = settings.paths.bronze_dir / "tenders.parquet"
    api_dir = settings.paths.bronze_dir / "api" / plan
    api_path = api_dir / "tenders.parquet"
    items_path = api_dir / "items.parquet"
    segments_path = settings.paths.data_dir / "external" / "procurement_segments.csv"
    thresholds_path = settings.paths.data_dir / "external" / "thresholds.csv"
    census_path = settings.paths.reports_dir / "metrics" / "feed_census.json"
    metrics_path = settings.paths.reports_dir / "metrics" / "population_estimates.json"
    table_path = settings.paths.reports_dir / "tables" / "population_estimates"

    inputs = (frame_path, api_path, items_path, segments_path, thresholds_path, census_path)
    missing = [path for path in inputs if not path.exists()]
    if missing:
        typer.echo("Не знайдено вхідних файлів: " + ", ".join(str(path) for path in missing), err=True)
        raise typer.Exit(1)

    started = time.perf_counter()
    try:
        report, frame_rows = _population(frame_path, api_path, items_path, segments_path, thresholds_path, census_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    params = {
        "plan": plan,
        "frame": str(frame_path),
        "api": str(api_path),
        "items": str(items_path),
        "segments": str(segments_path),
        "thresholds": str(thresholds_path),
        "census": str(census_path),
        "seed": settings.pipeline.pipeline_seed,
    }
    _write_population_metrics(metrics_path, report, params, frame_rows, time.perf_counter() - started)
    _write_population_tables(table_path, report)

    mandatory = next((domain for domain in report.domains if domain.domain == "mandatory"), None)
    headline = mandatory.by_value[0] if mandatory else report.completeness[0]
    typer.echo(
        f"Population [{plan}]: {report.design.sample_procedures} процедур у {report.design.strata} стратах, "
        f"{headline.label} = {headline.point * 100:.2f} % "
        f"[{headline.ci_low * 100:.2f}; {headline.ci_high * 100:.2f}], "
        f"метрики у {metrics_path}, таблиця у {table_path.with_suffix('.md')}"
    )


def _write_population_metrics(
    path: Path, report: PopulationReport, params: dict[str, Any], input_rows: int, duration_s: float
) -> None:
    """Записує популяційні оцінки, параметри запуску та стан Git."""
    sha, dirty = git_state()
    payload: dict[str, Any] = {
        "step": "population",
        "git_sha": sha,
        "git_dirty": dirty,
        "generated_at": datetime.now(UTC).isoformat(),
        "params": params,
        "input_rows": input_rows,
        "output_rows": report.design.sample_procedures,
        "duration_s": duration_s,
        **report.as_metrics(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _write_population_tables(base_path: Path, report: PopulationReport) -> None:
    """Експортує оцінки у Markdown для перегляду, CSV для перевірки й LaTeX для вставки."""
    table = report.as_table()
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.with_suffix(".md").write_text(render_population_markdown(report), encoding="utf-8")
    table.write_csv(base_path.with_suffix(".csv"))
    base_path.with_suffix(".tex").write_text(render_latex(table), encoding="utf-8")


@app.command()
def benchmark(rows: Annotated[int, typer.Option("--rows", help="Кількість рядків для заміру")]) -> None:
    """Порівнює продуктивність обробників."""
    not_implemented(f"analysis benchmark --rows {rows}")


@app.command()
def metrics() -> None:
    """Перераховує reports/metrics/*.json."""
    not_implemented("analysis metrics")
