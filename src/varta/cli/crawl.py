import asyncio
import enum
import json
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from varta.cli._common import not_implemented
from varta.core.config import ProzorroSettings, Settings
from varta.core.exceptions import VartaError
from varta.core.pipeline import pipeline_step
from varta.services.prozorro.client import ProzorroClient
from varta.services.prozorro.feed_census import FeedCensus, summarise

app = typer.Typer(no_args_is_help=True, help="Збір даних із Prozorro API")


class Plan(enum.StrEnum):
    verification = "verification"
    enrichment = "enrichment"


@app.command("plan-verification")
def plan_verification() -> None:
    """Побудувати план стратифікованої вибірки для верифікації."""
    not_implemented("crawl plan-verification")


@app.command("plan-enrichment")
def plan_enrichment() -> None:
    """Оцінити обсяг ярусу збагачення аналітичної сукупності."""
    not_implemented("crawl plan-enrichment")


@app.command()
def run(plan: Annotated[Plan, typer.Option("--plan", help="Який план збирати")]) -> None:
    """Виконати збір за планом."""
    not_implemented(f"crawl run --plan {plan.value}")


@app.command()
def status() -> None:
    """Показати стан збору."""
    not_implemented("crawl status")


async def _run_census(prozorro: ProzorroSettings, census_path: Path, since: date) -> None:
    """Обхід стрічки в асинхронному контексті HTTP-клієнта."""
    async with ProzorroClient(prozorro) as client:
        await FeedCensus(client, census_path, since).run()


@pipeline_step("crawl-census")
def _crawl_feed(prozorro: ProzorroSettings, census_path: Path, since: date) -> None:
    """Крок обходу стрічки. Провенанс цього кроку не залежить від зведення."""
    asyncio.run(_run_census(prozorro, census_path, since))


@pipeline_step("census-summarise")
def _write_summary(census_path: Path, frame: Path | None, metrics_path: Path) -> dict[str, Any]:
    """Крок зведення. Помилка тут не позначає обхід як провалений."""
    result = summarise(census_path, frame)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    return result


@app.command()
def census(
    ctx: typer.Context,
    since: Annotated[datetime | None, typer.Option("--since", help="нижня межа обходу")] = None,
    frame: Annotated[
        Path | None,
        typer.Option("--frame", help="bronze-Parquet із колонкою id для оцінки недобору переписом"),
    ] = None,
) -> None:
    """Суцільний перепис procurementMethodType зі стрічки змін Prozorro."""
    settings: Settings = ctx.obj
    census_since = since.date() if since is not None else settings.prozorro.census_since
    census_path = settings.paths.bronze_dir / "census" / "feed_census.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "feed_census.json"

    try:
        _crawl_feed(settings.prozorro, census_path, census_since)
        result = _write_summary(census_path, frame, metrics_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    typer.echo(
        f"перепис: {result['records']} записів, {result['duration_s']:.1f} c, "
        f"{result['actual_rps']:.1f} rps сирих елементів, розмір сторінки {result['page_size']}"
    )
