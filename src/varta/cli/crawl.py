import enum
from typing import Annotated

import typer

from varta.cli._common import not_implemented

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
