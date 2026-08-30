import typer

from varta.cli._common import not_implemented

app = typer.Typer(no_args_is_help=True, help="Конвеєр оброблення даних")


@app.command()
def bronze() -> None:
    """raw -> bronze: нормалізація сирих відповідей у Parquet."""
    not_implemented("etl bronze")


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
