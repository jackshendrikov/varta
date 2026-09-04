import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from varta.cli._common import not_implemented
from varta.core.pipeline import pipeline_step
from varta.viz.figures.verification import plot_field_agreement, plot_method_type_distribution

if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Рисунки й таблиці дисертації")


@pipeline_step("figures")
def _figures(verification_path: Path, population_path: Path, out_dir: Path, dpi: int) -> tuple[Path, ...]:
    """Крок конвеєра: рисунки розділу верифікації з уже порахованих метрик."""
    agreement_png, agreement_svg = plot_field_agreement(verification_path, out_dir, dpi)
    methods_png, methods_svg = plot_method_type_distribution(population_path, out_dir, dpi)
    return agreement_png, agreement_svg, methods_png, methods_svg


def _warn_run_mismatch(verification_path: Path, population_path: Path) -> None:
    """Попереджає, що рисунки зібрані з метрик різних прогонів конвеєра; це не блокує генерацію."""
    left_sha, left_at = _provenance(verification_path)
    right_sha, right_at = _provenance(population_path)
    if left_sha == right_sha:
        return
    typer.echo(
        f"Figures: вхідні метрики з різних прогонів - {verification_path.name}: {left_sha} ({left_at}), "
        f"{population_path.name}: {right_sha} ({right_at})",
        err=True,
    )


def _provenance(metrics_path: Path) -> tuple[str, str]:
    """Пара (git_sha, generated_at) з файла метрик; відсутні поля дають порожні рядки."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    return str(payload.get("git_sha", "")), str(payload.get("generated_at", ""))


@app.command()
def figures(ctx: typer.Context, dpi: Annotated[int, typer.Option("--dpi", help="Роздільність рисунків")] = 300) -> None:
    """Згенерувати reports/figures/*.png і *.svg."""
    settings: Settings = ctx.obj
    metrics_dir = settings.paths.reports_dir / "metrics"
    verification_path = metrics_dir / "verification.json"
    population_path = metrics_dir / "population_estimates.json"
    out_dir = settings.paths.reports_dir / "figures"

    missing = [path for path in (verification_path, population_path) if not path.exists()]
    if missing:
        typer.echo("Не знайдено вхідних файлів: " + ", ".join(str(path) for path in missing), err=True)
        raise typer.Exit(1)

    try:
        _warn_run_mismatch(verification_path, population_path)
        written = _figures(verification_path, population_path, out_dir, dpi)
    except (json.JSONDecodeError, KeyError) as exc:
        typer.echo(f"Figures: не вдалося прочитати метрики: {exc}", err=True)
        raise typer.Exit(1) from None

    typer.echo(f"Figures [{dpi} dpi]: записано " + ", ".join(str(path) for path in written))


@app.command()
def tables() -> None:
    """Згенерувати reports/tables/*.md."""
    not_implemented("viz tables")
