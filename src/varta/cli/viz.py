import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from varta.cli._common import not_implemented, require_files
from varta.core.pipeline import pipeline_step
from varta.viz.figures.external_validity import plot_cumulative_capture
from varta.viz.figures.injection import plot_injection_curve
from varta.viz.figures.robustness import plot_precision_stability
from varta.viz.figures.verification import plot_field_agreement, plot_method_type_distribution

if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Рисунки й таблиці дисертації")


@pipeline_step("figures")
def _figures(
    verification_path: Path,
    population_path: Path,
    injection_path: Path,
    external_validity_path: Path | None,
    robustness_path: Path | None,
    out_dir: Path,
    dpi: int,
) -> tuple[Path, ...]:
    """Будує та зберігає рисунки верифікації й валідації на основі розрахованих метрик."""
    written = [
        *plot_field_agreement(verification_path, out_dir, dpi),
        *plot_method_type_distribution(population_path, out_dir, dpi),
        *plot_injection_curve(injection_path, out_dir, dpi),
    ]
    if external_validity_path is not None:
        written.extend(plot_cumulative_capture(external_validity_path, out_dir, dpi))
    if robustness_path is not None:
        written.extend(plot_precision_stability(robustness_path, out_dir, dpi))
    return tuple(written)


def _warn_run_mismatch(
    verification_path: Path, population_path: Path, injection_path: Path, *optional_paths: Path | None
) -> None:
    """Перевіряє консистентність походження вхідних метрик та попереджає про розбіжність їхніх прогонів."""
    paths = [path for path in (verification_path, population_path, injection_path, *optional_paths) if path is not None]
    provenance = [(path, *_provenance(path)) for path in paths]
    if len({sha for _, sha, _ in provenance}) <= 1:
        return
    details = ", ".join(f"{path.name}: {sha} ({at})" for path, sha, at in provenance)
    typer.echo(f"Figures: вхідні метрики з різних прогонів - {details}", err=True)


def _provenance(metrics_path: Path) -> tuple[str, str]:
    """Витягує ідентифікатор коміту git_sha та позначку часу generated_at з JSON-файла метрик."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    return str(payload.get("git_sha", "")), str(payload.get("generated_at", ""))


@app.command()
def figures(ctx: typer.Context, dpi: Annotated[int, typer.Option("--dpi", help="Роздільність рисунків")] = 300) -> None:
    """Генерує графічні матеріали у форматах PNG та SVG для звіту."""
    settings: Settings = ctx.obj
    metrics_dir = settings.paths.reports_dir / "metrics"
    verification_path = metrics_dir / "verification.json"
    population_path = metrics_dir / "population_estimates.json"
    external_validity_path = metrics_dir / "external_validity.json"
    robustness_path = metrics_dir / "robustness.json"
    injection_path = metrics_dir / "injection.json"
    out_dir = settings.paths.reports_dir / "figures"

    require_files(verification_path, population_path, injection_path)

    # Не блокує локальний пайплайн за відсутності необов'язкових артефактів
    external_validity = external_validity_path if external_validity_path.exists() else None
    if external_validity is None:
        typer.echo(
            f"Figures: {external_validity_path.name} не знайдено - крива накопиченої частки пропущена "
            "(спершу `varta analysis external-validity`)",
            err=True,
        )

    robustness = robustness_path if robustness_path.exists() else None
    if robustness is None:
        typer.echo(
            f"Figures: {robustness_path.name} не знайдено - рисунок стабільності P@k пропущено "
            "(спершу `varta analysis robustness`)",
            err=True,
        )

    try:
        _warn_run_mismatch(verification_path, population_path, injection_path, external_validity, robustness)
        written = _figures(
            verification_path, population_path, injection_path, external_validity, robustness, out_dir, dpi
        )
    except (json.JSONDecodeError, ValueError, KeyError) as exc:
        typer.echo(f"Figures: не вдалося прочитати метрики: {exc}", err=True)
        raise typer.Exit(1) from None

    typer.echo(f"Figures [{dpi} dpi]: записано " + ", ".join(str(path) for path in written))


@app.command()
def tables() -> None:
    """Генерує підсумкові Markdown-таблиці для розділу результатів."""
    not_implemented("viz tables")
