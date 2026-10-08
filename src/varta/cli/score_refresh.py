import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from varta.cli._common import catch_varta_error
from varta.core.config import get_settings
from varta.core.diagnostics import MemorySampler
from varta.core.pipeline import git_state, pipeline_step
from varta.db.bulk_copy import build_conninfo
from varta.db.score_refresh import RefreshOptions, RefreshReport, refresh_scores
from varta.services.etl._product_models import ProductOptions
from varta.services.etl.acceptance_gate import (
    ACCEPTANCE_REPORT_NAME,
    AcceptanceExpectation,
    check_acceptance,
    decide_refresh_gate,
)
from varta.services.etl.score_refresh import build_score_refresh, read_refresh_manifest, verify_refresh_bundle

if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(help="Оновлення балів у завантаженому наборі без повного перезавантаження")


def _write_metrics(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


@pipeline_step("product-scores")
def _product_scores(target: Path, previous: Path, output: Path, memory_limit_mb: int) -> Path:
    """Будує дельту балів між повною цільовою та попередньою публікаціями без перебудови з джерел."""
    return build_score_refresh(target, previous, output, ProductOptions(memory_limit_mb=memory_limit_mb))


@app.command("product-scores")
def product_scores(
    ctx: typer.Context,
    target: Annotated[
        Path, typer.Argument(exists=True, file_okay=False, help="каталог повного продуктового набору нової моделі")
    ],
    previous: Annotated[
        Path,
        typer.Option(
            "--previous", exists=True, file_okay=False, help="каталог продуктового набору, який уже завантажено в БД"
        ),
    ],
    acceptance_report: Annotated[
        Path | None, typer.Option("--acceptance-report", help="звіт top-k-acceptance; його відсутність лише попереджає")
    ] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir")] = None,
    memory_limit_mb: Annotated[int, typer.Option("--memory-limit-mb", min=128)] = 4096,
) -> None:
    """Будує лише дельту балів і страт (змінені рядки fact_tender та tender_features, повні малі агрегати)."""
    settings: Settings = ctx.obj
    output = output_dir or settings.paths.data_dir / "products"
    sampler = MemorySampler("score-refresh-build")
    started = time.perf_counter()
    sampler.start()
    try:
        with catch_varta_error():
            result = _product_scores(target, previous, output, memory_limit_mb)
    finally:
        sampler.stop()
    delta = verify_refresh_bundle(result)
    report_path = acceptance_report or settings.paths.reports_dir / "metrics" / ACCEPTANCE_REPORT_NAME
    check = check_acceptance(report_path, AcceptanceExpectation.from_manifest(delta))
    if not check.accepted:
        typer.echo(f"УВАГА: приймання топу для цієї моделі не підтверджено ({check.reason})", err=True)
    git_sha, git_dirty, _ = git_state()
    _write_metrics(
        settings.paths.reports_dir / "metrics" / "score_refresh_build.json",
        {
            "step": "product-scores",
            "git_sha": git_sha,
            "git_dirty": git_dirty,
            "delta_id": delta.delta_id,
            "base_dataset_id": delta.base_dataset_id,
            "model_id": delta.model_id,
            "model_sha256": delta.model_sha256,
            "rows": {name: item.rows for name, item in delta.files.items()},
            "output_bytes": sum(path.stat().st_size for path in result.iterdir()),
            "duration_s": time.perf_counter() - started,
            "peak_memory_bytes": sampler.peak,
        },
    )
    typer.echo(f"Дельту балів підготовлено: {result}")


@pipeline_step("refresh-scores")
def _refresh_scores(
    directory: Path,
    batch_size: int,
    copy_batch_size: int,
    vacuum_every: int,
    min_free_gb: float,
    max_growth_gb: float,
    disk_path: Path | None,
    resume: bool,
    api_stopped: bool,
    dry_run: bool,
    acceptance_report: Path,
    allow_unaccepted: bool,
) -> RefreshReport:
    """Застосовує дельту до завантаженого набору лише з прийнятим топом; реквізити БД у журнал не потрапляють."""
    check = check_acceptance(acceptance_report, AcceptanceExpectation.from_manifest(read_refresh_manifest(directory)))
    acceptance, gate_lines = decide_refresh_gate(check, allow_unaccepted=allow_unaccepted, dry_run=dry_run)
    options = RefreshOptions(
        batch_size=batch_size,
        copy_batch_size=copy_batch_size,
        vacuum_every=vacuum_every,
        min_free_gb=min_free_gb,
        max_growth_gb=max_growth_gb,
        disk_path=disk_path,
        resume=resume,
        api_stopped=api_stopped,
        dry_run=dry_run,
        acceptance=acceptance,
    )
    report = refresh_scores(build_conninfo(get_settings().db), directory, options)
    report.lines[:0] = gate_lines
    return report


@app.command("refresh-scores")
def refresh_scores_command(
    ctx: typer.Context,
    directory: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="каталог дельти з product-scores")],
    batch_size: Annotated[int, typer.Option("--batch-size", min=1, help="рядків в одному пакеті UPDATE")] = 100_000,
    vacuum_every: Annotated[int, typer.Option("--vacuum-every", min=1, help="VACUUM після кожних N пакетів")] = 10,
    min_free_gb: Annotated[
        float,
        typer.Option(
            "--min-free-gb",
            min=0,
            help="мінімум вільного місця на диску --disk-path, що має лишитись після оціненого піку",
        ),
    ] = 25.0,
    max_growth_gb: Annotated[
        float, typer.Option("--max-growth-gb", min=0.01, help="ліміт зростання pg_database_size за запуск, ГБ")
    ] = 20.0,
    disk_path: Annotated[
        Path | None,
        typer.Option("--disk-path", help="шлях на диску, де лежить том Docker; за замовчуванням поточний каталог"),
    ] = None,
    resume: Annotated[bool, typer.Option("--resume", help="продовжити перерване оновлення цієї ж дельти")] = False,
    api_stopped: Annotated[
        bool,
        typer.Option(
            "--api-stopped", help="підтвердження, що API зупинено: під час оновлення читачі бачать змішаний стан"
        ),
    ] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="лише оцінка й перелік дій, без змін у БД")] = False,
    acceptance_report: Annotated[
        Path | None,
        typer.Option(
            "--acceptance-report",
            help="звіт top-k-acceptance із status pass для моделі дельти; типово reports/metrics/top_k_acceptance.json",
        ),
    ] = None,
    allow_unaccepted: Annotated[
        bool,
        typer.Option(
            "--allow-unaccepted", help="обійти відсутнє чи провалене приймання; факт обходу пишеться в журнал"
        ),
    ] = False,
) -> None:
    """Оновлює бали, страти та похідні агрегати на місці; dataset_id, active_dataset і приватні записи не змінюються."""
    settings: Settings = ctx.obj
    started = time.perf_counter()
    with catch_varta_error():
        report = _refresh_scores(
            directory,
            batch_size,
            settings.pipeline.copy_batch_size,
            vacuum_every,
            min_free_gb,
            max_growth_gb,
            disk_path,
            resume,
            api_stopped,
            dry_run,
            acceptance_report or settings.paths.reports_dir / "metrics" / ACCEPTANCE_REPORT_NAME,
            allow_unaccepted,
        )
    for line in report.lines:
        typer.echo(line)
    if not dry_run:
        git_sha, git_dirty, _ = git_state()
        _write_metrics(
            settings.paths.reports_dir / "metrics" / "score_refresh_load.json",
            {
                "step": "refresh-scores",
                "git_sha": git_sha,
                "git_dirty": git_dirty,
                "duration_s": time.perf_counter() - started,
                **report.as_metrics(),
            },
        )
    typer.echo(f"Статус: {report.status}; змінено рядків дельти: {report.rows}")
