import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final

import typer

from varta.cli._common import catch_varta_error
from varta.cli.support import app as support_app
from varta.core.pipeline import git_state, pipeline_step
from varta.services.analysis.model_development.support import (
    DEVELOPMENT_STEP,
    REUSED_STEP,
    SUPPORT_CANDIDATES_PATH,
    RunInfo,
    SupportCandidateConfig,
    SupportDevelopmentReport,
    SupportInputPaths,
    SupportReusedReport,
    build_reused_report,
    build_support_development_report,
    ensure_development_allowed,
    ensure_reused_not_evaluated,
    load_support_candidates,
    support_output_paths,
    write_development_outputs,
    write_reused_outputs,
)
from varta.services.etl.indicators import versioned_artifact_path

if TYPE_CHECKING:
    from varta.core.config import Settings

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_CONFIG_DIR: Final = _REPO_ROOT / "config"
# Історія моніторингів рахується тим самим mapping, що й у замороженого скорера; v2 дає лише мітки конкуренції
_AUDIT_VIOLATION_MAPPING_PATH: Final = _CONFIG_DIR / "audit_violation_types_v1.csv"
_COMPETITION_MAPPING_PATH: Final = _CONFIG_DIR / "audit_violation_types_v2.csv"

app = typer.Typer(no_args_is_help=True, help="Розробка скорера в області підтримки моделі")
app.add_typer(support_app)


def _input_paths(settings: "Settings", config: SupportCandidateConfig) -> SupportInputPaths:
    """Розкладає входи кроку: заморожені silver, ознаки референса й мітки та сирі висновки моніторингів."""
    data_dir = settings.paths.data_dir
    audit_dir = settings.paths.bronze_dir / "audit"
    return SupportInputPaths(
        silver=data_dir / "silver" / "tenders.parquet",
        indicators=versioned_artifact_path(
            data_dir / "gold" / "indicators.parquet", config.reference.feature_set_version
        ),
        labels=data_dir / "silver" / "audit_labels_v1.parquet",
        label_details=audit_dir / "monitoring_details_v1.parquet",
        audit_history_details=audit_dir / "monitoring_details_audit_history_v1.parquet",
        audit_violation_mapping=_AUDIT_VIOLATION_MAPPING_PATH,
        competition_mapping=_COMPETITION_MAPPING_PATH,
        candidates_config=SUPPORT_CANDIDATES_PATH,
    )


@pipeline_step(DEVELOPMENT_STEP)
def _develop(
    silver: Path,
    indicators: Path,
    labels: Path,
    label_details: Path,
    audit_history_details: Path,
    audit_violation_mapping: Path,
    competition_mapping: Path,
    candidates_config: Path,
) -> SupportDevelopmentReport:
    """Навчає й порівнює зареєстрованих кандидатів на dev-фолдах і застосовує правило вибору."""
    paths = SupportInputPaths(
        silver,
        indicators,
        labels,
        label_details,
        audit_history_details,
        audit_violation_mapping,
        competition_mapping,
        candidates_config,
    )
    return build_support_development_report(paths, load_support_candidates(candidates_config))


@pipeline_step(REUSED_STEP)
def _evaluate_reused(
    silver: Path,
    indicators: Path,
    labels: Path,
    label_details: Path,
    audit_history_details: Path,
    audit_violation_mapping: Path,
    competition_mapping: Path,
    candidates_config: Path,
    development_metrics: Path,
) -> SupportReusedReport:
    """Оцінює вже обраного кандидата й референс на reused_2025 один раз."""
    paths = SupportInputPaths(
        silver,
        indicators,
        labels,
        label_details,
        audit_history_details,
        audit_violation_mapping,
        competition_mapping,
        candidates_config,
    )
    config = load_support_candidates(candidates_config)
    return build_reused_report(paths, config, development_metrics=development_metrics)


def _params(config: SupportCandidateConfig, paths: SupportInputPaths, *, reused: bool) -> dict[str, Any]:
    """Параметри запуску для метрик кроку."""
    return {
        "candidates_config": str(paths.candidates_config),
        "config_version": config.version,
        "config_fingerprint": config.fingerprint,
        "random_state": config.random_state,
        "bootstrap_repeats": config.bootstrap_repeats,
        "topk_bootstrap_refits": config.topk_refits,
        "evaluate_selected_on_reused": reused,
        "inputs": {name: str(path) for name, path in paths.as_dict().items()},
    }


@app.command("develop-support")
def support_model_development(
    ctx: typer.Context,
    evaluate_selected_on_reused: Annotated[
        bool,
        typer.Option(
            "--evaluate-selected-on-reused",
            help="одноразово оцінити на reused_2025 кандидата, уже обраного в записаному dev-звіті",
        ),
    ] = False,
) -> None:
    """Розробляє скорер в області підтримки на dev-фолдах; reused_2025 - лише окремим явним прапорцем."""
    settings: Settings = ctx.obj
    with catch_varta_error():
        config = load_support_candidates()
    paths = _input_paths(settings, config)
    outputs = support_output_paths(settings.paths.reports_dir)
    git_sha, git_dirty, _ = git_state()
    started = time.perf_counter()
    inputs = paths.as_dict()

    if evaluate_selected_on_reused:
        with catch_varta_error():
            ensure_reused_not_evaluated(outputs)
            reused = _evaluate_reused(**inputs, development_metrics=outputs.metrics)
            run = RunInfo(
                step=REUSED_STEP,
                git_sha=git_sha,
                git_dirty=git_dirty,
                params=_params(config, paths, reused=True),
                duration_s=time.perf_counter() - started,
                generated_at=datetime.now(UTC),
            )
            write_reused_outputs(reused, outputs, run=run)
        block = reused.blocks[0]
        aucs = ", ".join(
            f"{name} AUC {result.metrics.auc_roc:.4f}"
            for name, result in block.candidates.items()
            if result.metrics.auc_roc is not None
        )
        typer.echo(
            f"reused_2025 (одноразово): {aucs} на {block.counts.evaluation_in_support} мічених рядках підтримки. "
            f"Метрики у {outputs.reused_metrics}"
        )
        return

    with catch_varta_error():
        ensure_development_allowed(outputs)
        report = _develop(**inputs)
        run = RunInfo(
            step=DEVELOPMENT_STEP,
            git_sha=git_sha,
            git_dirty=git_dirty,
            params=_params(config, paths, reused=False),
            duration_s=time.perf_counter() - started,
            generated_at=datetime.now(UTC),
        )
        write_development_outputs(report, outputs, run=run)
    selection = report.selection
    typer.echo(
        f"Кандидати області підтримки ({time.perf_counter() - started:.1f} с): вибір {selection.status}, "
        f"обрано {selection.selected or '-'}, допустимі {', '.join(selection.eligible) or '-'}. "
        f"Метрики у {outputs.metrics}, таблиці у {outputs.table_md.parent}"
    )
