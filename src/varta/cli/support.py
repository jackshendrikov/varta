import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final

import typer

from varta.cli._common import catch_varta_error, require_files
from varta.cli.etl import _product_views
from varta.core.diagnostics import MemorySampler
from varta.core.exceptions import ScoringError
from varta.core.pipeline import git_state, pipeline_step
from varta.domain.features import FeatureSetVersion
from varta.domain.scoring.support import SUPPORT_FEATURE_SET_VERSION
from varta.services.analysis.model_development.support import (
    SUPPORT_CANDIDATES_PATH,
    SupportInputPaths,
    build_population_source,
    file_sha256,
    load_support_candidates,
    support_output_paths,
)
from varta.services.analysis.support_scorer import (
    SupportFreezeInputs,
    SupportScorerPaths,
    SupportScorerReport,
    SupportScoringReport,
    build_run_manifest,
    build_support_scorer_report,
    freeze_input_digests,
    freeze_is_current,
    is_current,
    load_support_artifact,
    load_support_bootstrap,
    persist_support_artifact,
    persist_support_bootstrap,
    score_support_population,
    support_bounds_uah,
    support_scorer_paths,
)
from varta.services.etl.gold import GoldReport, build_gold
from varta.services.etl.indicators import versioned_artifact_path

if TYPE_CHECKING:
    from varta.core.config import Settings

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_CONFIG_DIR: Final = _REPO_ROOT / "config"
_MODELS_DIR: Final = _REPO_ROOT / "models"
_MART_TENDER_SQL: Final = _REPO_ROOT / "sql" / "mart_tender.sql"
_AUDIT_VIOLATION_MAPPING_PATH: Final = _CONFIG_DIR / "audit_violation_types_v1.csv"
_COMPETITION_MAPPING_PATH: Final = _CONFIG_DIR / "audit_violation_types_v2.csv"
_REFERENCE_FEATURE_SET: Final = FeatureSetVersion.V3.value

app = typer.Typer(no_args_is_help=True, help="Заморожування й скорування моделі області підтримки")


def _vocabulary_path(settings: "Settings", version: str) -> Path:
    """Словник категорій тієї версії набору ознак, на якій побудовано відповідні ознаки."""
    return _MODELS_DIR / f"category_vocabulary_{settings.pipeline.scaler_version}_{version}.json"


def _input_paths(settings: "Settings") -> SupportInputPaths:
    """Входи кроків: silver, ознаки v4, мітки й сирі висновки моніторингів, як у розробці кандидатів."""
    data_dir = settings.paths.data_dir
    audit_dir = settings.paths.bronze_dir / "audit"
    return SupportInputPaths(
        silver=data_dir / "silver" / "tenders.parquet",
        indicators=versioned_artifact_path(data_dir / "gold" / "indicators.parquet", SUPPORT_FEATURE_SET_VERSION),
        labels=data_dir / "silver" / "audit_labels_v1.parquet",
        label_details=audit_dir / "monitoring_details_v1.parquet",
        audit_history_details=audit_dir / "monitoring_details_audit_history_v1.parquet",
        audit_violation_mapping=_AUDIT_VIOLATION_MAPPING_PATH,
        competition_mapping=_COMPETITION_MAPPING_PATH,
        candidates_config=SUPPORT_CANDIDATES_PATH,
    )


def _output_paths(settings: "Settings") -> SupportScorerPaths:
    """Нові вихідні файли; жоден не збігається з артефактами замороженого комплекту."""
    return support_scorer_paths(_MODELS_DIR, settings.paths.reports_dir, settings.paths.data_dir / "gold")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Записує JSON у UTF-8 з LF та відсортованими ключами для стабільного вмісту."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


@pipeline_step("freeze_support")
def _freeze_support(
    silver: Path,
    indicators: Path,
    labels: Path,
    label_details: Path,
    audit_history_details: Path,
    audit_violation_mapping: Path,
    competition_mapping: Path,
    candidates_config: Path,
    vocabulary: Path,
    reference_vocabulary: Path,
    development_metrics: Path,
    git_sha: str,
) -> SupportScorerReport:
    """Донавчає обраного кандидата на всіх мічених рядках навчального вікна й перевіряє відтворення."""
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
    inputs = SupportFreezeInputs(paths, vocabulary, reference_vocabulary, development_metrics)
    return build_support_scorer_report(
        inputs, load_support_candidates(candidates_config), fitted_at=datetime.now(UTC), git_sha=git_sha
    )


@app.command("freeze-support")
def freeze_support(ctx: typer.Context) -> None:
    """Заморожує модель області підтримки в окремий артефакт і маніфест; заморожені артефакти не чіпає."""
    settings: Settings = ctx.obj
    paths = _input_paths(settings)
    outputs = _output_paths(settings)
    metrics = support_output_paths(settings.paths.reports_dir).metrics
    inputs = SupportFreezeInputs(
        paths,
        _vocabulary_path(settings, SUPPORT_FEATURE_SET_VERSION.value),
        _vocabulary_path(settings, _REFERENCE_FEATURE_SET),
        metrics,
    )
    require_files(*inputs.files().values())

    git_sha, git_dirty, source_sha256 = git_state()
    with catch_varta_error():
        digests = freeze_input_digests(inputs)
        if freeze_is_current(outputs.artifact, outputs.scorer_manifest, digests, bootstrap=outputs.bootstrap):
            typer.echo(f"Freeze-support: артефакт {outputs.artifact} уже заморожено на цих входах, без змін")
            return
        report = _freeze_support(**paths.as_dict(), **_vocabulary_args(inputs), git_sha=git_sha)

    persist_support_artifact(report.artifact, outputs.artifact)
    artifact_sha256 = file_sha256(outputs.artifact)
    # Репліки - окремий файл, прив'язаний до хешу артефакту: сам артефакт від їх появи не змінюється
    persist_support_bootstrap(report.bootstrap, outputs.bootstrap, artifact_sha256=artifact_sha256)
    manifest = report.as_manifest()
    manifest.update(
        {
            "git_dirty": git_dirty,
            "source_sha256": source_sha256,
            "freeze_inputs_sha256": digests,
            "artifact_path": str(outputs.artifact),
            "artifact_sha256": artifact_sha256,
            "bootstrap_path": str(outputs.bootstrap),
            "bootstrap_sha256": file_sha256(outputs.bootstrap),
        }
    )
    _write_json(outputs.scorer_manifest, manifest)
    support = report.artifact.support
    typer.echo(
        f"Freeze-support: {report.candidate} на {report.n_train_rows} з {report.n_labeled_rows} мічених рядків "
        f"вікна {report.artifact.scorer.train_start}…{report.artifact.scorer.train_end} "
        f"({report.n_train_positive} позитивних), підтримка [{support.min_value_kop}; {support.max_value_kop}] коп., "
        f"C={report.artifact.scorer.c}, {report.n_model_columns} колонок, відтворення розійшлося на "
        f"{report.replay_score_max_abs_diff:.2e}; бутстреп-реплік {len(report.bootstrap.replicas)} з "
        f"{report.bootstrap.n_requested}. Артефакт {outputs.artifact}, репліки {outputs.bootstrap}, "
        f"маніфест {outputs.scorer_manifest}"
    )


def _vocabulary_args(inputs: SupportFreezeInputs) -> dict[str, Path]:
    """Аргументи кроку заморожування, що не входять до набору входів SupportInputPaths."""
    return {
        "vocabulary": inputs.vocabulary,
        "reference_vocabulary": inputs.reference_vocabulary,
        "development_metrics": inputs.development_metrics,
    }


@pipeline_step("score_support")
def _score_support(
    silver: Path,
    indicators: Path,
    labels: Path,
    label_details: Path,
    audit_history_details: Path,
    audit_violation_mapping: Path,
    competition_mapping: Path,
    candidates_config: Path,
    artifact: Path,
    bootstrap: Path,
    output: Path,
    diagnostics: Path,
    replicas: Path,
) -> SupportScoringReport:
    """Скорує сукупність сегмента A замороженою моделлю й пише входи приймання топу для оцінених процедур."""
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
    source = build_population_source(paths, load_support_candidates(candidates_config))
    return score_support_population(
        source,
        silver,
        load_support_artifact(artifact),
        output,
        diagnostics=diagnostics,
        replicas=replicas,
        bootstrap=load_support_bootstrap(bootstrap, artifact_path=artifact),
    )


@pipeline_step("gold_support")
def _gold_support(
    silver: Path,
    bronze: Path,
    scores: Path,
    census: Path,
    api_tenders: Path,
    external_dir: Path,
    out_dir: Path,
    sql_path: Path,
) -> GoldReport:
    """Будує каталог процедур із балами моделі області підтримки в окремому каталозі gold."""
    return build_gold(silver, bronze, scores, census, api_tenders, external_dir, out_dir, sql_path)


@app.command("score-support")
def score_support(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/bronze/api")] = "accepted",
) -> None:
    """Скорує сукупність моделлю області підтримки й будує окремий gold-набір та маніфест для продуктових вітрин."""
    settings: Settings = ctx.obj
    paths = _input_paths(settings)
    outputs = _output_paths(settings)
    vocabulary = _vocabulary_path(settings, SUPPORT_FEATURE_SET_VERSION.value)
    bronze = settings.paths.bronze_dir / "tenders.parquet"
    census = settings.paths.bronze_dir / "census" / "feed_census.parquet"
    api_tenders = settings.paths.bronze_dir / "api" / plan / "tenders.parquet"
    external_dir = settings.paths.data_dir / "external"
    mart = outputs.gold_dir / "mart_tender.parquet"
    require_files(
        outputs.artifact,
        outputs.bootstrap,
        paths.silver,
        paths.indicators,
        paths.audit_history_details,
        paths.audit_violation_mapping,
        paths.candidates_config,
        vocabulary,
        bronze,
        census,
        api_tenders,
        _MART_TENDER_SQL,
    )

    with catch_varta_error():
        artifact = load_support_artifact(outputs.artifact)
        scorer = artifact.scorer
        # Репліки, перенавчені з іншого артефакту, дали б стійкість топу чужої моделі
        load_support_bootstrap(outputs.bootstrap, artifact_path=outputs.artifact)
        digests = {
            "artifact": file_sha256(outputs.artifact),
            "bootstrap": file_sha256(outputs.bootstrap),
            "silver": file_sha256(paths.silver),
            "indicators": file_sha256(paths.indicators),
            "audit_history_details": file_sha256(paths.audit_history_details),
            "category_vocabulary": file_sha256(vocabulary),
            "bronze": file_sha256(bronze),
            "census": file_sha256(census),
            "api_tenders": file_sha256(api_tenders),
            "mart_sql": file_sha256(_MART_TENDER_SQL),
        }
        # Скорування на інших входах, ніж ті, на яких модель заморожено, дало б бал, якого продуктова збірка не прийме
        frozen = {
            "silver": scorer.input_sha256.get("silver"),
            "indicators": scorer.input_sha256.get("indicators"),
            "audit_history_details": scorer.input_sha256.get("audit_history_details"),
            "category_vocabulary": scorer.category_vocabulary_sha256,
        }
        changed = sorted(name for name, expected in frozen.items() if digests[name] != expected)
        if changed:
            raise ScoringError(
                f"support scoring: входи {', '.join(changed)} відрізняються від тих, на яких заморожено модель"
            )
        recorded = {
            "scores": outputs.scores,
            "mart": mart,
            "diagnostics": outputs.diagnostics,
            "replicas": outputs.replicas,
        }
        if outputs.run_manifest.exists() and is_current(outputs.scoring_metrics, digests, recorded):
            typer.echo(f"Score-support: набір {outputs.gold_dir} уже побудовано на цих входах, без змін")
            return

        started = time.perf_counter()
        sampler = MemorySampler("support-cli-mem-sampler")
        sampler.start()
        try:
            scoring = _score_support(
                **paths.as_dict(),
                artifact=outputs.artifact,
                bootstrap=outputs.bootstrap,
                output=outputs.scores,
                diagnostics=outputs.diagnostics,
                replicas=outputs.replicas,
            )
            gold = _gold_support(
                paths.silver,
                bronze,
                outputs.scores,
                census,
                api_tenders,
                external_dir,
                outputs.gold_dir,
                _MART_TENDER_SQL,
            )
        finally:
            sampler.stop()
        git_sha, git_dirty, source_sha256 = git_state()
        generated_at = datetime.now(UTC)
        _write_json(
            outputs.scoring_metrics,
            {
                "step": "score_support",
                "generated_at": generated_at.isoformat(),
                "git_sha": git_sha,
                "git_dirty": git_dirty,
                "source_sha256": source_sha256,
                "model_id": scorer.model_id,
                "input_sha256": digests,
                "output_sha256": {name: file_sha256(path) for name, path in recorded.items()},
                "scoring": scoring.as_metrics(),
                "gold": gold.as_metrics(),
                "duration_s": time.perf_counter() - started,
                "peak_memory_bytes": max(sampler.peak, scoring.peak_memory_bytes),
            },
        )
        _write_json(
            outputs.run_manifest,
            build_run_manifest(
                artifact,
                {
                    "silver": paths.silver,
                    "mart": mart,
                    "indicators": paths.indicators,
                    "audit_history_details": paths.audit_history_details,
                    "artifact": outputs.artifact,
                    "vocabulary": vocabulary,
                },
                git_sha=git_sha,
                git_dirty=git_dirty,
                generated_at=generated_at,
                scoring=scoring.as_metrics(),
            ),
        )
    typer.echo(
        f"Score-support: {scoring.n_scored} з {scoring.n_population} процедур оцінено, "
        f"поза балом {scoring.n_by_reason}, "
        f"{scoring.n_distinct_scores} різних значень бала, реплік {scoring.n_replicas}. Набір {outputs.gold_dir} "
        f"(входи приймання топу: {outputs.diagnostics.name}, {outputs.replicas.name}), "
        f"метрики {outputs.scoring_metrics}"
    )


@app.command("product-views-support")
def product_views_support(
    ctx: typer.Context,
    output_dir: Annotated[Path | None, typer.Option("--output-dir")] = None,
    memory_limit_mb: Annotated[int, typer.Option("--memory-limit-mb", min=128)] = 1024,
) -> None:
    """Будує продуктові вітрини з набору моделі області підтримки; межі суми беруться з її артефакту."""
    settings: Settings = ctx.obj
    outputs = _output_paths(settings)
    require_files(outputs.artifact, outputs.run_manifest)
    with catch_varta_error():
        lower, upper = support_bounds_uah(load_support_artifact(outputs.artifact).support)
        result = _product_views(
            _REPO_ROOT,
            outputs.run_manifest,
            output_dir or settings.paths.data_dir / "products",
            memory_limit_mb,
            lower,
            upper,
        )
    typer.echo(f"Продуктові вітрини моделі області підтримки підготовлено: {result}")
