import json
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final

import duckdb
import polars as pl
import psycopg
import typer
from pydantic import SecretStr

from varta.cli import support_validation, watchlist_validation
from varta.cli._common import catch_varta_error, not_implemented, require_files
from varta.cli.formatters import (
    bunching_exclusion_summary,
    bunching_headline,
    external_validity_lift_summary,
    injection_summary,
    manual_review_lift_summary,
    manual_review_reliability_summary,
)
from varta.core.exceptions import SchemaError, VartaError
from varta.core.pipeline import git_state, pipeline_step
from varta.domain.features import FeatureSetVersion
from varta.domain.identifiers import IdentifierClassifier
from varta.domain.thresholds import ThresholdResolver
from varta.domain.thresholds import decree1178_start as _decree1178_start
from varta.repository.models import DEFAULT_PER_BUYER
from varta.services.analysis.auc_ceiling import (
    AUC_CEILING_REGISTRY_PATH,
    AucCeilingReport,
    build_auc_ceiling_report,
    render_auc_ceiling_metrics_json,
    render_auc_learning_curve_markdown,
    render_model_errors_markdown,
)
from varta.services.analysis.audit_history_features import AUDIT_HISTORY_FEATURES, read_audit_history_conclusions
from varta.services.analysis.baseline_comparison import compute_baseline_comparison, render_baseline_markdown
from varta.services.analysis.bunching import BunchingArtifact, compute_bunching
from varta.services.analysis.concentration import ConcentrationArtifact, compute_concentration
from varta.services.analysis.evidence_manifest import EvidenceRoots
from varta.services.analysis.evidence_manifest import evaluate as evaluate_evidence
from varta.services.analysis.evidence_manifest import load_config as load_evidence_config
from varta.services.analysis.evidence_manifest import render_markdown as render_evidence_markdown
from varta.services.analysis.external_validity import ExternalValidityReport, compute_external_validity
from varta.services.analysis.frozen_scorer import FrozenScorerSpec, load_frozen_scorer_spec
from varta.services.analysis.injection import CARRIER_ROWS, CASES_PER_LEVEL, SEEDS, InjectionArtifact, compute_injection
from varta.services.analysis.injection_scorer import ScorerSensitivity, compute_scorer_sensitivity
from varta.services.analysis.manual_review import (
    PRECISION_KS,
    ContextReenrichment,
    ManualReviewExport,
    ManualReviewReport,
    compute_manual_review,
    export_blind_review,
    export_context_reenrichment,
)
from varta.services.analysis.model_development import load_candidate_registry
from varta.services.analysis.population import (
    PopulationReport,
    estimate_population,
    load_census_counts,
    load_disclosure_bands,
    load_segment_map,
)
from varta.services.analysis.population import render_markdown as render_population_markdown
from varta.services.analysis.price_feasibility import (
    FOCUS_CPV_PREFIX,
    FOCUS_SEGMENT,
    GATE_MIN_PROCEDURES,
    PriceFeasibilityArtifact,
    compute_price_feasibility,
    load_unit_comparability,
)
from varta.services.analysis.profiling import (
    COVERAGE_COLUMNS,
    PROFILE_COLUMNS,
    CoverageReport,
    ProfileReport,
    QualityReport,
    profile_coverage,
    profile_quality,
    profile_references,
    render_quality_markdown,
)
from varta.services.analysis.regime_break import RegimeBreakArtifact, compute_regime_break
from varta.services.analysis.robustness import RobustnessReport, compute_robustness
from varta.services.analysis.scoring import _file_sha256, load_scorer_artifact
from varta.services.analysis.scoring.top_k_acceptance import (
    DEFAULT_AMOUNT_FEATURES,
    AcceptanceConfig,
    AcceptanceReport,
    CriterionStatus,
    OverallStatus,
    ProductInput,
    RunMetadata,
    acceptance_payload,
    bind_product,
    config_params,
    evaluate_acceptance,
    load_product_frame,
    read_replicas,
    read_support_bounds,
)
from varta.services.analysis.splitting import SplittingArtifact, compute_splitting
from varta.services.analysis.support_scorer import support_scorer_paths
from varta.services.analysis.verification import VerificationReport, compare, render_latex, render_markdown
from varta.services.etl.external import (
    load_cpv_category_map,
    load_edrpou_placeholders,
    load_edrpou_validation_rows,
    load_threshold_rows,
)
from varta.services.etl.indicators import versioned_artifact_path
from varta.services.prozorro.sampling import read_regimes
from varta.viz.figures.benchmarks import plot_engine_benchmark

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_SPLITTING_SQL: Final = _REPO_ROOT / "sql" / "indicators_splitting.sql"
_CONFIG_DIR: Final = _REPO_ROOT / "config"
_MODELS_DIR: Final = _REPO_ROOT / "models"
_CANDIDATES_PATH: Final = _CONFIG_DIR / "model_development_v1.json"
_AUC_CEILING_REGISTRY_PATH: Final = _CONFIG_DIR / "auc_ceiling_v1.json"
_AUDIT_VIOLATION_MAPPING_PATH: Final = _CONFIG_DIR / "audit_violation_types_v1.csv"
_FROZEN_SCORER_SPEC_PATH: Final = _CONFIG_DIR / "frozen_scorer_v1.json"
_EVIDENCE_CONFIG_PATH: Final = _CONFIG_DIR / "thesis_evidence_v1.json"

_DIRECT_PLAN: Final = "benchmark"
_MAX_FAILED_SHARE: Final = 0.03
# Неповне приймання не є ні успіхом, ні провалом моделі: автоматизація має відрізняти його від обох
_ACCEPTANCE_EXIT_CODES: Final = {OverallStatus.PASS: 0, OverallStatus.FAIL: 1, OverallStatus.INCOMPLETE: 2}

if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Аналіз і артефакти дисертації")
app.add_typer(watchlist_validation.app, name="watchlist")
app.add_typer(support_validation.app)


@pipeline_step("profile")
def _profile(
    frame_path: Path,
    thresholds_path: Path,
    cpv_map_path: Path,
    validation_path: Path,
    placeholders_path: Path,
    layer: str,
) -> tuple[QualityReport, ProfileReport]:
    """Профілює якість даних таблиці та розраховує повноту покриття довідників."""
    resolver = ThresholdResolver(load_threshold_rows(thresholds_path))
    classifier = IdentifierClassifier(load_edrpou_validation_rows(validation_path))
    cpv_map = load_cpv_category_map(cpv_map_path)
    placeholders = load_edrpou_placeholders(placeholders_path)

    scan = pl.scan_parquet(frame_path)
    present = set(scan.collect_schema().names())
    missing = [name for name in PROFILE_COLUMNS if name not in present]
    if missing:
        raise SchemaError(f"profile: у каркасі {frame_path.name} бракує колонок {', '.join(missing)}")

    frame = scan.collect()
    return profile_quality(frame, layer), profile_references(frame, resolver, cpv_map, classifier, placeholders)


@app.command()
def profile(
    ctx: typer.Context,
    frame: Annotated[
        Path | None, typer.Option("--frame", help="Parquet шару замість data/bronze/tenders.parquet")
    ] = None,
    layer: Annotated[str, typer.Option("--layer", help="назва шару (доступний лише bronze)")] = "bronze",
) -> None:
    """Оцінює технічну якість шару даних і валідує відповідність зовнішнім класифікаторам."""
    settings: Settings = ctx.obj
    if layer != "bronze":
        typer.echo(f"profile: підтримується лише шар bronze, отримано '{layer}'", err=True)
        raise typer.Exit(1)

    frame_path = frame if frame is not None else settings.paths.bronze_dir / "tenders.parquet"
    external = settings.paths.data_dir / "external"
    thresholds_path = external / "thresholds.csv"
    cpv_map_path = external / "cpv_category_map.csv"
    validation_path = external / "edrpou_validation.csv"
    placeholders_path = external / "edrpou_placeholders.csv"

    inputs = (frame_path, thresholds_path, cpv_map_path, validation_path, placeholders_path)
    absent = [path for path in inputs if not path.exists()]
    if absent:
        typer.echo("Не знайдено вхідних файлів: " + ", ".join(str(path) for path in absent), err=True)
        raise typer.Exit(1)

    quality_path = settings.paths.reports_dir / "metrics" / f"quality_{layer}.json"
    profile_path = settings.paths.reports_dir / "metrics" / "profile.json"
    table_path = settings.paths.reports_dir / "tables" / f"data_quality_{layer}.md"

    started = time.perf_counter()
    with catch_varta_error():
        quality, references = _profile(
            frame_path, thresholds_path, cpv_map_path, validation_path, placeholders_path, layer
        )

    duration_s = time.perf_counter() - started
    params = {
        "layer": layer,
        "frame": str(frame_path),
        "thresholds": str(thresholds_path),
        "cpv_map": str(cpv_map_path),
        "edrpou_validation": str(validation_path),
        "edrpou_placeholders": str(placeholders_path),
    }
    _write_metrics(quality_path, "profile", params, quality.n_rows, quality.n_rows, duration_s, quality.as_metrics())
    _write_metrics(
        profile_path, "profile", params, references.n_rows, references.n_rows, duration_s, references.as_metrics()
    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(render_quality_markdown(quality), encoding="utf-8")

    excluded = sum(1 for finding in references.placeholders if finding.decision == "exclude")
    typer.echo(
        f"Profile [{layer}]: {quality.n_rows} рядків, дублікатів tender_id {quality.duplicate_tender_id}; "
        f"thresholds_coverage {references.thresholds.salient.share:.4f}, "
        f"CPV без категорії {references.cpv_unmapped.share:.4f}, "
        f"deferred {references.disclosure_dropped.share:.4f}; заглушок підтверджено {excluded}. "
        f"Метрики у {quality_path}, {profile_path} і {table_path}"
    )


@pipeline_step("verify")
def _verify(
    frame_path: Path, api_path: Path, items_path: Path, cpv_map_path: Path, thresholds_path: Path
) -> tuple[VerificationReport, int]:
    """Звіряє вибірковий каркас закупівель із первинними даними Prozorro API за ключем id."""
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
    """Порівнює атрибути вибірки з первинним джерелом API та фіксує узгодженість полів."""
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
    require_files(*inputs)

    started = time.perf_counter()
    with catch_varta_error():
        report, frame_rows = _verify(frame_path, api_path, items_path, cpv_map_path, thresholds_path)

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
    _write_metrics(
        metrics_path,
        "verify",
        params,
        frame_rows,
        report.matched_rows,
        time.perf_counter() - started,
        report.as_metrics(),
    )
    _write_tables(table_path, report)

    values = next(item for item in report.fields if item.field == "tender_value")
    typer.echo(
        f"Verify [{plan}]: зіставлено {report.matched_rows} із {report.api_rows} процедур, "
        f"tender_value збігається у {values.agreed}, "
        f"метрики у {metrics_path}, таблиця у {table_path.with_suffix('.md')}"
    )


def _write_metrics(
    path: Path,
    step: str,
    params: dict[str, Any],
    input_rows: int,
    output_rows: int,
    duration_s: float,
    body: dict[str, Any],
) -> None:
    """Записує метрики етапу конвеєра та метадані стану git у JSON-файл."""
    sha, dirty, source_sha256 = git_state()
    payload: dict[str, Any] = {
        "step": step,
        "git_sha": sha,
        "git_dirty": dirty,
        "source_sha256": source_sha256,
        "generated_at": datetime.now(UTC).isoformat(),
        "params": params,
        "input_rows": input_rows,
        "output_rows": output_rows,
        "duration_s": duration_s,
        **body,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _write_tables(base_path: Path, report: VerificationReport) -> None:
    """Експортує результати верифікації у форматах Markdown, CSV та LaTeX."""
    table = report.as_agreement_table()
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.with_suffix(".md").write_text(render_markdown(table), encoding="utf-8")
    table.write_csv(base_path.with_suffix(".csv"))
    base_path.with_suffix(".tex").write_text(render_latex(table), encoding="utf-8")


@pipeline_step("coverage")
def _coverage(frame_path: Path, thresholds_path: Path, focus_year: int, baseline_year: int) -> CoverageReport:
    """Аналізує помісячну щільність розкриття процедур у розрізі регуляторних режимів."""
    resolver = ThresholdResolver(load_threshold_rows(thresholds_path))
    scan = pl.scan_parquet(frame_path)
    missing = [name for name in COVERAGE_COLUMNS if name not in scan.collect_schema().names()]
    if missing:
        raise SchemaError(f"coverage: у каркасі {frame_path.name} бракує колонок {', '.join(missing)}")
    frame = scan.select(COVERAGE_COLUMNS).collect()
    return profile_coverage(frame, resolver, focus_year, baseline_year)


@app.command()
def coverage(
    ctx: typer.Context,
    frame: Annotated[
        Path | None, typer.Option("--frame", help="Parquet шару замість data/bronze/tenders.parquet")
    ] = None,
    layer: Annotated[str, typer.Option("--layer", help="назва шару, з якого взято каркас")] = "bronze",
    focus_year: Annotated[int, typer.Option("--focus-year", help="рік, який перевіряє правило рішення")] = 2022,
    baseline_year: Annotated[int, typer.Option("--baseline-year", help="рік, що задає рівень порівняння")] = 2023,
) -> None:
    """Визначає динаміку розкриття даних за місяцями для підтвердження меж регуляторних режимів."""
    settings: Settings = ctx.obj
    frame_path = frame if frame is not None else settings.paths.bronze_dir / "tenders.parquet"
    thresholds_path = settings.paths.data_dir / "external" / "thresholds.csv"
    metrics_path = settings.paths.reports_dir / "metrics" / "coverage_by_month.json"

    require_files(frame_path, thresholds_path)

    started = time.perf_counter()
    with catch_varta_error():
        report = _coverage(frame_path, thresholds_path, focus_year, baseline_year)

    params = {
        "layer": layer,
        "frame": str(frame_path),
        "thresholds": str(thresholds_path),
        "focus_year": focus_year,
        "baseline_year": baseline_year,
    }
    _write_metrics(
        metrics_path,
        "coverage",
        params,
        report.total_rows,
        len(report.months),
        time.perf_counter() - started,
        report.as_metrics(),
    )

    typer.echo(
        f"Coverage [{layer}]: {len(report.months)} місяців, {report.total_rows} процедур; "
        f"вердикт '{report.hypothesis.verdict}' - {report.hypothesis.verdict_note} "
        f"Метрики у {metrics_path}"
    )


@pipeline_step("population")
def _population(
    frame_path: Path, api_path: Path, items_path: Path, segments_path: Path, thresholds_path: Path, census_path: Path
) -> tuple[PopulationReport, int]:
    """Екстраполює стратифіковані оцінки повноти та вартості на генеральну сукупність."""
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
    """Обчислює зважені популяційні оцінки з довірчими інтервалами для генеральної сукупності."""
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
    require_files(*inputs)

    started = time.perf_counter()
    with catch_varta_error():
        report, frame_rows = _population(frame_path, api_path, items_path, segments_path, thresholds_path, census_path)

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
    """Формує та записує JSON-файл популяційних оцінок і стану пайплайну."""
    sha, dirty, source_sha256 = git_state()
    payload: dict[str, Any] = {
        "step": "population",
        "git_sha": sha,
        "git_dirty": dirty,
        "source_sha256": source_sha256,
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
    """Зберігає підсумкові звіти популяційних оцінок у форматах Markdown, CSV та LaTeX."""
    table = report.as_table()
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.with_suffix(".md").write_text(render_population_markdown(report), encoding="utf-8")
    table.write_csv(base_path.with_suffix(".csv"))
    base_path.with_suffix(".tex").write_text(render_latex(table), encoding="utf-8")


@pipeline_step("bunching")
def _bunching(frame_path: Path, thresholds_path: Path) -> BunchingArtifact:
    """Оцінює співвідношення емпіричних щільностей сум договорів навколо вартісних порогів."""
    resolver = ThresholdResolver(load_threshold_rows(thresholds_path))
    return compute_bunching(frame_path, resolver)


@app.command()
def bunching(
    ctx: typer.Context,
    frame: Annotated[
        Path | None, typer.Option("--frame", help="Parquet шару замість data/silver/tenders.parquet")
    ] = None,
) -> None:
    """Виявляє аномальне скупчення сум контрактів безпосередньо нижче регуляторних меж."""
    settings: Settings = ctx.obj
    frame_path = frame if frame is not None else settings.paths.data_dir / "silver" / "tenders.parquet"
    thresholds_path = settings.paths.data_dir / "external" / "thresholds.csv"
    metrics_path = settings.paths.reports_dir / "metrics" / "bunching.json"

    require_files(frame_path, thresholds_path)

    started = time.perf_counter()
    with catch_varta_error():
        artifact = _bunching(frame_path, thresholds_path)

    report = artifact.report
    params = {"frame": str(frame_path), "thresholds": str(thresholds_path)}
    _write_metrics(
        metrics_path,
        "bunching",
        params,
        report.input_rows,
        report.retained_rows,
        time.perf_counter() - started,
        artifact.as_metrics(),
    )

    typer.echo(
        f"Bunching: {report.retained_rows} із {report.input_rows} процедур після виключень "
        f"({report.excluded_rows} виключено: {bunching_exclusion_summary(report)}); "
        f"{bunching_headline(report)} Метрики у {metrics_path}"
    )


@pipeline_step("splitting")
def _splitting(frame_path: Path, thresholds_path: Path, placeholders_path: Path) -> SplittingArtifact:
    """Ідентифікує підозрілі серії договорів дроблення в межах ковзного 30-денного інтервалу."""
    resolver = ThresholdResolver(load_threshold_rows(thresholds_path))
    placeholders = load_edrpou_placeholders(placeholders_path)
    return compute_splitting(frame_path, resolver, _SPLITTING_SQL, placeholders)


@app.command()
def splitting(
    ctx: typer.Context,
    frame: Annotated[
        Path | None, typer.Option("--frame", help="Parquet шару замість data/silver/tenders.parquet")
    ] = None,
) -> None:
    """Розраховує ознаки штучного дроблення предмета закупівлі між тими самими контрагентами."""
    settings: Settings = ctx.obj
    frame_path = frame if frame is not None else settings.paths.data_dir / "silver" / "tenders.parquet"
    thresholds_path = settings.paths.data_dir / "external" / "thresholds.csv"
    placeholders_path = settings.paths.data_dir / "external" / "edrpou_placeholders.csv"
    metrics_path = settings.paths.reports_dir / "metrics" / "splitting.json"

    require_files(frame_path, thresholds_path, placeholders_path)

    started = time.perf_counter()
    with catch_varta_error():
        artifact = _splitting(frame_path, thresholds_path, placeholders_path)

    report = artifact.report
    params = {"frame": str(frame_path), "thresholds": str(thresholds_path), "placeholders": str(placeholders_path)}
    _write_metrics(
        metrics_path,
        "splitting",
        params,
        report.input_rows,
        report.retained_rows,
        time.perf_counter() - started,
        artifact.as_metrics(),
    )

    typer.echo(
        f"Splitting: {report.retained_rows} із {report.input_rows} рядків утримано "
        f"({report.excluded_rows} виключено); груп із 3+ договорами у серії: "
        f"{report.groups_3plus} із {report.groups_total}. Метрики у {metrics_path}"
    )


@pipeline_step("concentration")
def _concentration(
    frame_path: Path, thresholds_path: Path, validation_path: Path, placeholders_path: Path, pii_hash_pepper: SecretStr
) -> ConcentrationArtifact:
    """Обчислює метрики концентрації постачальників та індекс Херфіндаля-Хіршмана."""
    resolver = ThresholdResolver(load_threshold_rows(thresholds_path))
    classifier = IdentifierClassifier(load_edrpou_validation_rows(validation_path))
    placeholders = load_edrpou_placeholders(placeholders_path)
    return compute_concentration(frame_path, resolver, classifier, pii_hash_pepper, placeholders)


@app.command()
def concentration(
    ctx: typer.Context,
    frame: Annotated[
        Path | None, typer.Option("--frame", help="Parquet шару замість data/silver/tenders.parquet")
    ] = None,
) -> None:
    """Визначає монополізацію портфелів замовників через частки постачальників та індекс HHI."""
    settings: Settings = ctx.obj
    frame_path = frame if frame is not None else settings.paths.data_dir / "silver" / "tenders.parquet"
    external = settings.paths.data_dir / "external"
    thresholds_path = external / "thresholds.csv"
    validation_path = external / "edrpou_validation.csv"
    placeholders_path = external / "edrpou_placeholders.csv"
    metrics_path = settings.paths.reports_dir / "metrics" / "concentration.json"

    require_files(frame_path, thresholds_path, validation_path, placeholders_path)

    started = time.perf_counter()
    with catch_varta_error():
        artifact = _concentration(
            frame_path, thresholds_path, validation_path, placeholders_path, settings.pipeline.pii_hash_pepper
        )

    report = artifact.report
    params = {
        "frame": str(frame_path),
        "thresholds": str(thresholds_path),
        "edrpou_validation": str(validation_path),
        "placeholders": str(placeholders_path),
    }
    _write_metrics(
        metrics_path,
        "concentration",
        params,
        report.input_rows,
        report.retained_rows,
        time.perf_counter() - started,
        artifact.as_metrics(),
    )

    typer.echo(
        f"Concentration: {report.retained_rows} із {report.input_rows} рядків утримано "
        f"({report.excluded_rows} виключено); замовників у звіті: {len(report.by_buyer)}. "
        f"Метрики у {metrics_path}"
    )


@pipeline_step("regime_break")
def _regime_break(frame_path: Path, thresholds_path: Path) -> RegimeBreakArtifact:
    """Порівнює структурні зміни у щільності сум навколо порога 100 тис. грн до і після постанови №1178."""
    resolver = ThresholdResolver(load_threshold_rows(thresholds_path))
    return compute_regime_break(frame_path, resolver)


@app.command("regime-break")
def regime_break(
    ctx: typer.Context,
    frame: Annotated[
        Path | None, typer.Option("--frame", help="Parquet шару замість data/silver/tenders.parquet")
    ] = None,
) -> None:
    """Аналізує регуляторний розрив у щільності сум для валідації квазі-експериментального дизайну."""
    settings: Settings = ctx.obj
    frame_path = frame if frame is not None else settings.paths.data_dir / "silver" / "tenders.parquet"
    thresholds_path = settings.paths.data_dir / "external" / "thresholds.csv"
    metrics_path = settings.paths.reports_dir / "metrics" / "regime_break.json"

    require_files(frame_path, thresholds_path)

    started = time.perf_counter()
    with catch_varta_error():
        artifact = _regime_break(frame_path, thresholds_path)

    params = {"frame": str(frame_path), "thresholds": str(thresholds_path)}
    _write_metrics(
        metrics_path,
        "regime_break",
        params,
        artifact.input_rows,
        artifact.retained_rows,
        time.perf_counter() - started,
        artifact.as_metrics(),
    )

    verdict = artifact.verdict
    typer.echo(
        f"Regime break: {artifact.retained_rows} із {artifact.input_rows} процедур у сукупності; "
        f"сигнал на {verdict['primary_signals']} із {verdict['primary_pairs']} справжніх пар, "
        f"значущих плацебо {verdict['placebo_significant']} із {verdict['placebo_pairs']}; "
        f"природний експеримент {'підтверджено' if verdict['natural_experiment_supported'] else 'не підтверджено'}. "
        f"Метрики у {metrics_path}"
    )


@pipeline_step("price_feasibility")
def _price_feasibility(
    frame_path: Path, items_path: Path, comparability_path: Path, *, direct: bool
) -> PriceFeasibilityArtifact:
    """Оцінює придатність та повноту номенклатурних одиниць для побудови цінових порівнянь."""
    return compute_price_feasibility(frame_path, items_path, load_unit_comparability(comparability_path), direct=direct)


def _metrics_plan(path: Path) -> str | None:
    """Витягує ідентифікатор плану збору із наявного JSON-файла метрик."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    params = payload.get("params") if isinstance(payload, dict) else None
    plan = params.get("plan") if isinstance(params, dict) else None
    return plan if isinstance(plan, str) else None


def _check_crawl_complete(path: Path, plan: str) -> None:
    """Перевіряє успішне завершення збору без перевищення ліміту помилок або аварійних обривів."""
    if not path.exists():
        raise SchemaError(f"Метрики збору '{plan}' не знайдено: {path} - спершу `just crawl-{plan}`")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaError(f"{path.name}: не читається як JSON ({exc})") from exc
    if not isinstance(payload, dict):
        raise SchemaError(f"{path.name}: очікувався об'єкт JSON")

    total, failed, interrupted = payload.get("total"), payload.get("failed"), payload.get("interrupted")
    if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
        raise SchemaError(f"{path.name}: поле 'total' має бути додатним цілим")
    if not isinstance(failed, int) or isinstance(failed, bool):
        raise SchemaError(f"{path.name}: поле 'failed' має бути цілим")
    if interrupted is True:
        raise SchemaError(f"{path.name}: збір перервано (interrupted=true) - завершіть `just crawl-{plan}`")

    share = failed / total
    if share > _MAX_FAILED_SHARE:
        raise SchemaError(
            f"{path.name}: частка помилок {share * 100:.2f} % перевищує допуск {_MAX_FAILED_SHARE * 100:.0f} % "
            f"({failed} із {total}) - прямий рахунок на неповному зборі не приймається"
        )


@app.command("price-feasibility")
def price_feasibility(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/bronze/api")] = "verification",
    frame: Annotated[
        Path | None, typer.Option("--frame", help="Parquet шару замість data/silver/tenders.parquet")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="перезаписати метрики, що належать іншому плану збору")
    ] = False,
) -> None:
    """Оцінює технічну можливість розрахунку зіставних цін за специфікацією товарів."""
    settings: Settings = ctx.obj
    frame_path = frame if frame is not None else settings.paths.data_dir / "silver" / "tenders.parquet"
    items_path = settings.paths.bronze_dir / "api" / plan / "items.parquet"
    comparability_path = settings.paths.data_dir / "external" / "unit_comparability.csv"
    metrics_filename = "price_feasibility.json" if plan == "verification" else f"price_feasibility_{plan}.json"
    metrics_path = settings.paths.reports_dir / "metrics" / metrics_filename
    direct = plan == _DIRECT_PLAN

    require_files(frame_path, items_path, comparability_path)

    owner = _metrics_plan(metrics_path)
    if owner is not None and owner != plan and not force:
        typer.echo(
            f"Price feasibility: {metrics_path} належить плану '{owner}', а запуск іде з планом '{plan}'; "
            "перезапис заблоковано, повторіть із --force",
            err=True,
        )
        raise typer.Exit(1)

    if direct:
        crawl_metrics_path = settings.paths.reports_dir / "metrics" / f"crawl_{plan}.json"
        with catch_varta_error():
            _check_crawl_complete(crawl_metrics_path, plan)

    started = time.perf_counter()
    with catch_varta_error():
        artifact = _price_feasibility(frame_path, items_path, comparability_path, direct=direct)

    params = {
        "plan": plan,
        "direct": direct,
        "frame": str(frame_path),
        "items": str(items_path),
        "unit_comparability": str(comparability_path),
        "gate_min_procedures": GATE_MIN_PROCEDURES,
        "focus_segment": FOCUS_SEGMENT,
        "focus_cpv_prefix": FOCUS_CPV_PREFIX,
    }
    _write_metrics(
        metrics_path,
        "price_feasibility",
        params,
        artifact.input_rows,
        artifact.overall.n_all,
        time.perf_counter() - started,
        artifact.as_metrics(),
    )

    focus, estimate, gate = artifact.focus, artifact.estimate, artifact.gate
    basis = "за нижньою межею" if gate.provisional else "за прямим рахунком n_dimensional"
    verdict = (
        "рішення попереднє до прямої вибірки суцільного збору"
        if gate.provisional
        else "рішення остаточне (суцільний збір)"
    )
    typer.echo(
        f"Price feasibility [{plan}]: сегмент {FOCUS_SEGMENT} у CPV {FOCUS_CPV_PREFIX}* - сирі числа вибірки "
        f"n_dimensional {focus.n_dimensional}, n_countable {focus.n_countable}, n_all {focus.n_all} "
        f"із {focus.tenders_with_items}; сукупність клітинки {estimate.population_total}, оцінка "
        f"{estimate.extrapolated_point:.0f} [{estimate.extrapolated_low:.0f}; {estimate.extrapolated_high:.0f}]. "
        f"Ворота {basis} проти {GATE_MIN_PROCEDURES}: епік E4 "
        f"{'продовжується' if gate.epic_e4_continues else 'скасовано'}"
        f"{' (поріг тримається лише на n_countable)' if gate.holds_on_countable_only else ''}, "
        f"{verdict}. Метрики у {metrics_path}"
    )


@pipeline_step("external_validity")
def _external_validity(
    scores_path: Path,
    monitoring_index_path: Path,
    population_path: Path,
    n_bins: int,
    random_state: int,
    train_end: date,
) -> ExternalValidityReport:
    """Вимірює концентрацію та показник ліфту підтверджених порушень ДАСУ у верхніх децилях скорингу."""
    return compute_external_validity(
        scores_path,
        monitoring_index_path,
        population_path,
        train_end=train_end,
        n_bins=n_bins,
        random_state=random_state,
    )


def _accepted_scorer_spec() -> FrozenScorerSpec:
    """Завантажує конфігурацію фінального прийнятого скорера з реєстру моделей."""
    return load_frozen_scorer_spec(_FROZEN_SCORER_SPEC_PATH, load_candidate_registry(_AUC_CEILING_REGISTRY_PATH))


def _accepted_scorer_train_end() -> date:
    """Повертає дату завершення навчального інтервалу для зафіксованої моделі."""
    spec = _accepted_scorer_spec()
    return load_scorer_artifact(_MODELS_DIR / f"scorer_{spec.candidate}_{spec.version}.json").train_end


def _accepted_scorer_train_window() -> tuple[date, date]:
    """Визначає початкову та кінцеву дати інтервалу навчання замороженого скорера."""
    spec = _accepted_scorer_spec()
    artifact = load_scorer_artifact(_MODELS_DIR / f"scorer_{spec.candidate}_{spec.version}.json")
    return artifact.train_start, artifact.train_end


@app.command("external-validity")
def external_validity(
    ctx: typer.Context, n_bins: Annotated[int, typer.Option("--n-bins", help="кількість бінів рангу; 10 - децилі")] = 10
) -> None:
    """Оцінює зовнішню валідність моделі через зіставлення її рангів із висновками перевірок ДАСУ."""
    settings: Settings = ctx.obj
    scores_path = settings.paths.data_dir / "gold" / "scores.parquet"
    population_path = settings.paths.data_dir / "gold" / "mart_tender.parquet"
    conclusion_labels_path = settings.paths.data_dir / "silver" / "audit_labels_v1.parquet"
    legacy_monitoring_path = settings.paths.bronze_dir / "audit" / "monitoring_index.parquet"
    monitoring_index_path = conclusion_labels_path if conclusion_labels_path.exists() else legacy_monitoring_path
    metrics_path = settings.paths.reports_dir / "metrics" / "external_validity.json"

    inputs = (scores_path, monitoring_index_path, population_path, _AUC_CEILING_REGISTRY_PATH, _FROZEN_SCORER_SPEC_PATH)
    require_files(*inputs)

    started = time.perf_counter()
    seed = settings.pipeline.pipeline_seed
    with catch_varta_error():
        train_end = _accepted_scorer_train_end()
        report = _external_validity(scores_path, monitoring_index_path, population_path, n_bins, seed, train_end)

    intersection = f"мічених у перетині зі скорованою популяцією {report.n_labeled} з {report.n_scored_population}"
    params = {
        "scores": str(scores_path),
        "monitoring_index": str(monitoring_index_path),
        "population": str(population_path),
        "train_end": train_end.isoformat(),
        "n_bins": n_bins,
        "seed": seed,
        "intersection_note": (
            f"{intersection}; частка звітується від міченої підмножини, а не від сукупності моніторингів; "
            f"повний зовнішній критерій (усі методи закупівлі, без перетину зі скорованою популяцією) - "
            f"{report.n_external_labels} бінарних міток"
        ),
    }
    spec = _accepted_scorer_spec()
    payload = report.as_metrics()
    models = payload.get("models", {})
    if "additive_context" in models:
        models[spec.candidate] = models.pop("additive_context")
    payload["model_id"] = spec.candidate
    payload["label_policy"] = "primary_label" if monitoring_index_path == conclusion_labels_path else "status_compat"
    payload["input_sha256"] = {
        "scores": _file_sha256(scores_path),
        "population": _file_sha256(population_path),
        "labels": _file_sha256(monitoring_index_path),
        "scorer_artifact": _file_sha256(_MODELS_DIR / f"scorer_{spec.candidate}_{spec.version}.json"),
    }
    _write_metrics(
        metrics_path,
        "external_validity",
        params,
        report.n_input_rows,
        report.n_labeled,
        time.perf_counter() - started,
        payload,
    )

    typer.echo(
        f"External validity: {intersection} (зовнішній критерій загалом - {report.n_external_labels} міток), "
        f"з них addressed {report.n_addressed}; поза тестом {report.n_train_window_rows} рядків вікна навчання "
        f"(до {train_end.isoformat()}) і {report.n_without_population_match} без пари у вітрині; базова частка "
        f"{report.base_rate * 100:.2f} %, ліфт верхнього з {n_bins} бінів - {external_validity_lift_summary(report)}. "
        f"Метрики у {metrics_path}"
    )


_DEFAULT_MANUAL_REVIEW_TOP_N: Final = 60
_DEFAULT_MANUAL_REVIEW_CONTROL_N: Final = 60


@pipeline_step("manual_review_export")
def _manual_review_export(mart_path: Path, top_n: int, control_n: int, seed: int) -> ManualReviewExport:
    """Генерує рандомізовану сліпу вибірку з високоризикових і контрольних процедур для експертної розмітки."""
    return export_blind_review(mart_path, top_n, control_n, seed)


@app.command("manual-review-export")
def manual_review_export(
    ctx: typer.Context,
    top_n: Annotated[
        int, typer.Option("--top-n", help="скільки процедур топу вивантажити")
    ] = _DEFAULT_MANUAL_REVIEW_TOP_N,
    control_n: Annotated[
        int, typer.Option("--control-n", help="скільки випадкових процедур контролю додати")
    ] = _DEFAULT_MANUAL_REVIEW_CONTROL_N,
    force: Annotated[bool, typer.Option("--force", help="перезаписати наявні файли ручної перевірки")] = False,
) -> None:
    """Формує деідентифіковану вибірку процедур для сліпого аудиту експертами."""
    settings: Settings = ctx.obj
    mart_path = settings.paths.data_dir / "gold" / "mart_tender.parquet"
    output_path = settings.paths.data_dir / "external" / "manual_review.csv"
    key_path = settings.paths.reports_dir / "tables" / "manual_review_key.csv"
    metrics_path = settings.paths.reports_dir / "metrics" / "manual_review_export.json"

    # Захист від перезапису робочого файла розмітки з уже проставленими вердиктами
    if (output_path.exists() or key_path.exists()) and not force:
        typer.echo(
            f"Manual review: {output_path} або {key_path} уже існують - можливо, там уже є вердикти; "
            "повторіть із --force для перегенерації (стара відповідність review_id втрачається)",
            err=True,
        )
        raise typer.Exit(1)
    if not mart_path.exists():
        typer.echo(f"Не знайдено {mart_path}", err=True)
        raise typer.Exit(1)

    started = time.perf_counter()
    with catch_varta_error():
        export = _manual_review_export(mart_path, top_n, control_n, settings.pipeline.pipeline_seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    export.blind_frame.write_csv(output_path)
    export.key_frame.write_csv(key_path)
    _write_metrics(
        metrics_path,
        "manual_review_export",
        {
            "mart": str(mart_path),
            "top_n": top_n,
            "control_n": control_n,
            "seed": settings.pipeline.pipeline_seed,
            "population": "information_complete",
        },
        export.total_scored_rows,
        export.blind_frame.height,
        time.perf_counter() - started,
        {
            "eligible_rows": export.eligible_rows,
            "review_sha256": _file_sha256(output_path),
            "key_sha256": _file_sha256(key_path),
        },
    )
    typer.echo(
        f"Manual review: {top_n} топ + {control_n} контроль із {export.eligible_rows} information-complete "
        f"рядків ({export.total_scored_rows} прошкорованих загалом) "
        f"перемішано наосліп у {output_path}; ключ у {key_path}; метрики у {metrics_path}; "
        "протокол - reports/tables/manual_review_protocol.md"
    )


@pipeline_step("manual_review_score")
def _manual_review_score(review_path: Path, key_path: Path) -> ManualReviewReport:
    """Обчислює показники точності та ліфту на основі заповнених експертних вердиктів."""
    return compute_manual_review(review_path, key_path, PRECISION_KS)


@app.command("manual-review-score")
def manual_review_score(ctx: typer.Context) -> None:
    """Розраховує метрики точності та ліфту за результатами сліпого ручного аудиту."""
    settings: Settings = ctx.obj
    review_path = settings.paths.data_dir / "external" / "manual_review.csv"
    key_path = settings.paths.reports_dir / "tables" / "manual_review_key.csv"
    metrics_path = settings.paths.reports_dir / "metrics" / "manual_review.json"

    missing = [path for path in (review_path, key_path) if not path.exists()]
    if missing:
        typer.echo(
            "Не знайдено " + ", ".join(str(path) for path in missing) + " - спершу `manual-review-export`", err=True
        )
        raise typer.Exit(1)

    started = time.perf_counter()
    with catch_varta_error():
        report = _manual_review_score(review_path, key_path)

    payload = report.as_metrics()
    payload["input_sha256"] = {"review": _file_sha256(review_path), "key": _file_sha256(key_path)}
    payload["evidence_scope"] = "fixed_historical_sample_post_hoc_corrected"
    payload["final_scorer_validation"] = False
    payload["interpretation"] = (
        "Межі сценарні; статистична перевага топу не підтверджена. Вердикти виправлено після отримання "
        "попередніх метрик. Ліміт insufficient_info не є доказом надійності. "
        "Оцінка стосується цієї історичної вибірки, а не перевірки top-k нового скорера."
    )
    _write_metrics(
        metrics_path,
        "manual_review",
        {"review": str(review_path), "key": str(key_path), "precision_ks": list(PRECISION_KS)},
        report.n_top_reviewed + report.n_control_reviewed,
        report.n_top_reviewed + report.n_control_reviewed,
        time.perf_counter() - started,
        payload,
    )
    typer.echo(
        f"Manual review: топ {report.precision_lower:.2f}-{report.precision_upper:.2f}, "
        f"контроль {report.base_rate_lower:.2f}-{report.base_rate_upper:.2f}, "
        f"ліфт {manual_review_lift_summary(report)}; {manual_review_reliability_summary(report)}; "
        f"ключ {report.key_hash[:12]}. Метрики у {metrics_path}"
    )


@pipeline_step("manual_review_reenrich")
def _manual_review_reenrich(key_path: Path, mart_path: Path, review_path: Path, out_path: Path) -> ContextReenrichment:
    """Вивантажує розширені контекстні поля для процедур із невизначеним експертним статусом."""
    return export_context_reenrichment(key_path, mart_path, review_path, out_path)


@app.command("manual-review-reenrich")
def manual_review_reenrich(
    ctx: typer.Context,
    mart: Annotated[
        Path | None, typer.Option("--mart", help="Parquet вітрини замість data/gold/mart_tender.parquet")
    ] = None,
) -> None:
    """Формує додатковий контекст для процедур, де експертам забракло інформації."""
    settings: Settings = ctx.obj
    mart_path = mart or settings.paths.data_dir / "gold" / "mart_tender.parquet"
    review_path = settings.paths.data_dir / "external" / "manual_review.csv"
    key_path = settings.paths.reports_dir / "tables" / "manual_review_key.csv"
    out_path = settings.paths.reports_dir / "tables" / "manual_review_reenrichment.csv"

    missing = [path for path in (review_path, key_path, mart_path) if not path.exists()]
    if missing:
        typer.echo("Не знайдено " + ", ".join(str(path) for path in missing), err=True)
        raise typer.Exit(1)

    with catch_varta_error():
        result = _manual_review_reenrich(key_path, mart_path, review_path, out_path)

    typer.echo(
        f"Manual review reenrich: {result.n_insufficient} рядків insufficient_info, "
        f"нові значення є для {result.n_rows_recovered} з них ({result.frame.height} полів); "
        f"перелік у {out_path}, {review_path} не змінено"
    )


@dataclass(slots=True, frozen=True)
class _ScorerInputs:
    """Зберігає шляхи до артефактів скорера, словника категорій та зафіксовану версію набору ознак."""

    artifact: Path
    vocabulary: Path
    feature_set_version: FeatureSetVersion


def _accepted_scorer_inputs(settings: "Settings") -> _ScorerInputs:
    """Формує структуру шляхів до навченої моделі та відповідного категоріального словника."""
    spec = _accepted_scorer_spec()
    version = spec.feature_set_version
    return _ScorerInputs(
        artifact=_MODELS_DIR / f"scorer_{spec.candidate}_{spec.version}.json",
        vocabulary=_MODELS_DIR / f"category_vocabulary_{settings.pipeline.scaler_version}_{version.value}.json",
        feature_set_version=version,
    )


@pipeline_step("injection")
def _injection(
    frame_path: Path,
    items_path: Path,
    thresholds_path: Path,
    placeholders_path: Path,
    carrier_rows: int,
    cases_per_level: int,
    indicators_path: Path,
    scorer_artifact_path: Path,
    category_vocabulary_path: Path,
    audit_details_path: Path,
    audit_violation_mapping_path: Path,
) -> tuple[InjectionArtifact, ScorerSensitivity]:
    """Виконує симуляцію патернів зловживань та оцінює чутливість моделей до внесених збурень."""
    resolver = ThresholdResolver(load_threshold_rows(thresholds_path))
    placeholders = load_edrpou_placeholders(placeholders_path)
    scorer_artifact = load_scorer_artifact(scorer_artifact_path)
    # Завантаження висновків аудитів необхідне лише за наявності відповідних ознак у моделі
    audit_conclusions = (
        read_audit_history_conclusions(audit_details_path, frame_path, audit_violation_mapping_path)
        if set(scorer_artifact.feature_names) & set(AUDIT_HISTORY_FEATURES)
        else None
    )
    sensitivity = compute_scorer_sensitivity(
        frame_path,
        indicators_path,
        resolver,
        scorer_artifact,
        artifact_sha256=_file_sha256(scorer_artifact_path),
        category_vocabulary_path=category_vocabulary_path,
        carrier_rows=carrier_rows,
        cases_per_level=cases_per_level,
        seeds=SEEDS,
        audit_conclusions=audit_conclusions,
    )
    artifact = compute_injection(
        frame_path,
        items_path,
        resolver,
        _SPLITTING_SQL,
        placeholders,
        carrier_rows=carrier_rows,
        cases_per_level=cases_per_level,
        seeds=SEEDS,
    )
    return artifact, sensitivity


@app.command()
def injection(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/bronze/api")] = "verification",
    frame: Annotated[
        Path | None, typer.Option("--frame", help="Parquet шару замість data/silver/tenders.parquet")
    ] = None,
    carrier_rows: Annotated[int, typer.Option("--carrier-rows", help="Обсяг носія - копії шару")] = CARRIER_ROWS,
    cases: Annotated[int, typer.Option("--cases", help="Кількість випадків на рівень інтенсивності")] = CASES_PER_LEVEL,
    indicators: Annotated[
        Path | None,
        typer.Option("--indicators", help="Parquet ознак замість data/gold/indicators_<версія набору скорера>.parquet"),
    ] = None,
) -> None:
    """Проводить тестування стійкості через ін'єкцію синтетичних аномалій у реальний каркас даних."""
    settings: Settings = ctx.obj
    frame_path = frame if frame is not None else settings.paths.data_dir / "silver" / "tenders.parquet"
    items_path = settings.paths.bronze_dir / "api" / plan / "items.parquet"
    external = settings.paths.data_dir / "external"
    thresholds_path = external / "thresholds.csv"
    placeholders_path = external / "edrpou_placeholders.csv"
    metrics_path = settings.paths.reports_dir / "metrics" / "injection.json"
    audit_details_path = settings.paths.bronze_dir / "audit" / "monitoring_details_audit_history_v1.parquet"

    with catch_varta_error():
        scorer = _accepted_scorer_inputs(settings)
    indicators_path = indicators or versioned_artifact_path(
        settings.paths.data_dir / "gold" / "indicators.parquet", scorer.feature_set_version
    )

    inputs = (
        frame_path,
        items_path,
        thresholds_path,
        placeholders_path,
        indicators_path,
        scorer.artifact,
        scorer.vocabulary,
    )
    require_files(*inputs)

    started = time.perf_counter()
    with catch_varta_error():
        artifact, sensitivity = _injection(
            frame_path,
            items_path,
            thresholds_path,
            placeholders_path,
            carrier_rows,
            cases,
            indicators_path,
            scorer.artifact,
            scorer.vocabulary,
            audit_details_path,
            _AUDIT_VIOLATION_MAPPING_PATH,
        )

    params = {
        "plan": plan,
        "frame": str(frame_path),
        "items": str(items_path),
        "thresholds": str(thresholds_path),
        "placeholders": str(placeholders_path),
        "indicators": str(indicators_path),
        "scorer_artifact": str(scorer.artifact),
        "category_vocabulary": str(scorer.vocabulary),
        "carrier_rows": carrier_rows,
        "cases_per_level": cases,
        "seeds": list(artifact.seeds),
    }
    _write_metrics(
        metrics_path,
        "injection",
        params,
        artifact.carrier_rows,
        artifact.total_cases,
        time.perf_counter() - started,
        {**artifact.as_metrics(), "scorer_sensitivity": sensitivity.as_dict()},
    )

    identity = sensitivity.identity
    typer.echo(
        f"Injection: {artifact.total_cases} випадків у носії на {artifact.carrier_rows} рядків "
        f"({artifact.window[0]}..{artifact.window[1]}); {injection_summary(artifact)}. Скорер "
        f"{sensitivity.model_id}: {sensitivity.hosts} носіїв сегмента A, еталон рангу {sensitivity.reference_rows} "
        f"рядків, контроль тотожності - {identity.mismatched} розбіжностей з {identity.hosts}. Метрики у {metrics_path}"
    )


_FINAL_PROTOCOL_NAME: Final = "model_evaluation_protocol_v3_final.json"


@pipeline_step("robustness")
def _robustness(
    scores_path: Path, indicators_path: Path, protocol_path: Path, scorer_artifact_path: Path, test_year: int
) -> RobustnessReport:
    """Оцінює робастність скорингу, конкордантність рангів та зв'язок з ортогональними ознаками."""
    return compute_robustness(
        scores_path,
        indicators_path,
        protocol_path,
        load_scorer_artifact(scorer_artifact_path),
        artifact_sha256=_file_sha256(scorer_artifact_path),
        test_year=test_year,
    )


@app.command()
def robustness(
    ctx: typer.Context,
    scores: Annotated[
        Path | None, typer.Option("--scores", help="Parquet балів замість data/gold/scores.parquet")
    ] = None,
    indicators: Annotated[
        Path | None,
        typer.Option("--indicators", help="Parquet ознак замість data/gold/indicators_<версія набору скорера>.parquet"),
    ] = None,
    protocol: Annotated[
        Path | None,
        typer.Option("--protocol", help=f"JSON фінального протоколу замість reports/tables/{_FINAL_PROTOCOL_NAME}"),
    ] = None,
) -> None:
    """Аналізує стабільність точності P@k та рангову узгодженість фінального скорера."""
    settings: Settings = ctx.obj
    metrics_path = settings.paths.reports_dir / "metrics" / "robustness.json"
    test_year = settings.pipeline.pipeline_test_year
    started = time.perf_counter()
    with catch_varta_error():
        scorer = _accepted_scorer_inputs(settings)
        scores_path = scores or settings.paths.data_dir / "gold" / "scores.parquet"
        indicators_path = indicators or versioned_artifact_path(
            settings.paths.data_dir / "gold" / "indicators.parquet", scorer.feature_set_version
        )
        protocol_path = protocol or settings.paths.reports_dir / "tables" / _FINAL_PROTOCOL_NAME
        report = _robustness(scores_path, indicators_path, protocol_path, scorer.artifact, test_year)

    params = {
        "scores": str(scores_path),
        "indicators": str(indicators_path),
        "protocol": str(protocol_path),
        "scorer_artifact": str(scorer.artifact),
        "test_year": test_year,
    }
    _write_metrics(
        metrics_path,
        "robustness",
        params,
        report.n_scored,
        report.n_joined,
        time.perf_counter() - started,
        report.as_metrics(),
    )

    taus = [item.tau_b for item in report.agreement if item.tau_b is not None]
    precision = "; ".join(
        f"P@{point.k} {point.precision:.3f} [{point.ci_low:.3f}; {point.ci_high:.3f}]"
        for point in report.precision.points
    )
    typer.echo(
        f"Robustness: {report.model_id} у блоці {report.precision.block_id} - {precision or 'жодне k не оцінене'}; "
        f"tau-b між балами {min(taus, default=float('nan')):.3f}..{max(taus, default=float('nan')):.3f} "
        f"на {report.n_scored} рядках; кореляцій з ознаками поза скорером {len(report.associations)} "
        f"на {report.n_joined} рядках. Метрики у {metrics_path}"
    )


@pipeline_step("auc_ceiling")
def _auc_ceiling(
    indicators_path: Path,
    silver_path: Path,
    labels_path: Path,
    predictions_path: Path,
    registry_path: Path,
    audit_details_path: Path,
    plan_path: Path,
    seed: int,
    feature_set_version: FeatureSetVersion,
) -> AucCeilingReport:
    """Будує емпіричну криву навчання та досліджує теоретичну стелю показника AUC-ROC."""
    return build_auc_ceiling_report(
        indicators_path,
        silver_path,
        labels_path,
        predictions_path,
        registry_path,
        random_state=seed,
        audit_details_path=audit_details_path,
        plan_path=plan_path,
        feature_set_version=feature_set_version,
    )


@app.command("auc-ceiling")
def auc_ceiling(
    ctx: typer.Context,
    feature_set_version: Annotated[
        FeatureSetVersion,
        typer.Option("--feature-set-version", help="версія набору ознак; читає indicators_<версія>.parquet"),
    ] = FeatureSetVersion.V3,
) -> None:
    """Аналізує граничні можливості моделі через криві навчання та аналіз помилкових класифікацій."""
    settings: Settings = ctx.obj
    indicators_path = versioned_artifact_path(
        settings.paths.data_dir / "gold" / "indicators.parquet", feature_set_version
    )
    silver_path = settings.paths.data_dir / "silver" / "tenders.parquet"
    labels_path = settings.paths.data_dir / "silver" / "audit_labels_v1.parquet"
    tables_dir = settings.paths.reports_dir / "tables"
    metrics_dir = settings.paths.reports_dir / "metrics"
    predictions_path = versioned_artifact_path(
        tables_dir / "model_development_predictions.parquet", feature_set_version
    )
    audit_details_path = settings.paths.bronze_dir / "audit" / "monitoring_details_audit_history_v1.parquet"
    plan_path = metrics_dir / "audit_history_plan.json"

    inputs = (indicators_path, silver_path, labels_path, predictions_path, AUC_CEILING_REGISTRY_PATH)
    missing = [str(path) for path in inputs if not path.exists()]
    if missing:
        typer.echo(f"Не знайдено вхідних файлів: {', '.join(missing)}", err=True)
        raise typer.Exit(1)

    started = time.perf_counter()
    with catch_varta_error():
        report = _auc_ceiling(
            indicators_path,
            silver_path,
            labels_path,
            predictions_path,
            AUC_CEILING_REGISTRY_PATH,
            audit_details_path,
            plan_path,
            settings.pipeline.pipeline_seed,
            feature_set_version,
        )

    metrics_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "auc_ceiling_diagnostic_v1.json"
    curve_path = tables_dir / "auc_learning_curve_v1.md"
    errors_path = tables_dir / "model_errors_v1.md"
    with metrics_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_auc_ceiling_metrics_json(report, generated_at=datetime.now(UTC)))
    with curve_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_auc_learning_curve_markdown(report))
    with errors_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_model_errors_markdown(report))

    curve = "; ".join(
        f"{point.block_id}@{point.fraction:.0%}={point.auc_median:.4f}"
        for point in report.learning_curve
        if point.auc_median is not None and point.fraction in (0.5, 1.0)
    )
    published = sum(1 for item in report.error_slices if item.status == "published")
    typer.echo(
        f"AUC ceiling ({time.perf_counter() - started:.1f} с): крива {curve}; "
        f"sample_limited={'так' if report.sample_limited.sample_limited else 'ні'}; "
        f"зрізів з підтримкою {published} з {len(report.error_slices)}; "
        f"фаза B - {report.audit_history.status}. Артефакти: {metrics_path}, {curve_path}, {errors_path}"
    )


@pipeline_step("benchmark_engines")
def _engine_benchmark(source: Path, dsn: str, rows: int, repeats: int) -> dict[str, Any]:
    """Вимірює швидкодію обчислювальних рушіїв обробки даних."""
    from varta.services.analysis.benchmarks import compute_engine_benchmark  # noqa: PLC0415

    return compute_engine_benchmark(source, dsn, rows=rows, repeats=repeats)


@pipeline_step("baseline_comparison")
def _baseline_comparison_run(
    silver_path: Path,
    bronze_path: Path,
    scores_path: Path,
    labels_path: Path,
    train_start: date,
    train_end: date,
    seed: int,
    bootstrap_repeats: int,
) -> dict[str, Any]:
    """Порівнює дискримінаційну здатність моделі з правилами базової лінії."""
    return compute_baseline_comparison(
        silver_path,
        bronze_path,
        scores_path,
        labels_path,
        train_start=train_start,
        train_end=train_end,
        seed=seed,
        bootstrap_repeats=bootstrap_repeats,
    )


@app.command()
def benchmark(
    ctx: typer.Context,
    rows: Annotated[int, typer.Option("--rows", help="Рядків у фіксованій підвибірці")] = 1_000_000,
    repeats: Annotated[int, typer.Option("--repeats", help="Повторів кожного рушія")] = 3,
) -> None:
    """Порівнює продуктивність DuckDB, Polars та PostgreSQL на фіксованій вибірці."""
    settings: Settings = ctx.obj
    source = settings.paths.bronze_dir / "tenders.parquet"
    started = time.perf_counter()
    try:
        report = _engine_benchmark(source, settings.db.dsn, rows, repeats)
    except (VartaError, duckdb.Error, pl.exceptions.PolarsError, psycopg.Error, ImportError, OSError) as exc:
        typer.echo(f"Benchmark: {exc}", err=True)
        raise typer.Exit(1) from None
    suffix = "" if rows == 1_000_000 and repeats == 3 else "_pilot"
    metrics_path = settings.paths.reports_dir / "metrics" / f"benchmark_engines{suffix}.json"
    table_path = settings.paths.reports_dir / "tables" / f"benchmark_engines{suffix}.md"
    figure_path = settings.paths.reports_dir / "figures" / f"рисунок_3_х_benchmark{suffix}.png"
    report["input_sha256"] = {"bronze": _file_sha256(source)}
    _write_metrics(
        metrics_path,
        "benchmark_engines",
        {"rows": rows, "repeats": repeats},
        rows,
        rows,
        time.perf_counter() - started,
        report,
    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    from varta.services.analysis.benchmarks import render_engine_markdown  # noqa: PLC0415

    table_path.write_text(render_engine_markdown(report), encoding="utf-8")
    plot_engine_benchmark(report, figure_path)
    typer.echo(f"Benchmark: {rows} рядків, {repeats} повтори; {table_path}")


@app.command("baseline-comparison")
def baseline_comparison(
    ctx: typer.Context,
    bootstrap_repeats: Annotated[
        int, typer.Option("--bootstrap-repeats", help="Повторів бутстрепа для інтервалів")
    ] = 2000,
) -> None:
    """Зіставляє ефективність моделі проти простого евристичного правила CPV."""
    settings: Settings = ctx.obj
    silver_path = settings.paths.data_dir / "silver" / "tenders.parquet"
    bronze_path = settings.paths.bronze_dir / "tenders.parquet"
    scores_path = settings.paths.data_dir / "gold" / "scores.parquet"
    labels_path = settings.paths.data_dir / "silver" / "audit_labels_v1.parquet"
    started = time.perf_counter()
    try:
        train_start, train_end = _accepted_scorer_train_window()
        report = _baseline_comparison_run(
            silver_path,
            bronze_path,
            scores_path,
            labels_path,
            train_start,
            train_end,
            settings.pipeline.pipeline_seed,
            bootstrap_repeats,
        )
    except (VartaError, duckdb.Error, pl.exceptions.PolarsError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    report["input_sha256"] = {
        name: _file_sha256(path)
        for name, path in {
            "silver": silver_path,
            "bronze": bronze_path,
            "scores": scores_path,
            "labels": labels_path,
        }.items()
    }
    spec = _accepted_scorer_spec()
    report["input_sha256"]["scorer_artifact"] = _file_sha256(
        _MODELS_DIR / f"scorer_{spec.candidate}_{spec.version}.json"
    )
    metrics_path = settings.paths.reports_dir / "metrics" / "baseline_comparison.json"
    table_path = settings.paths.reports_dir / "tables" / "porivniannia_z_bazovoiu_liniieiu.md"
    _write_metrics(
        metrics_path,
        "baseline_comparison",
        {
            "train_start": train_start.isoformat(),
            "train_end": train_end.isoformat(),
            "bootstrap_repeats": bootstrap_repeats,
        },
        report["n_labeled_scored"],
        report["n_labeled_common"],
        time.perf_counter() - started,
        report,
    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(render_baseline_markdown(report), encoding="utf-8")
    typer.echo(
        f"Порівняння: спільних мічених {report['n_labeled_common']} із {report['n_labeled_scored']}; {table_path}"
    )


@pipeline_step("top_k_acceptance")
def _top_acceptance(
    product_dir: Path,
    score_column: str,
    amount_features: tuple[str, ...],
    replicas_path: Path,
    audit_flags_path: Path,
    buyer_rank_column: str | None,
    config: AcceptanceConfig,
) -> tuple[AcceptanceReport, ProductInput]:
    """Приймає топ-K продуктового набору за критеріями артефактів ранжування."""
    product = load_product_frame(
        product_dir,
        score_column=score_column,
        amount_features=amount_features,
        audit_flags_path=audit_flags_path,
        buyer_rank_column=buyer_rank_column,
    )
    report = evaluate_acceptance(
        product.frame, columns=product.columns, config=config, replicas=read_replicas(replicas_path)
    )
    return report, product


def _acceptance_input(option: Path | None, default: Path, what: str) -> Path:
    """Шлях входу приймання: явна опція або файл, який пише score-support; відсутній типовий - явна помилка."""
    if option is not None:
        return option
    if not default.exists():
        typer.echo(
            f"Приймання топу: не знайдено {what} {default}. Його створює `just score-support` "
            "(varta model score-support); інший файл задайте опцією.",
            err=True,
        )
        raise typer.Exit(1)
    return default


def _uah_to_kop(value: str | None, option: str) -> int | None:
    """Переводить межу суми з гривень у цілі копійки без округлення."""
    if value is None:
        return None
    try:
        kop = Decimal(value) * 100
    except InvalidOperation:
        raise typer.BadParameter(f"{option}: очікується десяткове число гривень") from None
    if kop != kop.to_integral_value():
        raise typer.BadParameter(f"{option}: сума задана точніше за копійку")
    return int(kop)


@app.command("top-k-acceptance")
def top_acceptance(
    ctx: typer.Context,
    product_dir: Annotated[
        Path, typer.Argument(exists=True, file_okay=False, help="каталог продуктового набору з fact_tender.parquet")
    ],
    score_column: Annotated[str, typer.Option("--score-column", help="колонка бала для ранжування")] = "score_final",
    amount_feature: Annotated[
        list[str] | None, typer.Option("--amount-feature", help="ознака суми в розкладі бала; можна повторювати")
    ] = None,
    replicas: Annotated[
        Path | None,
        typer.Option(
            "--replicas",
            exists=True,
            dir_okay=False,
            help="Parquet реплік: replicate_id, tender_id, score; типово support_replicas.parquet зі score-support",
        ),
    ] = None,
    audit_flags: Annotated[
        Path | None,
        typer.Option(
            "--audit-flags",
            exists=True,
            dir_okay=False,
            help="Parquet: tender_id, audit_no_prior_audit, audit_history_365d_censored; "
            "типово support_diagnostics.parquet зі score-support",
        ),
    ] = None,
    per_buyer: Annotated[
        int, typer.Option("--per-buyer", min=1, help="найбільше процедур одного замовника в продуктовому списку")
    ] = DEFAULT_PER_BUYER,
    buyer_rank_column: Annotated[
        str | None,
        typer.Option("--buyer-rank-column", help="колонка рангу замовника у вітрині; типово buyer_rank, якщо вона є"),
    ] = None,
    model_artifact: Annotated[
        Path | None,
        typer.Option(
            "--model-artifact", exists=True, dir_okay=False, help="JSON моделі з support.min_value_kop/max_value_kop"
        ),
    ] = None,
    support_amount_min: Annotated[
        str | None, typer.Option("--support-amount-min", help="нижня межа суми підтримки моделі, грн")
    ] = None,
    support_amount_max: Annotated[
        str | None, typer.Option("--support-amount-max", help="верхня межа суми підтримки моделі, грн")
    ] = None,
    min_distinct_scores: Annotated[
        int | None, typer.Option("--min-distinct-scores", min=1, help="мінімум різних балів у топі; без нього - звіт")
    ] = None,
    output: Annotated[Path | None, typer.Option("--output", dir_okay=False, help="файл метрик")] = None,
) -> None:
    """Перевіряє продуктовий топ; зберігає звіт і повертає 0 для pass, 1 для fail, 2 для incomplete."""
    settings: Settings = ctx.obj
    features = tuple(amount_feature) if amount_feature else DEFAULT_AMOUNT_FEATURES
    option_bounds = (
        _uah_to_kop(support_amount_min, "--support-amount-min"),
        _uah_to_kop(support_amount_max, "--support-amount-max"),
    )
    support_outputs = support_scorer_paths(_MODELS_DIR, settings.paths.reports_dir, settings.paths.data_dir / "gold")
    flags_path = _acceptance_input(audit_flags, support_outputs.diagnostics, "прапорців історії аудитів")
    replicas_path = _acceptance_input(replicas, support_outputs.replicas, "реплік скорингу")
    with catch_varta_error():
        # Звіт має стосуватися саме опублікованого набору й саме його моделі, інакше гейт оновлення нічого не доводить
        binding = bind_product(product_dir, model_artifact)
        artifact_bounds = read_support_bounds(model_artifact) if model_artifact is not None else (None, None)
        # Межа з командного рядка переважає межу з артефакту моделі
        bounds = tuple(
            option if option is not None else artifact
            for option, artifact in zip(option_bounds, artifact_bounds, strict=True)
        )
        config = AcceptanceConfig(
            buyer_display_cap=per_buyer,
            support_min_kop=bounds[0],
            support_max_kop=bounds[1],
            min_distinct_scores=min_distinct_scores,
            seed=settings.pipeline.pipeline_seed,
        )
    started = time.perf_counter()
    with catch_varta_error():
        report, product = _top_acceptance(
            product_dir, score_column, features, replicas_path, flags_path, buyer_rank_column, config
        )
    duration_s = time.perf_counter() - started

    inputs = {name: _file_sha256(path) for name, path in product.inputs.items()}
    inputs["replicas"] = _file_sha256(replicas_path)
    model_sha256 = _file_sha256(model_artifact) if model_artifact is not None else None
    if model_sha256 is not None:
        inputs["model_artifact"] = model_sha256
    git_sha, git_dirty, _ = git_state()
    params: dict[str, object] = {
        "product_dir": str(product_dir),
        "dataset_id": binding.dataset_id,
        "stratification": binding.stratification,
        "per_buyer": per_buyer,
        "score_column": score_column,
        "amount_features": list(features),
        "amount_features_found": list(product.amount_features_found),
        "audit_flags": str(flags_path),
        "audit_flags_source": product.audit_flags_source,
        "replicas": str(replicas_path),
        "buyer_rank_column": product.columns.buyer_rank,
        "model_artifact": str(model_artifact) if model_artifact is not None else None,
        # Зв'язок звіту з моделлю: оновлення балів звіряє цей хеш з артефактом, який публікує
        "model_artifact_sha256": model_sha256,
        **config_params(config),
    }
    metadata = RunMetadata(
        git_sha=git_sha,
        git_dirty=git_dirty,
        params=params,
        inputs=inputs,
        duration_s=duration_s,
        generated_at=datetime.now(UTC),
    )
    metrics_path = output or settings.paths.reports_dir / "metrics" / "top_k_acceptance.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(acceptance_payload(report, metadata), handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    counts = ", ".join(f"{status.value} {count}" for status, count in report.counts.items())
    disclosed = ", ".join(f"{status.value} {count}" for status, count in report.disclosed_counts.items())
    # Необчислене розкрите обмеження робить підсумок неповним, тож це має бути видно в консолі
    unfinished = report.disclosed_counts[CriterionStatus.NOT_COMPUTED] > 0
    pending = "; неповно через необчислені розкриті обмеження" if unfinished else ""
    typer.echo(
        f"Приймання топу: {report.status.value} за продуктовим списком ({counts}); розкриті обмеження: {disclosed}"
        f"{pending}; "
        f"скоровано {report.scored_rows} з {report.input_rows}, сукупностей {len(report.scopes)}. "
        f"Метрики у {metrics_path}"
    )
    exit_code = _ACCEPTANCE_EXIT_CODES[report.status]
    if exit_code:
        raise typer.Exit(exit_code)


@app.command()
def metrics() -> None:
    """Перераховує та синхронізує розрахункові метрики дослідження."""
    not_implemented("analysis metrics")


@app.command("final-manifest")
def final_manifest(ctx: typer.Context) -> None:
    """Валідує актуальність, цілісність та зв'язність усіх артефактів карти доказів."""
    settings: Settings = ctx.obj
    if not _EVIDENCE_CONFIG_PATH.exists():
        typer.echo(f"Не знайдено конфіг карти доказів: {_EVIDENCE_CONFIG_PATH}", err=True)
        raise typer.Exit(1)

    with catch_varta_error():
        config = load_evidence_config(_EVIDENCE_CONFIG_PATH)
        roots = EvidenceRoots(data_dir=settings.paths.data_dir, reports_dir=settings.paths.reports_dir)
        report = evaluate_evidence(config, roots)

    metrics_path = settings.paths.reports_dir / "metrics" / "final_run_manifest.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(report.as_dict(), handle, ensure_ascii=False, indent=2)

    table_path = settings.paths.reports_dir / "tables" / "thesis_evidence_manifest.md"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(render_evidence_markdown(report), encoding="utf-8", newline="\n")

    verdict = "accepted" if report.accepted else "НЕ ПРИЙНЯТО"
    typer.echo(
        f"Final manifest: {len(report.entries)} записів, вердикт {verdict}"
        f"{'; порушники: ' + ', '.join(report.offenders) if report.offenders else ''}. "
        f"Артефакти: {metrics_path}, {table_path}"
    )
    if not report.accepted:
        raise typer.Exit(1)
