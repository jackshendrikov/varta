import hashlib
import json
import tempfile
import time
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final

import polars as pl
import typer
from alembic.config import Config
from pydantic import SecretStr

from varta.cli._common import catch_varta_error
from varta.cli.score_refresh import app as score_refresh_app
from varta.core.config import get_settings
from varta.core.diagnostics import MemorySampler
from varta.core.exceptions import VartaError
from varta.core.pipeline import git_state, pipeline_step
from varta.db.bulk_copy import BulkCopyReport, build_conninfo, bulk_copy_gold
from varta.db.product_load import publish_product_views
from varta.db.watchlist_load import publish_watchlist
from varta.domain.features import DEFAULT_FEATURE_SET_VERSION, FeatureSetVersion
from varta.domain.scoring.artifact import ScorerArtifact
from varta.domain.scoring.gbm import ClassWeight
from varta.services.analysis.frozen_scorer import (
    FrozenScorerReport,
    FrozenScorerSpec,
    build_frozen_scorer_report,
    load_frozen_scorer_spec,
)
from varta.services.analysis.model_development import (
    DevelopmentReport,
    FeatureScope,
    build_model_development_report,
    load_candidate_registry,
    render_model_ablation_markdown,
    render_model_development_trials_json,
)
from varta.services.analysis.scoring import (
    ProtocolReport,
    ScoringReport,
    build_evaluation_protocol_report,
    compute_scoring,
    load_scorer_artifact,
    load_tuning_grid,
    persist_scorer_artifact,
    render_evaluation_protocol_markdown,
    render_split_manifest_json,
    render_tuning_fingerprint_json,
)
from varta.services.etl._product_models import ProductOptions
from varta.services.etl._product_strata import Stratification
from varta.services.etl.accepted_snapshot import accept_enrichment, restore_enrichment
from varta.services.etl.bronze import BronzeReport, build_bronze
from varta.services.etl.contracts import (
    BRONZE_CONTRACT,
    GOLD_CONTRACT,
    SILVER_CONTRACT,
    ContractReport,
    LayerContract,
    validate_layer,
)
from varta.services.etl.dimensions import build_dimensions, dimension_coverage
from varta.services.etl.gold import GoldReport, build_gold
from varta.services.etl.indicators import (
    HistoryFeaturesReport,
    IndicatorsReport,
    build_feature_coverage,
    build_ind_tender,
    build_pair_history,
    render_dating_sensitivity_markdown,
    validate_pair_history_artifact,
    versioned_artifact_path,
)
from varta.services.etl.product_views import build_product_views, inventory_product_sources
from varta.services.etl.silver import SilverReport, build_silver, expected_enriched_count
from varta.services.etl.watchlist import (
    WatchlistOptions,
    build_watchlist,
    unobserved_rules,
    verify_watchlist_bundle,
    watchlist_context,
)
from varta.services.prozorro.parser import ParseReport, TenderParser, write_cause_details

_LAYER_CONTRACTS: Final[dict[str, LayerContract]] = {"bronze": BRONZE_CONTRACT, "silver": SILVER_CONTRACT}
_GOLD_FILES: Final[dict[str, str]] = {
    "mart_tender": "mart_tender.parquet",
    "dim_cpv": "dim_cpv.parquet",
    "dim_region": "dim_region.parquet",
}
_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
# Допустима частка I1=1 без знайденої серії, понад яку збірка лишає попередження
_WATCHLIST_ORPHAN_LIMIT: Final = 0.01
_SILVER_SQL: Final = _REPO_ROOT / "sql" / "silver_tenders.sql"
_MART_TENDER_SQL: Final = _REPO_ROOT / "sql" / "mart_tender.sql"
_SPLITTING_SQL: Final = _REPO_ROOT / "sql" / "indicators_splitting.sql"
_CONCENTRATION_SQL: Final = _REPO_ROOT / "sql" / "indicators_concentration.sql"
_PAIR_HISTORY_SQL: Final = _REPO_ROOT / "sql" / "pair_history.sql"
_MODELS_DIR: Final = _REPO_ROOT / "models"
_CONFIG_DIR: Final = _REPO_ROOT / "config"
_SCORING_WEIGHTS_PATH: Final = _CONFIG_DIR / "scoring_weights_v2.csv"
_TUNING_GRID_PATH: Final = _CONFIG_DIR / "gbm_tuning_grid_v1.csv"
_CANDIDATES_PATH: Final = _CONFIG_DIR / "model_development_v1.json"
_AUC_CEILING_REGISTRY_PATH: Final = _CONFIG_DIR / "auc_ceiling_v1.json"
_AUDIT_VIOLATION_MAPPING_PATH: Final = _CONFIG_DIR / "audit_violation_types_v1.csv"
_FROZEN_SCORER_SPEC_PATH: Final = _CONFIG_DIR / "frozen_scorer_v1.json"


def _layer_path(settings: "Settings", layer: str) -> Path:
    """Повертає абсолютний шлях до Parquet-файла зазначеного шару даних."""
    if layer == "silver":
        return settings.paths.data_dir / "silver" / "tenders.parquet"
    return settings.paths.bronze_dir / "tenders.parquet"


def _write_metrics_json(path: Path, payload: dict[str, Any]) -> None:
    """Записує метрики кроку конвеєра разом із метаданими походження у форматі JSON."""
    git_sha, git_dirty, source_sha256 = git_state()
    enriched: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "source_sha256": source_sha256,
        **payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(enriched, handle, ensure_ascii=False, indent=2)


def _contract_columns(contract: LayerContract) -> list[str]:
    """Формує відсортований перелік колонок, необхідних для валідації контракту шару."""
    columns = {rule.column for rule in contract.rules}
    columns.update(rule.not_null_when for rule in contract.rules if rule.not_null_when is not None)
    return sorted(columns)


if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Конвеєр оброблення даних")
app.add_typer(score_refresh_app)


@pipeline_step("bronze")
def _bronze(frame_paths: list[Path], out_path: Path) -> BronzeReport:
    """Перетворює сирі CSV-вивантаження каркаса на типізований Parquet-файл bronze."""
    return build_bronze(frame_paths, out_path)


@app.command()
def bronze(
    ctx: typer.Context,
    frame_dir: Annotated[
        Path | None, typer.Option("--frame-dir", help="каталог із tenders_*.csv замість data/raw/kaggle")
    ] = None,
) -> None:
    """Нормалізує вихідні CSV-файли каркаса у типізований Parquet-архів bronze."""
    settings: Settings = ctx.obj
    source_dir = frame_dir if frame_dir is not None else settings.paths.kaggle_dir
    frame_paths = sorted(source_dir.glob("tenders_*.csv"))
    out_path = settings.paths.bronze_dir / "tenders.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "bronze.json"

    if not frame_paths:
        typer.echo(f"Каркас не знайдено: {source_dir}/tenders_*.csv", err=True)
        raise typer.Exit(1)

    with catch_varta_error():
        report = _bronze(frame_paths, out_path)

    _write_metrics_json(metrics_path, report.as_metrics())

    mismatch = "; ".join(
        f"{name}: очікувано {expected}, фактично {actual}"
        for name, (expected, actual) in report.expected_mismatch.items()
    )
    if mismatch:
        if frame_dir is None:
            typer.echo(f"Bronze: недобір рядків відносно очікуваного - {mismatch}", err=True)
            raise typer.Exit(1)
        typer.echo(f"Bronze: попередження - розбіжність із очікуваним (--frame-dir): {mismatch}", err=True)

    typer.echo(
        f"Bronze: {report.total_rows} рядків {report.rows_by_year}, "
        f"пікова пам'ять {report.peak_memory_bytes / 1024 / 1024:.0f} МБ, "
        f"Parquet {report.parquet_bytes / 1024 / 1024:.1f} МБ проти CSV {report.csv_bytes / 1024 / 1024:.1f} МБ"
    )


@pipeline_step("parse")
def _parse(raw_root: Path, out_tenders: Path, out_items: Path, out_cause_details: Path) -> ParseReport:
    """Розбирає сирі JSON-відповіді API Prozorro у нормалізовані Parquet-таблиці та реєстр підстав."""
    parser = TenderParser(raw_root)
    report = parser.run(out_tenders, out_items)
    write_cause_details(parser.tender_rows, out_cause_details)
    return report


@app.command()
def parse(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/raw/api")] = "verification",
) -> None:
    """Парсить сирі відповіді Prozorro API у структуровані таблиці процедур і номенклатури."""
    settings: Settings = ctx.obj
    raw_root = settings.paths.raw_api_dir / plan
    out_dir = settings.paths.bronze_dir / "api" / plan
    out_tenders = out_dir / "tenders.parquet"
    out_items = out_dir / "items.parquet"
    metrics_dir = settings.paths.reports_dir / "metrics"
    metrics_path = metrics_dir / f"parse_{plan}.json"
    cause_path = metrics_dir / f"cause_details_{plan}.json"

    if not raw_root.is_dir():
        typer.echo(f"Сирі відповіді плану '{plan}' не знайдено: {raw_root}", err=True)
        raise typer.Exit(1)

    with catch_varta_error():
        report = _parse(raw_root, out_tenders, out_items, cause_path)

    _write_metrics_json(metrics_path, report.as_metrics())

    unknown = "; ".join(f"{field}: {', '.join(values)}" for field, values in report.unknown_enums.items() if values)
    typer.echo(
        f"Parse [{plan}]: {report.tenders} процедур і {report.items} позицій із {report.files} файлів "
        f"за {report.duration_s:.1f} с у {out_dir}; підстава відома у {report.tenders_with_cause}; "
        f"значення поза переліком - {unknown or 'немає'}"
    )


@pipeline_step("contracts")
def _validate_layer(layer: str, layer_path: Path) -> ContractReport:
    """Валідує структуру та обмеження Parquet-файла зазначеного шару проти схеми контракту."""
    contract = _LAYER_CONTRACTS[layer]
    # Оптимізація пам'яті: зчитуються лише задіяні у правилах валідації стовпці
    if layer == "silver":
        frame = pl.read_parquet(layer_path, columns=_contract_columns(contract))
    else:
        frame = pl.read_parquet(layer_path)
    return validate_layer(contract, frame)


def _gold_dir(settings: "Settings") -> Path:
    """Повертає цільову директорію артефактів вітрини даних gold."""
    return settings.paths.data_dir / "gold"


def _file_digest(path: Path) -> str:
    """Обчислює контрольний хеш SHA-256 для бінарного вмісту вказаного файла."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@pipeline_step("contracts")
def _validate_gold(gold_dir: Path) -> dict[str, ContractReport]:
    """Перевіряє сукупність таблиць gold-шару проти зафіксованих правил GOLD_CONTRACT."""
    reports = {
        name: validate_layer(GOLD_CONTRACT[name], pl.read_parquet(gold_dir / filename))
        for name, filename in _GOLD_FILES.items()
    }
    dimension_coverage(
        gold_dir / "mart_tender.parquet",
        pl.read_parquet(gold_dir / "dim_cpv.parquet"),
        pl.read_parquet(gold_dir / "dim_region.parquet"),
    )
    return reports


def _write_gold_contract_metrics(metrics_path: Path, reports: dict[str, ContractReport], *, gold_dir: Path) -> None:
    """Зберігає консолідований звіт валідації контрактів gold-шару у JSON-файл."""
    payload: dict[str, Any] = {"gold_dir": str(gold_dir)}
    payload.update({_GOLD_FILES[name]: report.as_metrics() for name, report in reports.items()})
    coverage = dimension_coverage(
        gold_dir / "mart_tender.parquet",
        pl.read_parquet(gold_dir / "dim_cpv.parquet"),
        pl.read_parquet(gold_dir / "dim_region.parquet"),
    )
    payload["dimension_coverage"] = coverage
    _write_metrics_json(metrics_path, payload)
    _write_metrics_json(metrics_path.with_name("dimension_coverage.json"), coverage)


def _run_gold_contracts(settings: "Settings") -> dict[str, ContractReport]:
    """Координує валідацію всіх вітрин gold-шару та зберігає фінальні метрики відповідності."""
    gold_dir = _gold_dir(settings)
    missing = [filename for filename in _GOLD_FILES.values() if not (gold_dir / filename).exists()]
    if missing:
        typer.echo(f"Не знайдено Parquet gold: {', '.join(str(gold_dir / name) for name in missing)}", err=True)
        raise typer.Exit(1)

    with catch_varta_error():
        reports = _validate_gold(gold_dir)

    metrics_path = settings.paths.reports_dir / "metrics" / "contracts_gold.json"
    _write_gold_contract_metrics(metrics_path, reports, gold_dir=gold_dir)
    return reports


@app.command()
def contracts(
    ctx: typer.Context,
    layer: Annotated[
        str, typer.Option("--layer", help="назва шару: " + ", ".join((*_LAYER_CONTRACTS, "gold")))
    ] = "bronze",
) -> None:
    """Перевіряє цілісність Parquet-файлів шару за строгими правилами контракту даних."""
    settings: Settings = ctx.obj

    if layer == "gold":
        reports = _run_gold_contracts(settings)
        summary = ", ".join(f"{name} {report.total_rows} рядків" for name, report in reports.items())
        violations = sum(len(report.violations) for report in reports.values())
        typer.echo(f"Контракт gold: {summary}, порушень - {violations}")
        return

    if layer not in _LAYER_CONTRACTS:
        typer.echo(f"Невідомий шар: {layer} (доступні: {', '.join((*_LAYER_CONTRACTS, 'gold'))})", err=True)
        raise typer.Exit(1)

    layer_path = _layer_path(settings, layer)
    if not layer_path.exists():
        typer.echo(f"Не знайдено Parquet шару: {layer_path}", err=True)
        raise typer.Exit(1)

    metrics_path = settings.paths.reports_dir / "metrics" / f"contracts_{layer}.json"

    with catch_varta_error():
        report = _validate_layer(layer, layer_path)

    _write_metrics_json(metrics_path, report.as_metrics())

    typer.echo(f"Контракт {layer}: {report.total_rows} рядків, порушень - {len(report.violations)}")


@pipeline_step("silver")
def _silver(
    bronze_path: Path,
    census_path: Path,
    api_tenders_path: Path,
    external_dir: Path,
    out_path: Path,
    sql_path: Path,
    expected_enriched: int,
    pii_hash_pepper: SecretStr,
) -> SilverReport:
    """Об'єднує дані bronze, результати перепису та збагачення API у вітрину silver."""
    return build_silver(
        bronze_path,
        census_path,
        api_tenders_path,
        external_dir,
        out_path,
        sql_path,
        expected_enriched=expected_enriched,
        pii_hash_pepper=pii_hash_pepper,
    )


@app.command()
def silver(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/bronze/api")] = "verification",
    source_plan: Annotated[
        list[str] | None,
        typer.Option("--source-plan", help="вхідний план accepted union; параметр повторюється для кожного плану"),
    ] = None,
    snapshot: Annotated[
        str | None, typer.Option("--snapshot", help="відновити незмінний accepted snapshot за ID")
    ] = None,
) -> None:
    """Формує шар silver: класифікує процедури, застосовує вартісні пороги та маскує персональні дані."""
    settings: Settings = ctx.obj
    if snapshot and (plan != "accepted" or source_plan):
        typer.echo("--snapshot потребує --plan accepted і не поєднується з --source-plan", err=True)
        raise typer.Exit(1)
    if plan == "accepted":
        try:
            manifest = (
                restore_enrichment(settings, snapshot) if snapshot else accept_enrichment(settings, plans=source_plan)
            )
        except (VartaError, OSError) as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from None
        typer.echo(
            f"Accepted snapshot {manifest['snapshot_id']}: "
            f"{manifest['union']['accepted_unique_ids']} унікальних API ID; "
            f"{manifest['union']['expected_enriched_rows']} збагачених рядків каркаса. "
            "Дані ретроспективні; indicators/score потребують нового прогону."
        )
        return
    if source_plan:
        typer.echo("--source-plan потребує --plan accepted", err=True)
        raise typer.Exit(1)
    bronze_path = settings.paths.bronze_dir / "tenders.parquet"
    census_path = settings.paths.bronze_dir / "census" / "feed_census.parquet"
    api_tenders_path = settings.paths.bronze_dir / "api" / plan / "tenders.parquet"
    external_dir = settings.paths.data_dir / "external"
    out_path = settings.paths.data_dir / "silver" / "tenders.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "silver.json"

    expected_enriched = expected_enriched_count(bronze_path, api_tenders_path)

    with catch_varta_error():
        report = _silver(
            bronze_path,
            census_path,
            api_tenders_path,
            external_dir,
            out_path,
            _SILVER_SQL,
            expected_enriched,
            settings.pipeline.pii_hash_pepper,
        )

    _write_metrics_json(metrics_path, report.as_metrics())

    if report.enriched_rows != expected_enriched:
        typer.echo("Кількість enriched у silver відрізняється від перетину плану з каркасом", err=True)
        raise typer.Exit(1)

    typer.echo(
        f"Silver: {report.total_rows} рядків, сегменти {report.rows_by_segment}, "
        f"збагачено {report.enriched_rows} ({report.enriched_share:.1%}), "
        f"покриття значущих порогів {report.threshold_salient_coverage:.3f}, "
        f"пікова пам'ять {report.peak_memory_bytes / 1024 / 1024:.0f} МБ"
    )


def _labeled_tender_ids(settings: "Settings") -> list[str] | None:
    """Витягує список унікальних ідентифікаторів розмічених процедур для оцінки покриття ознак."""
    labels_path = settings.paths.data_dir / "silver" / "audit_labels_v1.parquet"
    if not labels_path.exists():
        return None
    return (
        pl.scan_parquet(labels_path)
        .filter(pl.col("primary_label").is_not_null())
        .select("tender_id")
        .unique()
        .collect()
        .get_column("tender_id")
        .to_list()
    )


@pipeline_step("indicators")
def _indicators(
    silver_path: Path,
    external_dir: Path,
    splitting_sql: Path,
    concentration_sql: Path,
    out_path: Path,
    scaler_path: Path,
    registry_path: Path,
    train_start: date,
    train_end: date,
    concentration_window_days: int,
    scaler_version: str,
    pii_hash_pepper: SecretStr,
    feature_set_version: FeatureSetVersion,
    pair_history_path: Path | None = None,
) -> IndicatorsReport:
    """Розраховує вектор ознак ind_tender та калібрує нормалізатор ознак на вікні навчання."""
    return build_ind_tender(
        silver_path,
        external_dir,
        splitting_sql,
        concentration_sql,
        out_path,
        scaler_path,
        registry_path,
        train_start=train_start,
        train_end=train_end,
        concentration_window_days=concentration_window_days,
        scaler_version=scaler_version,
        pii_hash_pepper=pii_hash_pepper,
        feature_set_version=feature_set_version,
        pair_history_path=pair_history_path,
    )


def _indicator_report_paths(settings: "Settings", feature_set_version: FeatureSetVersion) -> tuple[Path, Path, Path]:
    """Шляхи звітів покриття й датування; для v4 вони версійні, щоб не замінити звіти замороженого комплекту v3."""
    metrics_dir = settings.paths.reports_dir / "metrics"
    paths = (
        metrics_dir / "feature_coverage.json",
        metrics_dir / "dating_sensitivity.json",
        settings.paths.reports_dir / "tables" / "dating_sensitivity.md",
    )
    if feature_set_version is FeatureSetVersion.V4:
        return (
            versioned_artifact_path(paths[0], feature_set_version),
            versioned_artifact_path(paths[1], feature_set_version),
            versioned_artifact_path(paths[2], feature_set_version),
        )
    return paths


@app.command()
def indicators(
    ctx: typer.Context,
    feature_set_version: Annotated[
        FeatureSetVersion,
        typer.Option(
            "--feature-set-version", help="версія набору ознак; пізніші за v1 пишуться в окремі файли з суфіксом версії"
        ),
    ] = DEFAULT_FEATURE_SET_VERSION,
) -> None:
    """Генерує вектор ризик-індикаторів ind_tender, фітує скейлер та оновлює реєстр ознак."""
    settings: Settings = ctx.obj
    silver_path = _layer_path(settings, "silver")
    external_dir = settings.paths.data_dir / "external"
    out_path = versioned_artifact_path(_gold_dir(settings) / "indicators.parquet", feature_set_version)
    scaler_path = versioned_artifact_path(
        _MODELS_DIR / f"scaler_{settings.pipeline.scaler_version}.json", feature_set_version
    )
    registry_path = settings.paths.reports_dir / "tables" / "feature_registry.md"
    metrics_path = versioned_artifact_path(
        settings.paths.reports_dir / "metrics" / "indicators.json", feature_set_version
    )
    coverage_path, dating_metrics_path, dating_table_path = _indicator_report_paths(settings, feature_set_version)
    if not silver_path.exists():
        typer.echo(f"Не знайдено Parquet silver: {silver_path}", err=True)
        raise typer.Exit(1)

    pair_history_path: Path | None = None
    if feature_set_version is FeatureSetVersion.V3:
        pair_history_path = _gold_dir(settings) / "pair_history_v3.parquet"
        history_metrics_path = settings.paths.reports_dir / "metrics" / "history_features.json"
        with catch_varta_error():
            validate_pair_history_artifact(pair_history_path, history_metrics_path, silver_path)

    with catch_varta_error():
        report = _indicators(
            silver_path,
            external_dir,
            _SPLITTING_SQL,
            _CONCENTRATION_SQL,
            out_path,
            scaler_path,
            registry_path,
            settings.pipeline.pipeline_train_start,
            settings.pipeline.pipeline_train_end,
            settings.pipeline.concentration_window_days,
            settings.pipeline.scaler_version,
            settings.pipeline.pii_hash_pepper,
            feature_set_version,
            pair_history_path,
        )

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if feature_set_version is not FeatureSetVersion.V1:
        coverage = build_feature_coverage(
            out_path, silver_path, version=feature_set_version, labeled_ids=_labeled_tender_ids(settings)
        )
        with coverage_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(coverage, handle, ensure_ascii=False, indent=2)
    _write_metrics_json(metrics_path, report.as_metrics())
    with dating_metrics_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(report.dating_sensitivity.to_dict(), handle, ensure_ascii=False, indent=2)
    dating_table_path.parent.mkdir(parents=True, exist_ok=True)
    dating_table_path.write_text(
        render_dating_sensitivity_markdown(report.dating_sensitivity), encoding="utf-8", newline="\n"
    )

    typer.echo(
        f"Indicators: {report.total_rows} рядків ind_tender, навчальне вікно {report.train_window_rows}; "
        f"концентрація ліво-цензурована у {report.concentration_left_censored_share:.1%}; "
        f"scaler на {report.scaler_n_fit_rows} рядках -> {scaler_path.name}; "
        f"пікова пам'ять {report.peak_memory_bytes / 1024 / 1024:.0f} МБ. Метрики у {metrics_path}; "
        f"діагностика датування ({report.dating_sensitivity.focal_rows} рядків фокуса) "
        f"у {dating_metrics_path} і {dating_table_path}"
    )


@pipeline_step("history_features")
def _history_features(
    silver_path: Path,
    external_dir: Path,
    sql_path: Path,
    out_path: Path,
    pii_hash_pepper: SecretStr,
    focal_ids_path: Path | None,
) -> HistoryFeaturesReport:
    """Генерує ретроспективні показники взаємодії пар замовник-постачальник на даних silver."""
    return build_pair_history(
        silver_path, external_dir, sql_path, out_path, pii_hash_pepper=pii_hash_pepper, focal_ids_path=focal_ids_path
    )


@app.command("history-features")
def history_features(
    ctx: typer.Context,
    pilot: Annotated[
        bool, typer.Option("--pilot", help="лише рядки з відомою primary-міткою; історія все одно з повного silver")
    ] = False,
) -> None:
    """Розраховує ознаки історії взаємодії пар замовник-постачальник та фіксує метрики."""
    settings: Settings = ctx.obj
    silver_path = _layer_path(settings, "silver")
    external_dir = settings.paths.data_dir / "external"
    suffix = "_pilot" if pilot else ""
    out_path = _gold_dir(settings) / f"pair_history_v3{suffix}.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / f"history_features{suffix}.json"

    if not silver_path.exists():
        typer.echo(f"Не знайдено Parquet silver: {silver_path}", err=True)
        raise typer.Exit(1)

    with tempfile.TemporaryDirectory() as tmp_dir:
        focal_ids_path: Path | None = None
        if pilot:
            labeled = _labeled_tender_ids(settings)
            if labeled is None:
                typer.echo("Не знайдено версійних міток audit_labels_v1: pilot не має списку id", err=True)
                raise typer.Exit(1)
            focal_ids_path = Path(tmp_dir) / "focal_ids.parquet"
            pl.DataFrame({"tender_id": labeled}, schema={"tender_id": pl.String}).write_parquet(focal_ids_path)
        with catch_varta_error():
            report = _history_features(
                silver_path,
                external_dir,
                _PAIR_HISTORY_SQL,
                out_path,
                settings.pipeline.pii_hash_pepper,
                focal_ids_path,
            )

    _write_metrics_json(metrics_path, report.as_metrics())
    typer.echo(
        f"HistoryFeatures ({report.scope}): {report.n_rows} рядків, deferred {report.deferred_share:.1%}, "
        f"{report.duration_s:.0f} с, пік {report.peak_memory_bytes / 1024 / 1024:.0f} МБ. "
        f"Таблиця {out_path}, метрики {metrics_path}"
    )


def _frozen_scorer_spec() -> FrozenScorerSpec:
    """Завантажує специфікацію зафіксованої продуктової конфігурації моделі скорингу."""
    return load_frozen_scorer_spec(_FROZEN_SCORER_SPEC_PATH, load_candidate_registry(_AUC_CEILING_REGISTRY_PATH))


def _frozen_scorer_settings() -> tuple[FrozenScorerSpec, ClassWeight]:
    """Повертає специфікацію замороженого скорера та налаштування вагових коефіцієнтів класів."""
    registry = load_candidate_registry(_AUC_CEILING_REGISTRY_PATH)
    spec = load_frozen_scorer_spec(_FROZEN_SCORER_SPEC_PATH, registry)
    candidate = next(item for item in registry.candidates if item.name == spec.candidate)
    return spec, candidate.class_weight


def _scorer_artifact_path(spec: FrozenScorerSpec) -> Path:
    """Формує шлях до серіалізованого артефакту скорера відповідно до його назви та версії."""
    return _MODELS_DIR / f"scorer_{spec.candidate}_{spec.version}.json"


def _required_audit_inputs(spec: FrozenScorerSpec, details_path: Path) -> tuple[Path, ...]:
    """Визначає перелік обов'язкових вхідних файлів історії аудитів для обраної моделі."""
    registry = load_candidate_registry(_AUC_CEILING_REGISTRY_PATH)
    candidate = next(item for item in registry.candidates if item.name == spec.candidate)
    if candidate.scope is FeatureScope.CONTEXT_AUDIT_HISTORY:
        return details_path, _AUDIT_VIOLATION_MAPPING_PATH
    return ()


def _category_vocabulary_path(
    settings: "Settings", spec: FrozenScorerSpec, feature_set_version: FeatureSetVersion | None = None
) -> Path:
    """Повертає шлях до словника категоріальних ознак для конкретної версії пайплайну."""
    version = feature_set_version or spec.feature_set_version
    return _MODELS_DIR / f"category_vocabulary_{settings.pipeline.scaler_version}_{version.value}.json"


@pipeline_step("score")
def _score(
    indicators_path: Path,
    silver_path: Path,
    monitoring_index_path: Path,
    weights_path: Path,
    scaler_path: Path,
    scorer_artifact_path: Path,
    category_vocabulary_path: Path,
    train_start: date,
    train_end: date,
    test_year: int,
    random_state: int,
    scores_output_path: Path,
    confirm_reused_test: bool,
    audit_details_path: Path,
    audit_violation_mapping_path: Path,
) -> ScoringReport:
    """Обчислює фінальні оцінки ризику процедур та результати порівняльних бейзлайнів."""
    return compute_scoring(
        indicators_path,
        silver_path,
        monitoring_index_path,
        weights_path,
        scaler_path,
        scorer_artifact_path,
        category_vocabulary_path,
        train_start=train_start,
        train_end=train_end,
        test_year=test_year,
        random_state=random_state,
        confirm_reused_test=confirm_reused_test,
        scores_output_path=scores_output_path,
        audit_details_path=audit_details_path,
        audit_violation_mapping_path=audit_violation_mapping_path,
    )


@app.command()
def score(
    ctx: typer.Context,
    confirm_reused_test: Annotated[
        bool,
        typer.Option(
            "--confirm-reused-test",
            help="явно підтвердити прогін на вікні оцінювання фолду reused_test (одноразовий фінальний benchmark)",
        ),
    ] = False,
) -> None:
    """Застосовує заморожений скорер і бейзлайн-моделі для формування фінального скорингу."""
    settings: Settings = ctx.obj
    with catch_varta_error():
        spec = _frozen_scorer_spec()

    indicators_path = versioned_artifact_path(_gold_dir(settings) / "indicators.parquet", spec.feature_set_version)
    silver_path = _layer_path(settings, "silver")
    conclusion_labels_path = settings.paths.data_dir / "silver" / "audit_labels_v1.parquet"
    legacy_monitoring_path = settings.paths.bronze_dir / "audit" / "monitoring_index.parquet"
    # Пріоритет віддається версійованим міткам, фолбек зберігається для сумісності з ранніми даними
    monitoring_index_path = conclusion_labels_path if conclusion_labels_path.exists() else legacy_monitoring_path
    scaler_path = _MODELS_DIR / f"scaler_{settings.pipeline.scaler_version}.json"
    scorer_artifact_path = _scorer_artifact_path(spec)
    category_vocabulary_path = _category_vocabulary_path(settings, spec)
    audit_details_path = settings.paths.bronze_dir / "audit" / "monitoring_details_audit_history_v1.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "scoring_models.json"

    missing = [
        str(path)
        for path in (
            indicators_path,
            silver_path,
            monitoring_index_path,
            _SCORING_WEIGHTS_PATH,
            scaler_path,
            scorer_artifact_path,
            category_vocabulary_path,
            *_required_audit_inputs(spec, audit_details_path),
        )
        if not path.exists()
    ]
    if missing:
        typer.echo(f"Не знайдено вхідних файлів: {', '.join(missing)}", err=True)
        raise typer.Exit(1)

    scores_output_path = _gold_dir(settings) / "scores.parquet"

    with catch_varta_error():
        report = _score(
            indicators_path,
            silver_path,
            monitoring_index_path,
            _SCORING_WEIGHTS_PATH,
            scaler_path,
            scorer_artifact_path,
            category_vocabulary_path,
            settings.pipeline.pipeline_train_start,
            settings.pipeline.pipeline_train_end,
            settings.pipeline.pipeline_test_year,
            settings.pipeline.pipeline_seed,
            scores_output_path,
            confirm_reused_test,
            audit_details_path,
            _AUDIT_VIOLATION_MAPPING_PATH,
        )

    _write_metrics_json(metrics_path, report.as_metrics())

    final_model = report.models[spec.candidate]
    final_auc = final_model.as_dict().get("auc_roc")
    gbm = report.models["gbm"]
    gbm_auc = gbm.as_dict().get("auc_roc")
    typer.echo(
        f"Score: тестова неконкурентна популяція {report.noncompetitive_test_population}, "
        f"join-невідповідностей {report.join_mismatches}; "
        f"фінальний {spec.candidate} AUC {final_auc if final_auc is not None else 'н/д'}; "
        f"порівняльний GBM AUC {gbm_auc if gbm_auc is not None else 'н/д'}, "
        f"навчання на {gbm.n_train_rows} промоніторених рядках. Метрики у {metrics_path}"
    )


@pipeline_step("freeze_scorer")
def _freeze_scorer(
    indicators_path: Path,
    silver_path: Path,
    labels_path: Path,
    registry_path: Path,
    spec_path: Path,
    category_vocabulary_path: Path,
    audit_details_path: Path,
    audit_violation_mapping_path: Path,
    git_sha: str,
    fitted_at: datetime,
) -> FrozenScorerReport:
    """Навчає фінальну версію скорера на навчальному вікні та верифікує відтворюваність результату."""
    return build_frozen_scorer_report(
        indicators_path,
        silver_path,
        labels_path,
        registry_path,
        spec_path,
        category_vocabulary_path,
        git_sha=git_sha,
        fitted_at=fitted_at,
        audit_details_path=audit_details_path,
        violation_mapping_path=audit_violation_mapping_path,
    )


@app.command("freeze-scorer")
def freeze_scorer(ctx: typer.Context) -> None:
    """Фіксує фінальний скорер: навчає модель, генерує артефакт і реєструє маніфест прийняття."""
    settings: Settings = ctx.obj
    with catch_varta_error():
        spec = _frozen_scorer_spec()

    indicators_path = versioned_artifact_path(_gold_dir(settings) / "indicators.parquet", spec.feature_set_version)
    silver_path = _layer_path(settings, "silver")
    labels_path = settings.paths.data_dir / "silver" / "audit_labels_v1.parquet"
    artifact_path = _scorer_artifact_path(spec)
    category_vocabulary_path = _category_vocabulary_path(settings, spec)
    audit_details_path = settings.paths.bronze_dir / "audit" / "monitoring_details_audit_history_v1.parquet"
    manifest_path = settings.paths.reports_dir / "metrics" / "accepted_scorer_manifest.json"

    missing = [
        str(path)
        for path in (
            indicators_path,
            silver_path,
            labels_path,
            _AUC_CEILING_REGISTRY_PATH,
            category_vocabulary_path,
            *_required_audit_inputs(spec, audit_details_path),
        )
        if not path.exists()
    ]
    if missing:
        typer.echo(f"Не знайдено вхідних файлів: {', '.join(missing)}", err=True)
        raise typer.Exit(1)

    git_sha, git_dirty, source_sha256 = git_state()
    with catch_varta_error():
        report = _freeze_scorer(
            indicators_path,
            silver_path,
            labels_path,
            _AUC_CEILING_REGISTRY_PATH,
            _FROZEN_SCORER_SPEC_PATH,
            category_vocabulary_path,
            audit_details_path,
            _AUDIT_VIOLATION_MAPPING_PATH,
            git_sha,
            datetime.now(UTC),
        )

    persist_scorer_artifact(report.artifact, artifact_path)
    manifest = report.as_manifest()
    manifest["git_dirty"] = git_dirty
    manifest["source_sha256"] = source_sha256
    manifest["artifact_path"] = str(artifact_path)
    manifest["artifact_sha256"] = _file_digest(artifact_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)

    typer.echo(
        f"Freeze-scorer: {report.candidate} на {report.n_train_rows} мічених рядках вікна "
        f"{report.artifact.train_start}…{report.artifact.train_end} ({report.n_train_positive} позитивних), "
        f"{report.n_model_columns} колонок моделі, {report.n_iter} ітерацій; відтворення розійшлося на "
        f"{report.replay_score_max_abs_diff:.2e}. Артефакт {artifact_path}, маніфест {manifest_path}"
    )


@pipeline_step("evaluate_protocol")
def _evaluate_protocol(
    indicators_path: Path,
    silver_path: Path,
    monitoring_index_path: Path,
    weights_path: Path,
    tuning_grid_path: Path,
    random_state: int,
    feature_set_version: FeatureSetVersion,
    additive_c: float,
    additive_balanced: bool,
    confirm_reused_test: bool = False,
    scorer_artifact: ScorerArtifact | None = None,
    category_vocabulary_sha256: str | None = None,
    audit_details_path: Path | None = None,
    audit_violation_mapping_path: Path | None = None,
) -> ProtocolReport:
    """Виконує валідацію моделей за фіксованим протоколом на хронологічних вибірках."""
    kwargs: dict[str, Any] = {
        "random_state": random_state,
        "additive_c": additive_c,
        "additive_balanced": additive_balanced,
        "confirm_reused_test": confirm_reused_test,
        "scorer_artifact": scorer_artifact,
        "category_vocabulary_sha256": category_vocabulary_sha256,
        "audit_details_path": audit_details_path,
        "audit_violation_mapping_path": audit_violation_mapping_path,
    }
    if feature_set_version is not DEFAULT_FEATURE_SET_VERSION:
        kwargs["feature_set_version"] = feature_set_version

    return build_evaluation_protocol_report(
        indicators_path, silver_path, monitoring_index_path, weights_path, tuning_grid_path, **kwargs
    )


@app.command("evaluate-protocol")
def evaluate_protocol(
    ctx: typer.Context,
    feature_set_version: Annotated[
        FeatureSetVersion,
        typer.Option("--feature-set-version", help="версія набору ознак; читає indicators_<версія>.parquet"),
    ] = DEFAULT_FEATURE_SET_VERSION,
    confirm_reused_test: Annotated[
        bool,
        typer.Option(
            "--confirm-reused-test",
            help=(
                "одноразове фінальне конфірмаційне оцінювання замороженого скорера на фолді reused_test; "
                "артефакти пишуться з суфіксом _final і не перезаписують попередні"
            ),
        ),
    ] = False,
) -> None:
    """Запускає заморожений протокол тестування моделей із побудовою маніфестів та метрик."""
    settings: Settings = ctx.obj
    indicators_path = versioned_artifact_path(_gold_dir(settings) / "indicators.parquet", feature_set_version)
    silver_path = _layer_path(settings, "silver")
    monitoring_index_path = settings.paths.data_dir / "silver" / "audit_labels_v1.parquet"
    tables_dir = settings.paths.reports_dir / "tables"
    audit_details_path = settings.paths.data_dir / "bronze" / "audit" / "monitoring_details_audit_history_v1.parquet"

    # Протокол не підтримує legacy fallback для уникнення ліку даних та викривлення горизонтів
    if not monitoring_index_path.exists():
        typer.echo(
            f"Не знайдено версійних міток {monitoring_index_path}: заморожений протокол оцінки моделей потребує "
            "audit_labels_v1 (версійовані мітки порушення) і не підтримує застарілий monitoring_index",
            err=True,
        )
        raise typer.Exit(1)

    with catch_varta_error():
        scorer_spec, class_weight = _frozen_scorer_settings()

    scorer_artifact_path = _scorer_artifact_path(scorer_spec)
    category_vocabulary_path = _category_vocabulary_path(settings, scorer_spec, feature_set_version)
    protocol_inputs = (
        indicators_path,
        silver_path,
        _SCORING_WEIGHTS_PATH,
        _TUNING_GRID_PATH,
        _CANDIDATES_PATH,
        _FROZEN_SCORER_SPEC_PATH,
        *(
            (scorer_artifact_path, category_vocabulary_path, *_required_audit_inputs(scorer_spec, audit_details_path))
            if confirm_reused_test
            else ()
        ),
    )
    missing = [str(path) for path in protocol_inputs if not path.exists()]
    if missing:
        typer.echo(f"Не знайдено вхідних файлів: {', '.join(missing)}", err=True)
        raise typer.Exit(1)

    scorer_artifact = load_scorer_artifact(scorer_artifact_path) if confirm_reused_test else None
    category_vocabulary_sha256 = _file_digest(category_vocabulary_path) if confirm_reused_test else None

    with catch_varta_error():
        report = _evaluate_protocol(
            indicators_path,
            silver_path,
            monitoring_index_path,
            _SCORING_WEIGHTS_PATH,
            _TUNING_GRID_PATH,
            settings.pipeline.pipeline_seed,
            feature_set_version,
            scorer_spec.c,
            class_weight is ClassWeight.BALANCED,
            confirm_reused_test=confirm_reused_test,
            scorer_artifact=scorer_artifact,
            category_vocabulary_sha256=category_vocabulary_sha256,
            audit_details_path=audit_details_path,
            audit_violation_mapping_path=_AUDIT_VIOLATION_MAPPING_PATH,
        )

    tables_dir.mkdir(parents=True, exist_ok=True)

    def _final(path: Path) -> Path:
        return path.with_name(f"{path.stem}_final{path.suffix}") if confirm_reused_test else path

    protocol_path = _final(versioned_artifact_path(tables_dir / "model_evaluation_protocol.md", feature_set_version))
    manifest_path = _final(versioned_artifact_path(tables_dir / "split_cohort_manifest.json", feature_set_version))
    fingerprint_path = _final(versioned_artifact_path(tables_dir / "gbm_tuning_fingerprint.json", feature_set_version))
    metrics_path = _final(versioned_artifact_path(tables_dir / "model_evaluation_protocol.json", feature_set_version))

    with protocol_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_evaluation_protocol_markdown(report))
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_split_manifest_json(report))
    with fingerprint_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            render_tuning_fingerprint_json(
                load_tuning_grid(_TUNING_GRID_PATH), seed=settings.pipeline.pipeline_seed, report=report
            )
        )
    if confirm_reused_test:
        with metrics_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(report.as_dict(), handle, ensure_ascii=False, indent=2, sort_keys=True)

    chronological = [block for block in report.blocks if block.block_kind == "chronological_fold"]
    summaries = []
    for block in chronological:
        name = next((candidate for candidate in block.models if candidate.startswith("additive_context")), "gbm")
        model = block.models.get(name)
        value = f"{model.metrics.auc_roc:.4f}" if model and model.metrics.auc_roc is not None else "?/?"
        summaries.append(f"{block.block_id} {name}={value}")

    typer.echo(
        f"Evaluate-protocol: {len(report.manifest)} фолдів, {len(report.blocks)} блоків, "
        f"кандидатів {len(report.models)} ({', '.join(report.models)}); "
        f"AUC-ROC {'; '.join(summaries)}. Артефакти у {tables_dir}"
    )


@pipeline_step("model_development")
def _model_development(
    indicators_path: Path,
    silver_path: Path,
    labels_path: Path,
    weights_path: Path,
    tuning_grid_path: Path,
    registry_path: Path,
    random_state: int,
    feature_set_version: FeatureSetVersion,
) -> DevelopmentReport:
    """Проводить абляційні експерименти над моделями-кандидатами на historical development-вибірці."""
    return build_model_development_report(
        indicators_path,
        silver_path,
        labels_path,
        weights_path,
        tuning_grid_path,
        registry_path,
        random_state=random_state,
        feature_set_version=feature_set_version,
    )


@app.command("model-development")
def model_development(
    ctx: typer.Context,
    feature_set_version: Annotated[
        FeatureSetVersion,
        typer.Option("--feature-set-version", help="версія набору ознак; читає indicators_<версія>.parquet"),
    ] = FeatureSetVersion.V3,
) -> None:
    """Виконує абляційний аналіз архітектур моделей та вивантажує порівняльні метрики."""
    settings: Settings = ctx.obj
    indicators_path = versioned_artifact_path(_gold_dir(settings) / "indicators.parquet", feature_set_version)
    silver_path = _layer_path(settings, "silver")
    labels_path = settings.paths.data_dir / "silver" / "audit_labels_v1.parquet"
    metrics_dir = settings.paths.reports_dir / "metrics"
    tables_dir = settings.paths.reports_dir / "tables"

    inputs = (indicators_path, silver_path, labels_path, _SCORING_WEIGHTS_PATH, _TUNING_GRID_PATH, _CANDIDATES_PATH)
    missing = [str(path) for path in inputs if not path.exists()]
    if missing:
        typer.echo(f"Не знайдено вхідних файлів: {', '.join(missing)}", err=True)
        raise typer.Exit(1)

    with catch_varta_error():
        report = _model_development(
            indicators_path,
            silver_path,
            labels_path,
            _SCORING_WEIGHTS_PATH,
            _TUNING_GRID_PATH,
            _CANDIDATES_PATH,
            settings.pipeline.pipeline_seed,
            feature_set_version,
        )

    metrics_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = versioned_artifact_path(metrics_dir / "model_development.json", feature_set_version)
    ablation_path = versioned_artifact_path(tables_dir / "model_ablation.md", feature_set_version)
    trials_path = versioned_artifact_path(tables_dir / "model_development_trials.json", feature_set_version)
    predictions_path = versioned_artifact_path(
        tables_dir / "model_development_predictions.parquet", feature_set_version
    )
    _write_metrics_json(metrics_path, report.as_metrics())
    with ablation_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_model_ablation_markdown(report))
    with trials_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_model_development_trials_json(report))
    report.predictions.write_parquet(predictions_path, compression="zstd")

    best = "; ".join(
        f"{block.block_id}: "
        + "; ".join(
            f"{name}={result.metrics.auc_roc:.4f}"
            for name, result in block.candidates.items()
            if result.metrics.auc_roc is not None
        )
        for block in report.blocks
        if block.block_kind == "chronological_fold"
    )
    typer.echo(
        f"Model-development: {len(report.blocks)} блоків, кандидатів {len(report.blocks[0].candidates)}, "
        f"без метрик {len(report.skipped)}; рішення {report.go_no_go.decision}. AUC-ROC {best}. "
        f"Метрики у {metrics_path}"
    )


@pipeline_step("gold")
def _gold(
    silver_path: Path,
    bronze_path: Path,
    scores_path: Path,
    census_path: Path,
    api_tenders_path: Path,
    external_dir: Path,
    out_dir: Path,
    sql_path: Path,
) -> GoldReport:
    """Генерує вітрину mart_tender та супутні довідники вимірів gold-шару."""
    return build_gold(
        silver_path, bronze_path, scores_path, census_path, api_tenders_path, external_dir, out_dir, sql_path
    )


@app.command()
def gold(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/bronze/api")] = "verification",
) -> None:
    """Створює цільові вітрини mart_tender і довідники суб'єктів на основі silver та скорингу."""
    settings: Settings = ctx.obj
    silver_path = _layer_path(settings, "silver")
    bronze_path = settings.paths.bronze_dir / "tenders.parquet"
    scores_path = _gold_dir(settings) / "scores.parquet"
    census_path = settings.paths.bronze_dir / "census" / "feed_census.parquet"
    api_tenders_path = settings.paths.bronze_dir / "api" / plan / "tenders.parquet"
    external_dir = settings.paths.data_dir / "external"
    out_dir = _gold_dir(settings)
    metrics_path = settings.paths.reports_dir / "metrics" / "gold.json"

    missing = [
        str(path)
        for path in (silver_path, bronze_path, scores_path, census_path, api_tenders_path, _MART_TENDER_SQL)
        if not path.exists()
    ]
    if missing:
        typer.echo(f"Не знайдено вхідних файлів: {', '.join(missing)}", err=True)
        raise typer.Exit(1)

    with catch_varta_error():
        report = _gold(
            silver_path,
            bronze_path,
            scores_path,
            census_path,
            api_tenders_path,
            external_dir,
            out_dir,
            _MART_TENDER_SQL,
        )

    mart_path = out_dir / "mart_tender.parquet"
    gold_metrics = {
        **report.as_metrics(),
        "input_sha256": {
            "silver": _file_digest(silver_path),
            "bronze": _file_digest(bronze_path),
            "scores": _file_digest(scores_path),
            "census": _file_digest(census_path),
            "api_tenders": _file_digest(api_tenders_path),
            "sql": _file_digest(_MART_TENDER_SQL),
        },
        "mart_tender_sha256": _file_digest(mart_path),
    }
    _write_metrics_json(metrics_path, gold_metrics)

    typer.echo(
        f"Gold: {report.total_rows} рядків mart_tender, без скорингу {report.unscored_rows} "
        f"({report.unscored_share:.1%}), замасковано імен {report.masked_supplier_names}. Метрики у {metrics_path}"
    )


def _alembic_config() -> Config:
    """Ініціалізує та повертає об'єкт конфігурації Alembic для виконання міграцій."""
    cfg = Config(str(_REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_REPO_ROOT / "alembic"))
    return cfg


@pipeline_step("product-views")
def _product_views(
    root: Path,
    manifest: Path,
    output: Path,
    memory_limit_mb: int,
    support_amount_min: Decimal | None = None,
    support_amount_max: Decimal | None = None,
) -> Path:
    """Збирає версійні продуктові дані з прийнятого наукового комплекту."""
    sources = inventory_product_sources(root, manifest)
    strata = Stratification(support_amount_min=support_amount_min, support_amount_max=support_amount_max)
    return build_product_views(sources, output, ProductOptions(memory_limit_mb=memory_limit_mb, stratification=strata))


@pipeline_step("dimensions")
def _dimensions(catalog: Path, external: Path, output: Path) -> dict[str, Any]:
    """Готує окремі довідники без повторної побудови прийнятого каталогу."""
    return build_dimensions(catalog, external, output)


@app.command("dimensions")
def dimensions(
    ctx: typer.Context,
    catalog: Annotated[Path | None, typer.Option("--catalog")] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir")] = None,
) -> None:
    """Будує перевірені CPV і регіони та звіт покриття окремо від наукових входів."""
    settings: Settings = ctx.obj
    output = output_dir or settings.paths.data_dir / "dimensions"
    with catch_varta_error():
        report = _dimensions(
            catalog or _gold_dir(settings) / "mart_tender.parquet", settings.paths.data_dir / "external", output
        )
    _write_metrics_json(settings.paths.reports_dir / "metrics" / "dimension_coverage.json", report)
    typer.echo(f"Довідники та звіт покриття підготовлено: {output}")


@app.command("product-views")
def product_views(
    ctx: typer.Context,
    accepted_manifest: Annotated[Path | None, typer.Option("--accepted-manifest")] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir")] = None,
    memory_limit_mb: Annotated[int, typer.Option("--memory-limit-mb", min=128)] = 1024,
    support_amount_min: Annotated[
        str | None, typer.Option("--support-amount-min", help="нижня межа суми підтримки моделі, грн")
    ] = None,
    support_amount_max: Annotated[
        str | None, typer.Option("--support-amount-max", help="верхня межа суми підтримки моделі, грн")
    ] = None,
) -> None:
    """Готує продуктові Parquet і manifest окремо від прийнятих артефактів."""
    settings: Settings = ctx.obj
    manifest = accepted_manifest or settings.paths.reports_dir / "metrics" / "final_run_manifest.json"
    output = output_dir or settings.paths.data_dir / "products"
    try:
        bounds = [None if value is None else Decimal(value) for value in (support_amount_min, support_amount_max)]
    except InvalidOperation:
        raise typer.BadParameter("Межі підтримки мають бути десятковими числами") from None
    with catch_varta_error():
        result = _product_views(_REPO_ROOT, manifest, output, memory_limit_mb, bounds[0], bounds[1])
    typer.echo(f"Продуктові вітрини підготовлено: {result}")


@pipeline_step("load-product")
def _load_product(directory: Path, batch_size: int) -> str:
    """Публікує готовий набір без запису реквізитів БД у журнал."""
    manifest = publish_product_views(build_conninfo(get_settings().db), directory, batch_size=batch_size)
    return manifest.dataset_id


@app.command("load-product")
def load_product(ctx: typer.Context, directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)]) -> None:
    """Атомарно публікує підготовлені вітрини у мігрованій PostgreSQL."""
    settings: Settings = ctx.obj
    with catch_varta_error():
        dataset_id = _load_product(directory, settings.pipeline.copy_batch_size)
    typer.echo(f"Опубліковано набір даних: {dataset_id}")


@pipeline_step("indicator-watchlist")
def _indicator_watchlist(
    base_dir: Path,
    thresholds: Path,
    output: Path,
    memory_limit_mb: int,
    threads: int,
    batch_rows: int,
    score_refresh_manifest: Path | None = None,
    temp_limit_mb: int = 8192,
) -> Path:
    """Збирає вітрину індикаторів над опублікованим продуктовим набором, не змінюючи сам набір."""
    options = WatchlistOptions(
        memory_limit_mb=memory_limit_mb, threads=threads, batch_rows=batch_rows, temp_limit_mb=temp_limit_mb
    )
    return build_watchlist(
        base_dir, output, watchlist_context(thresholds), options, score_refresh_manifest=score_refresh_manifest
    )


@app.command("indicator-watchlist")
def indicator_watchlist(
    ctx: typer.Context,
    base_dir: Annotated[
        Path, typer.Argument(exists=True, file_okay=False, help="каталог опублікованого продуктового набору")
    ],
    output_dir: Annotated[Path | None, typer.Option("--output-dir")] = None,
    thresholds: Annotated[Path | None, typer.Option("--thresholds")] = None,
    memory_limit_mb: Annotated[int, typer.Option("--memory-limit-mb", min=128)] = 2048,
    threads: Annotated[int, typer.Option("--threads", min=1)] = 2,
    batch_rows: Annotated[int, typer.Option("--batch-rows", min=1)] = 100_000,
    temp_limit_mb: Annotated[
        int, typer.Option("--temp-limit-mb", min=128, help="межа тимчасових файлів DuckDB у МБ")
    ] = 8192,
    score_refresh_manifest: Annotated[
        Path | None, typer.Option("--score-refresh-manifest", exists=True, dir_okay=False)
    ] = None,
    metrics_path: Annotated[Path | None, typer.Option("--metrics-path")] = None,
) -> None:
    """Будує вітрину індикаторів I-1..I-3 окремо від продуктових вітрин і пише метрики збірки."""
    settings: Settings = ctx.obj
    output = output_dir or settings.paths.data_dir / "products"
    thresholds_path = thresholds or settings.paths.data_dir / "external" / "thresholds.csv"
    sampler = MemorySampler("indicator-watchlist-build")
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    sampler.start()
    try:
        with catch_varta_error():
            result = _indicator_watchlist(
                base_dir,
                thresholds_path,
                output,
                memory_limit_mb,
                threads,
                batch_rows,
                score_refresh_manifest,
                temp_limit_mb,
            )
    finally:
        sampler.stop()
    duration_s = time.perf_counter() - started
    manifest = verify_watchlist_bundle(result)
    if manifest.built_at < started_at:
        typer.echo(f"Вітрину вже зібрано: {result}; метрики не змінено")
        return
    _write_metrics_json(
        metrics_path or settings.paths.reports_dir / "metrics" / "indicator_watchlist.json",
        {
            "step": "indicator-watchlist",
            "watchlist_id": manifest.watchlist_id,
            "base_dataset_id": manifest.base_dataset_id,
            "rules_version": manifest.rules.version,
            "score_refresh_id": manifest.score_refresh_id,
            "score_refresh_files": manifest.score_refresh_files,
            "files": {name: item.model_dump() for name, item in manifest.files.items()},
            "input_rows": manifest.base_rows,
            "output_rows": manifest.files["indicator_watchlist"].rows,
            "output_bytes": sum(path.stat().st_size for path in result.iterdir()),
            "duration_s": duration_s,
            "peak_memory_bytes": sampler.peak,
            "parameters": manifest.parameters.model_dump(),
            "counters": manifest.counters,
            "coverage": manifest.coverage,
        },
    )
    typer.echo(f"Вітрину індикаторів підготовлено: {result}")
    for rule in unobserved_rules(manifest):
        typer.echo(f"УВАГА: правило {rule} не має жодного відомого значення; перевірте наявність ознаки", err=True)


@pipeline_step("load-watchlist")
def _load_watchlist(directory: Path, thresholds: Path, batch_size: int) -> str:
    """Публікує готову вітрину індикаторів і довідник норм без запису реквізитів БД у журнал."""
    manifest = publish_watchlist(build_conninfo(get_settings().db), directory, thresholds, batch_size=batch_size)
    return manifest.watchlist_id


@app.command("load-watchlist")
def load_watchlist(
    ctx: typer.Context,
    directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    thresholds: Annotated[Path | None, typer.Option("--thresholds")] = None,
) -> None:
    """Атомарно публікує вітрину індикаторів і довідник норм у мігрованій PostgreSQL."""
    settings: Settings = ctx.obj
    thresholds_path = thresholds or settings.paths.data_dir / "external" / "thresholds.csv"
    with catch_varta_error():
        watchlist_id = _load_watchlist(directory, thresholds_path, settings.pipeline.copy_batch_size)
    typer.echo(f"Опубліковано вітрину індикаторів: {watchlist_id}")


@pipeline_step("load")
def _load(gold_dir: Path, alembic_cfg: Config, batch_size: int) -> BulkCopyReport:
    """Виконує пакетне завантаження вітрин gold-шару в реляційну базу PostgreSQL."""
    # conninfo будується всередині, щоб уникнути витоку конфіденційних даних у логи пайплайну
    conninfo = build_conninfo(get_settings().db)
    return bulk_copy_gold(conninfo, gold_dir, alembic_cfg, batch_size=batch_size)


@app.command()
def load(
    ctx: typer.Context,
    gold_dir: Annotated[Path | None, typer.Option("--gold-dir", help="каталог gold Parquet замість data/gold")] = None,
) -> None:
    """Завантажує Parquet-файли gold-шару у базу даних PostgreSQL через COPY."""
    settings: Settings = ctx.obj
    directory = gold_dir if gold_dir is not None else _gold_dir(settings)

    missing = [filename for filename in _GOLD_FILES.values() if not (directory / filename).exists()]
    if missing:
        typer.echo(f"Не знайдено Parquet gold: {', '.join(str(directory / name) for name in missing)}", err=True)
        raise typer.Exit(1)

    with catch_varta_error():
        reports = _validate_gold(directory)

    metrics_path = settings.paths.reports_dir / "metrics" / "contracts_gold.json"
    _write_gold_contract_metrics(metrics_path, reports, gold_dir=directory)

    with catch_varta_error():
        report = _load(directory, _alembic_config(), settings.pipeline.copy_batch_size)

    load_metrics_path = settings.paths.reports_dir / "metrics" / "load.json"
    _write_metrics_json(load_metrics_path, report.as_metrics())

    typer.echo(
        f"Load: fact_tender {report.fact_tender_rows} рядків, dim_cpv {report.dim_cpv_rows} рядків, "
        f"dim_region {report.dim_region_rows} рядків за {report.total_duration_s:.1f} с "
        f"({report.rows_per_second:.0f} рядків/с). Метрики у {load_metrics_path}"
    )
