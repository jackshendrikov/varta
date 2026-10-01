import asyncio
import enum
import hashlib
import json
import signal
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from time import perf_counter
from types import FrameType
from typing import Annotated, Any

import polars as pl
import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from varta.cli._common import catch_varta_error, require_files
from varta.core.config import PipelineSettings, ProzorroSettings, Settings
from varta.core.exceptions import SchemaError, VartaError
from varta.core.pipeline import git_state, pipeline_step
from varta.services.analysis.audit_labels import build_audit_labels
from varta.services.analysis.scope import (
    NIGHT_BUDGET_HOURS,
    ScopeReport,
    build_benchmark_plan,
    build_enrichment_plan,
    build_full_enrichment_plan,
    compute_scope,
    render_markdown,
)
from varta.services.prozorro.audit_client import (
    AUDIT_HISTORY_SEGMENTS,
    AuditClient,
    AuditHistoryPlan,
    MonitoringIndex,
    audit_coverage,
    collect_monitoring_conclusions,
    plan_audit_history_collection,
)
from varta.services.prozorro.client import ProzorroClient
from varta.services.prozorro.crawler import CrawlResult, TenderCrawler, procedures_per_second, read_plan
from varta.services.prozorro.feed_census import FeedCensus, summarise
from varta.services.prozorro.progress import ProgressStore
from varta.services.prozorro.sampling import SamplingPlan, build_verification_plan

app = typer.Typer(no_args_is_help=True, help="Збір даних із Prozorro API")


class Plan(enum.StrEnum):
    verification = "verification"
    enrichment = "enrichment"
    enrichment_full = "enrichment_full"
    benchmark = "benchmark"


@pipeline_step("plan-verification")
def _plan_verification(
    frame_paths: list[Path], thresholds_path: Path, pipeline: PipelineSettings, plan_path: Path, design_path: Path
) -> SamplingPlan:
    """Будує план стратифікованої вибірки процедур для верифікації каркаса."""
    return build_verification_plan(frame_paths, thresholds_path, pipeline, plan_path, design_path)


@app.command("plan-verification")
def plan_verification(
    ctx: typer.Context,
    frame_dir: Annotated[
        Path | None, typer.Option("--frame-dir", help="каталог із tenders_*.csv замість data/raw/kaggle")
    ] = None,
) -> None:
    """Формує план стратифікованої вибірки для верифікації каркаса даних."""
    settings: Settings = ctx.obj
    source_dir = frame_dir if frame_dir is not None else settings.paths.kaggle_dir
    frame_paths = sorted(source_dir.glob("tenders_*.csv"))
    thresholds_path = settings.paths.data_dir / "external" / "thresholds.csv"
    plan_path = settings.paths.raw_api_dir / Plan.verification.value / "plan.jsonl"
    design_path = settings.paths.reports_dir / "tables" / "sampling_design.md"

    if not frame_paths:
        typer.echo(f"Каркас вибірки не знайдено: {source_dir}/tenders_*.csv", err=True)
        raise typer.Exit(1)

    with catch_varta_error():
        plan = _plan_verification(frame_paths, thresholds_path, settings.pipeline, plan_path, design_path)

    typer.echo(
        f"План верифікації: {len(plan.tender_ids)} процедур у {len(plan.strata)} стратах "
        f"із каркаса на {plan.frame_rows}; виключено не в гривні {plan.excluded_non_uah} "
        f"({plan.non_uah_share:.2f} %), з невизначеною вартістю {plan.excluded_invalid_value} "
        f"({plan.invalid_value_share:.2f} %), повторів {plan.excluded_duplicate_id}, "
        f"поза довідником порогів {plan.excluded_unknown_period}; {plan_path}, {design_path}"
    )


@pipeline_step("plan-enrichment")
def _plan_enrichment(
    silver_path: Path, items_path: Path, actual_rps: float, plan_path: Path
) -> tuple[ScopeReport, int, int]:
    """Обчислює межі вибірки, фіксує кошик CPV та будує план збагачення другого ярусу."""
    report = compute_scope(silver_path, items_path, actual_rps)
    planned = build_enrichment_plan(silver_path, report.chosen_cpv5, plan_path)
    return report, int(pl.scan_parquet(silver_path).select(pl.len()).collect().item()), planned


@pipeline_step("plan-enrichment-full")
def _plan_enrichment_full(silver_path: Path, plan_path: Path) -> int:
    """Будує повний план збагачення без застосування фільтра за кодами CPV."""
    return build_full_enrichment_plan(silver_path, plan_path)


@app.command("plan-enrichment")
def plan_enrichment(
    ctx: typer.Context,
    full: Annotated[
        bool,
        typer.Option(
            "--full",
            help="Без фільтра CPV - усі неконкурентні процедури вище порогу, поза воротами варіанта плану "
            "без фільтра CPV і NIGHT_BUDGET_HOURS; пише в окремий план `enrichment_full`, не чіпає scope.json",
        ),
    ] = False,
) -> None:
    """Оцінює обсяг ярусу збагачення, фіксує кошик CPV і формує план збору."""
    settings: Settings = ctx.obj
    silver_path = settings.paths.data_dir / "silver" / "tenders.parquet"

    if full:
        if not silver_path.exists():
            typer.echo(f"Не знайдено вхідних файлів: {silver_path}", err=True)
            raise typer.Exit(1)

        plan_path = settings.paths.raw_api_dir / Plan.enrichment_full.value / "plan.jsonl"
        metrics_path = settings.paths.reports_dir / "metrics" / "scope_full.json"
        crawl_metrics_path = settings.paths.reports_dir / "metrics" / f"crawl_{Plan.verification.value}.json"

        started = perf_counter()
        with catch_varta_error():
            planned = _plan_enrichment_full(silver_path, plan_path)

        estimate = ""
        if crawl_metrics_path.exists():
            try:
                actual_rps = procedures_per_second(crawl_metrics_path)
                estimate = f"; оцінка {planned / actual_rps / 3600:.1f} год при {actual_rps:.2f} процедури/с ярусу 1"
            except VartaError:
                estimate = ""

        _write_metrics(
            metrics_path,
            "plan-enrichment-full",
            {"silver": str(silver_path), "plan": str(plan_path)},
            planned,
            planned,
            perf_counter() - started,
            {},
        )
        typer.echo(
            f"Ворота обсягу (усі, поза варіантом плану без фільтра CPV): {planned} процедур у "
            f"плані{estimate}; {plan_path}, {metrics_path}"
        )
        return

    items_path = settings.paths.bronze_dir / "api" / Plan.verification.value / "items.parquet"
    crawl_metrics_path = settings.paths.reports_dir / "metrics" / f"crawl_{Plan.verification.value}.json"
    metrics_path = settings.paths.reports_dir / "metrics" / "scope.json"
    table_path = settings.paths.reports_dir / "tables" / "enrichment_scope.md"
    plan_path = settings.paths.raw_api_dir / Plan.enrichment.value / "plan.jsonl"

    started = perf_counter()
    with catch_varta_error():
        actual_rps = procedures_per_second(crawl_metrics_path)
        report, silver_rows, planned = _plan_enrichment(silver_path, items_path, actual_rps, plan_path)

    params = {
        "silver": str(silver_path),
        "items": str(items_path),
        "crawl_metrics": str(crawl_metrics_path),
        "plan": str(plan_path),
        "actual_rps": actual_rps,
        "night_budget_hours": NIGHT_BUDGET_HOURS,
    }
    _write_metrics(
        metrics_path, "plan-enrichment", params, silver_rows, planned, perf_counter() - started, report.as_metrics()
    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(render_markdown(report), encoding="utf-8")

    chosen = report.chosen_candidate()
    steps = report.candidates[: report.candidates.index(chosen) + 1]
    if not chosen.fits_budget:
        typer.echo(
            f"УВАГА: {chosen.estimated_hours:.1f} год перевищує бюджет {NIGHT_BUDGET_HOURS:.0f} год - "
            "це стартовий кандидат, звужувати кошик нікуди; рішення про додаткові ночі збору за людиною",
            err=True,
        )

    typer.echo(
        f"Ворота обсягу: кошик {' '.join(candidate.step for candidate in steps)} "
        f"({len(report.chosen_cpv5)} кодів cpv5), {planned} процедур у плані, "
        f"оцінка {chosen.estimated_hours:.2f} год при {actual_rps:.2f} процедури/с; "
        f"{plan_path}, {metrics_path}, {table_path}"
    )


def _read_chosen_cpv5(scope_metrics_path: Path) -> list[str]:
    """Зчитує перелік відібраних кодів CPV із раніше збереженого артефакту scope.json."""
    if not scope_metrics_path.exists():
        raise SchemaError("кошик CPV не визначено - спершу `just scope` (ворота обсягу)")
    try:
        payload = json.loads(scope_metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaError(f"{scope_metrics_path.name}: не читається як JSON ({exc})") from exc

    chosen = payload.get("chosen") if isinstance(payload, dict) else None
    cpv5 = chosen.get("cpv5") if isinstance(chosen, dict) else None
    if not isinstance(cpv5, list) or not all(isinstance(code, str) for code in cpv5):
        raise SchemaError("кошик CPV не визначено - спершу `just scope` (ворота обсягу)")
    return list(cpv5)


@pipeline_step("plan-benchmark")
def _plan_benchmark(silver_path: Path, chosen_cpv5: Sequence[str], plan_path: Path) -> int:
    """Формує план збору конкурентного сегмента для бенчмарку за зафіксованими кодами CPV."""
    return build_benchmark_plan(silver_path, chosen_cpv5, plan_path)


@app.command("plan-benchmark")
def plan_benchmark(ctx: typer.Context) -> None:
    """Будує план збору конкурентного сегмента C за визначеним кошиком CPV."""
    settings: Settings = ctx.obj
    silver_path = settings.paths.data_dir / "silver" / "tenders.parquet"
    scope_metrics_path = settings.paths.reports_dir / "metrics" / "scope.json"
    plan_path = settings.paths.raw_api_dir / Plan.benchmark.value / "plan.jsonl"

    with catch_varta_error():
        chosen_cpv5 = _read_chosen_cpv5(scope_metrics_path)
        planned = _plan_benchmark(silver_path, chosen_cpv5, plan_path)

    typer.echo(f"План бенчмарку: {planned} процедур сегмента C у {len(chosen_cpv5)} кодах cpv5; {plan_path}")


def _write_metrics(
    path: Path,
    step: str,
    params: dict[str, Any],
    input_rows: int,
    output_rows: int,
    duration_s: float,
    body: dict[str, Any],
) -> None:
    """Зберігає параметри запуску, тривалість, обсяги даних і стан Git у JSON-файл метрик."""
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


def _make_progress(total: int, initial: int, *, enabled: bool) -> tuple[Callable[[], None], Callable[[], None]]:
    """Ініціалізує та повертає колбеки оновлення й завершення індикатора прогресу збору."""

    def _noop() -> None: ...

    if not enabled:
        return _noop, _noop

    progress = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=Console(stderr=True),
    )
    task_id = progress.add_task("Збір", total=total, completed=initial)
    started = perf_counter()
    done = 0
    progress.start()

    def _advance() -> None:
        nonlocal done
        done += 1
        elapsed = perf_counter() - started
        rps = done / elapsed if elapsed > 0 else 0.0
        progress.update(task_id, advance=1, description=f"Збір ({rps:.1f} rps)")

    return _advance, progress.stop


async def _run_crawler(prozorro: ProzorroSettings, plan_dir: Path, workers: int, *, show_progress: bool) -> CrawlResult:
    """Виконує конкурентний збір даних через краулер із коректною обробкою сигналу SIGINT."""
    shutdown = asyncio.Event()
    loop = asyncio.get_running_loop()

    previous = signal.getsignal(signal.SIGINT)

    def _on_sigint(_signum: int, _frame: FrameType | None) -> None:
        signal.signal(signal.SIGINT, previous)
        loop.call_soon_threadsafe(shutdown.set)

    signal.signal(signal.SIGINT, _on_sigint)
    try:
        plan_ids = read_plan(plan_dir / "plan.jsonl")
        with ProgressStore(plan_dir / "progress.db") as store:
            remaining = len(set(plan_ids) - store.settled_ids())
        advance, finish = _make_progress(len(plan_ids), len(plan_ids) - remaining, enabled=show_progress)
        try:
            async with ProzorroClient(prozorro) as client:
                crawler = TenderCrawler(client, plan_dir, workers=workers, shutdown=shutdown, on_advance=advance)
                return await crawler.run()
        finally:
            finish()
    finally:
        signal.signal(signal.SIGINT, previous)


@pipeline_step("crawl-run")
def _crawl_run(prozorro: ProzorroSettings, plan_dir: Path, workers: int, *, show_progress: bool) -> CrawlResult | None:
    """Запускає цикл подій краулера та перехоплює переривання користувача."""
    try:
        return asyncio.run(_run_crawler(prozorro, plan_dir, workers, show_progress=show_progress))
    except KeyboardInterrupt:
        return None


@pipeline_step("crawl-summarise")
def _crawl_summarise(result: CrawlResult, metrics_path: Path, *, rps: int, workers: int) -> None:
    """Зберігає підсумкові показники збору разом із конфігурацією пропускної здатності."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"rps": rps, "workers": workers, **result.as_metrics()}
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


@app.command()
def run(
    ctx: typer.Context,
    plan: Annotated[Plan, typer.Option("--plan", help="Який план збирати")],
    workers: Annotated[
        int | None, typer.Option("--workers", min=1, help="Кількість воркерів замість PROZORRO_CONCURRENCY")
    ] = None,
    rps: Annotated[int | None, typer.Option("--rps", min=1, help="Ліміт запитів/с замість PROZORRO_RPS з .env")] = None,
) -> None:
    """Виконує збір за планом із відновленням через progress.db."""
    settings: Settings = ctx.obj
    plan_dir = settings.paths.raw_api_dir / plan.value
    worker_count = workers if workers is not None else settings.prozorro.concurrency
    rps_value = rps if rps is not None else settings.prozorro.rps
    # Локальний оверрайд налаштувань уникає перезапису глобального конфігураційного файлу
    prozorro = settings.prozorro.model_copy(update={"concurrency": worker_count, "rps": rps_value})
    metrics_path = settings.paths.reports_dir / "metrics" / f"crawl_{plan.value}.json"
    show_progress = sys.stderr.isatty()

    with catch_varta_error():
        result = _crawl_run(prozorro, plan_dir, worker_count, show_progress=show_progress)
        if result is None:
            typer.echo("Збір перервано, прогрес збережено", err=True)
            return

        _crawl_summarise(result, metrics_path, rps=rps_value, workers=worker_count)

    if result.interrupted:
        completed = result.fetched + result.not_found + result.failed
        typer.echo(f"Збір перервано: {completed}/{result.total} процедур, прогрес збережено", err=True)
        return

    typer.echo(
        f"Збір {plan.value}: {result.fetched} отримано, {result.not_found} відсутні, "
        f"{result.failed} помилок, {result.skipped} пропущено, {result.duration_s:.1f} c"
    )


@app.command()
def status(ctx: typer.Context) -> None:
    """Відображає поточний стан виконання збору для кожного доступного плану."""
    settings: Settings = ctx.obj
    root = settings.paths.raw_api_dir
    plan_dirs = sorted(p for p in root.iterdir() if (p / "progress.db").exists()) if root.exists() else []

    if not plan_dirs:
        typer.echo("немає жодного плану зі станом збору")
        return

    with catch_varta_error():
        for plan_dir in plan_dirs:
            with ProgressStore(plan_dir / "progress.db") as store:
                counts = store.counts()
                settled = store.settled_ids()
                recorded_fp = store.plan_fingerprint()

            plan_path = plan_dir / "plan.jsonl"
            stale = (
                plan_path.exists()
                and recorded_fp is not None
                and recorded_fp != hashlib.sha256(plan_path.read_bytes()).hexdigest()
            )
            queued = len(set(read_plan(plan_path)) - settled) if plan_path.exists() else "?"
            suffix = " (план змінено - лічильники стосуються попередньої вибірки)" if stale else ""
            typer.echo(
                f"{plan_dir.name}: {counts.fetched} отримано, {counts.not_found} відсутні, "
                f"{counts.failed} помилок, {queued} у черзі{suffix}"
            )


async def _run_census(prozorro: ProzorroSettings, census_path: Path, since: date) -> None:
    """Виконує асинхронний обхід стрічки змін Prozorro від зазначеної дати."""
    async with ProzorroClient(prozorro) as client:
        await FeedCensus(client, census_path, since).run()


@pipeline_step("crawl-census")
def _crawl_feed(prozorro: ProzorroSettings, census_path: Path, since: date) -> None:
    """Запускає процес обходу стрічки змін Prozorro."""
    asyncio.run(_run_census(prozorro, census_path, since))


@pipeline_step("census-summarise")
def _write_summary(census_path: Path, frame: Path | None, metrics_path: Path) -> dict[str, Any]:
    """Зводить результати обходу стрічки змін та зберігає їх у JSON-файл метрик."""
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
        Path | None, typer.Option("--frame", help="bronze-Parquet із колонкою id для оцінки недобору переписом")
    ] = None,
) -> None:
    """Виконує суцільний перепис типів процедур procurementMethodType зі стрічки змін Prozorro."""
    settings: Settings = ctx.obj
    census_since = since.date() if since is not None else settings.prozorro.census_since
    census_path = settings.paths.bronze_dir / "census" / "feed_census.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "feed_census.json"

    with catch_varta_error():
        _crawl_feed(settings.prozorro, census_path, census_since)
        result = _write_summary(census_path, frame, metrics_path)

    typer.echo(
        f"Перепис: {result['records']} записів, {result['duration_s']:.1f} c, "
        f"{result['actual_rps']:.1f} rps сирих елементів, розмір сторінки {result['page_size']}"
    )


# Базовий рівень записів стрічки за серпень 2026 року для виявлення аномальних обривів зв'язку
_MONITORING_CENSUS_FLOOR = 82_486
_AUDIT_LABEL_VERSION = "v1"
_AUDIT_TYPE_MAPPING_PATH = Path("config/audit_violation_types_v1.csv")


async def _run_audit_index(prozorro: ProzorroSettings, index_path: Path) -> None:
    """Збирає стрічку моніторингів ДАСУ в індексний файл Parquet."""
    async with ProzorroClient(prozorro, base_url=prozorro.audit_base_url) as client:
        await MonitoringIndex(AuditClient(client), index_path).run()


@pipeline_step("crawl-audit")
def _crawl_audit(prozorro: ProzorroSettings, index_path: Path) -> None:
    """Запускає обхід стрічки моніторингів ДАСУ."""
    asyncio.run(_run_audit_index(prozorro, index_path))


@pipeline_step("audit-coverage")
def _audit_coverage(index_path: Path, frame_path: Path, metrics_path: Path) -> dict[str, Any]:
    """Зіставляє зібрані моніторинги з каркасом даних та фіксує статистику покриття."""
    result = audit_coverage(index_path, frame_path)
    result["suspected_truncation"] = result["monitorings_total"] < _MONITORING_CENSUS_FLOOR
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    return result


@app.command()
def audit(
    ctx: typer.Context,
    frame: Annotated[
        Path | None,
        typer.Option("--frame", help="перепис стрічки Parquet з колонками id, tender_code, procurement_method_type"),
    ] = None,
) -> None:
    """Будує індекс моніторингів ДАСУ й розраховує частку покриття неконкурентного сегмента."""
    settings: Settings = ctx.obj
    index_path = settings.paths.bronze_dir / "audit" / "monitoring_index.parquet"
    frame_path = frame if frame is not None else settings.paths.bronze_dir / "census" / "feed_census.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "audit_coverage.json"

    with catch_varta_error():
        _crawl_audit(settings.prozorro, index_path)
        result = _audit_coverage(index_path, frame_path, metrics_path)

    if result["suspected_truncation"]:
        typer.echo(
            f"УВАГА: зібрано {result['monitorings_total']} < очікуваних >={_MONITORING_CENSUS_FLOOR}, "
            "імовірний обрив; видали *.checkpoint.jsonl і повтори",
            err=True,
        )

    nc = result["noncompetitive"]
    typer.echo(
        f"Моніторинги: {result['monitorings_total']} на {result['procedures_total']} процедур, "
        f"зіставлено {result['matched']}, поза переписом {result['unmatched']}; неконкурентний сегмент "
        f"{nc['total']} (addressed {nc['addressed']}, declined {nc['declined']}, completed {nc['completed']}, "
        f"closed {nc['closed']}, інші {nc['other']}); пар для навчання {result['binary_label_pairs']}"
    )


async def _run_audit_details(
    prozorro: ProzorroSettings, index_path: Path, cohort_path: Path, cache_dir: Path, details_path: Path
) -> dict[str, int]:
    """Вивантажує висновки моніторингу за ідентифікаторами для сегмента A."""
    async with ProzorroClient(prozorro, base_url=prozorro.audit_base_url) as client:
        return await collect_monitoring_conclusions(
            AuditClient(client), index_path, cohort_path, cache_dir, details_path, concurrency=prozorro.concurrency
        )


@pipeline_step("crawl-audit-details")
def _crawl_audit_details(
    prozorro: ProzorroSettings, index_path: Path, cohort_path: Path, cache_dir: Path, details_path: Path
) -> dict[str, int]:
    """Запускає завантаження детальних висновків ДАСУ для процедур сегмента A."""
    return asyncio.run(_run_audit_details(prozorro, index_path, cohort_path, cache_dir, details_path))


@app.command("audit-details")
def audit_details(
    ctx: typer.Context,
    cohort: Annotated[
        Path | None, typer.Option("--cohort", help="accepted silver із id, segment; дефолт data/silver/tenders.parquet")
    ] = None,
) -> None:
    """Вивантажує висновки ДАСУ для сегмента A та генерує версіоновані мітки аудиту."""
    settings: Settings = ctx.obj
    index_path = settings.paths.bronze_dir / "audit" / "monitoring_index.parquet"
    cohort_path = cohort or settings.paths.data_dir / "silver" / "tenders.parquet"
    cache_dir = settings.paths.raw_api_dir.parent / "audit" / "monitorings"
    details_path = settings.paths.bronze_dir / "audit" / f"monitoring_details_{_AUDIT_LABEL_VERSION}.parquet"
    labels_path = settings.paths.data_dir / "silver" / f"audit_labels_{_AUDIT_LABEL_VERSION}.parquet"
    audit_metrics_path = settings.paths.reports_dir / "metrics" / "label_audit.json"
    sensitivity_metrics_path = settings.paths.reports_dir / "metrics" / "label_sensitivity.json"

    require_files(index_path, cohort_path, _AUDIT_TYPE_MAPPING_PATH)
    with catch_varta_error():
        crawl_result = _crawl_audit_details(settings.prozorro, index_path, cohort_path, cache_dir, details_path)
        label_result = build_audit_labels(
            details_path,
            _AUDIT_TYPE_MAPPING_PATH,
            labels_path,
            audit_metrics_path,
            sensitivity_metrics_path,
            cohort_path=cohort_path,
            collection_metrics=crawl_result,
        )

    primary = label_result.sensitivity["policies"]["primary_label"]
    typer.echo(
        f"Висновки ДАСУ: selected {crawl_result['selected']}, fetched {crawl_result['fetched']}, "
        f"cache {crawl_result['cached']}, failed {crawl_result['failed']}; primary labels "
        f"+{primary['positive']}/-{primary['negative']}/?{primary['unknown']} -> {labels_path}"
    )


@pipeline_step("audit-history-plan")
def _plan_audit_history(
    index_path: Path, cohort_path: Path, cache_dir: Path, plan_metrics_path: Path
) -> AuditHistoryPlan:
    """Розраховує локальний обсяг дозбору висновків моніторингів для сегментів A, B та C."""
    plan = plan_audit_history_collection(index_path, cohort_path, cache_dir, segments=AUDIT_HISTORY_SEGMENTS)
    plan_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with plan_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(plan.as_dict(), handle, ensure_ascii=False, indent=2)
    return plan


async def _run_audit_history(
    prozorro: ProzorroSettings, index_path: Path, cohort_path: Path, cache_dir: Path, details_path: Path
) -> dict[str, int]:
    """Вивантажує деталі моніторингів ДАСУ для валідованих процедур сегментів A, B та C."""
    async with ProzorroClient(prozorro, base_url=prozorro.audit_base_url) as client:
        return await collect_monitoring_conclusions(
            AuditClient(client),
            index_path,
            cohort_path,
            cache_dir,
            details_path,
            concurrency=prozorro.concurrency,
            segments=AUDIT_HISTORY_SEGMENTS,
        )


@pipeline_step("crawl-audit-history")
def _crawl_audit_history(
    prozorro: ProzorroSettings, index_path: Path, cohort_path: Path, cache_dir: Path, details_path: Path
) -> dict[str, int]:
    """Запускає асинхронний збір висновків ДАСУ для сегментів A, B та C."""
    return asyncio.run(_run_audit_history(prozorro, index_path, cohort_path, cache_dir, details_path))


@app.command("audit-history")
def audit_history(
    ctx: typer.Context,
    cohort: Annotated[
        Path | None, typer.Option("--cohort", help="accepted silver із id, segment; дефолт data/silver/tenders.parquet")
    ] = None,
) -> None:
    """Дозбирає висновки моніторингів ДАСУ для когорт A, B та C у цільовий Parquet-файл."""
    settings: Settings = ctx.obj
    index_path = settings.paths.bronze_dir / "audit" / "monitoring_index.parquet"
    cohort_path = cohort or settings.paths.data_dir / "silver" / "tenders.parquet"
    cache_dir = settings.paths.raw_api_dir.parent / "audit" / "monitorings"
    details_path = (
        settings.paths.bronze_dir / "audit" / f"monitoring_details_audit_history_{_AUDIT_LABEL_VERSION}.parquet"
    )
    plan_metrics_path = settings.paths.reports_dir / "metrics" / "audit_history_plan.json"

    require_files(index_path, cohort_path)

    with catch_varta_error():
        plan = _plan_audit_history(index_path, cohort_path, cache_dir, plan_metrics_path)

    if plan.status == "collection_not_feasible":
        # Перевищення ліміту є валідним завершенням за критерієм обсягу без помилки виконання
        typer.echo(
            f"Дозбір audit-history неможливий у межах cap: total {plan.total}, cached {plan.cached}, "
            f"to_fetch {plan.to_fetch} > cap {plan.cap} -> {plan_metrics_path}"
        )
        return

    typer.echo(
        f"План audit-history: total {plan.total}, cached {plan.cached}, to_fetch {plan.to_fetch} (cap {plan.cap})"
    )

    with catch_varta_error():
        crawl_result = _crawl_audit_history(settings.prozorro, index_path, cohort_path, cache_dir, details_path)

    typer.echo(
        f"Висновки ДАСУ (сегменти A/B/C): selected {crawl_result['selected']}, fetched {crawl_result['fetched']}, "
        f"cache {crawl_result['cached']}, failed {crawl_result['failed']} -> {details_path}"
    )
