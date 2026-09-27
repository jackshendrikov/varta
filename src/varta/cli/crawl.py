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
from varta.services.prozorro.crawler import CrawlResult, TenderCrawler, read_plan
from varta.services.prozorro.feed_census import FeedCensus, summarise
from varta.services.prozorro.progress import ProgressStore
from varta.services.prozorro.sampling import SamplingPlan, build_verification_plan

app = typer.Typer(no_args_is_help=True, help="Збір даних із Prozorro API")

_FULL_SCOPE_NOTE = (
    "Варіант ADR-019, відхилений тоді через бюджет 16 год (дві ночі без нагляду): усі неконкурентні "
    "процедури вище чинного порогу, без фільтра CPV. Обрано свідомо поза автоматичними воротами - "
    "рішення й фактичний час збору задокументувати окремим записом у docs/journal, коли прогін завершено."
)


class Plan(enum.StrEnum):
    verification = "verification"
    enrichment = "enrichment"
    enrichment_full = "enrichment_full"
    benchmark = "benchmark"


@pipeline_step("plan-verification")
def _plan_verification(
    frame_paths: list[Path], thresholds_path: Path, pipeline: PipelineSettings, plan_path: Path, design_path: Path
) -> SamplingPlan:
    """Виконує крок побудови плану стратифікованої вибірки."""
    return build_verification_plan(frame_paths, thresholds_path, pipeline, plan_path, design_path)


@app.command("plan-verification")
def plan_verification(
    ctx: typer.Context,
    frame_dir: Annotated[
        Path | None, typer.Option("--frame-dir", help="каталог із tenders_*.csv замість data/raw/kaggle")
    ] = None,
) -> None:
    """Будує план стратифікованої вибірки для верифікації каркаса."""
    settings: Settings = ctx.obj
    source_dir = frame_dir if frame_dir is not None else settings.paths.kaggle_dir
    frame_paths = sorted(source_dir.glob("tenders_*.csv"))
    thresholds_path = settings.paths.data_dir / "external" / "thresholds.csv"
    plan_path = settings.paths.raw_api_dir / Plan.verification.value / "plan.jsonl"
    design_path = settings.paths.reports_dir / "tables" / "sampling_design.md"

    if not frame_paths:
        typer.echo(f"Каркас вибірки не знайдено: {source_dir}/tenders_*.csv", err=True)
        raise typer.Exit(1)

    try:
        plan = _plan_verification(frame_paths, thresholds_path, settings.pipeline, plan_path, design_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    typer.echo(
        f"План верифікації: {len(plan.tender_ids)} процедур у {len(plan.strata)} стратах "
        f"із каркаса на {plan.frame_rows}; виключено не в гривні {plan.excluded_non_uah} "
        f"({plan.non_uah_share:.2f} %), з невизначеною вартістю {plan.excluded_invalid_value} "
        f"({plan.invalid_value_share:.2f} %), повторів {plan.excluded_duplicate_id}, "
        f"поза довідником порогів {plan.excluded_unknown_period}; {plan_path}, {design_path}"
    )


def _read_procedures_per_second(metrics_path: Path) -> float:
    """Темп збору ярусу 1 у процедурах/с: `fetched / duration_s`, а не поле `actual_rps`."""
    if not metrics_path.exists():
        raise SchemaError(f"Метрики збору верифікації не знайдено: {metrics_path}")
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaError(f"{metrics_path.name}: не читається як JSON ({exc})") from exc

    fetched = payload.get("fetched") if isinstance(payload, dict) else None
    duration = payload.get("duration_s") if isinstance(payload, dict) else None
    if isinstance(fetched, bool) or not isinstance(fetched, int | float):
        raise SchemaError(f"{metrics_path.name}: немає числового поля 'fetched'")
    if isinstance(duration, bool) or not isinstance(duration, int | float) or duration <= 0:
        raise SchemaError(f"{metrics_path.name}: 'duration_s' має бути додатним числом")
    return float(fetched) / float(duration)


@pipeline_step("plan-enrichment")
def _plan_enrichment(
    silver_path: Path, items_path: Path, actual_rps: float, plan_path: Path
) -> tuple[ScopeReport, int, int]:
    """Виконує крок воріт обсягу: кошик CPV, оцінка часу і план ярусу 2."""
    report = compute_scope(silver_path, items_path, actual_rps)
    planned = build_enrichment_plan(silver_path, report.chosen_cpv5, plan_path)
    return report, int(pl.scan_parquet(silver_path).select(pl.len()).collect().item()), planned


@pipeline_step("plan-enrichment-full")
def _plan_enrichment_full(silver_path: Path, plan_path: Path) -> int:
    """Крок воріт обсягу, варіант "усі": план без фільтра CPV, поза кроками кошика ADR-019."""
    return build_full_enrichment_plan(silver_path, plan_path)


@app.command("plan-enrichment")
def plan_enrichment(
    ctx: typer.Context,
    full: Annotated[
        bool,
        typer.Option(
            "--full",
            help="Без фільтра CPV - усі неконкурентні процедури вище порогу, поза воротами ADR-019 і "
            "NIGHT_BUDGET_HOURS; пише в окремий план `enrichment_full`, не чіпає scope.json",
        ),
    ] = False,
) -> None:
    """Оцінює обсяг ярусу збагачення, фіксує кошик CPV і будує план збору."""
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
        try:
            planned = _plan_enrichment_full(silver_path, plan_path)
        except VartaError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from None

        estimate = ""
        if crawl_metrics_path.exists():
            try:
                actual_rps = _read_procedures_per_second(crawl_metrics_path)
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
            {"note": _FULL_SCOPE_NOTE},
        )
        typer.echo(
            f"Ворота обсягу (усі, поза ADR-019): {planned} процедур у плані{estimate}; {plan_path}, {metrics_path}"
        )
        return

    items_path = settings.paths.bronze_dir / "api" / Plan.verification.value / "items.parquet"
    crawl_metrics_path = settings.paths.reports_dir / "metrics" / f"crawl_{Plan.verification.value}.json"
    metrics_path = settings.paths.reports_dir / "metrics" / "scope.json"
    table_path = settings.paths.reports_dir / "tables" / "enrichment_scope.md"
    plan_path = settings.paths.raw_api_dir / Plan.enrichment.value / "plan.jsonl"

    started = perf_counter()
    try:
        actual_rps = _read_procedures_per_second(crawl_metrics_path)
        report, silver_rows, planned = _plan_enrichment(silver_path, items_path, actual_rps, plan_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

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
    """Кошик CPV зафіксований воротами обсягу (ING-5) - тут лише читається, не перераховується."""
    if not scope_metrics_path.exists():
        raise SchemaError("кошик CPV не визначено - спершу `just scope` (ING-5)")
    try:
        payload = json.loads(scope_metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaError(f"{scope_metrics_path.name}: не читається як JSON ({exc})") from exc

    chosen = payload.get("chosen") if isinstance(payload, dict) else None
    cpv5 = chosen.get("cpv5") if isinstance(chosen, dict) else None
    if not isinstance(cpv5, list) or not all(isinstance(code, str) for code in cpv5):
        raise SchemaError("кошик CPV не визначено - спершу `just scope` (ING-5)")
    return list(cpv5)


@pipeline_step("plan-benchmark")
def _plan_benchmark(silver_path: Path, chosen_cpv5: Sequence[str], plan_path: Path) -> int:
    """Виконує крок побудови плану бенчмарку над уже зафіксованим кошиком CPV."""
    return build_benchmark_plan(silver_path, chosen_cpv5, plan_path)


@app.command("plan-benchmark")
def plan_benchmark(ctx: typer.Context) -> None:
    """Будує план збору конкурентного сегмента C над кошиком CPV, зафіксованим ING-5."""
    settings: Settings = ctx.obj
    silver_path = settings.paths.data_dir / "silver" / "tenders.parquet"
    scope_metrics_path = settings.paths.reports_dir / "metrics" / "scope.json"
    plan_path = settings.paths.raw_api_dir / Plan.benchmark.value / "plan.jsonl"

    try:
        chosen_cpv5 = _read_chosen_cpv5(scope_metrics_path)
        planned = _plan_benchmark(silver_path, chosen_cpv5, plan_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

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
    """Записує метрики, параметри запуску та стан Git."""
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
    """Створює обробники оновлення та завершення індикатора прогресу."""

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
    """Запускає краулер і тимчасово встановлює обробник SIGINT."""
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
    """Виконує крок збору незалежно від подальшого зведення метрик."""
    try:
        return asyncio.run(_run_crawler(prozorro, plan_dir, workers, show_progress=show_progress))
    except KeyboardInterrupt:
        return None


@pipeline_step("crawl-summarise")
def _crawl_summarise(result: CrawlResult, metrics_path: Path, *, rps: int, workers: int) -> None:
    """Записує зведені метрики разом із фактично використаними rps/workers цього прогону.

    Раніше `rps`/`concurrency` ніде не потрапляли в crawl_<plan>.json - оцінки часу заднім числом
    (ADR-019) спирались на конфіг, який на момент прогону вже міг бути іншим.
    """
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
    """Виконує збір за планом із відновленням через `progress.db`."""
    settings: Settings = ctx.obj
    plan_dir = settings.paths.raw_api_dir / plan.value
    worker_count = workers if workers is not None else settings.prozorro.concurrency
    rps_value = rps if rps is not None else settings.prozorro.rps
    # Копія налаштувань лише на цей виклик - калібрування rps/concurrency без правки .env і рестарту
    prozorro = settings.prozorro.model_copy(update={"concurrency": worker_count, "rps": rps_value})
    metrics_path = settings.paths.reports_dir / "metrics" / f"crawl_{plan.value}.json"
    show_progress = sys.stderr.isatty()

    try:
        result = _crawl_run(prozorro, plan_dir, worker_count, show_progress=show_progress)
        if result is None:
            typer.echo("Збір перервано, прогрес збережено", err=True)
            return

        _crawl_summarise(result, metrics_path, rps=rps_value, workers=worker_count)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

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
    """Показує стан збору для кожного наявного плану."""
    settings: Settings = ctx.obj
    root = settings.paths.raw_api_dir
    plan_dirs = sorted(p for p in root.iterdir() if (p / "progress.db").exists()) if root.exists() else []

    if not plan_dirs:
        typer.echo("немає жодного плану зі станом збору")
        return

    try:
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
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None


async def _run_census(prozorro: ProzorroSettings, census_path: Path, since: date) -> None:
    """Виконує асинхронний обхід стрічки змін."""
    async with ProzorroClient(prozorro) as client:
        await FeedCensus(client, census_path, since).run()


@pipeline_step("crawl-census")
def _crawl_feed(prozorro: ProzorroSettings, census_path: Path, since: date) -> None:
    """Виконує крок обходу стрічки змін."""
    asyncio.run(_run_census(prozorro, census_path, since))


@pipeline_step("census-summarise")
def _write_summary(census_path: Path, frame: Path | None, metrics_path: Path) -> dict[str, Any]:
    """Записує підсумок обходу стрічки та повертає його як словник."""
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
    """Виконує повний перепис procurementMethodType зі стрічки змін Prozorro."""
    settings: Settings = ctx.obj
    census_since = since.date() if since is not None else settings.prozorro.census_since
    census_path = settings.paths.bronze_dir / "census" / "feed_census.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "feed_census.json"

    try:
        _crawl_feed(settings.prozorro, census_path, census_since)
        result = _write_summary(census_path, frame, metrics_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    typer.echo(
        f"Перепис: {result['records']} записів, {result['duration_s']:.1f} c, "
        f"{result['actual_rps']:.1f} rps сирих елементів, розмір сторінки {result['page_size']}"
    )


# Перепис стрічки станом на 2026-08; фактичне число лише зростає.
_MONITORING_CENSUS_FLOOR = 82_486
_AUDIT_LABEL_VERSION = "v1"
_AUDIT_TYPE_MAPPING_PATH = Path("config/audit_violation_types_v1.csv")


async def _run_audit_index(prozorro: ProzorroSettings, index_path: Path) -> None:
    """Виконує асинхронний обхід стрічки моніторингів ДАСУ."""
    async with ProzorroClient(prozorro, base_url=prozorro.audit_base_url) as client:
        await MonitoringIndex(AuditClient(client), index_path).run()


@pipeline_step("crawl-audit")
def _crawl_audit(prozorro: ProzorroSettings, index_path: Path) -> None:
    """Виконує крок обходу стрічки моніторингів ДАСУ."""
    asyncio.run(_run_audit_index(prozorro, index_path))


@pipeline_step("audit-coverage")
def _audit_coverage(index_path: Path, frame_path: Path, metrics_path: Path) -> dict[str, Any]:
    """Зводить покриття моніторингами проти каркаса й пише артефакт метрик."""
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
    """Будує індекс моніторингів ДАСУ і зводить покриття неконкурентного сегмента (ворота ING-7)."""
    settings: Settings = ctx.obj
    index_path = settings.paths.bronze_dir / "audit" / "monitoring_index.parquet"
    frame_path = frame if frame is not None else settings.paths.bronze_dir / "census" / "feed_census.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "audit_coverage.json"

    try:
        _crawl_audit(settings.prozorro, index_path)
        result = _audit_coverage(index_path, frame_path, metrics_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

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
    """Збирає conclusions за monitoring ID, відібраними з accepted segment A."""
    async with ProzorroClient(prozorro, base_url=prozorro.audit_base_url) as client:
        return await collect_monitoring_conclusions(
            AuditClient(client), index_path, cohort_path, cache_dir, details_path, concurrency=prozorro.concurrency
        )


@pipeline_step("crawl-audit-details")
def _crawl_audit_details(
    prozorro: ProzorroSettings, index_path: Path, cohort_path: Path, cache_dir: Path, details_path: Path
) -> dict[str, int]:
    return asyncio.run(_run_audit_details(prozorro, index_path, cohort_path, cache_dir, details_path))


@app.command("audit-details")
def audit_details(
    ctx: typer.Context,
    cohort: Annotated[
        Path | None, typer.Option("--cohort", help="accepted silver із id, segment; дефолт data/silver/tenders.parquet")
    ] = None,
) -> None:
    """Адресно збирає conclusions ДАСУ для segment A і будує versioned target Parquet."""
    settings: Settings = ctx.obj
    index_path = settings.paths.bronze_dir / "audit" / "monitoring_index.parquet"
    cohort_path = cohort or settings.paths.data_dir / "silver" / "tenders.parquet"
    cache_dir = settings.paths.raw_api_dir.parent / "audit" / "monitorings"
    details_path = settings.paths.bronze_dir / "audit" / f"monitoring_details_{_AUDIT_LABEL_VERSION}.parquet"
    labels_path = settings.paths.data_dir / "silver" / f"audit_labels_{_AUDIT_LABEL_VERSION}.parquet"
    audit_metrics_path = settings.paths.reports_dir / "metrics" / "label_audit.json"
    sensitivity_metrics_path = settings.paths.reports_dir / "metrics" / "label_sensitivity.json"

    missing = [path for path in (index_path, cohort_path, _AUDIT_TYPE_MAPPING_PATH) if not path.exists()]
    if missing:
        typer.echo("Не знайдено вхідних файлів: " + ", ".join(str(path) for path in missing), err=True)
        raise typer.Exit(1)
    try:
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
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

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
    """Рахує без мережі обсяг дозбору audit-history conclusions для сегментів A/B/C і пише артефакт метрик."""
    plan = plan_audit_history_collection(index_path, cohort_path, cache_dir, segments=AUDIT_HISTORY_SEGMENTS)
    plan_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with plan_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(plan.as_dict(), handle, ensure_ascii=False, indent=2)
    return plan


async def _run_audit_history(
    prozorro: ProzorroSettings, index_path: Path, cohort_path: Path, cache_dir: Path, details_path: Path
) -> dict[str, int]:
    """Збирає conclusions за monitoring ID, відібраними з accepted сегментів A/B/C."""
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
    return asyncio.run(_run_audit_history(prozorro, index_path, cohort_path, cache_dir, details_path))


@app.command("audit-history")
def audit_history(
    ctx: typer.Context,
    cohort: Annotated[
        Path | None, typer.Option("--cohort", help="accepted silver із id, segment; дефолт data/silver/tenders.parquet")
    ] = None,
) -> None:
    """Адресно дозбирає conclusions ДАСУ для сегментів A/B/C в окремий versioned Parquet.

    Не чіпає наявні `monitoring_details_v1.parquet`/`audit_labels_v1.parquet` (segment A)
    і не будує самі audit-history ознаки - лише сирі conclusions для окремого білдера.
    """
    settings: Settings = ctx.obj
    index_path = settings.paths.bronze_dir / "audit" / "monitoring_index.parquet"
    cohort_path = cohort or settings.paths.data_dir / "silver" / "tenders.parquet"
    cache_dir = settings.paths.raw_api_dir.parent / "audit" / "monitorings"
    details_path = (
        settings.paths.bronze_dir / "audit" / f"monitoring_details_audit_history_{_AUDIT_LABEL_VERSION}.parquet"
    )
    plan_metrics_path = settings.paths.reports_dir / "metrics" / "audit_history_plan.json"

    missing = [path for path in (index_path, cohort_path) if not path.exists()]
    if missing:
        typer.echo("Не знайдено вхідних файлів: " + ", ".join(str(path) for path in missing), err=True)
        raise typer.Exit(1)

    try:
        plan = _plan_audit_history(index_path, cohort_path, cache_dir, plan_metrics_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    if plan.status == "collection_not_feasible":
        # Перевищення hard cap - очікуваний результат воріт обсягу, а не помилка команди: без запитів, exit 0.
        typer.echo(
            f"Дозбір audit-history неможливий у межах cap: total {plan.total}, cached {plan.cached}, "
            f"to_fetch {plan.to_fetch} > cap {plan.cap} -> {plan_metrics_path}"
        )
        return

    typer.echo(
        f"План audit-history: total {plan.total}, cached {plan.cached}, to_fetch {plan.to_fetch} (cap {plan.cap})"
    )

    try:
        crawl_result = _crawl_audit_history(settings.prozorro, index_path, cohort_path, cache_dir, details_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    typer.echo(
        f"Висновки ДАСУ (сегменти A/B/C): selected {crawl_result['selected']}, fetched {crawl_result['fetched']}, "
        f"cache {crawl_result['cached']}, failed {crawl_result['failed']} -> {details_path}"
    )
