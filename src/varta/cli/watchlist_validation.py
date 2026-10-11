import json
import time
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import polars as pl
import typer

from varta.cli._common import catch_varta_error, require_files
from varta.core.diagnostics import MemorySampler
from varta.core.exceptions import ManualReviewError, SchemaError
from varta.core.pipeline import git_state, pipeline_step
from varta.domain.thresholds import ThresholdResolver
from varta.repository.models import WATCHLIST_PER_BUYER
from varta.services.analysis.indicator_watchlist_validation import (
    candidate_filter,
    collect_candidates,
    comparison_metrics,
    coverage_metrics,
    labelled_support_cohort,
    monitoring_coverage,
    read_monitoring_labels,
    relevant_rows,
    verify_candidate_totals,
    verify_validation_inputs,
)
from varta.services.analysis.injection import _injection_window
from varta.services.analysis.scoring import _file_sha256
from varta.services.analysis.support_scorer import load_support_artifact
from varta.services.analysis.watchlist_injection import compute_watchlist_injection
from varta.services.analysis.watchlist_manual_review import export_watchlist_review, review_key_hash, review_metrics
from varta.services.etl._watchlist_sources import read_overlay
from varta.services.etl.external import load_edrpou_placeholders, load_threshold_rows
from varta.services.etl.watchlist import verify_watchlist_bundle

app = typer.Typer(no_args_is_help=True, help="Валідація черги за предметними індикаторами")

_REVIEW_SCHEMA = {"review_id": pl.Int64, "tender_id": pl.String, "verdict": pl.String}
_KEY_SCHEMA = {"tender_id": pl.String, "buyer_id": pl.String}
_DELTA_FILE = "score_refresh_fact_tender.parquet"


class ValidationScope(StrEnum):
    """Відрізняє розробницьку вибірку від повного дослідницького прогону."""

    SAMPLE = "sample"
    FULL = "full"


def default_outputs(reports_dir: Path, data_dir: Path, scope: ValidationScope) -> tuple[Path, Path, Path]:
    """Розводить шляхи вибірки розробки й повного прогону, щоб sample не зайняв місце фінального звіту."""
    if scope is ValidationScope.SAMPLE:
        return (
            reports_dir / "metrics" / "indicator_watchlist_validation_sample.json",
            reports_dir / "tables" / "watchlist_manual_review_sample.csv",
            reports_dir / "tables" / "watchlist_manual_review_sample_key.csv",
        )
    # Шаблон заповнює автор, тож він лежить поряд із шаблоном першої ручної перевірки, а не серед згенерованого.
    return (
        reports_dir / "metrics" / "indicator_watchlist_validation.json",
        data_dir / "external" / "watchlist_manual_review.csv",
        reports_dir / "tables" / "watchlist_manual_review_key.csv",
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Атомарно записує метрики з детермінованим порядком ключів."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _guard_filled_template(blind: Path) -> None:
    """Не дає перезаписати шаблон, у якому автор уже почав розмітку."""
    if not blind.exists():
        return
    author_fields = ("verdict", "reviewer", "reviewed_at", "note")
    existing = pl.read_csv(blind, schema_overrides=dict.fromkeys(author_fields, pl.String))
    expressions = [pl.col(name).str.strip_chars() != "" for name in author_fields if name in existing.columns]
    if expressions and existing.filter(pl.any_horizontal(expressions)).height:
        raise ManualReviewError("watchlist review: заповнений шаблон не можна перезаписати")


@pipeline_step("indicator_watchlist_validation")
def _validate(
    fact: Path,
    context: Path,
    monitorings: Path,
    model: Path,
    thresholds: Path,
    mapping: Path,
    placeholders: Path,
    splitting_sql: Path,
    scope: ValidationScope,
    seed: int,
    bootstrap_repeats: int,
    cases: int,
    blind: Path,
    key: Path,
    review_context: Path | None = None,
    score_refresh_manifest: Path | None = None,
) -> dict[str, Any]:
    """Збирає метрики незалежних контурів і шаблон ручної перевірки над тим самим обсягом, що й вітрина."""
    bundle = verify_watchlist_bundle(context.parent)
    overlay = read_overlay(score_refresh_manifest, bundle.base_dataset_id)
    inputs = {
        "fact": fact,
        "context": context,
        "monitorings": monitorings,
        "model": model,
        "thresholds": thresholds,
        "mapping": mapping,
        "placeholders": placeholders,
        "splitting_sql": splitting_sql,
        **({"review_context": review_context} if review_context is not None else {}),
        **({"score_refresh_manifest": score_refresh_manifest} if score_refresh_manifest is not None else {}),
    }
    hashes = {name: _file_sha256(path) for name, path in inputs.items()}
    verify_validation_inputs(bundle, fact_sha256=hashes["fact"], model_sha256=hashes["model"], overlay=overlay)
    if hashes["context"] != bundle.files["tender_indicator_context"].sha256:
        raise SchemaError("watchlist validation: контекст не відповідає маніфесту вітрини")
    if hashes["thresholds"] != bundle.thresholds_sha256:
        raise SchemaError("watchlist validation: довідник порогів не відповідає маніфесту вітрини")
    artifact = load_support_artifact(model)
    support = artifact.support
    if support is None:
        raise SchemaError("watchlist validation: модель не містить меж підтримки")
    start = bundle.mandatory_start
    bounds = {"support_min_kop": support.min_value_kop, "support_max_kop": support.max_value_kop}
    labels = read_monitoring_labels(monitorings, mapping)
    rows = relevant_rows(
        fact,
        context,
        labels,
        mandatory_start=start,
        score_delta=overlay.directory / _DELTA_FILE if overlay else None,
        public_context=review_context,
        support_min_kop=support.min_value_kop,
        support_max_kop=support.max_value_kop,
    ).lazy()
    candidates = collect_candidates(rows, mandatory_start=start, **bounds)
    coverage = coverage_metrics(candidates, **bounds)
    verify_candidate_totals(bundle, coverage)
    export = export_watchlist_review(rows.filter(candidate_filter(start)), seed=seed, per_buyer=WATCHLIST_PER_BUYER)
    if key.exists():
        existing_key = pl.read_csv(key, schema_overrides=_KEY_SCHEMA)
        if review_key_hash(existing_key) != review_key_hash(export.key_frame):
            raise ManualReviewError("watchlist review: шлях ключа вже належить іншій вибірці")
    support_rows, support_labelled = labelled_support_cohort(rows, labels, mandatory_start=start, **bounds)
    comparisons: dict[str, Any] = {}
    for name, size, observed in (
        ("queue_candidates", candidates.height, candidates.join(labels, on="tender_id", how="inner")),
        ("model_support", support_rows, support_labelled),
    ):
        comparisons[name] = {
            "cohort_rows": size,
            "with_monitoring": observed.height,
            "without_monitoring": size - observed.height,
            "dasu": comparison_metrics(observed, "primary_label", seed=seed, repeats=bootstrap_repeats),
            "competition_core": comparison_metrics(observed, "competition_core", seed=seed, repeats=bootstrap_repeats),
        }
    first, last = candidates.select(pl.col("regime_date").min(), pl.col("regime_date").max().alias("last")).row(0)
    injections: dict[str, Any] = {"status": "empty_candidate_cohort"}
    if isinstance(first, date) and isinstance(last, date):
        resolver = ThresholdResolver(load_threshold_rows(thresholds))
        injections = compute_watchlist_injection(
            resolver,
            splitting_sql,
            load_edrpou_placeholders(placeholders),
            window=_injection_window(resolver, first, last),
            mandatory_start=start,
            support_min_kop=support.min_value_kop,
            support_max_kop=support.max_value_kop,
            cases=cases,
        )
    blind.parent.mkdir(parents=True, exist_ok=True)
    key.parent.mkdir(parents=True, exist_ok=True)
    export.blind_frame.write_csv(blind)
    export.key_frame.write_csv(key)
    groups = {group: export.key_frame.filter(pl.col("group") == group).height for group in ("I-1", "control")}
    return {
        "scope": scope.value,
        "research_results_ready": scope is ValidationScope.FULL,
        "input_rows": bundle.base_rows["fact_tender"],
        "output_rows": coverage["candidates"]["n"],
        "provenance": {name: {"path": str(path), "sha256": hashes[name]} for name, path in inputs.items()},
        "model_id": artifact.scorer.model_id,
        "bundle": {
            "watchlist_id": bundle.watchlist_id,
            "base_dataset_id": bundle.base_dataset_id,
            "score_refresh_id": bundle.score_refresh_id,
            "rules_version": bundle.rules.version,
            "mandatory_start": start.isoformat(),
        },
        "coverage": coverage,
        "injections": injections,
        "label_comparisons": comparisons,
        "monitoring_coverage": monitoring_coverage(monitorings, labels, rows),
        "manual_review": {
            "status": "pending_author_review",
            "blind_csv": str(blind),
            "key_csv": str(key),
            "key_sha256": review_key_hash(export.key_frame),
            "requested_per_group": export.requested_per_group,
            "per_buyer_limit": WATCHLIST_PER_BUYER,
            "selected": export.blind_frame.height,
            "groups": groups,
            "pool": {
                "information_complete_candidates": export.pool_rows,
                "i1_rows": export.i1_rows,
                "i1_eligible": export.i1_eligible_rows,
            },
            "complete_template": export.complete,
            "selection": (
                "I-1: перші процедури рівня I-1 з повним контекстом у типовому порядку черги "
                "(fired_count спадає, regime_date спадає, tender_id) з лімітом процедур замовника; "
                "control: псевдовипадкові за sha256(seed, tender_id) процедури з того самого пулу кандидатів "
                "з повним контекстом, без перетину з I-1."
            ),
            "protocol": (
                "Відкрити процедуру за source_url; вердикт risk_confirmed, risk_not_confirmed або insufficient_info "
                "з обґрунтуванням у note; ключ не відкривати, результати рахуються лише після розмітки всіх рядків."
            ),
        },
        "limitations": [
            "Мітки ДАСУ вибіркові; частки серед мічених не є ймовірностями порушення всієї сукупності.",
            "Невідомі стани правил виключено з групи відомого неспрацювання.",
            "Процедура без коду замовника в кластерному бутстрепі є окремим кластером (missing_buyer_rows).",
            "Синтетична повнота описує фіксований дизайн ін'єкцій; вона не є емпіричною повнотою реальних схем.",
            "Датасет містить лише завершені процедури; скасовані й такі, що не відбулися, не спостерігаються.",
            "Ручна перевірка обмежена процедурами з повним контекстом; межі сценарні, не довірчі інтервали.",
            *(
                ["Вибірка розробки не є випадковою дослідницькою вибіркою; повний прогін виконує автор."]
                if scope is ValidationScope.SAMPLE
                else []
            ),
        ],
    }


@app.command("validate")
def validate(
    ctx: typer.Context,
    fact: Annotated[Path, typer.Option("--fact")],
    context: Annotated[Path, typer.Option("--context", help="tender_indicator_context.parquet зібраної вітрини")],
    monitorings: Annotated[Path, typer.Option("--monitorings")],
    scope: Annotated[ValidationScope, typer.Option("--scope")],
    report: Annotated[Path | None, typer.Option("--report")] = None,
    blind: Annotated[Path | None, typer.Option("--blind")] = None,
    key: Annotated[Path | None, typer.Option("--key")] = None,
    model: Annotated[Path, typer.Option("--model")] = Path("models/scorer_additive_context_support_v2.json"),
    thresholds: Annotated[Path, typer.Option("--thresholds")] = Path("data/external/thresholds.csv"),
    mapping: Annotated[Path, typer.Option("--mapping")] = Path("config/audit_violation_types_v2.csv"),
    placeholders: Annotated[Path, typer.Option("--placeholders")] = Path("data/external/edrpou_placeholders.csv"),
    splitting_sql: Annotated[Path, typer.Option("--splitting-sql")] = Path("sql/indicators_splitting.sql"),
    seed: Annotated[int, typer.Option("--seed")] = 42,
    bootstrap_repeats: Annotated[int, typer.Option("--bootstrap-repeats", min=1)] = 2000,
    cases: Annotated[int, typer.Option("--cases", min=1)] = 200,
    review_context: Annotated[Path | None, typer.Option("--review-context")] = None,
    score_refresh_manifest: Annotated[
        Path | None, typer.Option("--score-refresh-manifest", help="та сама дельта балів, з якою зібрано вітрину")
    ] = None,
) -> None:
    """Перевіряє покриття, синтетичні ін'єкції та мічені процедури черги."""
    paths = getattr(ctx.obj, "paths", None)
    defaults = default_outputs(
        paths.reports_dir if paths is not None else Path("reports"),
        paths.data_dir if paths is not None else Path("data"),
        scope,
    )
    report_path, blind_path, key_path = (
        chosen or default for chosen, default in zip((report, blind, key), defaults, strict=True)
    )
    optional = tuple(path for path in (review_context, score_refresh_manifest) if path is not None)
    require_files(fact, context, monitorings, model, thresholds, mapping, placeholders, splitting_sql, *optional)
    started = time.perf_counter()
    memory = MemorySampler("watchlist-validation-memory")
    memory.start()
    try:
        with catch_varta_error():
            if scope is ValidationScope.SAMPLE and report_path.name == "indicator_watchlist_validation.json":
                raise SchemaError("watchlist validation: sample потребує окремої назви звіту")
            _guard_filled_template(blind_path)
            body = _validate(
                fact,
                context,
                monitorings,
                model,
                thresholds,
                mapping,
                placeholders,
                splitting_sql,
                scope,
                seed,
                bootstrap_repeats,
                cases,
                blind_path,
                key_path,
                review_context,
                score_refresh_manifest,
            )
    finally:
        memory.stop()
    sha, dirty, source = git_state()
    _write_json(
        report_path,
        {
            "step": "indicator_watchlist_validation",
            "git_sha": sha,
            "git_dirty": dirty,
            "source_sha256": source,
            "generated_at": datetime.now(UTC).isoformat(),
            "duration_s": time.perf_counter() - started,
            "peak_memory_bytes": memory.peak,
            "params": {"scope": scope.value, "seed": seed, "bootstrap_repeats": bootstrap_repeats, "cases": cases},
            **body,
        },
    )
    typer.echo(f"Watchlist validation [{scope.value}]: {body['output_rows']} кандидатів; метрики {report_path}")


@app.command("review-results")
def review_results(
    review: Annotated[Path, typer.Option("--review")],
    key: Annotated[Path, typer.Option("--key")],
    report: Annotated[Path, typer.Option("--report")] = Path("reports/metrics/indicator_watchlist_validation.json"),
) -> None:
    """Дописує авторські вердикти до метрик, перевіряючи незмінність сліпого ключа."""
    require_files(review, key, report)
    with catch_varta_error():
        payload = json.loads(report.read_text(encoding="utf-8"))
        key_frame = pl.read_csv(key, schema_overrides=_KEY_SCHEMA)
        if payload.get("manual_review", {}).get("key_sha256") != review_key_hash(key_frame):
            raise ManualReviewError("watchlist review: ключ не відповідає шаблону у звіті")
        result = review_metrics(pl.read_csv(review, schema_overrides=_REVIEW_SCHEMA), key_frame)
        payload["manual_review"]["results"] = result
        payload["manual_review"]["status"] = result["status"]
        payload["manual_review"]["review_sha256"] = _file_sha256(review)
        payload["manual_review"]["updated_at"] = datetime.now(UTC).isoformat()
        _write_json(report, payload)
    typer.echo(f"Watchlist review: результати записано у {report}")
