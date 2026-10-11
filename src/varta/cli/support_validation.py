import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from varta.cli._common import catch_varta_error, require_files
from varta.core.diagnostics import MemorySampler
from varta.core.exceptions import SchemaError
from varta.core.pipeline import git_state, pipeline_step
from varta.services.analysis.support_validation import SupportValidationInputs, compute_support_validation

app = typer.Typer(no_args_is_help=True, help="Незалежна перевірка замороженої моделі області підтримки")


@pipeline_step("validate_support")
def _validate_support(
    inputs: SupportValidationInputs,
    scope: str,
    random_state: int,
    bootstrap_repeats: int,
    cases: int,
    carrier_rows: int,
    memory_limit_mb: int,
) -> dict[str, object]:
    """Запускає метрики перевірки на заданому продуктовому наборі без зміни скорера."""
    return compute_support_validation(
        inputs,
        scope=scope,
        random_state=random_state,
        bootstrap_repeats=bootstrap_repeats,
        cases=cases,
        carrier_rows=carrier_rows,
        memory_limit_mb=memory_limit_mb,
    )


@app.command("validate-support")
def validate_support(
    facts: Annotated[Path, typer.Option("--facts")],
    features: Annotated[Path, typer.Option("--features")],
    monitorings: Annotated[Path, typer.Option("--monitorings")],
    artifact: Annotated[Path, typer.Option("--artifact")] = Path("models/scorer_additive_context_support_v2.json"),
    thresholds: Annotated[Path, typer.Option("--thresholds")] = Path("data/external/thresholds.csv"),
    violation_mapping: Annotated[Path, typer.Option("--violation-mapping")] = Path(
        "config/audit_violation_types_v2.csv"
    ),
    output: Annotated[Path, typer.Option("--output")] = Path("reports/metrics/support_validation.json"),
    scope: Annotated[str, typer.Option("--scope", help="population або sample")] = "population",
    random_state: Annotated[int, typer.Option("--random-state")] = 42,
    bootstrap_repeats: Annotated[int, typer.Option("--bootstrap-repeats", min=1)] = 2000,
    cases: Annotated[int, typer.Option("--cases", min=1)] = 200,
    carrier_rows: Annotated[int, typer.Option("--carrier-rows", min=1)] = 50000,
    memory_limit_mb: Annotated[int, typer.Option("--memory-limit-mb", min=128)] = 1024,
) -> None:
    """Записує валідність, реакцію ін'єкцій, рангову узгодженість і причини відсутності бала."""
    inputs = SupportValidationInputs(facts, features, monitorings, artifact, thresholds, violation_mapping)
    require_files(facts, features, monitorings, artifact, thresholds, violation_mapping)
    with catch_varta_error():
        if scope not in {"population", "sample"}:
            raise SchemaError("support validation: scope має бути population або sample")
        if scope == "sample" and output.name == "support_validation.json":
            raise SchemaError("support validation: sample потребує окремої назви звіту")
        started = time.perf_counter()
        sampler = MemorySampler("support-validation-mem-sampler")
        sampler.start()
        try:
            payload = _validate_support(
                inputs, scope, random_state, bootstrap_repeats, cases, carrier_rows, memory_limit_mb
            )
        finally:
            sampler.stop()
        git_sha, git_dirty, source_sha256 = git_state()
        payload.update(
            {
                "step": "validate_support",
                "generated_at": datetime.now(UTC).isoformat(),
                "git_sha": git_sha,
                "git_dirty": git_dirty,
                "source_sha256": source_sha256,
                "duration_s": time.perf_counter() - started,
                "peak_memory_bytes": sampler.peak,
            }
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
    typer.echo(f"Перевірено {payload['output_rows']} оцінених процедур після навчального вікна; звіт {output}")
