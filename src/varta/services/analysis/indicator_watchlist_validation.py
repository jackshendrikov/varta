import json
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis.audit_labels import (
    _resolve_tender,
    build_competition_labels,
    load_competition_violation_types,
    load_violation_type_mapping,
)
from varta.services.analysis.verification import wilson_interval
from varta.services.etl._watchlist_models import WatchlistManifest
from varta.services.etl._watchlist_sources import WatchlistOverlay

RULE_COLUMNS: Final = tuple(f"i{index}_state" for index in range(1, 5))
_STATES: Final = ("fired", "not_fired", "unknown")
_LEVELS: Final = (1, 2, 3)
_CANDIDATE_COLUMNS: Final = ("tender_id", "buyer_id", "regime_date", "level", "fired_count", *RULE_COLUMNS)
_FILTER_COLUMNS: Final = (
    "segment",
    "disclosure",
    "currency",
    "regime_date",
    "score_final",
    "score_unavailable_reason",
    "tender_value",
)
# Публічний контекст процедури потрібен лише сліпому шаблону; відсутні колонки не додаються.
_CONTEXT_COLUMNS: Final = (
    "tender_code",
    "published_date",
    "procurement_method_type",
    "category",
    "cpv2",
    "cpv5",
    "region",
    "award_value",
    "cause_title",
)


def proportion(successes: int, total: int) -> dict[str, Any]:
    """Повертає частку з інтервалом Вілсона; порожній знаменник лишається невідомим."""
    interval = wilson_interval(successes, total) if total else None
    return {
        "n": successes,
        "denominator": total,
        "point": successes / total if total else None,
        "ci95": list(interval) if interval else None,
    }


def amount_kop() -> pl.Expr:
    """Переводить опубліковану очікувану вартість у цілі копійки без проміжного float."""
    return (pl.col("tender_value") * 100).cast(pl.Int64)


def _regime_filter(mandatory_start: date) -> pl.Expr:
    """Спільна частина обох обсягів, що не залежить від бала й тому опускається до читання файлу."""
    return (
        (pl.col("segment") == "A")
        & (pl.col("disclosure") == "mandatory")
        & (pl.col("currency") == "UAH")
        & (pl.col("regime_date") >= mandatory_start)
    )


def candidate_filter(mandatory_start: date) -> pl.Expr:
    """Відбирає обсяг черги за підготовленими атрибутами процедури."""
    return (
        _regime_filter(mandatory_start)
        & pl.col("score_final").is_null()
        & (pl.col("score_unavailable_reason") == "outside_model_support")
    )


def support_filter(mandatory_start: date, support_min_kop: int, support_max_kop: int) -> pl.Expr:
    """Відбирає область підтримки моделі за її межами суми в тому самому режимі розкриття, що й черга."""
    return _regime_filter(mandatory_start) & amount_kop().is_between(support_min_kop, support_max_kop, closed="both")


def overlay_scores(facts: pl.LazyFrame, delta: Path, keys: pl.LazyFrame | None = None) -> pl.LazyFrame:
    """Заміщає бал і причину його відсутності значеннями застосованої дельти, зокрема явним NULL."""
    changes = pl.scan_parquet(delta).select("tender_id", "score_final", "score_unavailable_reason")
    if keys is not None:
        changes = changes.join(keys, on="tender_id", how="semi")
    changes = changes.select(
        "tender_id",
        pl.col("score_final").alias("_delta_score"),
        pl.col("score_unavailable_reason").alias("_delta_reason"),
        pl.lit(True).alias("_in_delta"),
    )
    repeated = changes.group_by("tender_id").len().filter(pl.col("len") > 1).select(pl.len()).collect().item()
    if repeated:
        raise SchemaError("watchlist validation: дельта балів містить повторний ідентифікатор процедури")
    order = facts.collect_schema().names()
    in_delta = pl.col("_in_delta").fill_null(False)
    return (
        facts.join(changes, on="tender_id", how="left")
        .with_columns(
            pl.when(in_delta).then(pl.col("_delta_score")).otherwise(pl.col("score_final")).alias("score_final"),
            pl.when(in_delta)
            .then(pl.col("_delta_reason"))
            .otherwise(pl.col("score_unavailable_reason"))
            .alias("score_unavailable_reason"),
        )
        .select(order)
    )


def _require_decimal_amount(frame: pl.LazyFrame) -> None:
    """Відхиляє джерело, де очікувана вартість уже пройшла через float."""
    if not isinstance(frame.collect_schema().get("tender_value"), pl.Decimal):
        raise SchemaError("watchlist validation: tender_value має бути Decimal; float для грошей недопустимий")


def relevant_rows(
    fact: Path,
    context: Path,
    labels: pl.DataFrame,
    *,
    mandatory_start: date,
    support_min_kop: int,
    support_max_kop: int,
    score_delta: Path | None = None,
    public_context: Path | None = None,
) -> pl.DataFrame:
    """Матеріалізує лише кандидатів, область підтримки й мічені процедури; повні джерела лише читаються потоком."""
    facts = pl.scan_parquet(fact)
    _require_decimal_amount(facts)
    names = facts.collect_schema().names()
    labelled = pl.col("tender_id").is_in(labels["tender_id"].implode())
    columns = [
        name for name in dict.fromkeys(("tender_id", "buyer_id", *_FILTER_COLUMNS, *_CONTEXT_COLUMNS)) if name in names
    ]
    # Умова без бала звужує ключі до з'єднань, тож дельта й стани правил не хешуються повністю.
    narrowed = (
        facts.filter((_regime_filter(mandatory_start) | labelled).fill_null(False))
        .select(columns)
        .collect(engine="streaming")
    )
    keys = narrowed.lazy().select("tender_id")
    frame = narrowed.lazy()
    if score_delta is not None:
        frame = overlay_scores(frame, score_delta, keys)
    if public_context is not None:
        extra = pl.scan_parquet(public_context)
        added = [name for name in extra.collect_schema().names() if name not in frame.collect_schema().names()]
        frame = frame.join(
            extra.select("tender_id", *added).join(keys, on="tender_id", how="semi"),
            on="tender_id",
            how="left",
            validate="1:1",
        )
    states = (
        pl.scan_parquet(context)
        .select("tender_id", "level", "fired_count", *RULE_COLUMNS)
        .join(keys, on="tender_id", how="semi")
    )
    keep = candidate_filter(mandatory_start) | support_filter(mandatory_start, support_min_kop, support_max_kop)
    return (
        frame.join(states, on="tender_id", how="left", validate="1:1")
        .filter((keep | labelled).fill_null(False))
        .collect(engine="streaming")
    )


def collect_candidates(
    population: pl.LazyFrame, *, mandatory_start: date, support_min_kop: int, support_max_kop: int
) -> pl.DataFrame:
    """Матеріалізує вузький кадр кандидатів один раз і перевіряє його узгодженість зі станами й межами моделі."""
    _require_decimal_amount(population)
    frame = (
        population.filter(candidate_filter(mandatory_start))
        .select(*_CANDIDATE_COLUMNS, amount_kop().alias("amount_kop"))
        .collect(engine="streaming")
    )
    invalid = frame.filter(pl.any_horizontal(*(~pl.col(name).is_in(_STATES).fill_null(False) for name in RULE_COLUMNS)))
    if invalid.height:
        raise SchemaError("watchlist validation: кандидат без підготовленого стану правила")
    # Кандидат усередині меж означає іншу модель або застарілий бал, тобто інший обсяг черги.
    inside = frame.filter(pl.col("amount_kop").is_between(support_min_kop, support_max_kop, closed="both"))
    if inside.height:
        raise SchemaError(
            f"watchlist validation: {inside.height} кандидатів усередині меж підтримки моделі; бал не відповідає моделі"
        )
    return frame


def labelled_support_cohort(
    population: pl.LazyFrame, labels: pl.DataFrame, *, mandatory_start: date, support_min_kop: int, support_max_kop: int
) -> tuple[int, pl.DataFrame]:
    """Повертає розмір області підтримки й лише її мічені процедури зі станами правил."""
    cohort = population.filter(support_filter(mandatory_start, support_min_kop, support_max_kop)).select(
        _CANDIDATE_COLUMNS
    )
    size = int(cohort.select(pl.len()).collect(engine="streaming").item())
    return size, cohort.join(labels.lazy(), on="tender_id", how="inner").collect(engine="streaming")


def monitoring_coverage(monitorings: Path, labels: pl.DataFrame, population: pl.LazyFrame) -> dict[str, int]:
    """Описує, скільки моніторингів і розв'язаних міток узагалі доступні наданій сукупності."""
    present = population.select("tender_id").join(labels.lazy().select("tender_id"), on="tender_id", how="semi")
    return {
        "monitoring_rows": int(pl.scan_parquet(monitorings).select(pl.len()).collect().item()),
        "procedures": labels.height,
        "in_population": int(present.select(pl.len()).collect(engine="streaming").item()),
        "primary_label_known": int(labels["primary_label"].is_not_null().sum()),
        "competition_core_known": int(labels["competition_core"].is_not_null().sum()),
    }


def coverage_metrics(candidates: pl.DataFrame, *, support_min_kop: int, support_max_kop: int) -> dict[str, Any]:
    """Обчислює покриття обсягу черги та смуги під областю підтримки за кількістю й сумою."""
    below = candidates.filter(pl.col("amount_kop") < support_min_kop)
    above = candidates.filter(pl.col("amount_kop") > support_max_kop)
    return {
        "definition": {
            "candidates": "segment A, disclosure mandatory, UAH, regime_date >= mandatory_start, "
            "score_final IS NULL, score_unavailable_reason = outside_model_support",
            "below_model_support": f"candidates with tender_value_kop < {support_min_kop}",
            "above_model_support": f"candidates with tender_value_kop > {support_max_kop}",
            "rules_in_queue": "denominator - candidates with any level I-1..I-3",
        },
        "candidates": _scope_block(candidates),
        "below_model_support": _scope_block(below),
        "above_model_support": _coverage_cell(above),
        "interpretation": "Частки описують наданий обсяг; вибірка не є оцінкою всієї сукупності без дизайну відбору.",
    }


def _scope_block(frame: pl.DataFrame) -> dict[str, Any]:
    """Збирає покриття, частки рівнів і правил до та після фільтра за рівнем для однієї підсукупності."""
    count = frame.height
    queue = frame.filter(pl.col("level").is_not_null())
    levels = {f"I-{level}": proportion(_count(frame, pl.col("level") == level), count) for level in _LEVELS}
    levels["none"] = proportion(count - queue.height, count)
    rules: dict[str, Any] = {}
    for index, name in enumerate(RULE_COLUMNS, 1):
        totals = {state: _count(frame, pl.col(name) == state) for state in _STATES}
        rules[f"I{index}"] = {state: proportion(totals[state], count) for state in _STATES}
        rules[f"I{index}"]["fired_known"] = proportion(totals["fired"], count - totals["unknown"])
    fired = {f"I{index}": pl.col(name) == "fired" for index, name in enumerate(RULE_COLUMNS, 1)}
    by_level: dict[str, Any] = {}
    for level in _LEVELS:
        subset = frame.filter(pl.col("level") == level)
        by_level[f"I-{level}"] = {rule: proportion(_count(subset, expr), subset.height) for rule, expr in fired.items()}
    return {
        **_coverage_cell(frame),
        "levels": levels,
        "rules": rules,
        "rules_in_queue": {rule: proportion(_count(queue, expr), queue.height) for rule, expr in fired.items()},
        "rules_by_level": by_level,
    }


def _count(frame: pl.DataFrame, condition: pl.Expr) -> int:
    """Рахує рядки, для яких умова істинна; невизначена умова не рахується."""
    return int(frame.select(condition.fill_null(False).sum()).item())


def _coverage_cell(frame: pl.DataFrame) -> dict[str, Any]:
    """Підсумовує кількість і цілі копійки процедур, зокрема входження до черги."""
    row = frame.select(
        pl.len().alias("n"),
        pl.col("amount_kop").sum().alias("sum_kop"),
        pl.col("amount_kop").is_null().sum().alias("missing_amount"),
        pl.col("level").is_not_null().sum().alias("in_queue"),
        pl.when(pl.col("level").is_not_null()).then(pl.col("amount_kop")).otherwise(0).sum().alias("in_queue_sum_kop"),
    ).row(0, named=True)
    counts = {name: int(value or 0) for name, value in row.items()}
    bounds = frame.select(pl.col("amount_kop").min().alias("min"), pl.col("amount_kop").max().alias("max")).row(0)
    return {
        **counts,
        "min_amount_kop": None if bounds[0] is None else int(bounds[0]),
        "max_amount_kop": None if bounds[1] is None else int(bounds[1]),
        "count_coverage": proportion(counts["in_queue"], counts["n"]),
        "sum_coverage": counts["in_queue_sum_kop"] / counts["sum_kop"] if counts["sum_kop"] else None,
    }


def verify_validation_inputs(
    manifest: WatchlistManifest, *, fact_sha256: str, model_sha256: str, overlay: WatchlistOverlay | None
) -> None:
    """Звіряє входи валідації з тими, над якими зібрано вітрину, щоб обсяг черги не розійшовся мовчки."""
    if manifest.base_files.get("fact_tender") != fact_sha256:
        raise SchemaError("watchlist validation: fact_tender не є базою, над якою зібрано вітрину")
    if manifest.source_model_sha256 is not None and manifest.source_model_sha256 != model_sha256:
        raise SchemaError("watchlist validation: модель відрізняється від тієї, з балом якої зібрано вітрину")
    delta_id = overlay.delta_id if overlay is not None else None
    hashes = overlay.hashes if overlay is not None else {}
    if manifest.score_refresh_id != delta_id or manifest.score_refresh_files != hashes:
        raise SchemaError(
            "watchlist validation: дельта балів не відповідає вітрині; потрібен той самий --score-refresh-manifest"
        )


def verify_candidate_totals(manifest: WatchlistManifest, coverage: dict[str, Any]) -> None:
    """Перевіряє, що валідація бачить ту саму кількість і суму кандидатів, що й збирач вітрини."""
    declared = manifest.coverage.get("candidates")
    observed = coverage["candidates"]
    if not isinstance(declared, dict) or (declared.get("n"), declared.get("sum_kop")) != (
        observed["n"],
        observed["sum_kop"],
    ):
        raise SchemaError("watchlist validation: кількість або сума кандидатів не збігається з маніфестом вітрини")


def read_monitoring_labels(path: Path, mapping: Path) -> pl.DataFrame:
    """Відновлює основні та вузькі мітки висновків за чинною політикою ДАСУ."""
    details = pl.read_parquet(path)
    required = {
        "tender_id",
        "status",
        "violation_occurred",
        "violation_types",
        "conclusion_published_at",
        "exclusion_reason",
    }
    missing = required - set(details.columns)
    if missing:
        raise SchemaError(f"watchlist validation: monitoring без колонок {', '.join(sorted(missing))}")
    # Як і в канонічному збирачі міток, моніторинг без процедури не утворює окремої процедури.
    details = details.filter(pl.col("tender_id").is_not_null() & (pl.col("tender_id").cast(pl.String) != ""))
    decoded: list[list[str] | None] = []
    for item in details["violation_types"]:
        try:
            codes: object = json.loads(item) if isinstance(item, str) else item
        except json.JSONDecodeError as exc:
            raise SchemaError("watchlist validation: violation_types не є JSON") from exc
        if codes is not None and (not isinstance(codes, list) or any(not isinstance(code, str) for code in codes)):
            raise SchemaError("watchlist validation: violation_types має бути списком кодів")
        decoded.append(codes)
    details = details.with_columns(pl.Series("violation_types", decoded, dtype=pl.List(pl.String)))
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in details.iter_rows(named=True):
        groups[str(row["tender_id"])].append(row)
    policy = load_violation_type_mapping(mapping)
    rows = [_resolve_tender(items, policy) for _, items in sorted(groups.items())]
    schema: dict[str, pl.DataType] = {
        "tender_id": pl.String(),
        "primary_label": pl.Int8(),
        "label_available_at": pl.Datetime("us", "UTC"),
    }
    primary = pl.DataFrame(rows, schema_overrides=schema) if rows else pl.DataFrame(schema=schema)
    competition = build_competition_labels(details, load_competition_violation_types(mapping))
    return primary.select("tender_id", "primary_label", "label_available_at").join(
        competition.select("tender_id", "competition_core", "competition_core_available_at"), on="tender_id", how="left"
    )


def comparison_metrics(frame: pl.DataFrame, label: str, *, seed: int, repeats: int = 2000) -> dict[str, Any]:
    """Порівнює мічені процедури зі спрацюванням і відомим неспрацюванням правил."""
    if repeats < 1:
        raise SchemaError("watchlist validation: кількість повторів має бути додатною")
    any_state = (
        pl.when(pl.any_horizontal(*(pl.col(name) == "fired" for name in RULE_COLUMNS)))
        .then(pl.lit("fired"))
        .when(pl.all_horizontal(*(pl.col(name) == "not_fired" for name in RULE_COLUMNS)))
        .then(pl.lit("not_fired"))
        .otherwise(pl.lit("unknown"))
    )
    labelled = frame.filter(pl.col(label).is_not_null()).with_columns(any_state.alias("any_rule"))
    output: dict[str, Any] = {
        "rows": frame.height,
        "labelled": labelled.height,
        "unlabelled": frame.height - labelled.height,
        "comparisons": "ретроспективні мічені процедури",
    }
    for name, state_column in (
        ("any_rule", "any_rule"),
        *((f"I{index}", column) for index, column in enumerate(RULE_COLUMNS, 1)),
    ):
        result: dict[str, Any] = {}
        for state in _STATES:
            selected = labelled.filter(pl.col(state_column) == state)
            positives = int(selected[label].cast(pl.Int8).sum() or 0)
            result[state] = {
                "n": selected.height,
                "positive": positives,
                "positive_fraction": proportion(positives, selected.height),
            }
        result["difference"] = _cluster_difference(labelled, state_column, label, seed=seed, repeats=repeats)
        for state in ("fired", "not_fired"):
            result[state]["positive_fraction"]["cluster_ci95"] = result["difference"][f"{state}_ci95"]
        output[name] = result
    return output


def _cluster_difference(frame: pl.DataFrame, state: str, label: str, *, seed: int, repeats: int) -> dict[str, Any]:
    """Бутстрепує різницю часток за замовниками, зберігаючи цілі кластери."""
    compared = frame.filter(pl.col(state).is_in(("fired", "not_fired")))
    missing_buyer = compared["buyer_id"].null_count()
    cluster = pl.col("buyer_id").cast(pl.String)
    if missing_buyer:
        if "tender_id" not in compared.columns:
            raise SchemaError("watchlist validation: рядок без замовника потребує tender_id для кластера")
        # Невідомого замовника не можна об'єднати з іншими, тож процедура стає окремим кластером.
        cluster = pl.coalesce(pl.lit("buyer:") + cluster, pl.lit("procedure:") + pl.col("tender_id").cast(pl.String))
    clusters = (
        compared.with_columns(cluster.alias("_cluster"))
        .group_by("_cluster")
        .agg(
            (pl.col(state) == "fired").sum().alias("fired_n"),
            ((pl.col(state) == "fired") & (pl.col(label) == 1)).sum().alias("fired_positive"),
            (pl.col(state) == "not_fired").sum().alias("not_n"),
            ((pl.col(state) == "not_fired") & (pl.col(label) == 1)).sum().alias("not_positive"),
        )
        .sort("_cluster")
    )
    buyers = compared["buyer_id"].drop_nulls().n_unique()
    sums = compared.select((pl.col(state) == "fired").sum(), (pl.col(state) == "not_fired").sum().alias("not_n")).row(0)
    fired_n, not_n = (int(item) for item in sums)
    point = None
    if fired_n and not_n:
        fired_positive = int(compared.filter(pl.col(state) == "fired")[label].cast(pl.Int8).sum())
        not_positive = int(compared.filter(pl.col(state) == "not_fired")[label].cast(pl.Int8).sum())
        point = fired_positive / fired_n - not_positive / not_n
    status = "ok"
    ci: list[float] | None = None
    fired_ci: list[float] | None = None
    not_fired_ci: list[float] | None = None
    valid = 0
    if point is None:
        status = "empty_comparison_group"
    elif clusters.height < 2:
        status = "insufficient_buyer_clusters"
    else:
        counts = clusters.select("fired_n", "fired_positive", "not_n", "not_positive").to_numpy()
        rng = np.random.default_rng(seed)
        estimates = []
        fired_estimates = []
        not_fired_estimates = []
        for _ in range(repeats):
            fn, fp, nn, np_ = counts[rng.integers(0, len(counts), size=len(counts))].sum(axis=0)
            if fn and nn:
                estimates.append(float(fp / fn - np_ / nn))
                fired_estimates.append(float(fp / fn))
                not_fired_estimates.append(float(np_ / nn))
        valid = len(estimates)
        if valid < max(2, repeats // 2):
            status = "insufficient_valid_resamples"
        else:
            ci = [float(value) for value in np.percentile(estimates, (2.5, 97.5))]
            fired_ci = [float(value) for value in np.percentile(fired_estimates, (2.5, 97.5))]
            not_fired_ci = [float(value) for value in np.percentile(not_fired_estimates, (2.5, 97.5))]
    if ci is not None:
        conclusion = "no_difference_detected" if ci[0] <= 0 <= ci[1] else "observed_difference"
    else:
        conclusion = "unavailable" if point is None else "insufficient"
    return {
        "point": point,
        "cluster_ci95": ci,
        "fired_ci95": fired_ci,
        "not_fired_ci95": not_fired_ci,
        "status": status,
        "conclusion": conclusion,
        "buyers": buyers,
        "clusters": clusters.height,
        "missing_buyer_rows": missing_buyer,
        "repeats": repeats,
        "valid_repeats": valid,
    }
