from collections.abc import Sequence
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.bunching import compute_bunching
from varta.services.analysis.indicator_watchlist_validation import proportion
from varta.services.analysis.injection import SEEDS, SHIFT_DELTAS_BP, SPLIT_PARTS, _shift_frame, _split_strata
from varta.services.analysis.splitting import compute_splitting
from varta.services.etl.external import PlaceholderRule


def _outside_support(minimum: int, maximum: int) -> pl.Expr:
    """Залишає синтетичні суми поза фіксованою областю підтримки моделі."""
    return (pl.col("tender_value_kop") < minimum) | (pl.col("tender_value_kop") > maximum)


def compute_watchlist_injection(
    resolver: ThresholdResolver,
    sql: Path,
    placeholders: Sequence[PlaceholderRule],
    *,
    window: tuple[date, date],
    mandatory_start: date,
    support_min_kop: int,
    support_max_kop: int,
    cases: int = 200,
    seeds: Sequence[int] = SEEDS,
) -> dict[str, Any]:
    """Відтворює ін'єкції чинними генераторами й детекторами лише в обсязі черги."""
    if cases < 1 or not seeds or support_min_kop <= 0 or support_max_kop < support_min_kop:
        raise SchemaError("watchlist injection: некоректний обсяг або межі підтримки")
    if window[0] > window[1] or window[0] < mandatory_start:
        raise SchemaError("watchlist injection: вікно має належати періоду обов'язкового розкриття")
    outside = _outside_support(support_min_kop, support_max_kop)
    splitting: list[dict[str, Any]] = []
    shifts: list[dict[str, Any]] = []
    broken_n = broken_hits = arbitrary_n = arbitrary_hits = 0
    with TemporaryDirectory() as work:
        path = Path(work) / "injected.parquet"
        for parts in SPLIT_PARTS:
            eligible_total = detected_total = 0
            strata: dict[int, dict[str, int]] = {}
            by_seed = []
            for seed in seeds:
                eligible_seed = detected_seed = 0
                for stratum in _split_strata(np.random.default_rng(seed), resolver, window, parts, cases):
                    frame = stratum.frame.with_columns(outside.alias("_eligible"))
                    ids = frame.group_by("buyer_id").agg(pl.col("_eligible").all()).filter(pl.col("_eligible"))
                    eligible = frame.join(ids.select("buyer_id"), on="buyer_id", how="semi").drop("_eligible")
                    n = ids.height
                    found = 0
                    if n:
                        eligible.write_parquet(path)
                        found = compute_splitting(path, resolver, sql, placeholders).report.groups_crossing_threshold
                        broken = eligible.with_columns(pl.col("id").alias("buyer_id"))
                        broken.write_parquet(path)
                        broken_hits += compute_splitting(
                            path, resolver, sql, placeholders
                        ).report.groups_crossing_threshold
                        broken_n += n
                    eligible_seed += n
                    detected_seed += found
                    cell = strata.setdefault(stratum.threshold_kop, {"eligible_cases": 0, "detected": 0})
                    cell["eligible_cases"] += n
                    cell["detected"] += found
                eligible_total += eligible_seed
                detected_total += detected_seed
                by_seed.append({"seed": seed, "eligible_cases": eligible_seed, "detected": detected_seed})
            splitting.append(
                {
                    "parts": parts,
                    "drawn_cases": cases * len(seeds),
                    "eligible_cases": eligible_total,
                    "excluded_cases": cases * len(seeds) - eligible_total,
                    "recall": proportion(detected_total, eligible_total),
                    "by_seed": by_seed,
                    "by_threshold": [
                        {
                            "threshold_kop": threshold,
                            **cell,
                            "recall": proportion(cell["detected"], cell["eligible_cases"]),
                        }
                        for threshold, cell in sorted(strata.items())
                    ],
                }
            )
        for delta in SHIFT_DELTAS_BP:
            eligible_total = detected_total = 0
            by_seed = []
            for seed in seeds:
                generated = _shift_frame(np.random.default_rng(seed), resolver, window, delta, cases)
                frame = generated.filter(outside)
                hits = 0
                if frame.height:
                    frame.write_parquet(path)
                    hits = compute_bunching(path, resolver).report.in_band_1pct_rows
                eligible_total += frame.height
                detected_total += hits
                by_seed.append({"seed": seed, "eligible_cases": frame.height, "detected": hits})
                if delta == 100:
                    control = generated.with_columns((pl.col("tender_value_kop") * 90 // 100).alias("tender_value_kop"))
                    control = control.filter(outside).filter(
                        pl.struct("regime_date", "category", "tender_value_kop").map_elements(
                            lambda row: (
                                resolver.band_disclosure(row["regime_date"], row["category"], row["tender_value_kop"])
                                == "mandatory"
                            ),
                            return_dtype=pl.Boolean,
                        )
                    )
                    arbitrary_n += control.height
                    if control.height:
                        control.write_parquet(path)
                        arbitrary_hits += compute_bunching(path, resolver).report.in_band_1pct_rows
            shifts.append(
                {
                    "delta_bp": delta,
                    "drawn_cases": cases * len(seeds),
                    "eligible_cases": eligible_total,
                    "excluded_cases": cases * len(seeds) - eligible_total,
                    "recall": proportion(detected_total, eligible_total),
                    "by_seed": by_seed,
                }
            )
    return {
        "design": {
            "cases_per_level": cases,
            "seeds": list(seeds),
            "window": [day.isoformat() for day in window],
            "mandatory_start": mandatory_start.isoformat(),
            "currency": "UAH",
            "disclosure": "mandatory",
            "segment": "A",
            "support_min_kop": support_min_kop,
            "support_max_kop": support_max_kop,
            "case_unit": "серія для I1; процедура для I2",
            "note": (
                "Генератори та детектори незмінні. Усі частини серії мають лежати поза підтримкою; "
                "виключені випадки не входять до знаменника."
            ),
        },
        "splitting": splitting,
        "threshold_shift": shifts,
        "negative_controls": [
            {"name": "separate_buyers", "false_positive_fraction": proportion(broken_hits, broken_n)},
            {
                "name": "arbitrary_amount_below_legal_band",
                "false_positive_fraction": proportion(arbitrary_hits, arbitrary_n),
            },
        ],
    }
