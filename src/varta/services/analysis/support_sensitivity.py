from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl

from varta.core.exceptions import ScoringError
from varta.domain.indicators.bunching import CONTROL_VALUES_KOP, proximity
from varta.domain.scoring.artifact import replay_scores
from varta.domain.scoring.support import support_exclusion, threshold_band_indicators
from varta.domain.scoring.support_artifact import SupportArtifact
from varta.domain.thresholds import RESOLVABLE_CATEGORIES, ThresholdResolver
from varta.services.analysis.injection import (
    MAX_GAP_DAYS,
    SEEDS,
    SHIFT_DELTAS_BP,
    SPLIT_PARTS,
    shifted_amount,
    split_amount,
)
from varta.services.analysis.injection_scorer import _direction, _t_interval, percentile_rank
from varta.services.analysis.support_scorer._artifact import support_preprocessor_from_artifact

__all__ = [
    "IDENTITY_TOLERANCE",
    "SENSITIVITY_BASE_COLUMNS",
    "compute_support_sensitivity",
    "replay_identity",
    "update_amount_features",
]

# Опублікований бал округлено до 9 знаків, тож розбіжність відтворення до 5e-10 - округлення, а не дефект.
IDENTITY_TOLERANCE: Final = 1e-8
SENSITIVITY_BASE_COLUMNS: Final = (
    "tender_id",
    "regime_date",
    "category",
    "currency",
    "disclosure",
    "tender_value_kop",
    "score_final",
)
_SERIES_WINDOW_DAYS: Final = 30
_CONTROL_DELTA_BP: Final = 90


def update_amount_features(host: Mapping[str, Any], amount_kop: int, resolver: ThresholdResolver) -> dict[str, Any]:
    """Перераховує суму, близькість до значущого порога й категорійні смуги на дату процедури."""
    row = dict(host)
    day, category = row["regime_date"], row["category"]
    band = resolver.resolve(day, category, amount_kop)
    nearest = proximity(amount_kop, resolver.salient_thresholds(day))
    row.update(
        tender_value_kop=amount_kop,
        disclosure=resolver.band_disclosure(day, category, amount_kop),
        distance_to_salient_threshold=nearest.distance_to_threshold,
        in_salient_band_1pct=None if nearest.in_band_1pct is None else int(nearest.in_band_1pct),
    )
    row.update(
        threshold_band_indicators(amount_kop, None if band is None else band.amount_kop, applicable=band is not None)
    )
    return row


def _score_frame(frame: pl.DataFrame, artifact: SupportArtifact) -> npt.NDArray[np.float64]:
    if frame.height == 0:
        return np.empty(0, dtype=np.float64)
    prepared = frame.with_columns(pl.col(name).cast(pl.Int64) for name in artifact.scorer.categorical_feature_names)
    return replay_scores(artifact.scorer, support_preprocessor_from_artifact(artifact).transform(prepared))


def _score(rows: Sequence[Mapping[str, Any]], artifact: SupportArtifact) -> npt.NDArray[np.float64]:
    if not rows:
        return np.empty(0, dtype=np.float64)
    return _score_frame(pl.DataFrame(rows, infer_schema_length=None), artifact)


def replay_identity(rows: pl.DataFrame, artifact: SupportArtifact) -> dict[str, Any]:
    """Порівнює бал, відтворений замороженою моделлю з наданих входів, з опублікованим."""
    published = rows.get_column("score_final").to_numpy().astype(np.float64)
    differences = np.abs(_score_frame(rows, artifact) - published)
    return {
        "n_rows": rows.height,
        "max_abs_score_diff": float(differences.max()) if differences.size else None,
        "n_mismatched": int(np.count_nonzero(differences > IDENTITY_TOLERANCE)),
        "tolerance": IDENTITY_TOLERANCE,
    }


def _eligible_hosts(rows: pl.DataFrame, resolver: ThresholdResolver) -> list[dict[str, Any]]:
    hosts = []
    for row in rows.iter_rows(named=True):
        if row["category"] not in RESOLVABLE_CATEGORIES or row["regime_date"] is None:
            continue
        threshold = resolver.resolve(row["regime_date"], row["category"], row["tender_value_kop"])
        if threshold is None or threshold.amount_kop <= 0:
            continue
        if 101 * threshold.amount_kop <= 100 * row["tender_value_kop"] < 131 * threshold.amount_kop:
            hosts.append({**row, "host_threshold_kop": threshold.amount_kop})
    return hosts


def _fragments(
    host: Mapping[str, Any], amounts: Sequence[int], gaps: Sequence[int], resolver: ThresholdResolver
) -> list[dict[str, Any]]:
    days = [host["regime_date"]]
    for gap in gaps:
        days.append(days[-1] + timedelta(days=gap))
    fragments = []
    for index, (amount, day) in enumerate(zip(amounts, days, strict=True)):
        row = update_amount_features({**host, "regime_date": day}, amount, resolver)
        window = [
            value
            for prior_day, value in zip(days[: index + 1], amounts[: index + 1], strict=True)
            if (day - prior_day).days < _SERIES_WINDOW_DAYS
        ]
        next_threshold = proximity(amount, resolver.salient_thresholds(day)).threshold_kop
        row["series_length"] = len(window)
        row["series_sum_crosses_threshold"] = int(
            next_threshold is not None
            and len(window) >= 2
            and sum(window) >= next_threshold
            and all(value < next_threshold for value in window)
        )
        fragments.append(row)
    return fragments


def _shift_summary(shifts: Sequence[float]) -> dict[str, Any]:
    """Середній зсув, напрям із ДІ Вілсона й частка незмінних рангів."""
    up = sum(value > 0 for value in shifts)
    down = sum(value < 0 for value in shifts)
    return {
        "n": len(shifts),
        "mean_shift_pp": float(np.mean(shifts)) if shifts else None,
        "median_shift_pp": float(np.median(shifts)) if shifts else None,
        "up": _direction(up, len(shifts)),
        "down": _direction(down, len(shifts)),
        "unchanged": _direction(len(shifts) - up - down, len(shifts)),
    }


def _point(
    hosts: Sequence[Mapping[str, Any]],
    reference: npt.NDArray[np.float64],
    artifact: SupportArtifact,
    resolver: ThresholdResolver,
    *,
    pattern: str,
    level: int,
    cases: int,
    seeds: Sequence[int],
) -> dict[str, Any]:
    shifts: list[float] = []
    max_shifts: list[float] = []
    seed_means: list[float] = []
    by_threshold: dict[str, int] = {}
    n_drawn = n_outside = n_scored = 0
    eligible = []
    for host in hosts:
        amounts = (
            split_amount(host["tender_value_kop"], level)
            if pattern == "splitting"
            else (shifted_amount(host["host_threshold_kop"], level),)
        )
        if all(
            resolver.band_disclosure(host["regime_date"], host["category"], value) == "mandatory" for value in amounts
        ):
            eligible.append((host, amounts))
    for seed in seeds:
        rng = np.random.default_rng(seed)
        seed_shifts = []
        for position in rng.integers(0, len(eligible), cases) if eligible else ():
            host, amounts = eligible[int(position)]
            n_drawn += 1
            if pattern == "splitting":
                gaps = rng.integers(1, MAX_GAP_DAYS + 1, len(amounts) - 1).tolist()
                rows = _fragments(host, amounts, gaps, resolver)
            else:
                rows = [update_amount_features(host, amounts[0], resolver)]
            flags = [
                support_exclusion(row["tender_value_kop"], row["currency"], row["disclosure"], artifact.support) is None
                for row in rows
            ]
            n_outside += sum(not flag for flag in flags)
            # Процентиль серії не визначений, якщо хоча б одна її частина лежить поза підтримкою.
            if not all(flags):
                continue
            scores = _score(rows, artifact)
            n_scored += len(scores)
            ranks = percentile_rank(reference, scores)
            baseline = float(percentile_rank(reference, np.array([host["score_final"]]))[0])
            shift = float(ranks.mean()) - baseline
            shifts.append(shift)
            max_shifts.append(float(ranks.max()) - baseline)
            seed_shifts.append(shift)
            key = str(host["host_threshold_kop"])
            by_threshold[key] = by_threshold.get(key, 0) + 1
        if seed_shifts:
            seed_means.append(float(np.mean(seed_shifts)))
    return {
        "level": level,
        "eligible_hosts": len(eligible),
        "n_drawn_cases": n_drawn,
        "n_scored_cases": len(shifts),
        "n_scored_cases_by_threshold_kop": dict(sorted(by_threshold.items(), key=lambda item: int(item[0]))),
        "n_scored_fragments": n_scored,
        "n_outside_support_fragments": n_outside,
        **_shift_summary(shifts),
        "mean_max_fragment_shift_pp": float(np.mean(max_shifts)) if max_shifts else None,
        "mean_shift_ci95_by_seed": _t_interval(seed_means),
        "n_seeds_with_scores": len(seed_means),
    }


def _recomputed_identity(
    hosts: Sequence[Mapping[str, Any]], artifact: SupportArtifact, resolver: ThresholdResolver
) -> dict[str, Any]:
    """Носій із власною сумою, пропущеною через той самий перерахунок, має отримати опублікований бал."""
    rows = [update_amount_features(host, host["tender_value_kop"], resolver) for host in hosts]
    published = np.array([host["score_final"] for host in hosts], dtype=np.float64)
    differences = np.abs(_score(rows, artifact) - published)
    return {
        "n_hosts": len(hosts),
        "max_abs_score_diff": float(differences.max()) if differences.size else None,
        "n_mismatched": int(np.count_nonzero(differences > IDENTITY_TOLERANCE)),
        "tolerance": IDENTITY_TOLERANCE,
    }


def _arbitrary_control(
    hosts: Sequence[Mapping[str, Any]],
    reference: npt.NDArray[np.float64],
    artifact: SupportArtifact,
    resolver: ThresholdResolver,
) -> dict[str, Any]:
    """Той самий зсув під довільне контрольне значення замість законного порога."""
    controls = []
    for host in hosts:
        # Контроль поза підтримкою не має бала, тож береться найближче контрольне значення, яке модель оцінює.
        candidates = [
            row
            for row in (
                update_amount_features(host, shifted_amount(value, _CONTROL_DELTA_BP), resolver)
                for value in CONTROL_VALUES_KOP
            )
            if support_exclusion(row["tender_value_kop"], row["currency"], row["disclosure"], artifact.support) is None
        ]
        if candidates:
            controls.append(min(candidates, key=lambda row: abs(row["tender_value_kop"] - host["tender_value_kop"])))
    scores = _score(controls, artifact)
    baselines = np.array([row["score_final"] for row in controls], dtype=np.float64)
    shifts = (percentile_rank(reference, scores) - percentile_rank(reference, baselines)).tolist()
    return {
        "delta_bp": _CONTROL_DELTA_BP,
        "control_values_kop": list(CONTROL_VALUES_KOP),
        "n_scored": len(controls),
        "n_I2_fired": sum(row["in_salient_band_1pct"] == 1 for row in controls),
        **_shift_summary(shifts),
        "mean_shift_ci95_by_host": _t_interval(shifts),
    }


def compute_support_sensitivity(
    rows: pl.DataFrame,
    reference: npt.NDArray[np.float64],
    artifact: SupportArtifact,
    resolver: ThresholdResolver,
    *,
    cases: int = 200,
    seeds: Sequence[int] = SEEDS,
) -> dict[str, Any]:
    """Перевіряє реакцію замороженої моделі на ін'єкції зі сталим контекстом замовника, пари й аудитів."""
    if reference.size == 0 or not np.isfinite(reference).all():
        raise ScoringError("support sensitivity: немає скінченного еталона рангу")
    reference = np.sort(reference)
    identity = replay_identity(rows, artifact)
    if identity["n_mismatched"]:
        raise ScoringError(
            f"support sensitivity: frozen replay не відтворює {identity['n_mismatched']} опублікованих балів"
        )
    hosts = _eligible_hosts(rows, resolver)
    recomputed = _recomputed_identity(hosts, artifact, resolver)
    if recomputed["n_mismatched"]:
        raise ScoringError(
            f"support sensitivity: перерахунок ознак суми розходиться з продуктом у {recomputed['n_mismatched']} носіях"
        )
    thresholds: dict[str, int] = {}
    for host in hosts:
        thresholds[str(host["host_threshold_kop"])] = thresholds.get(str(host["host_threshold_kop"]), 0) + 1
    return {
        "reference_rows": int(reference.size),
        "host_rows": len(hosts),
        "hosts_by_threshold_kop": dict(sorted(thresholds.items(), key=lambda item: int(item[0]))),
        "support_kop": {"min": artifact.support.min_value_kop, "max": artifact.support.max_value_kop},
        "cases_per_seed": cases,
        "seeds": list(seeds),
        "identity": identity,
        "recomputed_identity": recomputed,
        "patterns": {
            pattern: [
                _point(hosts, reference, artifact, resolver, pattern=pattern, level=level, cases=cases, seeds=seeds)
                for level in levels
            ]
            for pattern, levels in (("splitting", SPLIT_PARTS), ("threshold_shift", SHIFT_DELTAS_BP))
        },
        "arbitrary_amount_control": _arbitrary_control(hosts, reference, artifact, resolver),
        "note": "Процентиль виміряно відносно незмінного еталона оцінених процедур після навчального вікна. "
        "Контекст замовника, пари й аудитів збережено. Суму, смуги порогів і I2 перераховано для кожної ін'єкції; "
        "I1 і довжину серії перераховано лише для дроблення серед синтетичних частин, для зсуву вони лишаються як "
        "у носія. ДІ середнього зсуву побудовано за середніми seed, напрям має ДІ Вілсона. Процедури поза "
        "підтримкою не отримують екстрапольований бал: точка без оцінених випадків має NULL, а не нуль. Контроль "
        "зсуває суму на ту саму кількість б.п. під найближче контрольне значення, що лишається в підтримці; "
        "він змінює й log_amount, тож доводить відсутність спрацювання I2, а не чистий ефект порога.",
    }
