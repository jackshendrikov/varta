import json
import math
import random
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.services.analysis.scoring.top_k_acceptance import (
    AcceptanceColumns,
    AcceptanceConfig,
    AmountShareMethod,
    CriterionStatus,
    DeduplicationBasis,
    ListKind,
    ListOrder,
    OverallStatus,
    RunMetadata,
    acceptance_payload,
    evaluate_acceptance,
    explanation_columns,
    load_product_frame,
    read_replicas,
    read_support_bounds,
)

_K = 120
_N = 1200
_STRATUM = "competitive:50k-200k"
_HISTORY = AcceptanceColumns(no_prior_audit="audit_no_prior_audit", history_censored="audit_history_365d_censored")
_FULL = AcceptanceColumns(
    no_prior_audit="audit_no_prior_audit",
    history_censored="audit_history_365d_censored",
    amount_contribution="amount_contribution",
    log_odds="log_odds",
)

type Column = Callable[[int], object]


def _score(i: int) -> float:
    # Строго спадний бал: рядок i посідає місце i, тож склад топу відомий наперед
    return 1.0 - (i + 1) / (_N + 2)


def _frame(n: int = _N, **overrides: Column) -> pl.DataFrame:
    columns: dict[str, Column] = {
        "tender_id": lambda i: f"UA-{i:06d}",
        "score_final": _score,
        "stratum": lambda _: _STRATUM,
        "regime_date": lambda i: date(2025, i % 12 + 1, 15),
        "tender_value": lambda i: Decimal(100_000 + (i * 7919) % 50_000),
        "currency": lambda _: "UAH",
        "disclosure": lambda _: "mandatory",
        "buyer_id": lambda i: f"{i:08d}",
        "enriched": lambda i: i % 2 == 0,
        "score_unavailable_reason": lambda _: None,
        "audit_no_prior_audit": lambda i: float(i % 2),
        "audit_history_365d_censored": lambda i: float(i % 2),
        "amount_contribution": lambda i: 0.001 * ((i * 7919) % 50),
        "log_odds": lambda i: math.log(_score(i) / (1.0 - _score(i))),
        **overrides,
    }
    schema = {
        "tender_id": pl.String,
        "score_final": pl.Float64,
        "stratum": pl.String,
        "regime_date": pl.Date,
        "tender_value": pl.Decimal(18, 2),
        "currency": pl.String,
        "disclosure": pl.String,
        "buyer_id": pl.String,
        "enriched": pl.Boolean,
        "score_unavailable_reason": pl.String,
        "audit_no_prior_audit": pl.Float64,
        "audit_history_365d_censored": pl.Float64,
        "amount_contribution": pl.Float64,
        "log_odds": pl.Float64,
    }
    return pl.DataFrame({name: [build(i) for i in range(n)] for name, build in columns.items()}, schema=schema)


def _config(**overrides: object) -> AcceptanceConfig:
    defaults: dict[str, object] = {"ks": (_K,), "max_per_buyer": {_K: 3}, "jaccard_min": {_K: 0.5}, "seed": 20261007}
    return AcceptanceConfig(**{**defaults, **overrides})


def _replica(frame: pl.DataFrame, score: Callable[[int], float] = _score) -> pl.DataFrame:
    return pl.DataFrame(
        {"tender_id": frame.get_column("tender_id"), "score": [score(i) for i in range(frame.height)]},
        schema={"tender_id": pl.String, "score": pl.Float64},
    )


def _metadata() -> RunMetadata:
    return RunMetadata(
        git_sha="abc123",
        git_dirty=False,
        params={"k": [_K]},
        inputs={"fact_tender": "f" * 64},
        duration_s=1.5,
        generated_at=datetime(2026, 10, 7, 12, 0, tzinfo=UTC),
    )


# --- Основний сценарій ---------------------------------------------------------------------------


def test_acceptance_when_top_mirrors_population_then_overall_pass() -> None:
    # Arrange
    frame = _frame()

    # Act
    report = evaluate_acceptance(
        frame, columns=_FULL, config=_config(min_distinct_scores=10), replicas=(_replica(frame), _replica(frame))
    )

    # Assert
    assert report.status is OverallStatus.PASS
    assert report.counts[CriterionStatus.FAIL] == 0
    assert report.counts[CriterionStatus.NOT_COMPUTED] == 0
    assert [scope.stratum for scope in report.scopes] == [None, _STRATUM]


def test_month_criteria_when_top_has_no_month_shift_then_tvd_zero_and_pass() -> None:
    # Arrange
    frame = _frame()

    # Act
    top = evaluate_acceptance(frame, columns=_HISTORY, config=_config()).overall.top(_K, ListKind.RAW)

    # Assert
    assert top.criterion("month_tvd").value == pytest.approx(0.0)
    assert top.criterion("month_max_ratio").value == pytest.approx(1.0)
    assert top.criterion("december_ratio").value == pytest.approx(1.0)
    assert {top.criterion(name).status for name in ("month_tvd", "month_max_ratio", "december_ratio")} == {
        CriterionStatus.PASS
    }


def test_month_control_when_seed_fixed_then_random_top_tvd_is_reproducible_and_positive() -> None:
    # Arrange
    frame = _frame()

    # Act
    first = evaluate_acceptance(frame, columns=_HISTORY, config=_config()).overall.top(_K, ListKind.RAW)
    second = evaluate_acceptance(frame, columns=_HISTORY, config=_config()).overall.top(_K, ListKind.RAW)

    # Assert
    control = first.criterion("month_tvd").details["random_control"]
    assert control == second.criterion("month_tvd").details["random_control"]
    assert isinstance(control, dict)
    assert control["tvd_mean"] > 0.05
    assert control["replicates"] == AcceptanceConfig().null_replicates


def test_amount_share_when_contributions_present_then_contribution_method_is_labelled() -> None:
    # Arrange
    frame = _frame()

    # Act
    criterion = evaluate_acceptance(frame, columns=_FULL, config=_config()).overall.criterion("amount_log_odds_share")

    # Assert
    assert criterion.details["method"] == AmountShareMethod.CONTRIBUTION_VARIANCE
    assert criterion.value is not None
    assert criterion.value < 0.01
    assert criterion.status is CriterionStatus.PASS


def test_amount_share_when_contributions_absent_then_r2_method_is_labelled() -> None:
    # Arrange
    frame = _frame()

    # Act
    criterion = evaluate_acceptance(frame, columns=_HISTORY, config=_config()).overall.criterion(
        "amount_log_odds_share"
    )

    # Assert
    assert criterion.details["method"] == AmountShareMethod.R2_ON_LOG_AMOUNT
    assert criterion.value is not None
    assert criterion.status is CriterionStatus.PASS


def test_bootstrap_jaccard_when_replicas_identical_then_mean_one_with_interval() -> None:
    # Arrange
    frame = _frame()

    # Act
    report = evaluate_acceptance(frame, columns=_HISTORY, config=_config(), replicas=(_replica(frame),) * 3)

    # Assert
    criterion = report.overall.top(_K, ListKind.DEDUPLICATED).criterion("bootstrap_jaccard")
    assert criterion.value == pytest.approx(1.0)
    assert criterion.details["ci_low"] == pytest.approx(1.0)
    assert criterion.details["ci_high"] == pytest.approx(1.0)
    assert criterion.details["replicates"] == 3
    assert criterion.status is CriterionStatus.PASS


def test_bootstrap_jaccard_when_replica_reverses_ranking_then_fail() -> None:
    # Arrange
    frame = _frame()
    reversed_replica = _replica(frame, float)

    # Act
    report = evaluate_acceptance(frame, columns=_HISTORY, config=_config(), replicas=(reversed_replica,))

    # Assert
    criterion = report.overall.top(_K, ListKind.RAW).criterion("bootstrap_jaccard")
    assert criterion.value == pytest.approx(0.0)
    assert criterion.details["ci_low"] is None
    assert criterion.status is CriterionStatus.FAIL


def test_buyer_metrics_when_top_shares_buyers_then_unique_count_and_hhi_reported() -> None:
    # Arrange
    frame = _frame(buyer_id=lambda i: f"{i % 60:08d}")

    # Act
    top = evaluate_acceptance(frame, columns=_HISTORY, config=_config()).overall.top(_K, ListKind.RAW)

    # Assert
    assert top.criterion("unique_buyers").value == 60
    assert top.criterion("unique_buyers").status is CriterionStatus.REPORTED
    assert top.criterion("buyer_hhi").value == pytest.approx(1 / 60)
    assert top.criterion("max_per_buyer").value == 2


def test_scopes_when_two_strata_then_each_stratum_is_ranked_separately() -> None:
    # Arrange
    frame = _frame(stratum=lambda i: "a" if i < 600 else "b")

    # Act
    report = evaluate_acceptance(frame, columns=_HISTORY, config=_config())

    # Assert
    strata = {scope.stratum: scope for scope in report.scopes if scope.stratum is not None}
    assert set(strata) == {"a", "b"}
    assert strata["b"].n_population == 600
    assert strata["b"].top(_K, ListKind.RAW).size == _K
    assert report.overall.n_population == _N


def _single_buyer_strata() -> pl.DataFrame:
    """Один замовник: t0-t3 у першій страті з глобальними рангами 1-4, t4-t7 у другій з рівними балами й рангами 8-5."""
    rows = [
        {
            "tender_id": f"t{i}",
            "buyer_id": "00000001",
            "score_final": 0.9 - i * 0.1 if i < 4 else 0.55,
            "stratum_percentile": (3 - i) / 3 if i < 4 else 0.0,
            "stratum": "A:50k_100k" if i < 4 else "A:100k_200k",
            "buyer_rank": i + 1 if i < 4 else 12 - i,
            "regime_date": date(2025, 12, 1),
            "tender_value": Decimal(60_000 if i < 4 else 150_000),
            "currency": "UAH",
            "disclosure": "mandatory",
            "enriched": True,
            "score_unavailable_reason": None,
        }
        for i in range(8)
    ]
    return pl.DataFrame(rows, schema_overrides={"score_unavailable_reason": pl.String})


def test_deduplication_when_stratum_scope_then_rank_recomputed_inside_stratum_by_product_key() -> None:
    # Arrange: глобальний ранг відкинув би всю другу страту; після фільтра страти API показує t7 і t6
    frame = _single_buyer_strata()
    second = frame.get_column("stratum") == "A:100k_200k"
    # Репліка ставить t7 і t6 нагору другої страти, тож Жаккар 1.0 лише якщо основний топ - саме {t7, t6}
    replica = frame.select(
        "tender_id",
        pl.when(second & pl.col("tender_id").is_in(["t7", "t6"]))
        .then(0.95)
        .when(second)
        .then(0.05)
        .otherwise(pl.col("score_final"))
        .alias("score"),
    )
    columns = AcceptanceColumns(stratum_percentile="stratum_percentile", buyer_rank="buyer_rank")

    # Act
    report = evaluate_acceptance(
        frame,
        columns=columns,
        config=AcceptanceConfig(ks=(2,), max_per_buyer={2: 3}, jaccard_min={}),
        replicas=(replica,),
    )

    # Assert
    top = next(scope for scope in report.scopes if scope.stratum == "A:100k_200k").top(2, ListKind.PRODUCT)
    assert top.size == 2
    assert top.deduplication is DeduplicationBasis.RANK_WITHIN_SCOPE
    assert top.criterion("max_per_buyer").value == 2
    assert top.criterion("bootstrap_jaccard").value == pytest.approx(1.0)
    overall = report.overall.top(2, ListKind.PRODUCT)
    assert overall.size == 2
    assert overall.deduplication is DeduplicationBasis.PRODUCT_BUYER_RANK


def test_deduplication_when_overall_scope_then_product_buyer_rank_column_limits_buyer() -> None:
    # Arrange
    def buyer(i: int) -> str:
        # Замовник очолює страту a і має ще п'ять процедур на початку страти b
        return "00000099" if i < 3 or 600 <= i < 605 else f"{i:08d}"

    frame = _frame(stratum=lambda i: "a" if i < 600 else "b", buyer_id=buyer)
    # buyer_rank вітрини - нумерація в межах замовника за ключем продукту: процентиль у страті, бал, tender_id
    percentile = (pl.col("score_final").rank("min").over("stratum") - 1) / (pl.len().over("stratum") - 1)
    key = ["percentile", "score_final", "tender_id"]
    frame = (
        frame.with_columns(percentile.alias("percentile"))
        .sort(key, descending=True)
        .with_columns(pl.int_range(1, pl.len() + 1).over("buyer_id").alias("buyer_rank"))
        .drop("percentile")
    )

    # Act
    replica = frame.select("tender_id", pl.col("score_final").alias("score"))
    product = evaluate_acceptance(
        frame, columns=replace(_HISTORY, buyer_rank="buyer_rank"), config=_config(), replicas=(replica,)
    )
    recomputed = evaluate_acceptance(frame, columns=_HISTORY, config=_config())

    # Assert: загальний список обмежує замовника рангом вітрини, страта b - власним рангом після фільтра
    overall = product.overall.top(_K, ListKind.PRODUCT)
    stratum_b = next(scope for scope in product.scopes if scope.stratum == "b").top(_K, ListKind.PRODUCT)
    within = next(scope for scope in recomputed.scopes if scope.stratum == "b").top(_K, ListKind.PRODUCT)
    assert overall.deduplication is DeduplicationBasis.PRODUCT_BUYER_RANK
    assert overall.criterion("max_per_buyer").value == 3
    assert overall.criterion("bootstrap_jaccard").value == pytest.approx(1.0)
    assert stratum_b.deduplication is DeduplicationBasis.RANK_WITHIN_SCOPE
    assert stratum_b.criterion("max_per_buyer").value == 3
    assert stratum_b.criterion("bootstrap_jaccard").value == pytest.approx(1.0)
    assert within.deduplication is DeduplicationBasis.RANK_WITHIN_SCOPE


def test_distinct_scores_when_threshold_given_then_compared_otherwise_reported() -> None:
    # Arrange
    frame = _frame()

    # Act
    judged = evaluate_acceptance(frame, columns=_HISTORY, config=_config(min_distinct_scores=50))
    reported = evaluate_acceptance(frame, columns=_HISTORY, config=_config())

    # Assert
    assert judged.overall.top(_K, ListKind.RAW).criterion("distinct_scores").status is CriterionStatus.PASS
    assert reported.overall.top(_K, ListKind.RAW).criterion("distinct_scores").status is CriterionStatus.REPORTED
    assert reported.overall.top(_K, ListKind.RAW).criterion("distinct_scores").value == _K


def test_payload_when_rendered_then_numbers_are_numbers_and_metadata_present() -> None:
    # Arrange
    report = evaluate_acceptance(_frame(), columns=_HISTORY, config=_config())
    metadata = RunMetadata(
        git_sha="abc123",
        git_dirty=False,
        params={"k": [_K]},
        inputs={"fact_tender": "f" * 64},
        duration_s=1.5,
        generated_at=datetime(2026, 10, 7, 12, 0, tzinfo=UTC),
    )

    # Act
    payload = json.loads(json.dumps(acceptance_payload(report, metadata)))

    # Assert
    assert {"step", "git_sha", "params", "input_rows", "output_rows", "duration_s"} <= payload.keys()
    assert payload["input_rows"] == _N
    assert payload["generated_at"] == "2026-10-07T12:00:00+00:00"
    assert payload["inputs"]["fact_tender"] == "f" * 64
    first = payload["scopes"][0]["tops"][0]["criteria"][0]
    assert isinstance(first["value"], float | int)
    jaccard = next(c for c in payload["scopes"][0]["tops"][0]["criteria"] if c["name"] == "bootstrap_jaccard")
    assert jaccard["value"] is None
    assert jaccard["status"] == "not_computed"


def test_explanation_columns_when_indicators_json_then_amount_and_log_odds_extracted() -> None:
    # Arrange
    explanation = {
        "raw_score": 0.4,
        "contributions": {
            "log_amount": {"contribution": -0.3, "value": 8.0, "observed": True},
            "month": {"contribution": 0.7, "value": 1.0, "observed": True},
        },
    }
    frame = pl.DataFrame({"indicators": [json.dumps(explanation), "{}"]})

    # Act
    result = explanation_columns(frame, indicators_column="indicators", amount_features=("log_amount", "absent"))

    # Assert
    assert result.get_column("amount_contribution").to_list() == [pytest.approx(-0.3), None]
    assert result.get_column("log_odds").to_list() == [pytest.approx(0.4), None]


def _product_bundle(root: Path, features: dict[str, object] | None) -> pl.DataFrame:
    """Записує fact_tender і, якщо задано, tender_features із тим самим JSON для кожної процедури."""
    frame = _frame(n=24).drop("audit_no_prior_audit", "audit_history_365d_censored", "amount_contribution", "log_odds")
    explanation = json.dumps({"raw_score": 0.1, "contributions": {"log_amount": {"contribution": 0.2}}})
    frame.with_columns(pl.lit(explanation).alias("indicators")).write_parquet(root / "fact_tender.parquet")
    if features is not None:
        pl.DataFrame(
            {"tender_id": frame.get_column("tender_id"), "features": [json.dumps(features)] * 24}
        ).write_parquet(root / "tender_features.parquet")
    return frame


def test_load_product_frame_when_bundle_has_features_then_history_flags_joined(tmp_path: Path) -> None:
    # Arrange
    _product_bundle(tmp_path, {"indicator_values": {"audit_no_prior_audit": 1, "audit_history_365d_censored": 0}})

    # Act
    loaded = load_product_frame(tmp_path, score_column="score_final", amount_features=("log_amount",))

    # Assert
    assert loaded.frame.height == 24
    assert loaded.frame.get_column("audit_no_prior_audit").to_list() == [1.0] * 24
    assert loaded.frame.get_column("amount_contribution").to_list() == [pytest.approx(0.2)] * 24
    assert loaded.columns.no_prior_audit == "audit_no_prior_audit"
    assert loaded.audit_flags_source == "tender_features"
    assert set(loaded.inputs) == {"fact_tender", "tender_features"}


def test_load_product_frame_when_model_values_present_then_they_win_over_indicator_values(tmp_path: Path) -> None:
    # Arrange
    _product_bundle(
        tmp_path,
        {
            "model_values": {"audit_no_prior_audit": {"value": 0.0}, "audit_history_365d_censored": {"value": 1.0}},
            "indicator_values": {"audit_no_prior_audit": 1, "audit_history_365d_censored": 0},
        },
    )

    # Act
    loaded = load_product_frame(tmp_path, score_column="score_final", amount_features=("log_amount",))

    # Assert
    assert loaded.frame.get_column("audit_no_prior_audit").to_list() == [0.0] * 24
    assert loaded.frame.get_column("audit_history_365d_censored").to_list() == [1.0] * 24


def test_load_product_frame_when_audit_flags_file_given_then_it_wins_over_tender_features(tmp_path: Path) -> None:
    # Arrange
    frame = _product_bundle(tmp_path, {"model_values": {"audit_no_prior_audit": {"value": 0.0}}})
    flags_path = tmp_path / "flags.parquet"
    pl.DataFrame(
        {
            "tender_id": frame.get_column("tender_id"),
            "audit_no_prior_audit": [1] * 24,
            "audit_history_365d_censored": [1] * 24,
        }
    ).write_parquet(flags_path)

    # Act
    loaded = load_product_frame(
        tmp_path, score_column="score_final", amount_features=("log_amount",), audit_flags_path=flags_path
    )

    # Assert
    assert loaded.frame.get_column("audit_no_prior_audit").to_list() == [1.0] * 24
    assert loaded.audit_flags_source == "audit_flags"
    assert set(loaded.inputs) == {"fact_tender", "audit_flags"}


def test_load_product_frame_when_no_flag_source_then_history_criterion_not_computed(tmp_path: Path) -> None:
    # Arrange
    _product_bundle(tmp_path, None)

    # Act
    loaded = load_product_frame(tmp_path, score_column="score_final", amount_features=("log_amount",))
    report = evaluate_acceptance(loaded.frame, columns=loaded.columns, config=_config(ks=(10,), max_per_buyer={}))

    # Assert
    assert loaded.audit_flags_source is None
    assert loaded.columns.no_prior_audit is None
    criterion = report.overall.top(10, ListKind.RAW).criterion("missing_history_share_diff")
    assert criterion.status is CriterionStatus.NOT_COMPUTED


def test_load_product_frame_when_audit_flags_file_misses_scored_tender_then_schema_error(tmp_path: Path) -> None:
    # Arrange: діагностика від іншого скорування не покриває одну оцінену процедуру
    frame = _product_bundle(tmp_path, None)
    flags_path = tmp_path / "flags.parquet"
    pl.DataFrame(
        {
            "tender_id": frame.get_column("tender_id").head(23),
            "audit_no_prior_audit": [0] * 23,
            "audit_history_365d_censored": [0] * 23,
        }
    ).write_parquet(flags_path)

    # Act / Assert
    with pytest.raises(SchemaError, match="score-support"):
        load_product_frame(
            tmp_path, score_column="score_final", amount_features=("log_amount",), audit_flags_path=flags_path
        )


def test_load_product_frame_when_percentile_and_rank_columns_present_then_product_roles_mapped(tmp_path: Path) -> None:
    # Arrange
    frame = _product_bundle(tmp_path, None).with_columns(
        pl.lit(0.5).alias("stratum_percentile"),
        pl.lit(1, dtype=pl.Int64).alias("buyer_rank"),
        pl.lit(2, dtype=pl.Int64).alias("buyer_rank_filtered"),
    )
    frame.with_columns(pl.lit("{}").alias("indicators")).write_parquet(tmp_path / "fact_tender.parquet")

    # Act
    default = load_product_frame(tmp_path, score_column="score_final", amount_features=("log_amount",))
    chosen = load_product_frame(
        tmp_path, score_column="score_final", amount_features=("log_amount",), buyer_rank_column="buyer_rank_filtered"
    )

    # Assert
    assert default.columns.stratum_percentile == "stratum_percentile"
    assert default.columns.buyer_rank == "buyer_rank"
    assert chosen.columns.buyer_rank == "buyer_rank_filtered"
    with pytest.raises(SchemaError, match="absent_rank"):
        load_product_frame(
            tmp_path, score_column="score_final", amount_features=("log_amount",), buyer_rank_column="absent_rank"
        )


def test_load_product_frame_when_audit_flags_file_lacks_column_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    frame = _product_bundle(tmp_path, None)
    flags_path = tmp_path / "flags.parquet"
    pl.DataFrame({"tender_id": frame.get_column("tender_id"), "audit_no_prior_audit": [1] * 24}).write_parquet(
        flags_path
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="audit_history_365d_censored"):
        load_product_frame(
            tmp_path, score_column="score_final", amount_features=("log_amount",), audit_flags_path=flags_path
        )


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"support": {"min_value_kop": 5_000_000, "max_value_kop": 900_000_000}}, (5_000_000, 900_000_000)),
        ({"support": {"max_value_kop": 900_000_000}}, (None, 900_000_000)),
        ({"model_id": "m"}, (None, None)),
    ],
)
def test_read_support_bounds_when_artifact_given_then_kopiyky_read(
    tmp_path: Path, payload: dict[str, object], expected: tuple[int | None, int | None]
) -> None:
    # Arrange
    path = tmp_path / "model.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    # Act
    bounds = read_support_bounds(path)

    # Assert
    assert bounds == expected


def test_read_support_bounds_when_bound_is_not_integer_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"support": {"min_value_kop": 50000.5}}), encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="min_value_kop"):
        read_support_bounds(path)


def test_read_replicas_when_long_parquet_then_split_by_replicate_in_order(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "replicas.parquet"
    pl.DataFrame(
        {"replicate_id": [2, 1, 2, 1], "tender_id": ["a", "a", "b", "b"], "score": [0.1, 0.2, 0.3, 0.4]}
    ).write_parquet(path)

    # Act
    replicas = read_replicas(path)

    # Assert
    assert [replica.get_column("score").to_list() for replica in replicas] == [[0.2, 0.4], [0.1, 0.3]]


# --- Виявлення артефактів ------------------------------------------------------------------------


def test_amount_criteria_when_top_is_smallest_amounts_then_spearman_and_share_fail() -> None:
    # Arrange
    def value(i: int) -> Decimal:
        return Decimal(15 + i * 50)

    def log_odds(i: int) -> float:
        return -0.9 * math.log1p(float(value(i))) + 0.001 * (i % 3)

    frame = _frame(
        tender_value=value, amount_contribution=lambda i: -0.9 * math.log1p(float(value(i))), log_odds=log_odds
    )

    # Act
    with_contributions = evaluate_acceptance(frame, columns=_FULL, config=_config()).overall
    without_contributions = evaluate_acceptance(frame, columns=_HISTORY, config=_config()).overall

    # Assert
    assert with_contributions.criterion("spearman_abs_score_log_amount").value == pytest.approx(1.0)
    assert with_contributions.criterion("spearman_abs_score_log_amount").status is CriterionStatus.FAIL
    assert with_contributions.criterion("amount_log_odds_share").status is CriterionStatus.FAIL
    assert without_contributions.criterion("amount_log_odds_share").status is CriterionStatus.FAIL


@pytest.mark.parametrize(
    ("top_month", "failing"),
    [(1, {"month_tvd", "month_max_ratio", "december_ratio"}), (12, {"month_tvd", "month_max_ratio"})],
)
def test_month_criteria_when_top_is_single_month_then_fail(top_month: int, failing: set[str]) -> None:
    # Arrange
    frame = _frame(regime_date=lambda i: date(2025, top_month, 15) if i < _K else date(2025, i % 12 + 1, 15))

    # Act
    top = evaluate_acceptance(frame, columns=_HISTORY, config=_config()).overall.top(_K, ListKind.RAW)

    # Assert
    statuses = {name: top.criterion(name).status for name in ("month_tvd", "month_max_ratio", "december_ratio")}
    assert {name for name, status in statuses.items() if status is CriterionStatus.FAIL} == failing


def _config_100() -> AcceptanceConfig:
    return _config(ks=(100,), max_per_buyer={100: 3}, jaccard_min={})


def test_composition_when_top_100_is_random_then_passes_under_control_threshold() -> None:
    # Arrange
    order = list(range(_N))
    random.Random(7).shuffle(order)
    position = {row: place for place, row in enumerate(order)}
    frame = _frame(score_final=lambda i: 1.0 - (position[i] + 1) / (_N + 2))

    # Act
    top = evaluate_acceptance(frame, columns=_HISTORY, config=_config_100()).overall.top(100, ListKind.RAW)

    # Assert
    names = ("month_tvd", "month_max_ratio", "december_ratio", "enriched_ratio", "missing_history_share_diff")
    assert {name: top.criterion(name).status for name in names} == dict.fromkeys(names, CriterionStatus.PASS)
    tvd = top.criterion("month_tvd")
    assert tvd.details["fixed_threshold"] == pytest.approx(0.10)
    assert tvd.details["threshold_basis"] == "random_control"
    assert tvd.threshold == pytest.approx(tvd.details["control_threshold"])


def test_month_criteria_when_top_100_is_only_january_then_fail_despite_control() -> None:
    # Arrange
    frame = _frame(regime_date=lambda i: date(2025, 1, 15) if i < 100 else date(2025, i % 12 + 1, 15))

    # Act
    top = evaluate_acceptance(frame, columns=_HISTORY, config=_config_100()).overall.top(100, ListKind.RAW)

    # Assert
    names = ("month_tvd", "month_max_ratio", "december_ratio")
    assert {name: top.criterion(name).status for name in names} == dict.fromkeys(names, CriterionStatus.FAIL)


def test_bootstrap_jaccard_when_k_has_no_threshold_then_reported() -> None:
    # Arrange
    frame = _frame()

    # Act
    report = evaluate_acceptance(frame, columns=_HISTORY, config=_config(jaccard_min={}), replicas=(_replica(frame),))

    # Assert
    criterion = report.overall.top(_K, ListKind.RAW).criterion("bootstrap_jaccard")
    assert criterion.status is CriterionStatus.REPORTED
    assert criterion.value == pytest.approx(1.0)


def test_buyer_cap_when_one_buyer_spams_top_then_raw_fails_and_deduplicated_passes() -> None:
    # Arrange
    frame = _frame(buyer_id=lambda i: "00000001" if i < 50 else f"{i:08d}")

    # Act
    report = evaluate_acceptance(frame, columns=_HISTORY, config=_config())

    # Assert
    raw = report.overall.top(_K, ListKind.RAW).criterion("max_per_buyer")
    deduplicated = report.overall.top(_K, ListKind.DEDUPLICATED)
    assert raw.value == 50
    assert raw.status is CriterionStatus.FAIL
    assert deduplicated.criterion("max_per_buyer").value == 3
    assert deduplicated.criterion("max_per_buyer").status is CriterionStatus.PASS
    assert deduplicated.size == _K


def test_enriched_ratio_when_top_is_only_enriched_then_fail() -> None:
    # Arrange
    frame = _frame(enriched=lambda i: i < 156)

    # Act
    criterion = (
        evaluate_acceptance(frame, columns=_HISTORY, config=_config())
        .overall.top(_K, ListKind.RAW)
        .criterion("enriched_ratio")
    )

    # Assert
    assert criterion.value == pytest.approx(1.0 / 0.13)
    assert criterion.status is CriterionStatus.FAIL


def test_missing_history_when_top_is_only_no_prior_and_censored_then_fail() -> None:
    # Arrange
    def flag(i: int) -> float:
        return 1.0 if i < _K or i % 2 == 0 else 0.0

    frame = _frame(audit_no_prior_audit=flag, audit_history_365d_censored=flag)

    # Act
    criterion = (
        evaluate_acceptance(frame, columns=_HISTORY, config=_config())
        .overall.top(_K, ListKind.RAW)
        .criterion("missing_history_share_diff")
    )

    # Assert
    assert criterion.value == pytest.approx(1.0 - 0.55)
    assert criterion.status is CriterionStatus.FAIL


@pytest.mark.parametrize(
    ("overrides", "config"),
    [({"disclosure": lambda i: "voluntary" if i == 3 else "mandatory"}, {}), ({}, {"support_max_kop": 12_000_000})],
)
def test_outside_support_when_top_has_row_outside_support_then_fail(
    overrides: dict[str, Column], config: dict[str, object]
) -> None:
    # Arrange
    frame = _frame(**overrides)

    # Act
    criterion = (
        evaluate_acceptance(frame, columns=_HISTORY, config=_config(**config))
        .overall.top(_K, ListKind.RAW)
        .criterion("outside_support_share")
    )

    # Assert
    assert criterion.value is not None
    assert criterion.value > 0
    assert criterion.status is CriterionStatus.FAIL


def test_evaluate_when_required_column_missing_then_schema_error() -> None:
    # Arrange
    frame = _frame().drop("buyer_id")

    # Act / Assert
    with pytest.raises(SchemaError, match="buyer_id"):
        evaluate_acceptance(frame, columns=_HISTORY, config=_config())


def test_evaluate_when_mapped_optional_column_missing_then_schema_error() -> None:
    # Arrange
    frame = _frame().drop("audit_history_365d_censored")

    # Act / Assert
    with pytest.raises(SchemaError, match="audit_history_365d_censored"):
        evaluate_acceptance(frame, columns=_HISTORY, config=_config())


def test_evaluate_when_amount_is_float_then_schema_error() -> None:
    # Arrange
    frame = _frame().with_columns(pl.col("tender_value").cast(pl.Float64))

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_value"):
        evaluate_acceptance(frame, columns=_HISTORY, config=_config())


def test_evaluate_when_tender_id_duplicated_then_schema_error() -> None:
    # Arrange
    frame = _frame(tender_id=lambda i: f"UA-{i // 2:06d}")

    # Act / Assert
    with pytest.raises(SchemaError, match="tender_id"):
        evaluate_acceptance(frame, columns=_HISTORY, config=_config())


# --- Продуктовий порядок -------------------------------------------------------------------------

_BANDS = (("A:50k_100k", 60_000), ("A:100k_200k", 150_000), ("A:200k_1m", 300_000), ("A:ge_1m", 2_000_000))


def _strata_frame() -> pl.DataFrame:
    """Чотири страти по 2 000 процедур: верхні 25 кожної збагачені, сирі бали однієї страти вищі лише у верхівці."""
    rows: list[dict[str, object]] = []
    for group, (stratum, amount) in enumerate(_BANDS):
        for i in range(2000):
            score = ((0.99 if group == 0 else 0.85) - i / 2000) if i < 100 else 0.7 - (i - 100) / 4000
            rows.append(
                {
                    "tender_id": f"{group:02d}-{i:04d}",
                    "buyer_id": f"{len(rows) + 1:08d}",
                    "stratum": stratum,
                    "score_final": score,
                    "stratum_percentile": (1999 - i) / 1999,
                    "regime_date": date(2025, i % 12 + 1, 15),
                    "tender_value": Decimal(amount + (i * 7919) % 5000),
                    "currency": "UAH",
                    "disclosure": "mandatory",
                    "enriched": i < 25 or (i >= 100 and i % 4 == 0),
                    "score_unavailable_reason": None,
                    "audit_no_prior_audit": 0.0,
                    "audit_history_365d_censored": 0.0,
                    "amount_contribution": 0.0,
                    "log_odds": math.log(score / (1 - score)),
                }
            )
    return pl.DataFrame(
        rows, schema_overrides={"score_unavailable_reason": pl.String, "tender_value": pl.Decimal(18, 2)}
    )


@pytest.mark.parametrize("percentile_column", [None, "stratum_percentile"])
def test_acceptance_when_product_shows_top_of_each_stratum_then_product_list_fails_despite_score_list_pass(
    percentile_column: str | None,
) -> None:
    # Arrange: продукт упорядковує за процентилем у страті, тож показує по 25 верхніх збагачених з кожної страти
    frame = _strata_frame()
    replica = frame.select("tender_id", pl.col("score_final").alias("score"))
    columns = replace(_FULL, stratum_percentile=percentile_column)

    # Act
    report = evaluate_acceptance(frame, columns=columns, config=AcceptanceConfig(seed=42), replicas=(replica, replica))

    # Assert
    product = report.overall.top(100, ListKind.PRODUCT)
    by_score = report.overall.top(100, ListKind.DEDUPLICATED)
    assert product.gating is True
    assert by_score.gating is False
    assert product.criterion("enriched_ratio").value == pytest.approx(4.0)
    assert product.criterion("enriched_ratio").status is CriterionStatus.FAIL
    assert by_score.criterion("enriched_ratio").value == pytest.approx(1.0)
    assert by_score.criterion("enriched_ratio").status is CriterionStatus.PASS
    assert report.status is OverallStatus.FAIL


def test_status_when_only_supplementary_score_list_fails_then_product_list_decides_pass() -> None:
    # Arrange: один замовник займає верх сирого списку, а продукт обмежує його трьома процедурами
    frame = _frame(buyer_id=lambda i: "00000001" if i < 50 else f"{i:08d}")

    # Act
    report = evaluate_acceptance(
        frame, columns=_FULL, config=_config(min_distinct_scores=10), replicas=(_replica(frame), _replica(frame))
    )
    payload = acceptance_payload(report, _metadata())

    # Assert
    assert report.overall.top(_K, ListKind.RAW).criterion("max_per_buyer").status is CriterionStatus.FAIL
    assert report.overall.top(_K, ListKind.PRODUCT).criterion("max_per_buyer").status is CriterionStatus.PASS
    assert report.status is OverallStatus.PASS
    assert payload["summary"]["status"] == "pass"
    assert payload["summary"]["primary_list"] == "product"
    assert payload["summary"]["failed"] == []
    assert "overall/top120/raw/max_per_buyer" in payload["summary"]["supplementary"]["failed"]


def test_product_list_when_percentile_column_given_then_its_order_is_used_not_score() -> None:
    # Arrange: процентиль вітрини впорядковує страту протилежно до сирого бала
    frame = _frame().with_columns((pl.int_range(pl.len()) / (_N - 1)).alias("stratum_percentile"))
    columns = replace(_HISTORY, stratum_percentile="stratum_percentile")

    # Act
    report = evaluate_acceptance(frame, columns=columns, config=_config())

    # Assert: верх продуктового списку - рядки з найвищим процентилем, тобто з кінця сирого порядку
    product = report.overall.top(_K, ListKind.PRODUCT)
    assert product.order is ListOrder.PERCENTILE
    assert report.overall.top(_K, ListKind.DEDUPLICATED).order is ListOrder.SCORE
    assert product.criterion("distinct_scores").details["score_max"] == pytest.approx(_score(_N - _K))
    assert product.criterion("distinct_scores").details["score_min"] == pytest.approx(_score(_N - 1))


def test_status_when_only_disclosed_jaccard_fails_then_pass_and_fail_counted_as_disclosed() -> None:
    # Arrange: обернена репліка провалює лише стійкість продуктового списку в обох сукупностях
    frame = _frame()

    # Act
    report = evaluate_acceptance(
        frame, columns=_FULL, config=_config(min_distinct_scores=10), replicas=(_replica(frame, float),)
    )

    # Assert
    criterion = report.overall.top(_K, ListKind.PRODUCT).criterion("bootstrap_jaccard")
    assert criterion.value == pytest.approx(0.0)
    assert criterion.threshold == pytest.approx(0.5)
    assert criterion.status is CriterionStatus.FAIL
    assert report.status is OverallStatus.PASS
    assert report.counts[CriterionStatus.FAIL] == 0
    assert report.disclosed_counts == {
        CriterionStatus.PASS: 8,
        CriterionStatus.FAIL: 2,
        CriterionStatus.NOT_COMPUTED: 0,
        CriterionStatus.REPORTED: 0,
    }


def test_status_when_blocking_spearman_fails_then_fail_and_listed_outside_disclosed() -> None:
    # Arrange: сума спадає разом із балом, тож ранговий зв'язок бала з сумою дорівнює 1
    frame = _frame(tender_value=lambda i: Decimal(200_000 - 50 * i))

    # Act
    report = evaluate_acceptance(
        frame, columns=_FULL, config=_config(min_distinct_scores=10), replicas=(_replica(frame), _replica(frame))
    )
    payload = acceptance_payload(report, _metadata())

    # Assert
    assert report.overall.criterion("spearman_abs_score_log_amount").value == pytest.approx(1.0)
    assert report.status is OverallStatus.FAIL
    assert "overall/population/spearman_abs_score_log_amount" in payload["summary"]["failed"]
    assert payload["summary"]["disclosed"]["failed"] == []


def test_payload_when_disclosed_criterion_fails_then_summary_lists_it_only_under_disclosed() -> None:
    # Arrange
    frame = _frame()
    report = evaluate_acceptance(
        frame, columns=_FULL, config=_config(min_distinct_scores=10), replicas=(_replica(frame, float),)
    )

    # Act
    summary = json.loads(json.dumps(acceptance_payload(report, _metadata())))["summary"]

    # Assert
    assert summary["status"] == "pass"
    assert summary["failed"] == []
    assert summary["counts"]["fail"] == 0
    assert summary["disclosed"]["failed"] == [
        "overall/top120/product/bootstrap_jaccard",
        f"stratum={_STRATUM}/top120/product/bootstrap_jaccard",
    ]
    assert summary["disclosed"]["counts"] == {"pass": 8, "fail": 2, "not_computed": 0, "reported": 0}
    assert "overall/top120/raw/bootstrap_jaccard" in summary["supplementary"]["failed"]


def _spammer_frame() -> pl.DataFrame:
    """Дві страти по 50 процедур; спамер має a-0 (процентиль 1.0, бал 0.30) і b-1 (процентиль 48/49, бал 0.899).

    За ключем продукту (процентиль, бал, tender_id) його перша процедура - a-0, за сирим балом - b-1.
    """
    rows = [
        {
            "tender_id": f"{stratum}-{i:02d}",
            "score_final": base - i / 1000,
            "stratum": stratum,
            "stratum_percentile": (49 - i) / 49,
            "buyer_id": "00000099" if (stratum, i) in {("a", 0), ("b", 1)} else f"{stratum}{i:07d}",
        }
        for stratum, base in (("a", 0.30), ("b", 0.90))
        for i in range(50)
    ]
    key = ["stratum_percentile", "score_final", "tender_id"]
    return (
        pl.DataFrame(rows)
        .with_columns(
            pl.lit(date(2025, 3, 15)).alias("regime_date"),
            pl.lit(Decimal(100_000), dtype=pl.Decimal(18, 2)).alias("tender_value"),
            pl.lit("UAH").alias("currency"),
            pl.lit("mandatory").alias("disclosure"),
            pl.lit(value=False).alias("enriched"),
            pl.lit(None, dtype=pl.String).alias("score_unavailable_reason"),
        )
        .sort(key, descending=True)
        .with_columns(pl.int_range(1, pl.len() + 1).over("buyer_id").alias("buyer_rank"))
    )


def test_product_list_when_rank_by_product_key_then_replica_rank_uses_same_key_and_jaccard_is_one() -> None:
    # Arrange: ранг вітрини за ключем продукту; ранг репліки за сирим балом лишив би b-1 замість a-0 (Жаккар 9/11)
    frame = _spammer_frame()
    replica = frame.select("tender_id", pl.col("score_final").alias("score"))
    columns = AcceptanceColumns(stratum_percentile="stratum_percentile", buyer_rank="buyer_rank")
    config = AcceptanceConfig(ks=(10,), max_per_buyer={10: 3}, jaccard_min={10: 0.5}, buyer_display_cap=1, seed=7)

    # Act
    report = evaluate_acceptance(frame, columns=columns, config=config, replicas=(replica,))

    # Assert
    product = report.overall.top(10, ListKind.PRODUCT)
    assert product.criterion("max_per_buyer").value == 1
    assert product.criterion("bootstrap_jaccard").value == pytest.approx(1.0)
    by_score = report.overall.top(10, ListKind.DEDUPLICATED)
    assert by_score.criterion("bootstrap_jaccard").value == pytest.approx(1.0)


def test_product_list_when_buyer_rank_given_then_display_cap_applies_to_rank() -> None:
    # Arrange: ранг вітрини дозволяє лише першу процедуру кожного замовника
    frame = _frame(buyer_id=lambda i: f"{i // 4:08d}").with_columns(
        pl.int_range(1, pl.len() + 1).over("buyer_id").alias("buyer_rank")
    )
    columns = replace(_HISTORY, buyer_rank="buyer_rank")

    # Act
    report = evaluate_acceptance(frame, columns=columns, config=_config(buyer_display_cap=1))

    # Assert
    product = report.overall.top(_K, ListKind.PRODUCT)
    assert product.deduplication is DeduplicationBasis.PRODUCT_BUYER_RANK
    assert product.criterion("max_per_buyer").value == 1
    assert product.criterion("unique_buyers").value == _K


def test_evaluate_when_percentile_column_has_nulls_among_scored_then_schema_error() -> None:
    # Arrange: процедура з балом, але без процентиля, у вітрині не потрапила б у продуктовий список
    frame = _frame().with_columns(
        pl.when(pl.int_range(pl.len()) == 5).then(None).otherwise(0.5).alias("stratum_percentile")
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="stratum_percentile"):
        evaluate_acceptance(frame, columns=replace(_HISTORY, stratum_percentile="stratum_percentile"), config=_config())


# --- Граничні випадки ----------------------------------------------------------------------------


def test_plateau_when_all_scores_equal_then_one_distinct_value_and_spearman_not_computed() -> None:
    # Arrange
    frame = _frame(score_final=lambda _: 0.7)

    # Act
    report = evaluate_acceptance(frame, columns=_HISTORY, config=_config(min_distinct_scores=10))

    # Assert
    distinct = report.overall.top(_K, ListKind.RAW).criterion("distinct_scores")
    assert distinct.value == 1
    assert distinct.status is CriterionStatus.FAIL
    assert distinct.details["boundary_ties_outside_top"] == _N - _K
    assert report.overall.criterion("spearman_abs_score_log_amount").status is CriterionStatus.NOT_COMPUTED


def test_evaluate_when_no_scored_rows_then_all_not_computed_and_status_incomplete() -> None:
    # Arrange
    frame = _frame(score_final=lambda _: None)

    # Act
    report = evaluate_acceptance(frame, columns=_HISTORY, config=_config())

    # Assert
    assert report.scored_rows == 0
    assert report.overall.top(_K, ListKind.RAW).size == 0
    assert report.counts[CriterionStatus.PASS] == 0
    assert report.status is OverallStatus.INCOMPLETE


def test_top_when_k_exceeds_population_then_comparisons_not_computed() -> None:
    # Arrange
    frame = _frame(n=50)

    # Act
    top = evaluate_acceptance(frame, columns=_HISTORY, config=_config()).overall.top(_K, ListKind.RAW)

    # Assert
    assert top.size == 50
    assert top.covers_population
    for name in ("month_tvd", "december_ratio", "enriched_ratio", "missing_history_share_diff"):
        assert top.criterion(name).status is CriterionStatus.NOT_COMPUTED
    assert top.criterion("max_per_buyer").status is CriterionStatus.PASS


def test_overall_status_when_only_disclosed_jaccard_not_computed_then_incomplete_not_pass() -> None:
    # Arrange: без реплік стійкість не обчислюється, а решта критеріїв проходить
    frame = _frame()

    # Act
    report = evaluate_acceptance(frame, columns=_FULL, config=_config(min_distinct_scores=10))

    # Assert
    jaccard = report.overall.top(_K, ListKind.PRODUCT).criterion("bootstrap_jaccard")
    assert jaccard.value is None
    assert jaccard.status is CriterionStatus.NOT_COMPUTED
    assert report.counts[CriterionStatus.NOT_COMPUTED] == 0
    assert report.disclosed_counts[CriterionStatus.NOT_COMPUTED] == 2
    assert report.status is OverallStatus.INCOMPLETE
