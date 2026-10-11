from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.services.analysis.indicator_watchlist_validation import (
    collect_candidates,
    comparison_metrics,
    coverage_metrics,
    overlay_scores,
    proportion,
    read_monitoring_labels,
    relevant_rows,
    verify_candidate_totals,
    verify_validation_inputs,
)
from varta.services.etl._watchlist_models import WatchlistManifest
from varta.services.etl._watchlist_sources import WatchlistOverlay

_START = date(2022, 10, 19)
_SUPPORT = {"support_min_kop": 9_955_000, "support_max_kop": 10_490_400_000}


def _population() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "tender_id": ["a", "b", "c", "d", "e", "f"],
            "buyer_id": ["01", "01", "02", None, "03", "04"],
            "regime_date": [date(2024, 1, 1)] * 6,
            "segment": ["A"] * 6,
            "currency": ["UAH"] * 6,
            "disclosure": ["mandatory"] * 5 + ["voluntary"],
            "score_unavailable_reason": ["outside_model_support"] * 6,
            "score_final": [None] * 6,
            "tender_value": [
                Decimal("50000.00"),
                Decimal("99549.99"),
                Decimal("104904000.01"),
                Decimal("70000.00"),
                Decimal("70000.00"),
                Decimal("49999.99"),
            ],
            "level": [1, 2, 3, None, None, 1],
            "fired_count": [2, 1, 1, 0, 0, 2],
            "i1_state": ["fired", "not_fired", "not_fired", "unknown", "not_fired", "fired"],
            "i2_state": ["not_fired"] * 6,
            "i3_state": ["fired", "not_fired", "fired", "unknown", "not_fired", "fired"],
            "i4_state": ["not_fired"] * 6,
        },
        schema_overrides={"tender_value": pl.Decimal(18, 2), "score_final": pl.Float64},
    )


def _candidates(frame: pl.DataFrame | None = None) -> pl.DataFrame:
    return collect_candidates((_population() if frame is None else frame).lazy(), mandatory_start=_START, **_SUPPORT)


def test_coverage_when_exact_support_boundary_then_below_band_half_open_and_integer_money() -> None:
    # Arrange
    candidates = _candidates()

    # Act
    metrics = coverage_metrics(candidates, **_SUPPORT)

    # Assert
    below = metrics["below_model_support"]
    assert below["n"] == 4
    assert below["sum_kop"] == 28_954_999
    assert below["max_amount_kop"] == 9_954_999
    assert metrics["above_model_support"]["n"] == 1
    assert metrics["candidates"]["n"] == 5
    assert metrics["candidates"]["rules"]["I1"]["unknown"]["n"] == 1
    assert metrics["candidates"]["rules"]["I1"]["fired_known"]["denominator"] == 4


def test_relevant_rows_when_sources_mixed_then_overlay_applied_and_only_needed_rows_kept(tmp_path: Path) -> None:
    # Arrange
    population = pl.concat(
        [
            _population(),
            _population()
            .head(3)
            .with_columns(
                pl.Series("tender_id", ["s", "m", "x"]),
                pl.Series("tender_value", [Decimal("150000.00"), Decimal("10.00"), Decimal("10.00")]),
                pl.Series("disclosure", ["mandatory", "voluntary", "voluntary"]),
            ),
        ]
    )
    states = ["tender_id", "level", "fired_count", "i1_state", "i2_state", "i3_state", "i4_state"]
    fact, context, delta, public = (tmp_path / f"{name}.parquet" for name in ("fact", "context", "delta", "public"))
    population.drop(states[1:]).write_parquet(fact)
    population.select(states).write_parquet(context)
    pl.DataFrame(
        {"tender_id": ["e"], "score_final": [0.5], "score_unavailable_reason": [None]},
        schema_overrides={"score_unavailable_reason": pl.String},
    ).write_parquet(delta)
    population.select("tender_id", pl.lit("UA-1").alias("tender_code")).write_parquet(public)
    labels = pl.DataFrame({"tender_id": ["m", "absent"]})

    # Act
    rows = relevant_rows(
        fact, context, labels, mandatory_start=_START, score_delta=delta, public_context=public, **_SUPPORT
    )

    # Assert
    assert sorted(rows["tender_id"].to_list()) == ["a", "b", "c", "d", "m", "s"]
    assert rows.filter(pl.col("tender_id") == "a")["level"].to_list() == [1]
    assert rows["tender_code"].unique().to_list() == ["UA-1"]


def test_coverage_when_level_filter_applied_then_rule_shares_use_queue_denominator() -> None:
    # Arrange
    candidates = _candidates()

    # Act
    block = coverage_metrics(candidates, **_SUPPORT)["candidates"]

    # Assert
    assert block["rules_in_queue"]["I3"]["n"] == 2
    assert block["rules_in_queue"]["I3"]["denominator"] == 3
    assert block["rules_by_level"]["I-1"]["I1"]["point"] == 1.0
    assert block["rules_by_level"]["I-2"]["I3"]["point"] == 0.0
    assert block["levels"]["none"]["n"] == 2
    assert block["count_coverage"]["n"] == 3
    assert block["sum_coverage"] == pytest.approx(
        (5_000_000 + 9_954_999 + 10_490_400_001) / (5_000_000 + 9_954_999 + 10_490_400_001 + 14_000_000)
    )


def test_candidates_when_later_mandatory_start_then_earlier_rows_excluded() -> None:
    # Arrange
    population = _population().lazy()

    # Act
    candidates = collect_candidates(population, mandatory_start=date(2024, 1, 2), **_SUPPORT)

    # Assert
    assert candidates.height == 0


def test_candidates_when_amount_inside_model_support_then_schema_error() -> None:
    # Arrange
    frame = _population().with_columns(
        pl.when(pl.col("tender_id") == "c")
        .then(pl.lit(Decimal("99550.00")))
        .otherwise(pl.col("tender_value"))
        .alias("tender_value")
    )

    # Act / Assert
    with pytest.raises(SchemaError, match="меж підтримки"):
        _candidates(frame)


def test_candidates_when_float_money_then_schema_error() -> None:
    # Arrange
    frame = _population().with_columns(pl.col("tender_value").cast(pl.Float64))

    # Act / Assert
    with pytest.raises(SchemaError, match="Decimal"):
        _candidates(frame)


def test_candidates_when_context_missing_then_schema_error() -> None:
    # Arrange
    frame = _population().with_columns(pl.lit(None, dtype=pl.String).alias("i1_state"))

    # Act / Assert
    with pytest.raises(SchemaError, match="стану правила"):
        _candidates(frame)


def test_comparison_when_unknown_rule_then_never_counted_as_negative() -> None:
    # Arrange
    frame = _population().with_columns(pl.Series("primary_label", [1, 0, 1, 1, 0, 1]))

    # Act
    metrics = comparison_metrics(frame, "primary_label", seed=7, repeats=100)

    # Assert
    assert metrics["any_rule"]["unknown"]["n"] == 1
    assert metrics["any_rule"]["not_fired"]["n"] == 2
    assert metrics["any_rule"]["fired"]["n"] == 3
    assert metrics["any_rule"]["difference"]["point"] == 1.0


def test_bootstrap_when_one_buyer_then_conclusion_insufficient() -> None:
    # Arrange
    frame = _population().head(2).with_columns(pl.Series("primary_label", [1, 0]))

    # Act
    metric = comparison_metrics(frame, "primary_label", seed=7, repeats=100)["I1"]["difference"]

    # Assert
    assert metric["cluster_ci95"] is None
    assert metric["status"] == "insufficient_buyer_clusters"
    assert metric["conclusion"] == "insufficient"


def test_comparison_when_no_known_negative_group_then_unavailable() -> None:
    # Arrange
    frame = _population().filter(pl.col("i1_state") == "fired").with_columns(pl.lit(1).alias("primary_label"))

    # Act
    metric = comparison_metrics(frame, "primary_label", seed=7, repeats=100)["I1"]["difference"]

    # Assert
    assert metric["point"] is None
    assert metric["conclusion"] == "unavailable"


def test_bootstrap_when_many_buyers_then_deterministic_interval_contains_point() -> None:
    # Arrange
    rows = 40
    frame = pl.DataFrame(
        {
            "buyer_id": [f"{index // 2:08d}" for index in range(rows)],
            "primary_label": [1 if index % 4 == 0 or index % 7 == 0 else 0 for index in range(rows)],
            **{name: ["fired" if index % 2 == 0 else "not_fired" for index in range(rows)] for name in ("i1_state",)},
            **{name: ["not_fired"] * rows for name in ("i2_state", "i3_state", "i4_state")},
        }
    )

    # Act
    first = comparison_metrics(frame, "primary_label", seed=11, repeats=300)["I1"]
    second = comparison_metrics(frame, "primary_label", seed=11, repeats=300)["I1"]

    # Assert
    difference = first["difference"]
    assert difference["status"] == "ok"
    assert difference["cluster_ci95"] == second["difference"]["cluster_ci95"]
    assert difference["cluster_ci95"][0] <= difference["point"] <= difference["cluster_ci95"][1]
    assert first["fired"]["positive_fraction"]["ci95"][0] <= first["fired"]["positive_fraction"]["point"]
    assert difference["conclusion"] in {"no_difference_detected", "observed_difference"}


def test_comparison_when_missing_buyer_then_rows_resampled_as_singleton_clusters() -> None:
    # Arrange
    rows = 12
    frame = pl.DataFrame(
        {
            "tender_id": [f"t{index:02d}" for index in range(rows)],
            "buyer_id": [None] * 6 + ["00000001"] * 6,
            "primary_label": [1, 0] * 6,
            "i1_state": ["fired", "fired", "not_fired"] * 4,
            **{name: ["not_fired"] * rows for name in ("i2_state", "i3_state", "i4_state")},
        },
        schema_overrides={"buyer_id": pl.String},
    )

    # Act
    first = comparison_metrics(frame, "primary_label", seed=7, repeats=200)["I1"]["difference"]
    second = comparison_metrics(frame.reverse(), "primary_label", seed=7, repeats=200)["I1"]["difference"]

    # Assert
    assert first["status"] == "ok"
    assert first["missing_buyer_rows"] == 6
    assert first["buyers"] == 1
    assert first["clusters"] == 7
    assert first["cluster_ci95"] == second["cluster_ci95"]


def _monitorings(path: Path, tender_ids: list[str | None], codes: list[str], published: list[bool]) -> Path:
    pl.DataFrame(
        {
            "monitoring_id": [f"m{index}" for index in range(len(tender_ids))],
            "tender_id": tender_ids,
            "status": ["completed"] * len(tender_ids),
            "violation_occurred": [True] * len(tender_ids),
            "violation_types": codes,
            "conclusion_published_at": [datetime(2024, 1, 1, tzinfo=UTC) if flag else None for flag in published],
            "exclusion_reason": [None] * len(tender_ids),
        },
        schema_overrides={"conclusion_published_at": pl.Datetime("us", "UTC"), "tender_id": pl.String},
    ).write_parquet(path)
    return path


def test_labels_when_published_known_other_violation_then_primary_positive_core_negative(tmp_path: Path) -> None:
    # Arrange
    path = _monitorings(tmp_path / "m.parquet", ["a"], ['["corruptionChanges"]'], [True])

    # Act
    labels = read_monitoring_labels(path, Path("config/audit_violation_types_v2.csv"))

    # Assert
    assert labels["primary_label"].to_list() == [1]
    assert labels["competition_core"].to_list() == [False]


def test_labels_when_monitoring_without_tender_id_then_ignored(tmp_path: Path) -> None:
    # Arrange
    path = _monitorings(
        tmp_path / "m.parquet", ["a", None], ['["corruptionChanges"]', '["useProceduresNotByLaw"]'], [True, True]
    )

    # Act
    labels = read_monitoring_labels(path, Path("config/audit_violation_types_v2.csv"))

    # Assert
    assert labels["tender_id"].to_list() == ["a"]


def test_labels_when_malformed_json_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    path = _monitorings(tmp_path / "m.parquet", ["a"], ["invalid"], [True])

    # Act / Assert
    with pytest.raises(SchemaError):
        read_monitoring_labels(path, Path("config/audit_violation_types_v2.csv"))


@pytest.mark.parametrize(
    "codes,published,primary,core",
    [
        ('["useProceduresNotByLaw"]', True, 1, True),
        ('["unrecognizedCode"]', True, 1, None),
        ('["useProceduresNotByLaw"]', False, None, None),
    ],
)
def test_labels_when_outcome_unresolved_then_narrow_unknown_preserved(
    tmp_path: Path, codes: str, published: bool, primary: int | None, core: bool | None
) -> None:
    # Arrange
    path = _monitorings(tmp_path / "m.parquet", ["a"], [codes], [published])

    # Act
    labels = read_monitoring_labels(path, Path("config/audit_violation_types_v2.csv"))

    # Assert
    assert labels["primary_label"].to_list() == [primary]
    assert labels["competition_core"].to_list() == [core]


def test_proportion_when_empty_denominator_then_unknown_not_zero() -> None:
    assert proportion(0, 0) == {"n": 0, "denominator": 0, "point": None, "ci95": None}


def test_proportion_when_zero_successes_then_wilson_upper_bound_positive() -> None:
    # Act
    result = proportion(0, 10)

    # Assert
    assert result["point"] == 0.0
    assert result["ci95"][0] == 0.0
    assert result["ci95"][1] == pytest.approx(0.2775, abs=1e-4)


def _fact(path: Path) -> Path:
    pl.DataFrame(
        {
            "tender_id": ["t1", "t2"],
            "score_final": [Decimal("0.500000000"), None],
            "score_unavailable_reason": [None, "outside_model_support"],
        },
        schema_overrides={"score_final": pl.Decimal(10, 9)},
    ).write_parquet(path)
    return path


def test_overlay_when_delta_has_explicit_null_then_old_score_replaced(tmp_path: Path) -> None:
    # Arrange
    fact = _fact(tmp_path / "fact.parquet")
    delta = tmp_path / "delta.parquet"
    pl.DataFrame(
        {"tender_id": ["t1"], "score_final": [None], "score_unavailable_reason": ["outside_model_support"]},
        schema_overrides={"score_final": pl.Float64},
    ).write_parquet(delta)

    # Act
    frame = overlay_scores(pl.scan_parquet(fact), delta).sort("tender_id").collect()

    # Assert
    assert frame["score_final"].to_list() == [None, None]
    assert frame["score_unavailable_reason"].to_list() == ["outside_model_support"] * 2
    assert frame.columns == ["tender_id", "score_final", "score_unavailable_reason"]


def test_overlay_when_delta_repeats_tender_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    fact = _fact(tmp_path / "fact.parquet")
    delta = tmp_path / "delta.parquet"
    pl.DataFrame(
        {"tender_id": ["t1", "t1"], "score_final": [0.1, 0.2], "score_unavailable_reason": [None, None]},
        schema_overrides={"score_unavailable_reason": pl.String},
    ).write_parquet(delta)

    # Act / Assert
    with pytest.raises(SchemaError, match="повтор"):
        overlay_scores(pl.scan_parquet(fact), delta).collect()


def _manifest(**changes: object) -> WatchlistManifest:
    values: dict[str, object] = {
        "base_files": {"fact_tender": "f" * 64},
        "source_model_sha256": "a" * 64,
        "score_refresh_id": None,
        "score_refresh_files": {},
        "coverage": {"candidates": {"n": 3, "sum_kop": 300}},
        "mandatory_start": _START,
    }
    values.update(changes)
    return WatchlistManifest.model_construct(**values)


def _overlay(delta_id: str = "d" * 64) -> WatchlistOverlay:
    return WatchlistOverlay(Path(), delta_id, {"score_refresh_fact_tender": "e" * 64}, None, None)


def test_inputs_when_matching_bundle_then_accepted() -> None:
    # Arrange
    manifest = _manifest(score_refresh_id="d" * 64, score_refresh_files={"score_refresh_fact_tender": "e" * 64})

    # Act / Assert
    verify_validation_inputs(manifest, fact_sha256="f" * 64, model_sha256="a" * 64, overlay=_overlay())


@pytest.mark.parametrize(
    "manifest,fact,model,overlay,message",
    [
        (_manifest(), "0" * 64, "a" * 64, None, "fact_tender"),
        (_manifest(), "f" * 64, "0" * 64, None, "модель"),
        (_manifest(score_refresh_id="d" * 64), "f" * 64, "a" * 64, None, "дельт"),
        (_manifest(), "f" * 64, "a" * 64, _overlay(), "дельт"),
    ],
)
def test_inputs_when_bundle_differs_then_schema_error(
    manifest: WatchlistManifest, fact: str, model: str, overlay: WatchlistOverlay | None, message: str
) -> None:
    with pytest.raises(SchemaError, match=message):
        verify_validation_inputs(manifest, fact_sha256=fact, model_sha256=model, overlay=overlay)


def test_totals_when_candidate_count_differs_from_bundle_then_schema_error() -> None:
    # Arrange
    coverage = {"candidates": {"n": 2, "sum_kop": 300}}

    # Act / Assert
    with pytest.raises(SchemaError, match="кандидат"):
        verify_candidate_totals(_manifest(), coverage)


def test_totals_when_candidate_count_and_sum_match_then_accepted() -> None:
    verify_candidate_totals(_manifest(), {"candidates": {"n": 3, "sum_kop": 300}})
