import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from tests.support_validation_fixtures import AUDIT, procedure, publish, support_artifact, unscored, write_facts
from varta.core.exceptions import SchemaError
from varta.domain.scoring.support_artifact import SupportArtifact
from varta.services.analysis.scoring import _impute_and_scale
from varta.services.analysis.support_validation_inputs import (
    RESTORED_COLUMN,
    UNRESTORABLE_COLUMN,
    PreparedSupportInputs,
    inverse_soft_knee,
    prepare_support_inputs,
    read_scored_inputs,
    restoration_report,
)

_PAIR = "pair_prior_count_365d"
_DAYS = "audit_days_since_last_conclusion"


def _tamper(facts: pl.DataFrame, mutate: Callable[[dict[str, Any]], None]) -> pl.DataFrame:
    def apply(text: str) -> str:
        payload = json.loads(text)
        mutate(payload)
        return json.dumps(payload)

    return facts.with_columns(pl.col("indicators").map_elements(apply, return_dtype=pl.String))


def _prepare(
    tmp_path: Path,
    rows: list[dict[str, Any]],
    *,
    facts_hook: Callable[[pl.DataFrame], pl.DataFrame] = lambda frame: frame,
    features_hook: Callable[[pl.DataFrame], pl.DataFrame] = lambda frame: frame,
    extra: tuple[dict[str, Any], ...] = (),
) -> tuple[PreparedSupportInputs, SupportArtifact]:
    artifact = support_artifact()
    facts, features = publish(rows, artifact)
    write_facts(tmp_path / "facts.parquet", facts_hook(facts), extra)
    features_hook(features).write_parquet(tmp_path / "features.parquet")
    prepared = prepare_support_inputs(
        tmp_path / "facts.parquet", tmp_path / "features.parquet", tmp_path / "out", artifact, memory_limit_mb=128
    )
    return prepared, artifact


def test_inverse_when_grid_spans_knee_then_recovers_raw_values() -> None:
    artifact = support_artifact()
    scaler = artifact.scorer.scaler
    center, scale = scaler.centers[_PAIR], scaler.scales[_PAIR]
    grid = [-1e6, -50.0, -3.5, -3.000000001, -3.0, -2.5, 0.0, 2.999999999, 3.0, 3.000000001, 3.5, 10.0, 1e3, 1e5, 1e6]
    raw = [center + value * scale for value in grid]

    transformed = _impute_and_scale(pl.DataFrame({_PAIR: raw}), [_PAIR], scaler)[:, 0]
    restored = pl.DataFrame({"t": transformed}).select(inverse_soft_knee(pl.col("t")) * scale + center)["t"]

    assert all(abs(value) < 5.0 for value in transformed)
    for original, value in zip(raw, restored.to_list(), strict=True):
        assert value == pytest.approx(original, rel=1e-9, abs=1e-12)


def test_inverse_when_value_reaches_saturation_bound_then_null_instead_of_number() -> None:
    frame = pl.DataFrame({"t": [5.0, -5.0, 6.0, 4.999999999]})

    restored = frame.select(inverse_soft_knee(pl.col("t")))["t"].to_list()

    assert restored[:3] == [None, None, None]
    assert restored[3] is not None
    assert restored[3] > 1e9


def test_inputs_when_audit_absent_in_product_then_restored_from_explanation(tmp_path: Path) -> None:
    rows = [procedure(f"t{index}", audit_days_since_last_conclusion=40.0 + 900 * index) for index in range(3)]
    prepared, artifact = _prepare(tmp_path, rows)

    frame = read_scored_inputs(prepared, artifact)
    report = restoration_report(frame, artifact)

    assert frame[_DAYS].to_list() == pytest.approx([40.0, 940.0, 1840.0])
    assert frame["audit_known_outcomes_365d"].to_list() == pytest.approx([2.0] * 3)
    assert frame[RESTORED_COLUMN].to_list() == [len(AUDIT)] * 3
    assert report["features"][_DAYS]["n_restored"] == 3
    assert report["features"][_DAYS]["n_restored_beyond_knee"] == 2
    assert report["audit_consistency"]["passed"] is True
    assert report["n_rows_unrestorable"] == 0


def test_inputs_when_audit_never_observed_then_restored_value_stays_null(tmp_path: Path) -> None:
    prepared, artifact = _prepare(tmp_path, [procedure("t0", audit_days_since_last_conclusion=None)])

    frame = read_scored_inputs(prepared, artifact)

    assert frame[_DAYS][0] is None
    assert frame[UNRESTORABLE_COLUMN][0] == 0
    assert frame[RESTORED_COLUMN][0] == len(AUDIT) - 1


def test_inputs_when_original_disagrees_with_explanation_then_original_kept_and_cross_check_flags(
    tmp_path: Path,
) -> None:
    def corrupt(features: pl.DataFrame) -> pl.DataFrame:
        payload = json.loads(features["features"][0])
        payload["indicator_values"]["buyer_hhi_window"] = 0.9
        return features.with_columns(pl.Series("features", [json.dumps(payload)]))

    prepared, artifact = _prepare(tmp_path, [procedure("t0", buyer_hhi_window=0.3)], features_hook=corrupt)

    frame = read_scored_inputs(prepared, artifact)
    report = restoration_report(frame, artifact)

    assert frame["buyer_hhi_window"][0] == pytest.approx(0.9)
    assert report["features"]["buyer_hhi_window"]["max_cross_check_rel_error"] == pytest.approx(0.6)


def test_inputs_when_explanation_saturated_then_row_marked_unrestorable_not_zero(tmp_path: Path) -> None:
    def saturate(payload: dict[str, Any]) -> None:
        payload["contributions"][_DAYS]["value"] = 5.0

    prepared, artifact = _prepare(tmp_path, [procedure("t0")], facts_hook=lambda facts: _tamper(facts, saturate))

    frame = read_scored_inputs(prepared, artifact)
    report = restoration_report(frame, artifact)

    assert frame[_DAYS][0] is None
    assert frame[UNRESTORABLE_COLUMN][0] == 1
    assert report["n_rows_unrestorable"] == 1
    assert report["features"][_DAYS]["n_unrestorable"] == 1


def test_inputs_when_restored_count_fractional_then_audit_consistency_fails(tmp_path: Path) -> None:
    def shift(payload: dict[str, Any]) -> None:
        payload["contributions"]["audit_known_outcomes_365d"]["value"] += 0.1

    prepared, artifact = _prepare(tmp_path, [procedure("t0")], facts_hook=lambda facts: _tamper(facts, shift))

    report = restoration_report(read_scored_inputs(prepared, artifact), artifact)

    assert report["audit_consistency"]["passed"] is False
    assert report["audit_consistency"]["max_integer_deviation"]["audit_known_outcomes_365d"] == pytest.approx(0.3)


def test_inputs_when_scores_belong_to_other_model_then_schema_error(tmp_path: Path) -> None:
    def foreign(payload: dict[str, Any]) -> None:
        payload["model_id"] = "additive_context_audit_history"

    prepared, artifact = _prepare(tmp_path, [procedure("t0")], facts_hook=lambda facts: _tamper(facts, foreign))

    with pytest.raises(SchemaError, match="іншій моделі"):
        read_scored_inputs(prepared, artifact)


def test_inputs_when_contribution_missing_then_schema_error(tmp_path: Path) -> None:
    def drop(payload: dict[str, Any]) -> None:
        del payload["contributions"][_PAIR]

    prepared, artifact = _prepare(tmp_path, [procedure("t0")], facts_hook=lambda facts: _tamper(facts, drop))

    with pytest.raises(SchemaError, match=_PAIR):
        read_scored_inputs(prepared, artifact)


def test_inputs_when_feature_record_duplicated_then_schema_error(tmp_path: Path) -> None:
    prepared, artifact = _prepare(
        tmp_path, [procedure("t0"), procedure("t1")], features_hook=lambda features: pl.concat([features, features[:1]])
    )

    with pytest.raises(SchemaError, match="повторні"):
        read_scored_inputs(prepared, artifact)


def test_inputs_when_unscored_rows_present_then_only_insufficient_kept_with_feature_flag(tmp_path: Path) -> None:
    extra = (
        unscored("u1", reason="insufficient_inputs", value_kop=None, currency="UAH", disclosure="mandatory"),
        unscored("t0", reason="insufficient_inputs", value_kop=12_000_000, currency="UAH", disclosure="mandatory"),
        unscored("u3", reason="outside_model_support", value_kop=100, currency="UAH", disclosure="mandatory"),
    )
    renamed = extra[1] | {"tender_id": "u2"}

    def features_with_u2(features: pl.DataFrame) -> pl.DataFrame:
        return pl.concat([features, features.with_columns(pl.lit("u2").alias("tender_id"))])

    prepared, _ = _prepare(
        tmp_path, [procedure("t0")], features_hook=features_with_u2, extra=(extra[0], renamed, extra[2])
    )

    insufficient = pl.read_parquet(prepared.insufficient).sort("tender_id")

    assert prepared.n_input_rows == 4
    assert prepared.n_scored_facts == 1
    assert insufficient["tender_id"].to_list() == ["u1", "u2"]
    assert insufficient["feature_row_present"].to_list() == [False, True]
    assert insufficient["tender_value_kop"].to_list() == [None, 12_000_000]
