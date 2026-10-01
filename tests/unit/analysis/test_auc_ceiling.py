from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.features import FeatureSetVersion
from varta.services.analysis.auc_ceiling import (
    AUC_CEILING_REGISTRY_PATH,
    _audit_history_phase,
    _categorical_slices,
    _decide_audit_history,
    _target_sensitivity,
    buyer_cluster_subsample,
    evaluate_sample_limited,
    load_auc_ceiling_config,
)
from varta.services.analysis.audit_history_features import AUDIT_HISTORY_FEATURES
from varta.services.analysis.model_development import MODEL_DEVELOPMENT_REGISTRY_PATH, load_candidate_registry
from varta.services.analysis.scoring import FoldSpec

_TRAIN_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "buyer_id": pl.String,
    "label": pl.Int8,
}


def _train_frame() -> pl.DataFrame:
    """Дванадцять замовників по два рядки: вісім переважно негативних, чотири переважно позитивні."""
    rows: list[dict[str, Any]] = []
    for index in range(12):
        dominant = 1 if index < 4 else 0
        for position in range(2):
            rows.append(
                {
                    "tender_id": f"t{index:02d}{position}",
                    "buyer_id": f"b{index:02d}",
                    "label": dominant if position == 0 else dominant,
                }
            )
    return pl.DataFrame(rows, schema=_TRAIN_SCHEMA)


# ── підвибірка цілих замовників ─────────────────────────────────────────────


def test_subsample_when_half_of_buyers_requested_then_each_stratum_halved():
    # Arrange
    train = _train_frame()

    # Act
    subsample = buyer_cluster_subsample(train, fraction=0.5, seed=0)

    # Assert: 4 позитивні страти -> 2, 8 негативних -> 4, разом 6 замовників і 12 рядків
    buyers = set(subsample.get_column("buyer_id").to_list())
    assert len(buyers) == 6
    assert subsample.height == 12
    positive_buyers = {buyer for buyer in buyers if int(buyer[1:]) < 4}
    assert len(positive_buyers) == 2


def test_subsample_when_same_seed_twice_then_identical_selection():
    # Arrange
    train = _train_frame()

    # Act
    first = buyer_cluster_subsample(train, fraction=0.25, seed=7)
    second = buyer_cluster_subsample(train, fraction=0.25, seed=7)

    # Assert
    assert first.get_column("tender_id").to_list() == second.get_column("tender_id").to_list()
    assert len(set(first.get_column("buyer_id").to_list())) == 3


def test_subsample_when_buyer_selected_then_all_its_rows_kept():
    # Arrange
    train = _train_frame()

    # Act
    subsample = buyer_cluster_subsample(train, fraction=0.5, seed=3)

    # Assert: кластер не ділиться - кожен відібраний замовник приходить обома рядками
    counts = subsample.group_by("buyer_id").len().get_column("len").to_list()
    assert set(counts) == {2}


def test_subsample_when_full_fraction_then_frame_unchanged():
    # Arrange
    train = _train_frame()

    # Act
    subsample = buyer_cluster_subsample(train, fraction=1.0, seed=0)

    # Assert
    assert subsample.height == train.height


def test_subsample_when_fraction_out_of_range_then_scoring_error():
    # Arrange
    train = _train_frame()

    # Act / Assert
    with pytest.raises(ScoringError):
        buyer_cluster_subsample(train, fraction=0.0, seed=0)


# ── правило обмеженості обсягом ─────────────────────────────────────────────


def test_sample_limited_when_both_folds_gain_and_curve_grows_then_true():
    # Arrange: приріст 0,03 на обох фолдах, жодного падіння медіани
    curve = {
        "dev_2024h1": {0.25: 0.60, 0.5: 0.65, 0.75: 0.67, 1.0: 0.68},
        "dev_2024h2": {0.25: 0.58, 0.5: 0.62, 0.75: 0.64, 1.0: 0.65},
    }

    # Act
    verdict = evaluate_sample_limited(curve)

    # Assert
    assert verdict.sample_limited is True
    assert verdict.gain_by_block["dev_2024h1"] == pytest.approx(0.03)


def test_sample_limited_when_one_fold_below_threshold_then_false():
    # Arrange: другий фолд дає лише 0,01 приросту
    curve = {"dev_2024h1": {0.5: 0.65, 0.75: 0.67, 1.0: 0.68}, "dev_2024h2": {0.5: 0.62, 0.75: 0.625, 1.0: 0.63}}

    # Act
    verdict = evaluate_sample_limited(curve)

    # Assert
    assert verdict.sample_limited is False
    assert verdict.gain_by_block["dev_2024h2"] == pytest.approx(0.01)


def test_sample_limited_when_median_drops_on_a_step_then_false():
    # Arrange: приріст 50->100 достатній, але медіана падає на 0,01 на щаблі 50->75
    curve = {"dev_2024h1": {0.5: 0.65, 0.75: 0.64, 1.0: 0.68}, "dev_2024h2": {0.5: 0.62, 0.75: 0.64, 1.0: 0.66}}

    # Act
    verdict = evaluate_sample_limited(curve)

    # Assert
    assert verdict.sample_limited is False
    assert verdict.worst_drop_by_block["dev_2024h1"] == pytest.approx(0.01)


def test_sample_limited_when_point_undefined_then_false_without_substituting_zero():
    # Arrange
    curve = {"dev_2024h1": {0.5: 0.65, 0.75: 0.67, 1.0: 0.70}, "dev_2024h2": {0.5: None, 0.75: 0.64, 1.0: 0.66}}

    # Act
    verdict = evaluate_sample_limited(curve)

    # Assert
    assert verdict.sample_limited is False
    assert verdict.gain_by_block["dev_2024h2"] is None


# ── реєстр стелі ────────────────────────────────────────────────────────────


def test_registry_when_read_then_two_logistic_candidates_and_empty_ladder():
    # Arrange
    path = AUC_CEILING_REGISTRY_PATH

    # Act
    config = load_auc_ceiling_config(path)

    # Assert
    assert [spec.name for spec in config.registry.candidates] == ["additive_context", "additive_context_audit_history"]
    assert config.registry.scope_ladder == ()
    assert config.registry.extra_pairs == (("additive_context_audit_history", "additive_context"),)
    assert config.seeds == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    assert config.fractions == (0.25, 0.5, 0.75, 1.0)


def test_reference_candidate_when_compared_with_frozen_registry_then_identical_specification():
    # Arrange: опорний кандидат має бути дослівною копією замороженого результату протоколу оцінки
    frozen = next(
        spec
        for spec in load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH).candidates
        if spec.name == "additive_context"
    )

    # Act
    ceiling = next(
        spec
        for spec in load_auc_ceiling_config(AUC_CEILING_REGISTRY_PATH).registry.candidates
        if spec.name == "additive_context"
    )

    # Assert: нотатка різна, решта специфікації - ні
    assert replace(ceiling, note="") == replace(frozen, note="")


def test_logistic_c_grid_when_compared_with_frozen_registry_then_same_values():
    # Arrange
    frozen = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)

    # Act
    ceiling = load_auc_ceiling_config(AUC_CEILING_REGISTRY_PATH).registry

    # Assert
    assert ceiling.logistic_c_grid == frozen.logistic_c_grid
    assert ceiling.practical_delta_auc == frozen.practical_delta_auc


def test_registry_when_candidate_is_not_logistic_then_scoring_error(tmp_path: Path):
    # Arrange
    payload = (
        (AUC_CEILING_REGISTRY_PATH).read_text(encoding="utf-8").replace('"family": "logistic"', '"family": "gbm"', 1)
    )
    path = tmp_path / "auc_ceiling_broken.json"
    path.write_text(payload, encoding="utf-8")

    # Act / Assert
    with pytest.raises(ScoringError):
        load_auc_ceiling_config(path)


# ── ворота підтримки зрізів ─────────────────────────────────────────────────


def _slice_frame() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows: list[dict[str, Any]] = []
    for index in range(120):
        rows.append({"year": "2024", "label": 1 if index < 30 else 0, "score": float(rng.random())})
    for index in range(50):
        rows.append({"year": "2023", "label": 1 if index < 25 else 0, "score": float(rng.random())})
    return pl.DataFrame(rows, schema={"year": pl.String, "label": pl.Int8, "score": pl.Float64})


def test_slice_gate_when_support_below_minimum_then_marked_insufficient():
    # Arrange
    frame = _slice_frame()

    # Act
    slices = {item.value: item for item in _categorical_slices(frame, "year")}

    # Assert: 120 рядків із 30 позитивними проходять, 50 рядків - ні
    assert slices["2024"].status == "published"
    assert slices["2024"].auc_roc is not None
    assert slices["2023"].status == "insufficient_support"
    assert slices["2023"].auc_roc is None
    assert slices["2023"].n == 50


def test_target_sensitivity_when_column_absent_then_insufficient_support():
    # Arrange
    frame = _slice_frame().with_columns(pl.col("label").alias("primary_label"))

    # Act
    targets = {item.target: item for item in _target_sensitivity(frame, ("primary_label", "unanimous_label"))}

    # Assert
    assert targets["primary_label"].status == "published"
    assert targets["unanimous_label"].status == "insufficient_support"
    assert targets["unanimous_label"].n == 0


# ── фаза B без зібраних деталей ─────────────────────────────────────────────


def test_phase_b_when_details_absent_then_pending_collection_without_decision():
    # Arrange
    registry = load_auc_ceiling_config(AUC_CEILING_REGISTRY_PATH).registry

    # Act
    phase = _audit_history_phase(
        (),
        None,
        None,
        registry=registry,
        context_names=(),
        random_state=0,
        bootstrap_repeats=10,
        feature_set_version=FeatureSetVersion.V3,
    )

    # Assert
    assert phase.status == "pending_collection"
    assert phase.decision is None


def _phase_frames() -> tuple[tuple[FoldSpec, pl.DataFrame, pl.DataFrame], ...]:
    """Один синтетичний фолд: сигнал живе в log_amount, решта - шум; мітки зрілі через 30 днів."""
    rng = np.random.default_rng(1)
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "tender_id": pl.String,
        "regime_date": pl.Date,
        "buyer_id": pl.String,
        "log_amount": pl.Float64,
        "label": pl.Int8,
        "label_available_at": pl.Datetime("us", "UTC"),
    }

    def block(start: date, count: int, offset: int) -> pl.DataFrame:
        rows: list[dict[str, Any]] = []
        for index in range(count):
            label = index % 2
            moment = start + timedelta(days=index)
            rows.append(
                {
                    "tender_id": f"t{offset + index:04d}",
                    "regime_date": moment,
                    "buyer_id": f"b{index % 6:02d}",
                    "log_amount": float(rng.normal(0.0, 1.0)) + 1.5 * label,
                    "label": label,
                    "label_available_at": datetime(moment.year, moment.month, moment.day, tzinfo=UTC)
                    + timedelta(days=30),
                }
            )
        return pl.DataFrame(rows, schema=schema)

    fold = FoldSpec(
        fold_id="dev_2024h1",
        train_start=date(2023, 1, 1),
        train_end=date(2023, 12, 31),
        eval_start=date(2024, 1, 1),
        eval_end=date(2024, 6, 30),
        cohort_status="development",
    )
    return ((fold, block(date(2023, 1, 1), 120, 0), block(date(2024, 1, 10), 40, 1000)),)


def test_phase_b_when_conclusions_available_then_paired_delta_and_predefined_decision():
    # Arrange
    registry = load_auc_ceiling_config(AUC_CEILING_REGISTRY_PATH).registry
    blocks = _phase_frames()
    conclusions = pl.DataFrame(
        [
            {
                "tender_id": f"prior{index}",
                "buyer_id": f"b{index % 6:02d}",
                "published_date": date(2023, 6, 1) + timedelta(days=index),
                "outcome": index % 2,
            }
            for index in range(12)
        ],
        schema={"tender_id": pl.String, "buyer_id": pl.String, "published_date": pl.Date, "outcome": pl.Int8},
    )

    # Act
    phase = _audit_history_phase(
        blocks,
        conclusions,
        {"status": "ready", "total": 100, "cached": 100, "to_fetch": 0, "cap": 35000},
        registry=registry,
        context_names=("log_amount",),
        random_state=42,
        bootstrap_repeats=20,
        feature_set_version=FeatureSetVersion.V3,
    )

    # Assert: правило задане наперед, тому рішення є завжди, а різниця рахується на кожному фолді
    assert phase.status == "evaluated"
    assert phase.decision in {"freeze_context", "freeze_audit_history"}
    assert set(phase.delta_auc_by_block) == {"dev_2024h1"}
    assert phase.feature_names == AUDIT_HISTORY_FEATURES
    assert phase.coverage is not None and phase.coverage["n_events"] == 12


def test_phase_b_when_collection_exceeds_cap_then_freeze_context():
    # Arrange
    registry = load_auc_ceiling_config(AUC_CEILING_REGISTRY_PATH).registry
    plan = {"status": "collection_not_feasible", "total": 40000, "cached": 4766, "to_fetch": 35234, "cap": 35000}

    # Act
    phase = _audit_history_phase(
        (),
        None,
        plan,
        registry=registry,
        context_names=(),
        random_state=0,
        bootstrap_repeats=10,
        feature_set_version=FeatureSetVersion.V3,
    )

    # Assert: наперед визначене рішення при недосяжному зборі - заморозити контекст
    assert phase.status == "collection_not_feasible"
    assert phase.decision == "freeze_context"


def test_decide_audit_history_when_actual_run_values_then_freeze_audit_history():
    # Фактичні прирости на обох фолдах додатні, а їх середнє перевищує 0.02.
    by_block = {"dev_2024h1": 0.028927436261581008, "dev_2024h2": 0.019349134724087835}

    # Act
    decision, reason = _decide_audit_history(by_block)

    assert decision == "freeze_audit_history"
    assert reason == "середній приріст 0.024138 досяг порога, приріст на кожному фолді додатний"


def test_decide_audit_history_when_both_folds_clear_threshold_then_freeze_audit_history():
    # Arrange: обидва фолди рівно на порозі або вище - правило приймає кандидата
    by_block = {"dev_2024h1": 0.02, "dev_2024h2": 0.031}

    # Act
    decision, reason = _decide_audit_history(by_block)

    # Assert
    assert decision == "freeze_audit_history"
    assert reason == "середній приріст 0.025500 досяг порога, приріст на кожному фолді додатний"


def test_decide_audit_history_when_only_one_fold_present_then_freeze_context():
    decision, _reason = _decide_audit_history({"dev_2024h1": 0.05})

    assert decision == "freeze_context"


def test_decide_audit_history_when_one_fold_worsens_then_freeze_context():
    decision, _reason = _decide_audit_history({"dev_2024h1": 0.06, "dev_2024h2": -0.001})

    assert decision == "freeze_context"


def test_decide_audit_history_when_one_fold_missing_delta_then_freeze_context():
    # Arrange: фолд без визначеної різниці (None) не може підтвердити правило на "обох"
    by_block = {"dev_2024h1": 0.05, "dev_2024h2": None}

    # Act
    decision, _reason = _decide_audit_history(by_block)

    # Assert
    assert decision == "freeze_context"


def test_decide_audit_history_when_no_blocks_then_freeze_context():
    # Arrange: порожній словник фолдів - "усі" з by_block.values() дав би True мовчки без цього запобіжника
    by_block: dict[str, float | None] = {}

    # Act
    decision, _reason = _decide_audit_history(by_block)

    # Assert
    assert decision == "freeze_context"
