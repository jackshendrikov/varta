import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, FeatureGroup, FeatureSetVersion
from varta.domain.scoring.gbm import ClassWeight
from varta.domain.scoring.support import SUBJECT_INDICATOR_FEATURES, SUPPORT_MODEL_FEATURES, THRESHOLD_BAND_FEATURES
from varta.services.analysis.model_development import (
    CandidateFamily,
    CandidateSpec,
    FeatureScope,
    MonotoneMode,
    candidate_feature_names,
)
from varta.services.analysis.model_development.support import (
    SUPPORT_CANDIDATES_PATH,
    SelectionInterval,
    load_support_candidates,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
# Склад замороженого скорера additive_context_audit_history, переписаний з його маніфесту.
_FROZEN_NAMES = (
    "log_amount",
    "amount_to_threshold_ratio",
    "category_code",
    "cpv2_code",
    "cpv4_code",
    "method_code",
    "entity_kind_code",
    "disclosure_code",
    "month",
    "buyer_region_code",
    "context_not_enriched",
    "audit_known_outcomes_365d",
    "audit_positive_outcomes_365d",
    "audit_laplace_rate_365d",
    "audit_published_conclusions_365d",
    "audit_days_since_last_conclusion",
    "audit_no_prior_audit",
    "audit_history_365d_censored",
)


def _payload() -> dict[str, Any]:
    return json.loads(SUPPORT_CANDIDATES_PATH.read_text(encoding="utf-8"))


def _write(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _names(config: Any) -> dict[str, tuple[str, ...]]:
    return {candidate.name: candidate.feature_names for candidate in config.candidates}


# ── зареєстрований файл ─────────────────────────────────────────────────────


def test_load_when_shipped_config_read_then_at_most_six_candidates_with_reference_last():
    # Arrange / Act
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)

    # Assert
    assert len(config.candidates) + 1 <= 6
    assert config.candidate_names[-1] == config.reference.name == "c6_frozen_reference"
    assert config.selection.comparator == config.reference.name


def test_load_when_shipped_config_read_then_c1_is_base_specification_in_domain_order():
    # Arrange / Act
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)

    # Assert
    assert _names(config)["c1_full"] == SUPPORT_MODEL_FEATURES


def test_candidate_features_when_scope_is_support_v4_then_domain_order_restricted_to_available():
    # Arrange
    spec = CandidateSpec(
        name="support",
        family=CandidateFamily.LOGISTIC,
        scope=FeatureScope.SUPPORT_V4,
        variant="common",
        monotone=MonotoneMode.NONE,
        class_weight=ClassWeight.BALANCED,
        categorical=False,
        requires_version=FeatureSetVersion.V4,
        monotone_features=(),
        implemented=True,
        note="",
    )
    available = ("month", "context_not_enriched", *reversed(SUPPORT_MODEL_FEATURES[:-1]))

    # Act
    names = candidate_feature_names(spec, available)

    # Assert: календар і прапорець збагачення не проходять, порядок - доменний
    assert names == SUPPORT_MODEL_FEATURES[:-1]


def test_load_when_shipped_config_read_then_scope_is_support_v4():
    # Arrange / Act
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)

    # Assert
    assert config.feature_scope is FeatureScope.SUPPORT_V4


def test_load_when_shipped_config_read_then_ablations_drop_exactly_declared_blocks():
    # Arrange
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)
    names = _names(config)
    audit = tuple(name for name in SUPPORT_MODEL_FEATURES if FEATURES[name].group is FeatureGroup.AUDIT_HISTORY)
    c2 = tuple(name for name in SUPPORT_MODEL_FEATURES if name not in {"entity_kind_code", "buyer_region_code"})

    # Act / Assert
    assert names["c2_no_enrichment_context"] == c2
    assert names["c3_no_audit_history"] == tuple(name for name in c2 if name not in audit)
    assert names["c4_no_subject_indicators"] == tuple(name for name in c2 if name not in SUBJECT_INDICATOR_FEATURES)
    assert names["c5_no_threshold_bands"] == tuple(name for name in c2 if name not in THRESHOLD_BAND_FEATURES)


def test_load_when_shipped_config_read_then_reference_reproduces_frozen_scorer_recipe():
    # Arrange / Act
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)

    # Assert
    assert config.reference.model_id == "additive_context_audit_history"
    assert config.reference.feature_names == _FROZEN_NAMES
    assert config.reference.balanced is True
    assert config.c_grid == (0.01, 0.1, 1.0, 10.0)


def test_load_when_shipped_config_read_then_rule_is_every_fold_buyer_cluster_interval_with_margin():
    # Arrange / Act
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)

    # Assert
    assert config.selection.folds == ("dev_2024h1", "dev_2024h2")
    assert config.selection.margin == pytest.approx(-0.03)
    assert config.selection.interval is SelectionInterval.BUYER_CLUSTER
    assert config.selection.reference_interval is SelectionInterval.ROW
    assert "reused_2025" in config.excluded_folds
    assert "reused_2025" not in config.selection.folds


def test_load_when_shipped_config_read_then_support_quantiles_are_p1_p99_lower():
    # Arrange / Act
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)

    # Assert
    assert (config.lower_quantile, config.upper_quantile) == (Fraction(1, 100), Fraction(99, 100))
    assert config.random_state == 42


def test_load_when_shipped_config_read_then_frozen_input_hashes_copied_from_frozen_inputs():
    # Arrange
    frozen = json.loads((_REPO_ROOT / "config" / "frozen_inputs_v1.json").read_text(encoding="utf-8"))["sha256"]

    # Act
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)

    # Assert
    assert config.input_sha256["silver"] == frozen["silver_tenders"]
    assert config.input_sha256["indicators"] == frozen["indicators_v3"]
    assert config.input_sha256["labels"] == frozen["audit_labels_v1"]


# ── відхилення некоректного файлу ───────────────────────────────────────────


def test_load_when_seven_candidates_then_scoring_error(tmp_path: Path):
    # Arrange
    payload = _payload()
    payload["candidates"].append({"name": "c7_extra", "drop_blocks": ["audit_history"], "note": ""})

    # Act / Assert
    with pytest.raises(ScoringError, match="6"):
        load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)


def test_load_when_block_drifts_from_domain_constant_then_scoring_error(tmp_path: Path):
    # Arrange
    payload = _payload()
    payload["feature_blocks"]["subject_indicators"] = payload["feature_blocks"]["subject_indicators"][:-1]

    # Act / Assert
    with pytest.raises(ScoringError, match="subject_indicators"):
        load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)


def test_load_when_reused_fold_is_used_for_selection_then_scoring_error(tmp_path: Path):
    # Arrange
    payload = _payload()
    payload["selection_rule"]["folds"] = ["dev_2024h1", "reused_2025"]

    # Act / Assert
    with pytest.raises(ScoringError, match="reused_2025"):
        load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)


def test_load_when_reference_interval_equals_deciding_interval_then_scoring_error(tmp_path: Path):
    # Arrange
    payload = _payload()
    payload["selection_rule"]["reference_interval"] = payload["selection_rule"]["interval"]

    # Act / Assert
    with pytest.raises(ScoringError, match="довідковий"):
        load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)


def test_load_when_rule_aggregates_by_mean_then_scoring_error(tmp_path: Path):
    # Arrange
    payload = _payload()
    payload["selection_rule"]["aggregation"] = "mean"

    # Act / Assert
    with pytest.raises(ScoringError, match="every_fold"):
        load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)


def test_load_when_quantile_interpolates_then_scoring_error(tmp_path: Path):
    # Arrange
    payload = _payload()
    payload["support"]["quantile_method"] = "linear"

    # Act / Assert
    with pytest.raises(ScoringError, match="lower"):
        load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)


def test_load_when_c_grid_differs_from_frozen_registry_then_scoring_error(tmp_path: Path):
    # Arrange
    payload = _payload()
    payload["logistic"]["c_grid"] = [0.01, 0.1]

    # Act / Assert
    with pytest.raises(ScoringError, match="C"):
        load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)


def test_load_when_reference_registry_hash_differs_then_scoring_error(tmp_path: Path):
    # Arrange
    payload = _payload()
    payload["input_sha256"]["reference_registry"] = "0" * 64

    # Act / Assert
    with pytest.raises(ScoringError, match="reference_registry"):
        load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)


def test_load_when_candidate_drops_unknown_block_then_scoring_error(tmp_path: Path):
    # Arrange
    payload = _payload()
    payload["candidates"][1]["drop_blocks"] = ["calendar"]

    # Act / Assert
    with pytest.raises(ScoringError, match="calendar"):
        load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)


def test_load_when_same_file_read_twice_then_fingerprint_stable_and_text_sensitive(tmp_path: Path):
    # Arrange
    payload = _payload()
    first = load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)
    payload["purpose"] = payload["purpose"] + " "

    # Act
    second = load_support_candidates(_write(tmp_path, payload), repo_root=_REPO_ROOT)

    # Assert
    assert first.fingerprint != second.fingerprint
    assert load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT).fingerprint == (
        load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT).fingerprint
    )
