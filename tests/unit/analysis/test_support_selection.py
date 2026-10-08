import numpy as np
import pytest

from varta.services.analysis.model_development.support import (
    CandidateEvidence,
    SelectionInterval,
    SelectionRule,
    mean_pairwise_jaccard,
    select_support_candidate,
    top_k_ids,
)

_FOLDS = ("dev_2024h1", "dev_2024h2")
_RULE = SelectionRule(
    comparator="c6_frozen_reference", margin=-0.03, interval=SelectionInterval.BUYER_CLUSTER, folds=_FOLDS
)


def _evidence(name: str, n_features: int, lows: tuple[float | None, float | None], aucs=(0.70, 0.68)):
    return CandidateEvidence(
        name=name,
        n_features=n_features,
        auc_by_fold=dict(zip(_FOLDS, aucs, strict=True)),
        delta_lower_by_fold=dict(zip(_FOLDS, lows, strict=True)),
    )


# ── правило вибору ──────────────────────────────────────────────────────────


def test_select_when_several_pass_on_every_fold_then_fewest_features_wins():
    # Arrange
    evidence = [
        _evidence("c1_full", 26, (-0.01, -0.02)),
        _evidence("c4_no_subject_indicators", 16, (-0.025, -0.029)),
        _evidence("c2_no_enrichment_context", 24, (0.0, 0.01)),
    ]

    # Act
    selection = select_support_candidate(evidence, _RULE)

    # Assert
    assert selection.status == "selected"
    assert selection.selected == "c4_no_subject_indicators"
    assert selection.eligible == ("c4_no_subject_indicators", "c2_no_enrichment_context", "c1_full")


def test_select_when_feature_counts_tie_then_higher_mean_auc_wins():
    # Arrange
    evidence = [
        _evidence("a", 18, (-0.01, -0.01), aucs=(0.70, 0.66)),
        _evidence("b", 18, (-0.02, -0.02), aucs=(0.69, 0.69)),
    ]

    # Act
    selection = select_support_candidate(evidence, _RULE)

    # Assert: середнє 0,68 проти 0,69
    assert selection.selected == "b"


def test_select_when_one_fold_fails_despite_good_mean_then_candidate_not_eligible():
    # Arrange: середня нижня межа -0,015, але другий фолд нижче запасу
    evidence = [_evidence("c1_full", 26, (0.0, -0.031)), _evidence("c2_no_enrichment_context", 24, (-0.04, -0.01))]

    # Act
    selection = select_support_candidate(evidence, _RULE)

    # Assert
    assert selection.status == "no_candidate"
    assert selection.selected is None
    assert selection.eligible == ()


def test_select_when_lower_bound_equals_margin_then_candidate_eligible():
    # Arrange
    evidence = [_evidence("c5_no_threshold_bands", 18, (-0.03, -0.03))]

    # Act
    selection = select_support_candidate(evidence, _RULE)

    # Assert
    assert selection.selected == "c5_no_threshold_bands"


def test_select_when_interval_undefined_on_a_fold_then_candidate_not_eligible():
    # Arrange
    evidence = [_evidence("c1_full", 26, (0.01, None)), _evidence("c2_no_enrichment_context", 24, (0.0, 0.0))]

    # Act
    selection = select_support_candidate(evidence, _RULE)

    # Assert
    assert selection.selected == "c2_no_enrichment_context"
    assert selection.eligible == ("c2_no_enrichment_context",)


def test_select_when_fold_missing_from_evidence_then_candidate_not_eligible():
    # Arrange
    evidence = [
        CandidateEvidence(
            name="c1_full", n_features=26, auc_by_fold={"dev_2024h1": 0.7}, delta_lower_by_fold={"dev_2024h1": 0.0}
        )
    ]

    # Act
    selection = select_support_candidate(evidence, _RULE)

    # Assert
    assert selection.status == "no_candidate"


def test_select_when_reference_in_evidence_then_never_selected():
    # Arrange: референс проти себе дає нульову різницю й тривіально проходить запас
    evidence = [_evidence("c6_frozen_reference", 12, (0.0, 0.0)), _evidence("c1_full", 26, (-0.05, 0.0))]

    # Act
    selection = select_support_candidate(evidence, _RULE)

    # Assert
    assert selection.status == "no_candidate"
    assert "c6_frozen_reference" not in selection.eligible


def test_select_when_features_and_mean_auc_both_tie_then_tie_unresolved_without_choice():
    # Arrange
    evidence = [_evidence("b", 18, (0.0, 0.0), aucs=(0.70, 0.68)), _evidence("a", 18, (0.0, 0.0), aucs=(0.68, 0.70))]

    # Act
    selection = select_support_candidate(evidence, _RULE)

    # Assert
    assert selection.status == "tie_unresolved"
    assert selection.selected is None
    assert selection.tied == ("a", "b")


def test_select_when_nothing_given_then_no_candidate_with_rule_text():
    # Arrange / Act
    selection = select_support_candidate([], _RULE)

    # Assert
    assert selection.status == "no_candidate"
    assert "-0.030" in selection.rule
    assert selection.as_dict()["selected"] is None


# ── стійкість топ-K ─────────────────────────────────────────────────────────


def test_top_k_when_scores_tie_then_lower_tender_id_ranks_first():
    # Arrange
    scores = np.array([0.5, 0.9, 0.5, 0.1])
    ids = ["t3", "t9", "t1", "t0"]

    # Act
    top = top_k_ids(scores, ids, 2)

    # Assert
    assert top == frozenset({"t9", "t1"})


def test_mean_pairwise_jaccard_when_known_sets_then_average_of_pairs():
    # Arrange: J(AB)=1/3, J(AC)=1, J(BC)=1/3
    sets = [frozenset({"a", "b"}), frozenset({"b", "c"}), frozenset({"a", "b"})]

    # Act
    value = mean_pairwise_jaccard(sets)

    # Assert
    assert value == pytest.approx((1 / 3 + 1 + 1 / 3) / 3)


def test_mean_pairwise_jaccard_when_fewer_than_two_sets_then_none():
    # Arrange / Act / Assert
    assert mean_pairwise_jaccard([frozenset({"a"})]) is None
