from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
    FeatureSource,
    LabelProvenance,
    feature_space,
)
from varta.domain.scoring.support import (
    SUBJECT_INDICATOR_FEATURES,
    SUPPORT_FEATURE_SET_VERSION,
    SUPPORT_MODEL_FEATURES,
    SUPPORT_MODEL_ID,
    THRESHOLD_BAND_FEATURES,
    support_design_columns,
)
from varta.services.analysis.scoring import feature_set_fingerprint

# Календар, відсутність даних як ризик, прапорець збагачення й лінійна частка порога - артефакти ранжування.
_FORBIDDEN = {
    "month",
    "audit_no_prior_audit",
    "audit_history_365d_censored",
    "context_not_enriched",
    "amount_to_threshold_ratio",
}
# Склад і відбиток замороженого скорера additive_context_audit_history, переписані з його артефакту.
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
_FROZEN_FINGERPRINT = "18b4128f65ecfcb02f6cb80a9bb60aa624116a6fe7e160e6219f1d0ae2373005"


def _audit_names() -> tuple[str, ...]:
    return tuple(name for name, spec in FEATURES.items() if spec.group is FeatureGroup.AUDIT_HISTORY)


def test_support_model_when_identified_then_own_model_id_and_fourth_feature_set():
    # Arrange / Act
    identity = (SUPPORT_MODEL_ID, SUPPORT_FEATURE_SET_VERSION)

    # Assert
    assert identity == ("additive_context_support_v2", FeatureSetVersion.V4)


def test_support_model_features_when_listed_then_no_calendar_missingness_or_enrichment_flags():
    # Arrange
    names = set(SUPPORT_MODEL_FEATURES)

    # Act
    leaked = names & _FORBIDDEN

    # Assert
    assert len(names) == 26
    assert not leaked
    assert not [name for name in names if name.endswith("__missing")]


def test_support_model_features_when_listed_then_disclosure_code_absent():
    # Arrange: у підтримці режим розкриття завжди mandatory, тож код режиму сталий і дублює вільний член
    names = set(SUPPORT_MODEL_FEATURES)

    # Act
    present = "disclosure_code" in names

    # Assert
    assert present is False


def test_support_design_columns_when_every_level_reserved_then_no_missing_or_reserved_columns():
    # Arrange: усі коди зарезервовані - жодна відсутність значення не дістає власного коефіцієнта
    levels = {
        "category_code": (0, 1, 2),
        "cpv2_code": (0, 1, 2),
        "cpv4_code": (0, 1, 2),
        "method_code": (0, 1, 2),
        "entity_kind_code": (0, 1, 2),
        "buyer_region_code": (0, 1, 2),
    }

    # Act
    columns = support_design_columns(levels)

    # Assert
    assert not [column for column in columns if column.endswith("__missing")]
    assert not [column for column in columns if "==" in column]
    assert len(columns) == 20


def test_support_model_features_when_resolved_then_registered_computed_and_released_by_v4():
    # Arrange
    released = set(feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V4))
    audit = set(_audit_names())

    # Act
    outside = set(SUPPORT_MODEL_FEATURES) - released - audit

    # Assert: блок аудиту відкладений у ind_tender і приходить окремим білдером, решта - з простору v4
    assert not outside
    assert all(FEATURES[name].source is FeatureSource.COMPUTED for name in SUPPORT_MODEL_FEATURES)
    assert set(SUPPORT_MODEL_FEATURES) & audit == {
        "audit_known_outcomes_365d",
        "audit_positive_outcomes_365d",
        "audit_laplace_rate_365d",
        "audit_published_conclusions_365d",
        "audit_days_since_last_conclusion",
    }


def test_threshold_band_features_when_registered_then_binary_context_released_in_v4():
    # Arrange
    added = {name for name, spec in FEATURES.items() if spec.since is FeatureSetVersion.V4}

    # Act
    specs = [FEATURES[name] for name in sorted(added)]

    # Assert
    assert added == {
        "threshold_band_lt_0_90",
        "threshold_band_0_90_1_00",
        "threshold_band_1_00_1_10",
        "threshold_band_1_10_1_25",
        "threshold_band_1_25_1_50",
        "threshold_band_ge_1_50",
    }
    assert set(THRESHOLD_BAND_FEATURES) == added
    assert all(spec.dtype is FeatureDtype.BINARY for spec in specs)
    assert all(spec.group is FeatureGroup.CONTEXT for spec in specs)
    assert all(not spec.deferred and not spec.requires_enrichment for spec in specs)


def test_subject_indicators_when_listed_then_preregistered_signals_already_published_in_v3():
    # Arrange
    published = set(feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V3))

    # Act
    missing = set(SUBJECT_INDICATOR_FEATURES) - published

    # Assert: усі вісім уже є в indicator_values чинної вітрини, нових колонок ETL вони не вимагають
    assert SUBJECT_INDICATOR_FEATURES == (
        "in_salient_band_1pct",
        "distance_to_salient_threshold",
        "series_length",
        "series_sum_crosses_threshold",
        "buyer_hhi_window",
        "top_supplier_share_window",
        "pair_first_time",
        "pair_prior_count_365d",
    )
    assert not missing
    assert set(SUBJECT_INDICATOR_FEATURES) <= set(SUPPORT_MODEL_FEATURES)


def test_frozen_scorer_space_when_v4_registered_then_names_and_fingerprint_unchanged():
    # Arrange
    context = tuple(
        name
        for name in feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V3)
        if FEATURES[name].group is FeatureGroup.CONTEXT
    )

    # Act
    names = (*context, *_audit_names())

    # Assert
    assert names == _FROZEN_NAMES
    assert feature_set_fingerprint(names, FeatureSetVersion.V3) == _FROZEN_FINGERPRINT


def test_v3_space_when_v4_registered_then_band_features_absent():
    # Arrange
    v3 = set(feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V3))

    # Act
    bands = {name for name, spec in FEATURES.items() if spec.since is FeatureSetVersion.V4}

    # Assert
    assert len(v3) == 43
    assert not v3 & bands
