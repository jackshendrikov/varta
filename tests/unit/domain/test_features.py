import json

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.features import (
    DEFAULT_FEATURE_SET_VERSION,
    FEATURES,
    RESERVED_CATEGORY_CODES,
    CategoryState,
    CategoryVocabulary,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
    FeatureSource,
    FeatureSpec,
    LabelProvenance,
    apply_robust_scaler,
    category_vocabulary_from_dict,
    category_vocabulary_to_dict,
    feature_space,
    fit_category_vocabulary,
    fit_robust_scaler,
    label_source_names,
    precomputed_names,
    render_feature_registry,
    robust_scaler_from_dict,
    robust_scaler_to_dict,
    tier0_names,
)


def _spec(
    *,
    source: FeatureSource = FeatureSource.COMPUTED,
    requires_enrichment: bool = False,
    may_be_label_source: bool = False,
    deferred: bool = False,
    since: FeatureSetVersion = FeatureSetVersion.V1,
) -> FeatureSpec:
    """Синтетична специфікація: значущі лише прапорці, які перевіряє тест."""
    return FeatureSpec(
        group=FeatureGroup.THRESHOLD,
        source=source,
        dtype=FeatureDtype.CONTINUOUS,
        requires_enrichment=requires_enrichment,
        may_be_label_source=may_be_label_source,
        description="синтетична ознака",
        deferred=deferred,
        since=since,
    )


# Імена підібрані так, щоб жодне не було підрядком іншого: перевірки рендера шукають їх у тексті.
_SYNTHETIC: dict[str, FeatureSpec] = {
    "alpha_plain": _spec(),
    "beta_leaky": _spec(may_be_label_source=True),
    "gamma_precomputed": _spec(source=FeatureSource.PRECOMPUTED, may_be_label_source=True),
    "delta_frozen": _spec(source=FeatureSource.PRECOMPUTED),
    "epsilon_enriched": _spec(requires_enrichment=True),
    "zeta_deferred": _spec(deferred=True),
}


# Той самий реєстр плюс запис наступної версії: доводить, що склад уже випущеної версії від нього не зсувається.
_SYNTHETIC_NEXT: dict[str, FeatureSpec] = _SYNTHETIC | {"eta_next": _spec(since=FeatureSetVersion.V2)}

# Простір ознак версії v1 - контракт, зафіксований до появи контексту й історії постачальника.
_CURRENT_12: tuple[str, ...] = (
    "distance_to_salient_threshold",
    "in_salient_band_1pct",
    "series_length",
    "series_sum_crosses_threshold",
    "buyer_hhi_window",
    "top_supplier_share_window",
    "top_supplier_share_cpv5_window",
    "december_weight",
    "q4_weight",
    "days_to_award",
    "supplier_age_days",
    "is_cross_region",
)

# Приріст версії v2: контекст закупівлі й спостережена історія постачальника.
_V2_ADDED: tuple[str, ...] = (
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
    "supplier_observed_age_days",
    "supplier_history_support",
    "supplier_left_censored",
    "supplier_no_previous_history",
)

# Приріст версії v3: історія взаємодії поточної пари (замовник, постачальник).
_V3_ADDED: tuple[str, ...] = (
    "pair_prior_count_90d",
    "pair_prior_value_kop_90d",
    "supplier_share_in_buyer_90d",
    "buyer_supplier_diversity_90d",
    "supplier_buyer_diversity_90d",
    "buyer_history_support_90d",
    "pair_window_censored_90d",
    "pair_prior_count_365d",
    "pair_prior_value_kop_365d",
    "supplier_share_in_buyer_365d",
    "buyer_supplier_diversity_365d",
    "supplier_buyer_diversity_365d",
    "buyer_history_support_365d",
    "pair_window_censored_365d",
    "pair_first_time",
    "pair_days_since_last",
)


def _rows(values: list[float | None], name: str = "x") -> list[dict[str, float | None]]:
    """Набір рядків з єдиною ознакою name."""
    return [{name: value} for value in values]


def _vocabulary() -> CategoryVocabulary:
    """Словник, підібраний на трьох значеннях навчального вікна."""
    return fit_category_vocabulary(["services", "goods", "works", "goods"], feature_name="category_code", version="v1")


def test_feature_space_when_label_external_then_keeps_label_source_features():
    # Arrange
    registry = _SYNTHETIC

    # Act
    names = feature_space(LabelProvenance.EXTERNAL, registry=registry)

    # Assert
    assert names == ("alpha_plain", "beta_leaky", "epsilon_enriched")


def test_feature_space_when_label_internal_then_drops_label_source_features():
    # Arrange
    registry = _SYNTHETIC

    # Act
    names = feature_space(LabelProvenance.INTERNAL, registry=registry)

    # Assert
    assert names == ("alpha_plain", "epsilon_enriched")


def test_feature_space_when_label_none_then_matches_external():
    # Arrange
    registry = _SYNTHETIC

    # Act
    names = feature_space(LabelProvenance.NONE, registry=registry)

    # Assert
    assert names == feature_space(LabelProvenance.EXTERNAL, registry=registry)


def test_feature_space_when_registry_has_precomputed_then_excluded_for_every_label():
    # Arrange
    registry = _SYNTHETIC

    # Act
    spaces = [feature_space(label, registry=registry) for label in LabelProvenance]

    # Assert
    assert all("gamma_precomputed" not in names and "delta_frozen" not in names for names in spaces)


def test_feature_space_when_registry_has_deferred_then_excluded_for_every_label():
    # Arrange
    registry = _SYNTHETIC

    # Act
    spaces = [feature_space(label, registry=registry) for label in LabelProvenance]

    # Assert
    assert all("zeta_deferred" not in names for names in spaces)


def test_feature_space_when_real_registry_and_external_then_returns_computed_block():
    # Arrange
    label = LabelProvenance.EXTERNAL

    # Act
    names = feature_space(label)

    # Assert
    assert names == (
        "distance_to_salient_threshold",
        "in_salient_band_1pct",
        "series_length",
        "series_sum_crosses_threshold",
        "buyer_hhi_window",
        "top_supplier_share_window",
        "top_supplier_share_cpv5_window",
        "december_weight",
        "q4_weight",
        "days_to_award",
        "supplier_age_days",
        "is_cross_region",
    )


def test_feature_space_when_real_registry_and_internal_then_keeps_only_neutral_features():
    # Arrange
    label = LabelProvenance.INTERNAL

    # Act
    names = feature_space(label)

    # Assert
    assert names == ("december_weight", "q4_weight", "days_to_award", "supplier_age_days", "is_cross_region")


def test_feature_space_when_real_registry_and_no_label_then_matches_external():
    # Arrange
    label = LabelProvenance.NONE

    # Act
    names = feature_space(label)

    # Assert
    assert names == feature_space(LabelProvenance.EXTERNAL)


def test_feature_space_when_registry_empty_then_returns_empty():
    # Arrange
    registry: dict[str, FeatureSpec] = {}

    # Act
    names = feature_space(LabelProvenance.EXTERNAL, registry=registry)

    # Assert
    assert names == ()


def test_feature_space_when_registry_only_precomputed_then_returns_empty():
    # Arrange
    registry = {"gamma_precomputed": _SYNTHETIC["gamma_precomputed"], "delta_frozen": _SYNTHETIC["delta_frozen"]}

    # Act
    names = feature_space(LabelProvenance.EXTERNAL, registry=registry)

    # Assert
    assert names == ()


def test_precomputed_names_when_real_registry_then_lists_kaggle_aggregates():
    # Arrange
    registry = FEATURES

    # Act
    names = precomputed_names(registry)

    # Assert
    assert names == (
        "competitive_rate",
        "single_bidder_rate",
        "avg_discount_pct",
        "total_awards",
        "total_value",
        "total_bids",
    )


def test_label_source_names_when_real_registry_then_lists_structural_features():
    # Arrange
    registry = FEATURES

    # Act
    names = label_source_names(registry)

    # Assert
    assert names == (
        "distance_to_salient_threshold",
        "in_salient_band_1pct",
        "distance_to_category_threshold",
        "in_category_band_1pct",
        "local_density_loo_ratio",
        "series_length",
        "series_sum_crosses_threshold",
        "buyer_hhi_window",
        "top_supplier_share_window",
        "top_supplier_share_cpv5_window",
        "amount_to_threshold_ratio",
        # Смуги відношення до порога несуть ту саму інформацію про близькість до порога, що й відношення.
        "threshold_band_lt_0_90",
        "threshold_band_0_90_1_00",
        "threshold_band_1_00_1_10",
        "threshold_band_1_10_1_25",
        "threshold_band_1_25_1_50",
        "threshold_band_ge_1_50",
        # Блок історії моніторингу похідний від того самого зовнішнього критерію, що й мітка ДАСУ.
        "audit_known_outcomes_365d",
        "audit_positive_outcomes_365d",
        "audit_laplace_rate_365d",
        "audit_published_conclusions_365d",
        "audit_days_since_last_conclusion",
        "audit_no_prior_audit",
        "audit_history_365d_censored",
        "competitive_rate",
        "single_bidder_rate",
        "avg_discount_pct",
        "total_awards",
        "total_value",
        "total_bids",
    )


def test_tier0_names_when_real_registry_then_drops_enriched_and_deferred_features():
    # Arrange
    registry = FEATURES

    # Act
    names = tier0_names(registry)

    # Assert
    assert "distance_to_category_threshold" not in names
    assert "in_category_band_1pct" not in names
    assert "local_density_loo_ratio" not in names
    assert "days_to_award" not in names
    assert "supplier_age_days" not in names
    assert "is_cross_region" not in names
    assert "distance_to_salient_threshold" in names


def test_tier0_names_when_synthetic_registry_then_keeps_only_unenriched_and_available():
    # Arrange
    registry = _SYNTHETIC

    # Act
    names = tier0_names(registry)

    # Assert
    assert names == ("alpha_plain", "beta_leaky", "gamma_precomputed", "delta_frozen")


def test_fit_robust_scaler_when_nine_values_then_median_and_iqr():
    # Arrange
    rows = _rows([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])

    # Act
    params = fit_robust_scaler(rows, ["x"], version="v1")

    # Assert
    assert params.centers["x"] == 5.0
    assert params.scales["x"] == 4.0
    assert params.n_fit_rows == 9
    assert params.n_observed["x"] == 9
    assert params.feature_names == ("x",)
    assert params.version == "v1"


def test_fit_robust_scaler_when_four_values_then_interpolated_iqr():
    # Arrange
    rows = _rows([10.0, 20.0, 30.0, 40.0])

    # Act
    params = fit_robust_scaler(rows, ["x"], version="v1")

    # Assert
    assert params.centers["x"] == 25.0
    assert params.scales["x"] == 15.0


def test_fit_robust_scaler_when_values_contain_none_then_none_ignored():
    # Arrange
    rows = _rows([1.0, 2.0, None, 3.0, 4.0, 5.0, 6.0, 7.0, None, 8.0, 9.0])

    # Act
    params = fit_robust_scaler(rows, ["x"], version="v1")

    # Assert
    assert params.centers["x"] == 5.0
    assert params.scales["x"] == 4.0
    assert params.n_fit_rows == 11
    assert params.n_observed["x"] == 9


def test_fit_robust_scaler_when_several_features_then_each_fitted_independently():
    # Arrange
    rows: list[dict[str, float | None]] = [
        {"x": 1.0, "y": 10.0},
        {"x": 5.0, "y": 20.0},
        {"x": 9.0, "y": 30.0},
        {"x": 3.0, "y": 40.0},
    ]

    # Act
    params = fit_robust_scaler(rows, ["x", "y"], version="v1")

    # Assert
    assert params.centers == {"x": 4.0, "y": 25.0}
    assert params.scales == {"x": 3.5, "y": 15.0}
    assert params.n_observed == {"x": 4, "y": 4}


def test_fit_robust_scaler_when_single_value_then_scale_one():
    # Arrange
    rows = _rows([7.0])

    # Act
    params = fit_robust_scaler(rows, ["x"], version="v1")

    # Assert
    assert params.centers["x"] == 7.0
    assert params.scales["x"] == 1.0


def test_fit_robust_scaler_when_all_values_equal_then_scale_one():
    # Arrange
    rows = _rows([5.0, 5.0, 5.0, 5.0])

    # Act
    params = fit_robust_scaler(rows, ["x"], version="v1")

    # Assert
    assert params.centers["x"] == 5.0
    assert params.scales["x"] == 1.0


def test_fit_robust_scaler_when_feature_absent_in_rows_then_neutral_params():
    # Arrange
    rows = _rows([1.0, 2.0, 3.0])

    # Act
    params = fit_robust_scaler(rows, ["x", "missing"], version="v1")

    # Assert
    assert params.centers["missing"] == 0.0
    assert params.scales["missing"] == 1.0
    assert params.n_observed["missing"] == 0


def test_fit_robust_scaler_when_column_sparse_then_n_observed_counts_values_not_rows():
    # Arrange: ознака збагаченого зрізу - три значення на десять поданих рядків
    rows: list[dict[str, float | None]] = [{"dense": 1.0, "sparse": None} for _ in range(7)]
    rows.extend({"dense": 2.0, "sparse": value} for value in (10.0, 20.0, 30.0))

    # Act
    params = fit_robust_scaler(rows, ["dense", "sparse"], version="v1")

    # Assert
    assert params.n_fit_rows == 10
    assert params.n_observed == {"dense": 10, "sparse": 3}


def test_fit_robust_scaler_when_column_empty_versus_constant_then_n_observed_separates_them():
    # Arrange: обидві ознаки дадуть масштаб 1.0, розрізняє їх лише лічильник спостережень
    rows: list[dict[str, float | None]] = [{"constant": 5.0, "empty": None} for _ in range(4)]

    # Act
    params = fit_robust_scaler(rows, ["constant", "empty"], version="v1")

    # Assert
    assert params.scales == {"constant": 1.0, "empty": 1.0}
    assert params.n_observed == {"constant": 4, "empty": 0}


def test_fit_robust_scaler_when_no_rows_then_neutral_params_and_zero_rows():
    # Arrange
    rows: list[dict[str, float | None]] = []

    # Act
    params = fit_robust_scaler(rows, ["x"], version="v1")

    # Assert
    assert params.centers["x"] == 0.0
    assert params.scales["x"] == 1.0
    assert params.n_fit_rows == 0


def test_apply_robust_scaler_when_value_present_then_centered_and_scaled():
    # Arrange
    params = fit_robust_scaler(_rows([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]), ["x"], version="v1")

    # Act
    scaled = apply_robust_scaler({"x": 9.0}, params)

    # Assert
    assert scaled == {"x": 1.0}


def test_apply_robust_scaler_when_value_below_center_then_negative():
    # Arrange
    params = fit_robust_scaler(_rows([10.0, 20.0, 30.0, 40.0]), ["x"], version="v1")

    # Act
    scaled = apply_robust_scaler({"x": 10.0}, params)

    # Assert
    assert scaled == {"x": -1.0}


def test_apply_robust_scaler_when_value_is_none_then_stays_none():
    # Arrange
    params = fit_robust_scaler(_rows([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]), ["x"], version="v1")

    # Act
    scaled = apply_robust_scaler({"x": None}, params)

    # Assert
    assert scaled == {"x": None}


def test_apply_robust_scaler_when_key_missing_then_none():
    # Arrange
    params = fit_robust_scaler(_rows([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]), ["x"], version="v1")

    # Act
    scaled = apply_robust_scaler({}, params)

    # Assert
    assert scaled == {"x": None}


def test_apply_robust_scaler_when_row_has_extra_key_then_extra_dropped():
    # Arrange
    params = fit_robust_scaler(_rows([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]), ["x"], version="v1")

    # Act
    scaled = apply_robust_scaler({"x": 5.0, "tender_id": 1.0}, params)

    # Assert
    assert scaled == {"x": 0.0}


def test_robust_scaler_to_dict_when_params_fitted_then_json_safe_and_sorted():
    # Arrange
    params = fit_robust_scaler(_rows([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]), ["x", "a"], version="v1")

    # Act
    payload = robust_scaler_to_dict(params)

    # Assert
    assert list(payload) == ["centers", "feature_names", "n_fit_rows", "n_observed", "scales", "version"]
    assert list(payload["centers"]) == ["a", "x"]
    assert list(payload["n_observed"]) == ["a", "x"]
    assert json.loads(json.dumps(payload)) == payload


def test_robust_scaler_from_dict_when_round_trip_then_params_identical():
    # Arrange
    params = fit_robust_scaler(_rows([10.0, 20.0, 30.0, 40.0]), ["x"], version="v3")

    # Act
    restored = robust_scaler_from_dict(json.loads(json.dumps(robust_scaler_to_dict(params))))

    # Assert
    assert restored == params


def test_robust_scaler_from_dict_when_feature_order_given_then_order_preserved():
    # Arrange
    payload = {
        "centers": {"a": 1.0, "b": 2.0},
        "feature_names": ["b", "a"],
        "n_fit_rows": 4,
        "n_observed": {"a": 4, "b": 2},
        "scales": {"a": 1.0, "b": 2.0},
        "version": "v2",
    }

    # Act
    params = robust_scaler_from_dict(payload)

    # Assert
    assert params.feature_names == ("b", "a")
    assert params.n_fit_rows == 4
    assert params.n_observed == {"a": 4, "b": 2}


def test_robust_scaler_from_dict_when_key_missing_then_schema_error():
    # Arrange
    payload = {"centers": {"a": 1.0}, "feature_names": ["a"], "version": "v1"}

    # Act / Assert
    with pytest.raises(SchemaError, match="scales"):
        robust_scaler_from_dict(payload)


def test_robust_scaler_from_dict_when_feature_without_center_then_schema_error():
    # Arrange
    payload = {
        "centers": {"a": 1.0},
        "feature_names": ["a", "b"],
        "n_fit_rows": 3,
        "n_observed": {"a": 3, "b": 3},
        "scales": {"a": 1.0, "b": 2.0},
        "version": "v1",
    }

    # Act / Assert
    with pytest.raises(SchemaError, match="b"):
        robust_scaler_from_dict(payload)


def test_robust_scaler_from_dict_when_feature_without_observation_count_then_schema_error():
    # Arrange
    payload = {
        "centers": {"a": 1.0, "b": 2.0},
        "feature_names": ["a", "b"],
        "n_fit_rows": 3,
        "n_observed": {"a": 3},
        "scales": {"a": 1.0, "b": 2.0},
        "version": "v1",
    }

    # Act / Assert
    with pytest.raises(SchemaError, match="лічильника"):
        robust_scaler_from_dict(payload)


def test_render_feature_registry_when_real_registry_then_lists_every_feature():
    # Arrange
    registry = FEATURES

    # Act
    text = render_feature_registry(registry)

    # Assert
    assert all(name in text for name in registry)
    assert all(spec.description in text for spec in registry.values())


def test_render_feature_registry_when_real_registry_then_states_all_exclusion_rules():
    # Arrange
    registry = FEATURES

    # Act
    text = render_feature_registry(registry)

    # Assert
    assert "Виключення з простору навчання" in text
    assert "source = precomputed" in text
    assert "deferred = true" in text
    assert "may_be_label_source = true" in text
    assert "LabelProvenance.INTERNAL" in text


def test_render_feature_registry_when_synthetic_registry_then_rules_name_dropped_features():
    # Arrange
    registry = _SYNTHETIC

    # Act
    lines = render_feature_registry(registry).splitlines()

    # Assert
    rule_one = next(line for line in lines if line.startswith("- Правило 1"))
    rule_two = next(line for line in lines if line.startswith("- Правило 2"))
    rule_three = next(line for line in lines if line.startswith("- Правило 3"))
    assert "gamma_precomputed" in rule_one and "delta_frozen" in rule_one
    assert "zeta_deferred" in rule_two and "alpha_plain" not in rule_two
    assert "beta_leaky" in rule_three and "alpha_plain" not in rule_three


def test_render_feature_registry_when_synthetic_registry_then_space_size_matches_filters():
    # Arrange: 6 записів, з них 2 precomputed і 1 deferred -> external 3, internal 2
    registry = _SYNTHETIC

    # Act
    text = render_feature_registry(registry)

    # Assert
    assert "Розмір простору: external - 3, internal - 2, none - 3." in text


def test_render_feature_registry_when_feature_deferred_then_column_present():
    # Arrange / Act
    text = render_feature_registry(FEATURES)

    # Assert
    assert "| deferred |" in text
    assert "| local_density_loo_ratio | threshold | computed | continuous | ні | так | так |" in text


def test_feature_spec_when_concentration_window_then_dating_annotated():
    # Arrange / Act
    dated = {name for name, spec in FEATURES.items() if spec.dating is not None}

    # Assert
    assert dated == {"buyer_hhi_window", "top_supplier_share_window", "top_supplier_share_cpv5_window"}
    assert all(FEATURES[name].dating and "regime_date" in FEATURES[name].dating for name in dated)
    assert all(FEATURES[name].dating and "діагностик" in FEATURES[name].dating for name in dated)


def test_render_feature_registry_when_feature_dated_then_column_and_note_present():
    # Arrange / Act
    text = render_feature_registry(FEATURES)

    # Assert
    assert "| dating |" in text
    assert "Колонка `dating`" in text
    assert "buyer_hhi_window" in text.split("Колонка `dating`", 1)[1].split("\n", 1)[0]
    assert "reports/metrics/dating_sensitivity.json" in text


def test_feature_space_when_default_version_then_matches_current_twelve():
    # Arrange
    label = LabelProvenance.EXTERNAL

    # Act
    names = feature_space(label)

    # Assert
    assert names == _CURRENT_12
    assert DEFAULT_FEATURE_SET_VERSION is FeatureSetVersion.V1


def test_feature_space_when_next_version_registered_then_default_version_unchanged():
    # Arrange
    registry = _SYNTHETIC_NEXT

    # Act
    names = feature_space(LabelProvenance.EXTERNAL, registry=registry)

    # Assert
    assert names == ("alpha_plain", "beta_leaky", "epsilon_enriched")
    assert feature_space(LabelProvenance.EXTERNAL, registry=_SYNTHETIC) == names


def test_feature_space_when_version_requested_explicitly_then_next_feature_included():
    # Arrange
    registry = _SYNTHETIC_NEXT

    # Act
    names = feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V2, registry=registry)

    # Assert
    assert names == ("alpha_plain", "beta_leaky", "epsilon_enriched", "eta_next")


def test_feature_space_when_version_next_and_registry_precomputed_then_still_excluded():
    # Arrange
    registry = _SYNTHETIC_NEXT

    # Act
    names = feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V2, registry=registry)

    # Assert
    assert "gamma_precomputed" not in names
    assert "delta_frozen" not in names


def test_feature_space_when_real_registry_and_version_next_then_adds_context_and_history():
    # Arrange
    label = LabelProvenance.EXTERNAL

    # Act
    names = feature_space(label, version=FeatureSetVersion.V2)

    # Assert
    assert names == (*_CURRENT_12, *_V2_ADDED)


def test_feature_space_when_real_registry_and_version_v3_then_adds_pair_history_block():
    # Arrange
    label = LabelProvenance.EXTERNAL

    # Act
    names = feature_space(label, version=FeatureSetVersion.V3)

    # Assert
    assert names == (*_CURRENT_12, *_V2_ADDED, *_V3_ADDED)


def test_feature_space_when_version_v2_then_pair_history_block_absent():
    # Arrange
    label = LabelProvenance.EXTERNAL

    # Act
    names = set(feature_space(label, version=FeatureSetVersion.V2))

    # Assert: склад уже випущеної версії від появи записів v3 не зсувається
    assert not names & set(_V3_ADDED)
    assert not set(feature_space(label)) & set(_V3_ADDED)


def test_feature_space_when_version_v3_and_internal_then_pair_history_block_kept():
    # Arrange
    label = LabelProvenance.INTERNAL

    # Act
    names = set(feature_space(label, version=FeatureSetVersion.V3))

    # Assert: жодна ознака пакета не є джерелом внутрішньої проксі-мітки
    assert set(_V3_ADDED) <= names


def test_pair_history_specs_when_registered_then_integer_money_and_no_enrichment():
    # Arrange
    specs = [FEATURES[name] for name in _V3_ADDED]

    # Act
    money = FEATURES["pair_prior_value_kop_90d"]

    # Assert: сума пари - цілі копійки, тому шкала лічильна, а не неперервна
    assert money.dtype is FeatureDtype.COUNT
    assert "копійк" in money.description
    assert all(spec.since is FeatureSetVersion.V3 for spec in specs)
    assert all(spec.group is FeatureGroup.PAIR_HISTORY for spec in specs)
    assert all(spec.requires_enrichment is False for spec in specs)
    assert all(spec.may_be_label_source is False for spec in specs)
    assert all(spec.source is FeatureSource.COMPUTED for spec in specs)


def test_pair_history_specs_when_share_and_gap_registered_then_continuous_scale():
    # Arrange / Act
    share = FEATURES["supplier_share_in_buyer_90d"]
    gap = FEATURES["pair_days_since_last"]

    # Assert
    assert share.dtype is FeatureDtype.CONTINUOUS
    assert gap.dtype is FeatureDtype.CONTINUOUS
    assert FEATURES["pair_first_time"].dtype is FeatureDtype.BINARY
    assert FEATURES["pair_window_censored_365d"].dtype is FeatureDtype.BINARY


def test_feature_space_when_real_registry_and_version_next_and_internal_then_drops_threshold_ratio():
    # Arrange
    label = LabelProvenance.INTERNAL

    # Act
    names = feature_space(label, version=FeatureSetVersion.V2)

    # Assert
    assert "amount_to_threshold_ratio" not in names
    assert "log_amount" in names
    assert "supplier_observed_age_days" in names


def test_feature_space_when_real_registry_then_old_supplier_age_kept_separately():
    # Arrange
    names = feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V2)

    # Assert
    assert "supplier_age_days" in names
    assert "supplier_observed_age_days" in names
    assert FEATURES["supplier_age_days"].requires_enrichment is True
    assert FEATURES["supplier_observed_age_days"].requires_enrichment is False


def test_feature_spec_when_since_not_given_then_first_version():
    # Arrange / Act
    spec = FEATURES["distance_to_salient_threshold"]

    # Assert
    assert spec.since is FeatureSetVersion.V1


def test_fit_category_vocabulary_when_train_values_given_then_codes_follow_reserved():
    # Arrange
    values = ["services", "goods", "works", "goods"]

    # Act
    vocabulary = fit_category_vocabulary(values, feature_name="category_code", version="v1")

    # Assert
    assert vocabulary.codes == {"goods": 3, "services": 4, "works": 5}
    assert vocabulary.n_fit_rows == 4
    assert vocabulary.n_observed == 4
    assert vocabulary.feature_name == "category_code"
    assert vocabulary.version == "v1"


def test_fit_category_vocabulary_when_input_order_differs_then_codes_identical():
    # Arrange
    forward = ["goods", "services", "works"]
    backward = ["works", "services", "goods"]

    # Act
    first = fit_category_vocabulary(forward, feature_name="category_code", version="v1")
    second = fit_category_vocabulary(backward, feature_name="category_code", version="v1")

    # Assert
    assert first.codes == second.codes


def test_fit_category_vocabulary_when_values_missing_then_not_in_dictionary():
    # Arrange: порожнє значення - стан, а не категорія, тому коду в словнику не отримує
    values = ["goods", None, "", "   ", "goods"]

    # Act
    vocabulary = fit_category_vocabulary(values, feature_name="category_code", version="v1")

    # Assert
    assert vocabulary.codes == {"goods": 3}
    assert vocabulary.n_fit_rows == 5
    assert vocabulary.n_observed == 2


def test_fit_category_vocabulary_when_no_values_then_empty_dictionary():
    # Arrange
    values: list[str | None] = []

    # Act
    vocabulary = fit_category_vocabulary(values, feature_name="category_code", version="v1")

    # Assert
    assert vocabulary.codes == {}
    assert vocabulary.n_fit_rows == 0
    assert vocabulary.n_observed == 0


def test_encode_when_value_in_dictionary_then_fitted_code():
    # Arrange
    vocabulary = _vocabulary()

    # Act
    code = vocabulary.encode("works", enriched=True)

    # Assert
    assert code == 5


def test_encode_when_value_unseen_then_unknown_code():
    # Arrange
    vocabulary = _vocabulary()

    # Act
    code = vocabulary.encode("current_repair", enriched=True)

    # Assert
    assert code == RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN]


def test_encode_when_field_absent_in_enriched_row_then_absent_code():
    # Arrange
    vocabulary = _vocabulary()

    # Act
    code = vocabulary.encode(None, enriched=True)

    # Assert
    assert code == RESERVED_CATEGORY_CODES[CategoryState.ABSENT]


def test_encode_when_value_blank_in_enriched_row_then_absent_code():
    # Arrange
    vocabulary = _vocabulary()

    # Act
    code = vocabulary.encode("   ", enriched=True)

    # Assert
    assert code == RESERVED_CATEGORY_CODES[CategoryState.ABSENT]


def test_encode_when_row_not_enriched_then_structural_code():
    # Arrange
    vocabulary = _vocabulary()

    # Act
    code = vocabulary.encode(None, enriched=False)

    # Assert
    assert code == RESERVED_CATEGORY_CODES[CategoryState.NOT_ENRICHED]


def test_encode_when_three_missing_reasons_then_codes_differ():
    # Arrange
    vocabulary = _vocabulary()

    # Act
    codes = {
        vocabulary.encode("current_repair", enriched=True),
        vocabulary.encode(None, enriched=True),
        vocabulary.encode(None, enriched=False),
    }

    # Assert
    assert len(codes) == 3
    assert codes.isdisjoint(set(vocabulary.codes.values()))


def test_encode_when_value_given_for_not_enriched_row_then_schema_error():
    # Arrange
    vocabulary = _vocabulary()

    # Act / Assert
    with pytest.raises(SchemaError, match="незбагаченому"):
        vocabulary.encode("goods", enriched=False)


def test_category_vocabulary_to_dict_when_fitted_then_json_safe_and_sorted():
    # Arrange
    vocabulary = _vocabulary()

    # Act
    payload = category_vocabulary_to_dict(vocabulary)

    # Assert
    assert list(payload) == ["codes", "feature_name", "n_fit_rows", "n_observed", "reserved", "version"]
    assert list(payload["codes"]) == ["goods", "services", "works"]
    assert json.loads(json.dumps(payload)) == payload


def test_category_vocabulary_from_dict_when_round_trip_then_identical():
    # Arrange
    vocabulary = _vocabulary()

    # Act
    restored = category_vocabulary_from_dict(json.loads(json.dumps(category_vocabulary_to_dict(vocabulary))))

    # Assert
    assert restored == vocabulary


def test_category_vocabulary_from_dict_when_key_missing_then_schema_error():
    # Arrange
    payload = {"codes": {"goods": 3}, "feature_name": "category_code", "version": "v1"}

    # Act / Assert
    with pytest.raises(SchemaError, match="n_fit_rows"):
        category_vocabulary_from_dict(payload)


def test_category_vocabulary_from_dict_when_code_collides_with_reserved_then_schema_error():
    # Arrange
    payload = category_vocabulary_to_dict(_vocabulary())
    payload["codes"] = {"goods": RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN]}

    # Act / Assert
    with pytest.raises(SchemaError, match="зарезервован"):
        category_vocabulary_from_dict(payload)


def test_category_vocabulary_from_dict_when_reserved_layout_changed_then_schema_error():
    # Arrange: словник, підібраний за іншою розкладкою станів, мовчки переплутав би причини пропуску
    payload = category_vocabulary_to_dict(_vocabulary())
    payload["reserved"] = {"unknown": 1, "not_enriched": 0, "absent": 2}

    # Act / Assert
    with pytest.raises(SchemaError, match="стан"):
        category_vocabulary_from_dict(payload)


def test_category_vocabulary_from_dict_when_codes_duplicated_then_schema_error():
    # Arrange
    payload = category_vocabulary_to_dict(_vocabulary())
    payload["codes"] = {"goods": 3, "services": 3}

    # Act / Assert
    with pytest.raises(SchemaError, match="повторюються"):
        category_vocabulary_from_dict(payload)


def test_render_feature_registry_when_versioned_registry_then_version_column_and_rule():
    # Arrange
    registry = _SYNTHETIC_NEXT

    # Act
    text = render_feature_registry(registry)

    # Assert
    rule_four = next(line for line in text.splitlines() if line.startswith("- Правило 4"))
    assert "| since |" in text
    assert "eta_next" in rule_four
    assert "alpha_plain" not in rule_four


def test_render_feature_registry_when_registry_empty_then_header_without_rows():
    # Arrange
    registry: dict[str, FeatureSpec] = {}

    # Act
    text = render_feature_registry(registry)

    # Assert
    assert "| name | group | source | dtype |" in text
    assert "- Правило 1" in text
