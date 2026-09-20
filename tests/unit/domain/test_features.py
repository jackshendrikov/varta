import json

import pytest

from varta.core.exceptions import SchemaError
from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    FeatureGroup,
    FeatureSource,
    FeatureSpec,
    LabelProvenance,
    apply_robust_scaler,
    feature_space,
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


def _rows(values: list[float | None], name: str = "x") -> list[dict[str, float | None]]:
    """Набір рядків з єдиною ознакою name."""
    return [{name: value} for value in values]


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


def test_render_feature_registry_when_registry_empty_then_header_without_rows():
    # Arrange
    registry: dict[str, FeatureSpec] = {}

    # Act
    text = render_feature_registry(registry)

    # Assert
    assert "| name | group | source | dtype |" in text
    assert "- Правило 1" in text
