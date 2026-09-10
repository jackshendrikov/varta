from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    FeatureGroup,
    FeatureSource,
    LabelProvenance,
    feature_space,
    label_source_names,
    precomputed_names,
    tier0_names,
)


def test_precomputed_features_excluded_from_every_label_provenance():
    # Arrange
    forbidden = {name for name, spec in FEATURES.items() if spec.source is FeatureSource.PRECOMPUTED}

    # Act
    spaces = {label: set(feature_space(label)) for label in LabelProvenance}

    # Assert
    assert forbidden, "реєстр без жодного precomputed-запису не доводить заборону"
    assert all(not (names & forbidden) for names in spaces.values())


def test_deferred_features_excluded_from_every_label_provenance():
    # Arrange
    deferred = {name for name, spec in FEATURES.items() if spec.deferred}

    # Act
    spaces = {label: set(feature_space(label)) for label in LabelProvenance}

    # Assert
    assert deferred == {"distance_to_category_threshold", "in_category_band_1pct", "local_density_loo_ratio"}
    assert all(not (names & deferred) for names in spaces.values())


def test_internal_label_space_drops_label_source_features():
    # Arrange
    label_sources = set(label_source_names())

    # Act
    names = set(feature_space(LabelProvenance.INTERNAL))

    # Assert
    assert label_sources, "реєстр без жодної ознаки-джерела мітки не доводить фільтр"
    assert not (names & label_sources)


def test_external_label_space_keeps_threshold_block():
    # Arrange
    label = LabelProvenance.EXTERNAL

    # Act
    names = set(feature_space(label))

    # Assert
    assert "distance_to_salient_threshold" in names
    assert FEATURES["distance_to_salient_threshold"].may_be_label_source is True


def test_registry_entries_wellformed():
    # Arrange
    registry = FEATURES

    # Act
    descriptions = [spec.description.strip() for spec in registry.values()]

    # Assert
    assert len(set(registry)) == len(registry)
    assert all(isinstance(spec.group, FeatureGroup) for spec in registry.values())
    assert all(isinstance(spec.source, FeatureSource) for spec in registry.values())
    assert all(isinstance(spec.dtype, FeatureDtype) for spec in registry.values())
    assert all(descriptions)
    # Відкладена ознака не має значень, тому в переліку доступних на суцільній сукупності її бути не може.
    assert not {name for name, spec in registry.items() if spec.deferred} & set(tier0_names())
    assert set(precomputed_names()) == {
        "competitive_rate",
        "single_bidder_rate",
        "avg_discount_pct",
        "total_awards",
        "total_value",
        "total_bids",
    }
