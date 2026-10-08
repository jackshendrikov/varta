from varta.domain.features import (
    DEFAULT_FEATURE_SET_VERSION,
    FEATURES,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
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
    # Блок audit_history теж відкладений: конвеєр ind_tender його не наповнює, значення рахує окремий
    # pilot-білдер фінального bounded-експерименту скорингу, тому в простір навчання жодної
    # замороженої моделі ці колонки не входять.
    assert deferred == {
        "distance_to_category_threshold",
        "in_category_band_1pct",
        "local_density_loo_ratio",
        "audit_known_outcomes_365d",
        "audit_positive_outcomes_365d",
        "audit_laplace_rate_365d",
        "audit_published_conclusions_365d",
        "audit_days_since_last_conclusion",
        "audit_no_prior_audit",
        "audit_history_365d_censored",
    }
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
    assert all(isinstance(spec.since, FeatureSetVersion) for spec in registry.values())


def test_released_feature_set_version_not_shifted_by_new_registry_entries():
    # Arrange
    released = {label: set(feature_space(label)) for label in LabelProvenance}

    # Act
    next_version = {label: set(feature_space(label, version=FeatureSetVersion.V2)) for label in LabelProvenance}

    # Assert
    assert len(released[LabelProvenance.EXTERNAL]) == 12
    assert all(released[label] <= next_version[label] for label in LabelProvenance)
    assert all(
        name not in released[LabelProvenance.EXTERNAL]
        for name, spec in FEATURES.items()
        if spec.since is not DEFAULT_FEATURE_SET_VERSION
    )


def test_every_declared_feature_set_version_resolves_to_a_space():
    # Arrange
    versions = list(FeatureSetVersion)

    # Act: оголошена, але не внесена в порядок випуску версія тут падає, а не тихо дає порожній простір
    sizes = {version: len(feature_space(LabelProvenance.EXTERNAL, version=version)) for version in versions}

    # Assert
    assert sizes == {
        FeatureSetVersion.V1: 12,
        FeatureSetVersion.V2: 27,
        FeatureSetVersion.V3: 43,
        FeatureSetVersion.V4: 49,
    }


def test_categorical_features_belong_to_context_and_are_dictionary_coded():
    # Arrange
    categorical = {name for name, spec in FEATURES.items() if spec.dtype is FeatureDtype.CATEGORICAL}

    # Act
    groups = {FEATURES[name].group for name in categorical}

    # Assert
    assert categorical == {
        "category_code",
        "cpv2_code",
        "cpv4_code",
        "method_code",
        "entity_kind_code",
        "disclosure_code",
        "month",
        "buyer_region_code",
    }
    assert groups == {FeatureGroup.CONTEXT}
    # Код категорійної колонки приходить зі словника; сирі значення в матрицю не потрапляють ніколи.
    assert all("словник" in FEATURES[name].description for name in categorical)


def test_rules_period_identifier_not_registered_as_predictor():
    # Arrange
    registry = FEATURES

    # Act
    names = set(registry) | set(feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V2))

    # Assert: ідентифікатор періоду правил - поле когорти; сталий у межах вікна, він описував би розбиття
    assert "threshold_period_id" not in names
    assert "regime_code" not in names


def test_supplier_history_block_available_without_enrichment():
    # Arrange
    history = {name for name, spec in FEATURES.items() if spec.group is FeatureGroup.SUPPLIER_HISTORY}

    # Act
    tier0 = set(tier0_names())

    # Assert
    assert history == {
        "supplier_observed_age_days",
        "supplier_history_support",
        "supplier_left_censored",
        "supplier_no_previous_history",
    }
    assert history <= tier0
    # Ознака не стверджує вік юрособи: відлік іде від першої появи в каркасі, а не від реєстрації.
    assert "спостереженої появи" in FEATURES["supplier_observed_age_days"].description
    assert FEATURES["supplier_age_days"].group is FeatureGroup.COUNTERPARTY


def test_pair_history_block_available_without_enrichment_and_released_in_third_version():
    # Arrange
    pair = {name for name, spec in FEATURES.items() if spec.group is FeatureGroup.PAIR_HISTORY}

    # Act
    tier0 = set(tier0_names())

    # Assert
    assert pair == {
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
    }
    assert pair <= tier0
    assert all(FEATURES[name].since is FeatureSetVersion.V3 for name in pair)
    assert not pair & set(label_source_names())


def test_pair_history_money_features_are_integer_kopecks():
    # Arrange
    money = {name for name in FEATURES if name.startswith("pair_prior_value_kop_")}

    # Act
    dtypes = {FEATURES[name].dtype for name in money}

    # Assert: ціла шкала в реєстрі фіксує, що сума пари не стає float ні в матриці, ні у вітрині
    assert money == {"pair_prior_value_kop_90d", "pair_prior_value_kop_365d"}
    assert dtypes == {FeatureDtype.COUNT}
    assert all("копійк" in FEATURES[name].description for name in money)
