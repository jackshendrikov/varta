import json

import numpy as np
import polars as pl
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, FeatureSetVersion, LabelProvenance, RobustScalerParams, feature_space
from varta.domain.scoring.gbm import GBMScorer
from varta.services.analysis.scoring import (
    ProtocolReport,
    _baseline_feature_names,
    _fit_block_scaler,
    _impute_and_scale,
    _monotone_constraints,
    _raw_matrix,
    feature_set_fingerprint,
    missingness_matrix,
    render_split_manifest_json,
)

_V1 = FeatureSetVersion.V1
_V2 = FeatureSetVersion.V2
_V2_NAMES = feature_space(LabelProvenance.EXTERNAL, version=_V2, registry=FEATURES)
_V1_NAMES = feature_space(LabelProvenance.EXTERNAL, version=_V1, registry=FEATURES)


def _scaler(names: tuple[str, ...]) -> RobustScalerParams:
    return RobustScalerParams(
        version="t",
        feature_names=names,
        centers=dict.fromkeys(names, 0.0),
        scales=dict.fromkeys(names, 1.0),
        n_observed=dict.fromkeys(names, 1),
        n_fit_rows=1,
    )


def test_monotone_constraints_when_new_feature_has_no_weight_then_unconstrained() -> None:
    names = ("series_length", "cpv4_code", "log_amount")

    constraints = _monotone_constraints(names, {"series_length": 0.4})

    assert constraints == (1, 0, 0)


def test_monotone_constraints_when_v1_feature_has_no_weight_then_still_error() -> None:
    with pytest.raises(ScoringError, match="series_length"):
        _monotone_constraints(("series_length", "cpv4_code"), {})


def test_baseline_feature_names_when_v2_space_then_only_v1_members_in_order() -> None:
    assert _baseline_feature_names(_V2_NAMES) == _V1_NAMES
    assert _baseline_feature_names(_V1_NAMES) == _V1_NAMES


def test_impute_and_scale_when_categorical_and_binary_new_then_codes_kept_and_null_filled() -> None:
    frame = pl.DataFrame(
        {
            "cpv4_code": pl.Series([5, None, 0], dtype=pl.Int32),
            "supplier_left_censored": pl.Series([1, None, 0], dtype=pl.Int8),
            "series_length": pl.Series([2, None, 3], dtype=pl.Int64),
        }
    )

    matrix = _impute_and_scale(
        frame, ("cpv4_code", "supplier_left_censored", "series_length"), _scaler(("series_length",))
    )

    assert matrix[:, 0].tolist() == [5.0, 0.0, 0.0]
    assert matrix[:, 1].tolist() == [1.0, 0.0, 0.0]
    assert matrix[1, 2] == 0.0


def test_impute_and_scale_when_new_continuous_outside_scaler_then_scoring_error() -> None:
    frame = pl.DataFrame({"log_amount": [1.0]})

    with pytest.raises(ScoringError, match="log_amount"):
        _impute_and_scale(frame, ("log_amount",), _scaler(()))


def test_fit_block_scaler_when_categorical_in_space_then_not_scaled() -> None:
    train = pl.DataFrame(
        {
            "series_length": pl.Series([1, 2, 3], dtype=pl.Int64),
            "cpv4_code": pl.Series([3, 4, 5], dtype=pl.Int32),
            "supplier_left_censored": pl.Series([0, 1, 0], dtype=pl.Int8),
        }
    )

    params = _fit_block_scaler(train, ("series_length", "cpv4_code", "supplier_left_censored"), block_id="b")

    assert params.feature_names == ("series_length",)


def test_raw_matrix_when_categorical_then_float_codes_and_null_is_nan() -> None:
    frame = pl.DataFrame({"cpv4_code": pl.Series([4, None], dtype=pl.Int32)})

    matrix = _raw_matrix(frame, ("cpv4_code",))

    assert matrix[0, 0] == 4.0
    assert np.isnan(matrix[1, 0])


def test_missingness_matrix_when_mixed_dtypes_then_marks_filled_one_and_missing_zero() -> None:
    frame = pl.DataFrame(
        {
            "log_amount": [1.5, None, 0.0],
            "cpv4_code": pl.Series([7, 1, 2], dtype=pl.Int32),
            "supplier_left_censored": pl.Series([1, None, 0], dtype=pl.Int8),
        }
    )

    matrix = missingness_matrix(frame, ("log_amount", "cpv4_code", "supplier_left_censored"))

    assert matrix.tolist() == [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 1.0]]


def test_missingness_matrix_when_categorical_unknown_code_then_counted_as_missing() -> None:
    frame = pl.DataFrame({"cpv2_code": pl.Series([0, 3], dtype=pl.Int32)})

    matrix = missingness_matrix(frame, ("cpv2_code",))

    assert matrix.tolist() == [[0.0], [1.0]]


def test_feature_set_fingerprint_when_same_input_then_stable_and_sensitive_to_order_and_version() -> None:
    first = feature_set_fingerprint(_V2_NAMES, _V2)

    assert first == feature_set_fingerprint(_V2_NAMES, _V2)
    assert len(first) == 64
    assert first != feature_set_fingerprint(tuple(reversed(_V2_NAMES)), _V2)
    assert first != feature_set_fingerprint(_V2_NAMES, _V1)
    assert first != feature_set_fingerprint(_V1_NAMES, _V2)


def test_gbm_when_v2_names_then_allowed_only_with_matching_version() -> None:
    GBMScorer(_V2_NAMES, random_state=1, feature_set_version=_V2)

    with pytest.raises(ScoringError, match="cpv4_code"):
        GBMScorer(_V2_NAMES, random_state=1)


def test_split_manifest_when_report_rendered_then_version_and_fingerprint_present() -> None:
    report = ProtocolReport(
        feature_names=_V2_NAMES,
        manifest=(),
        blocks=(),
        practical_delta_auc=0.02,
        evaluation_label_basis="retrospective_final",
        additive_logistic_c=0.01,
        additive_class_weight="balanced",
        feature_set_version=_V2.value,
    )

    payload = json.loads(render_split_manifest_json(report))

    assert payload["feature_set_version"] == "v2"
    assert payload["feature_fingerprint"] == feature_set_fingerprint(_V2_NAMES, _V2)
