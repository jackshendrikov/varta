import math
from fractions import Fraction
from typing import Any

import numpy as np
import polars as pl
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, FeatureDtype
from varta.domain.scoring.support import SUPPORT_MODEL_FEATURES, ModelSupport, support_design_columns, support_exclusion
from varta.services.analysis.model_development.support import fit_support_preprocessor, in_support_expr, support_bounds

_P1 = Fraction(1, 100)
_P99 = Fraction(99, 100)
_SUPPORT = ModelSupport(min_value_kop=1_000_000, max_value_kop=100_000_000)
_CATEGORICAL = tuple(name for name in SUPPORT_MODEL_FEATURES if FEATURES[name].dtype is FeatureDtype.CATEGORICAL)


def _dtype(name: str) -> Any:
    spec = FEATURES[name]
    if spec.dtype is FeatureDtype.CATEGORICAL:
        return pl.Int32
    if spec.dtype is FeatureDtype.BINARY:
        return pl.Int8
    if spec.dtype is FeatureDtype.COUNT:
        return pl.Int64
    return pl.Float64


def _frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Рядки з усіма ознаками підтримки; не задані явно ознаки мають сталі значення."""
    schema: dict[str, Any] = {"tender_value_kop": pl.Int64, "currency": pl.String, "disclosure": pl.String}
    schema.update({name: _dtype(name) for name in SUPPORT_MODEL_FEATURES if name != "log_amount"})
    defaults: dict[str, Any] = {"tender_value_kop": 5_000_000, "currency": "UAH", "disclosure": "mandatory"}
    for name in SUPPORT_MODEL_FEATURES:
        if name == "log_amount":
            continue
        dtype = FEATURES[name].dtype
        defaults[name] = 3 if dtype is FeatureDtype.CATEGORICAL else (0 if dtype is FeatureDtype.BINARY else 1.0)
        if dtype is FeatureDtype.COUNT:
            defaults[name] = 1
    return pl.DataFrame([{**defaults, **row} for row in rows], schema=schema)


def _train() -> pl.DataFrame:
    values = [2_000_000, 4_000_000, 6_000_000, 8_000_000, 10_000_000]
    return _frame(
        [
            {
                "tender_value_kop": value,
                "category_code": 3 + index % 2,
                "cpv4_code": 10 + index,
                "series_length": index + 1,
                "audit_days_since_last_conclusion": float(10 * (index + 1)),
            }
            for index, value in enumerate(values)
        ]
    )


# ── межі підтримки ──────────────────────────────────────────────────────────


def test_support_bounds_when_values_one_to_101_then_lower_order_statistics():
    # Arrange: floor(0,01*100)=1 -> друге значення, floor(0,99*100)=99 -> сотое
    values = list(range(1, 102))

    # Act
    support = support_bounds(values, lower=_P1, upper=_P99)

    # Assert
    assert (support.min_value_kop, support.max_value_kop) == (2, 100)


def test_support_bounds_when_compared_with_numpy_lower_then_identical_on_random_kopiykas():
    # Arrange
    rng = np.random.default_rng(7)
    values = [int(value) for value in rng.integers(1, 10**11, size=4_321)]

    # Act
    support = support_bounds(values, lower=_P1, upper=_P99)

    # Assert: межа - наявна сума навчальних даних, без інтерполяції
    assert support.min_value_kop == int(np.quantile(values, 0.01, method="lower"))
    assert support.max_value_kop == int(np.quantile(values, 0.99, method="lower"))
    assert support.min_value_kop in values and support.max_value_kop in values


def test_support_bounds_when_single_value_then_degenerate_segment():
    # Arrange / Act
    support = support_bounds([7_000], lower=_P1, upper=_P99)

    # Assert
    assert (support.min_value_kop, support.max_value_kop) == (7_000, 7_000)


def test_support_bounds_when_no_values_then_scoring_error():
    # Arrange / Act / Assert
    with pytest.raises(ScoringError):
        support_bounds([], lower=_P1, upper=_P99)


@pytest.mark.parametrize("value", [None, 0, 999_999, 1_000_000, 50_000_000, 100_000_000, 100_000_001])
@pytest.mark.parametrize("currency", ["UAH", "USD", None])
@pytest.mark.parametrize("disclosure", ["mandatory", "voluntary", "deferred", None])
def test_in_support_expr_when_compared_with_domain_predicate_then_identical(
    value: int | None, currency: str | None, disclosure: str | None
):
    # Arrange
    frame = pl.DataFrame(
        {"tender_value_kop": [value], "currency": [currency], "disclosure": [disclosure]},
        schema={"tender_value_kop": pl.Int64, "currency": pl.String, "disclosure": pl.String},
    )

    # Act
    vectorized = frame.select(in_support_expr(_SUPPORT)).item()

    # Assert
    assert vectorized is (support_exclusion(value, currency, disclosure, _SUPPORT) is None)


# ── препроцесор ─────────────────────────────────────────────────────────────


def test_preprocessor_when_fitted_then_no_missing_columns_and_design_from_domain():
    # Arrange
    train = _train()

    # Act
    preprocessor = fit_support_preprocessor(train, SUPPORT_MODEL_FEATURES, support=_SUPPORT, block_id="t")

    # Assert
    expected = support_design_columns({name: preprocessor.category_levels[name] for name in _CATEGORICAL})
    assert preprocessor.output_feature_names == expected
    assert not [name for name in preprocessor.output_feature_names if name.endswith("__missing")]
    assert preprocessor.transform(train).shape == (train.height, len(expected))


def test_preprocessor_when_reserved_codes_in_train_then_they_get_no_column():
    # Arrange: 0, 1, 2 - невідомо, не збагачено, відсутнє
    train = _train().with_columns(pl.Series("entity_kind_code", [0, 1, 2, 3, 4], dtype=pl.Int32))

    # Act
    preprocessor = fit_support_preprocessor(train, SUPPORT_MODEL_FEATURES, support=_SUPPORT, block_id="t")

    # Assert
    assert preprocessor.category_levels["entity_kind_code"] == (3, 4)
    columns = [name for name in preprocessor.output_feature_names if name.startswith("entity_kind_code==")]
    assert columns == ["entity_kind_code==3", "entity_kind_code==4"]


def test_preprocessor_when_category_unseen_then_encoded_as_unknown_with_zero_block():
    # Arrange
    train = _train()
    preprocessor = fit_support_preprocessor(train, SUPPORT_MODEL_FEATURES, support=_SUPPORT, block_id="t")
    unseen = _frame([{"cpv4_code": 999}])
    unknown = _frame([{"cpv4_code": 0}])

    # Act
    mapped = preprocessor.encode_categories(unseen).get_column("cpv4_code").to_list()
    unseen_row = preprocessor.transform(unseen)
    unknown_row = preprocessor.transform(unknown)

    # Assert
    assert mapped == [0]
    np.testing.assert_array_equal(unseen_row, unknown_row)
    block = [index for index, name in enumerate(preprocessor.output_feature_names) if name.startswith("cpv4_code==")]
    assert unseen_row[0, block].sum() == 0.0


def test_preprocessor_when_numeric_missing_then_imputed_at_train_median_without_flag():
    # Arrange
    train = _train()
    preprocessor = fit_support_preprocessor(train, SUPPORT_MODEL_FEATURES, support=_SUPPORT, block_id="t")
    missing = _frame([{"audit_days_since_last_conclusion": None}])
    position = preprocessor.output_feature_names.index("audit_days_since_last_conclusion")

    # Act
    row = preprocessor.transform(missing)

    # Assert: після масштабування медіана навчальної частини дорівнює нулю
    assert row[0, position] == 0.0


def test_preprocessor_when_fitted_then_scaling_uses_train_median_and_iqr_only():
    # Arrange: навчальні суми 20, 40, 60, 80, 100 тис. грн
    train = _train()
    logs = [math.log1p(value / 100) for value in (2_000_000, 4_000_000, 6_000_000, 8_000_000, 10_000_000)]
    q25, q75 = np.quantile(logs, [0.25, 0.75])
    evaluation = _frame([{"tender_value_kop": 6_000_000}])

    # Act
    preprocessor = fit_support_preprocessor(train, SUPPORT_MODEL_FEATURES, support=_SUPPORT, block_id="t")
    shifted = fit_support_preprocessor(
        pl.concat([train, _frame([{"tender_value_kop": 90_000_000}])]),
        SUPPORT_MODEL_FEATURES,
        support=_SUPPORT,
        block_id="t",
    )

    # Assert
    assert preprocessor.scaler.centers["log_amount"] == pytest.approx(logs[2])
    assert preprocessor.scaler.scales["log_amount"] == pytest.approx(q75 - q25)
    assert preprocessor.transform(evaluation)[0, 0] == pytest.approx(0.0)
    assert shifted.scaler.centers["log_amount"] != pytest.approx(logs[2])


def test_preprocessor_when_amount_outside_support_then_log_amount_winsorized_to_bound():
    # Arrange
    train = _train()
    preprocessor = fit_support_preprocessor(train, SUPPORT_MODEL_FEATURES, support=_SUPPORT, block_id="t")
    above = _frame([{"tender_value_kop": 10**12}])
    at_bound = _frame([{"tender_value_kop": _SUPPORT.max_value_kop}])

    # Act / Assert
    np.testing.assert_array_equal(preprocessor.transform(above), preprocessor.transform(at_bound))


def test_preprocessor_when_subset_of_features_then_columns_are_subset_of_full_design():
    # Arrange
    train = _train()
    subset = tuple(name for name in SUPPORT_MODEL_FEATURES if name not in {"entity_kind_code", "buyer_region_code"})

    # Act
    full = fit_support_preprocessor(train, SUPPORT_MODEL_FEATURES, support=_SUPPORT, block_id="t")
    reduced = fit_support_preprocessor(train, subset, support=_SUPPORT, block_id="t")

    # Assert
    assert set(reduced.output_feature_names) < set(full.output_feature_names)
    assert not [name for name in reduced.output_feature_names if name.startswith(("entity_kind", "buyer_region"))]
    assert [name for name in full.output_feature_names if name in set(reduced.output_feature_names)] == list(
        reduced.output_feature_names
    )


def test_preprocessor_when_feature_outside_support_specification_then_scoring_error():
    # Arrange
    train = _train().with_columns(pl.lit(3, dtype=pl.Int32).alias("month"))

    # Act / Assert
    with pytest.raises(ScoringError, match="month"):
        fit_support_preprocessor(train, (*SUPPORT_MODEL_FEATURES, "month"), support=_SUPPORT, block_id="t")
