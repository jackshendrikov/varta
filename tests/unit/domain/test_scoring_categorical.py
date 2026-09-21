import numpy as np
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.scoring.categorical import (
    categorical_column_indices,
    fold_seen_category_codes,
    map_unseen_categories_to_unknown,
)

# Перша колонка неперервна, дві інші - категорійні коди словника; порядок задає позиції в матриці.
_NAMES = ("distance_to_salient_threshold", "cpv2_code", "month")
_CATEGORICAL = ("cpv2_code", "month")


def _train():
    """Train-матриця фолду: у cpv2_code бачені коди 3 і 4, у month - 5 і 7."""
    return np.array([[0.5, 3.0, 5.0], [0.7, 4.0, 5.0], [0.1, 3.0, 7.0], [0.9, 4.0, 7.0]], dtype=np.float64)


def test_seen_codes_when_train_column_has_two_values_then_set_of_those_codes():
    # Arrange
    train = _train()

    # Act
    seen = fold_seen_category_codes(train, feature_names=_NAMES, categorical_features=_CATEGORICAL)

    # Assert
    assert seen == {"cpv2_code": frozenset({3, 4}), "month": frozenset({5, 7})}


def test_seen_codes_when_train_column_holds_reserved_states_then_they_are_collected_as_codes():
    # Arrange: 0/1/2 - unknown/not_enriched/absent, у train вони звичайні категорії
    train = np.array([[0.5, 0.0, 5.0], [0.5, 1.0, 5.0], [0.5, 2.0, 5.0]], dtype=np.float64)

    # Act
    seen = fold_seen_category_codes(train, feature_names=_NAMES, categorical_features=("cpv2_code",))

    # Assert
    assert seen == {"cpv2_code": frozenset({0, 1, 2})}


def test_seen_codes_when_train_column_has_nan_then_nan_is_not_a_code():
    # Arrange
    train = np.array([[0.5, 3.0, 5.0], [0.5, np.nan, 5.0]], dtype=np.float64)

    # Act
    seen = fold_seen_category_codes(train, feature_names=_NAMES, categorical_features=("cpv2_code",))

    # Assert
    assert seen == {"cpv2_code": frozenset({3})}


def test_seen_codes_when_no_categorical_features_named_then_mapping_is_empty():
    # Arrange
    train = _train()

    # Act
    seen = fold_seen_category_codes(train, feature_names=_NAMES, categorical_features=())

    # Assert
    assert seen == {}


def test_remap_when_validation_code_absent_from_train_then_replaced_with_unknown_zero():
    # Arrange: код 9 у train фолду не траплявся, глобальний словник підібраний поза фолдом
    seen = fold_seen_category_codes(_train(), feature_names=_NAMES, categorical_features=_CATEGORICAL)
    validation = np.array([[0.3, 9.0, 5.0]], dtype=np.float64)

    # Act
    mapped = map_unseen_categories_to_unknown(validation, feature_names=_NAMES, seen_codes=seen)

    # Assert
    assert mapped.tolist() == [[0.3, 0.0, 5.0]]


def test_remap_when_validation_code_seen_in_train_then_left_unchanged():
    # Arrange
    seen = fold_seen_category_codes(_train(), feature_names=_NAMES, categorical_features=_CATEGORICAL)
    validation = np.array([[0.3, 4.0, 7.0]], dtype=np.float64)

    # Act
    mapped = map_unseen_categories_to_unknown(validation, feature_names=_NAMES, seen_codes=seen)

    # Assert
    assert mapped.tolist() == [[0.3, 4.0, 7.0]]


def test_remap_when_reserved_state_code_unseen_in_train_then_left_unchanged():
    # Arrange: not_enriched і absent - самостійні стани, зведення їх до unknown склеїло б різні причини
    seen = {"cpv2_code": frozenset({3, 4})}
    validation = np.array([[0.3, 1.0, 5.0], [0.3, 2.0, 5.0], [0.3, 0.0, 5.0]], dtype=np.float64)

    # Act
    mapped = map_unseen_categories_to_unknown(validation, feature_names=_NAMES, seen_codes=seen)

    # Assert
    assert mapped[:, 1].tolist() == [1.0, 2.0, 0.0]


def test_remap_when_applied_to_its_own_train_matrix_then_values_identical():
    # Arrange: усі коди train за побудовою бачені, тож перекодування на ньому - тотожність
    train = _train()
    seen = fold_seen_category_codes(train, feature_names=_NAMES, categorical_features=_CATEGORICAL)

    # Act
    mapped = map_unseen_categories_to_unknown(train, feature_names=_NAMES, seen_codes=seen)

    # Assert
    assert np.array_equal(mapped, train)


def test_remap_when_called_then_input_matrix_not_mutated():
    # Arrange
    validation = np.array([[0.3, 9.0, 5.0]], dtype=np.float64)
    original = validation.copy()

    # Act
    map_unseen_categories_to_unknown(validation, feature_names=_NAMES, seen_codes={"cpv2_code": frozenset({3})})

    # Assert
    assert np.array_equal(validation, original)


def test_remap_when_categorical_value_is_nan_then_nan_preserved():
    # Arrange: пропуск категорії - не небачений код; LightGBM обробляє його власним механізмом
    validation = np.array([[0.3, np.nan, 5.0]], dtype=np.float64)

    # Act
    mapped = map_unseen_categories_to_unknown(
        validation, feature_names=_NAMES, seen_codes={"cpv2_code": frozenset({3})}
    )

    # Assert
    assert bool(np.isnan(mapped[0, 1]))


def test_remap_when_column_is_not_categorical_then_values_left_unchanged():
    # Arrange: неперервна колонка не має словника, її значення поза train - норма
    validation = np.array([[42.5, 3.0, 5.0]], dtype=np.float64)

    # Act
    mapped = map_unseen_categories_to_unknown(
        validation, feature_names=_NAMES, seen_codes={"cpv2_code": frozenset({3}), "month": frozenset({5})}
    )

    # Assert
    assert float(mapped[0, 0]) == 42.5


def test_remap_when_no_categorical_features_named_then_matrix_returned_unchanged():
    # Arrange
    validation = np.array([[0.3, 9.0, 5.0]], dtype=np.float64)

    # Act
    mapped = map_unseen_categories_to_unknown(validation, feature_names=_NAMES, seen_codes={})

    # Assert
    assert np.array_equal(mapped, validation)


def test_remap_when_called_twice_then_results_bitwise_identical():
    # Arrange: фолд-локальне перекодування входить у відтворюваний прогін, тож детермінізм обов'язковий
    seen = fold_seen_category_codes(_train(), feature_names=_NAMES, categorical_features=_CATEGORICAL)
    validation = np.array([[0.3, 9.0, 11.0], [0.4, 3.0, 5.0]], dtype=np.float64)

    # Act
    first = map_unseen_categories_to_unknown(validation, feature_names=_NAMES, seen_codes=seen)
    second = map_unseen_categories_to_unknown(validation, feature_names=_NAMES, seen_codes=seen)

    # Assert
    assert np.array_equal(first, second)


def test_seen_codes_when_categorical_name_absent_from_feature_names_then_scoring_error():
    # Arrange
    train = _train()

    # Act / Assert
    with pytest.raises(ScoringError, match="method_code"):
        fold_seen_category_codes(train, feature_names=_NAMES, categorical_features=("method_code",))


def test_remap_when_seen_codes_name_absent_from_feature_names_then_scoring_error():
    # Arrange
    validation = np.array([[0.3, 9.0, 5.0]], dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError, match="method_code"):
        map_unseen_categories_to_unknown(validation, feature_names=_NAMES, seen_codes={"method_code": frozenset({3})})


def test_seen_codes_when_matrix_column_count_differs_from_feature_names_then_scoring_error():
    # Arrange: зсув колонок зібрав би словник із чужої ознаки й не зламав би жодного прогону
    train = np.array([[0.5, 3.0], [0.7, 4.0]], dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError):
        fold_seen_category_codes(train, feature_names=_NAMES, categorical_features=("cpv2_code",))


def test_remap_when_matrix_column_count_differs_from_feature_names_then_scoring_error():
    # Arrange
    validation = np.array([[0.5, 3.0], [0.7, 4.0]], dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError):
        map_unseen_categories_to_unknown(validation, feature_names=_NAMES, seen_codes={"cpv2_code": frozenset({3})})


def test_seen_codes_when_categorical_value_is_fractional_then_scoring_error():
    # Arrange: дробове значення в колонці кодів означає, що туди потрапила нормована величина
    train = np.array([[0.5, 3.5, 5.0]], dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError, match="cpv2_code"):
        fold_seen_category_codes(train, feature_names=_NAMES, categorical_features=("cpv2_code",))


def test_remap_when_categorical_value_is_negative_then_scoring_error():
    # Arrange: коди словника починаються з нуля; від'ємне значення LightGBM мовчки вважав би пропуском
    validation = np.array([[0.5, -1.0, 5.0]], dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError, match="cpv2_code"):
        map_unseen_categories_to_unknown(validation, feature_names=_NAMES, seen_codes={"cpv2_code": frozenset({3})})


def test_column_indices_when_names_are_categorical_then_positions_in_feature_order():
    # Arrange
    names = _NAMES

    # Act
    indices = categorical_column_indices(names, ("month", "cpv2_code"))

    # Assert: позиції беруться з порядку feature_names, а не з порядку переліку категорійних
    assert indices == (1, 2)


def test_column_indices_when_no_names_given_then_empty_tuple():
    # Arrange
    names = _NAMES

    # Act
    indices = categorical_column_indices(names, ())

    # Assert
    assert indices == ()


def test_column_indices_when_feature_is_continuous_in_registry_then_scoring_error():
    # Arrange: неперервну величину, оголошену категорійною, LightGBM розбив би на категорії-значення
    names = _NAMES

    # Act / Assert
    with pytest.raises(ScoringError, match="distance_to_salient_threshold"):
        categorical_column_indices(names, ("distance_to_salient_threshold",))
