import inspect
from datetime import date

import numpy as np
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, FeatureSetVersion, LabelProvenance, feature_space
from varta.domain.scoring.gbm import GBM_DEFAULT_PARAMS, ClassWeight, GBMScorer, balanced_scale_pos_weight

_EXTERNAL = feature_space(LabelProvenance.EXTERNAL, registry=FEATURES)
_NAMES = _EXTERNAL[:3]
# Категорійні коди живуть у блоці контексту, тобто в другій версії простору ознак.
_CAT_NAMES = ("distance_to_salient_threshold", "cpv2_code", "in_salient_band_1pct")
_CODE_COLUMN = 1
_N_CODES = 10
_ROWS_PER_CODE = 100
_CODE_ROWS = _N_CODES * _ROWS_PER_CODE

# поріг застосовності моделі: навчальне вікно починається 19.10.2022 - та сама дата, що захардкоджена в gbm.py
# як _TRAIN_WINDOW_FLOOR (не параметр конструктора, рев'ю прогону скорингу: межу, яку можна передати
# ззовні, можна й забути передати).
_MIN_TRAIN_DATE = date(2022, 10, 19)
_ROWS = 120
_VAL_ROWS = 60
_ES_ROUNDS = 5
_ES_N_ESTIMATORS = 50


def _separable():
    """Матриця, у якій знак першої колонки повністю визначає мітку."""
    x = np.random.default_rng(19).normal(size=(_ROWS, len(_NAMES)))
    y = (x[:, 0] > 0.0).astype(np.int8)
    return x, y


def _imbalanced():
    """Матриця з ~10 % позитивного класу - порядок дисбалансу зовнішньої мітки ДАСУ."""
    x = np.random.default_rng(23).normal(size=(_ROWS, len(_NAMES)))
    y = (x[:, 0] > 1.2816).astype(np.int8)
    return x, y


def _ascending_grid(n_points: int = 40):
    """Сітка, де росте лише перша колонка, решта зафіксовані в нулі - для перевірки монотонності."""
    grid = np.zeros((n_points, len(_NAMES)), dtype=np.float64)
    grid[:, 0] = np.linspace(-2.5, 2.5, n_points)
    return grid


def _dates(on: date = date(2023, 6, 1), n_rows: int = _ROWS):
    """Однакова дата процедури для всіх рядків навчальної вибірки."""
    return [on] * n_rows


def _holdout(n_rows: int = _VAL_ROWS):
    """Валідаційний зріз із тим самим правилом мітки, що й _separable, але з іншого сіда."""
    x = np.random.default_rng(101).normal(size=(n_rows, len(_NAMES)))
    y = (x[:, 0] > 0.0).astype(np.int8)
    return x, y


def _dictionary_codes(n_rows_per_code: int = _ROWS_PER_CODE):
    """Десять кодів словника рівними групами; мітка - непарність коду, тобто підмножина без порядку.

    Одним числовим порогом {1,3,5,7,9} не виділяється, тому результат одного пенька прямо показує,
    чи дійшла колонка до LightGBM як категорійна.
    """
    codes = np.repeat(np.arange(_N_CODES, dtype=np.float64), n_rows_per_code)
    x = np.zeros((codes.size, len(_CAT_NAMES)), dtype=np.float64)
    x[:, _CODE_COLUMN] = codes
    return x, (codes.astype(np.int64) % 2 == 1).astype(np.int8)


def _one_positive_in_ten():
    """Рівно 12 позитивних міток на 120 рядків: відношення класів 108/12 = 9,0 рахується руками."""
    x = np.random.default_rng(23).normal(size=(_ROWS, len(_NAMES)))
    y = np.zeros(_ROWS, dtype=np.int8)
    y[np.argsort(x[:, 0])[-12:]] = 1
    return x, y


def _balanced_holdout(n_rows: int = _VAL_ROWS):
    """Валідаційний зріз із рівним поділом класів - інша частка позитивних, ніж у навчальній вибірці."""
    x = np.random.default_rng(101).normal(size=(n_rows, len(_NAMES)))
    y = np.zeros(n_rows, dtype=np.int8)
    y[np.argsort(x[:, 0])[n_rows // 2 :]] = 1
    return x, y


def _mixed_direction(per_cell: int = 40):
    """Перша ознака монотонно підвищує мітку, друга діє U-подібно: мітка 1 на обох краях її сітки."""
    cells = [(first, second) for first in (-1.0, 1.0) for second in (-2.0, -1.0, 0.0, 1.0, 2.0)]
    x = np.repeat(np.array([[first, second, 0.0] for first, second in cells], dtype=np.float64), per_cell, axis=0)
    return x, ((x[:, 0] > 0.0) | (np.abs(x[:, 1]) >= 2.0)).astype(np.int8)


def _free_feature_grid():
    """Сітка другої ознаки при зафіксованій першій - для ознаки з нульовим обмеженням."""
    grid = np.zeros((5, len(_NAMES)), dtype=np.float64)
    grid[:, 0] = -1.0
    grid[:, 1] = [-2.0, -1.0, 0.0, 1.0, 2.0]
    return grid


def _constrained_feature_grid():
    """Сітка першої ознаки при зафіксованій другій - для ознаки з обмеженням +1."""
    grid = np.zeros((2, len(_NAMES)), dtype=np.float64)
    grid[:, 0] = [-1.0, 1.0]
    return grid


def _conjunction(n_rows: int = 80):
    """Мітка - кон'юнкція двох бінарних ознак: пеньок бере лише одну, тож потрібні рівно два дерева."""
    quarter = n_rows // 4
    x = np.zeros((n_rows, len(_NAMES)), dtype=np.float64)
    x[:, 0] = np.repeat([-1.0, -1.0, 1.0, 1.0], quarter)
    x[:, 1] = np.repeat([-1.0, 1.0, -1.0, 1.0], quarter)
    return x, ((x[:, 0] > 0.0) & (x[:, 1] > 0.0)).astype(np.int8)


def test_gbm_when_feature_names_from_external_space_then_constructed():
    # Arrange
    names = _EXTERNAL

    # Act
    scorer = GBMScorer(names, random_state=42)

    # Assert
    assert scorer.feature_names == names


def test_gbm_when_feature_name_is_precomputed_aggregate_then_scoring_error():
    # Arrange: competitive_rate - агрегат Kaggle за весь період, у просторі зовнішньої мітки його немає.
    names = (*_NAMES, "competitive_rate")

    # Act / Assert
    with pytest.raises(ScoringError, match="competitive_rate"):
        GBMScorer(names, random_state=42)


def test_gbm_when_feature_name_is_deferred_column_then_scoring_error():
    # Arrange
    names = (*_NAMES, "distance_to_category_threshold")

    # Act / Assert
    with pytest.raises(ScoringError, match="distance_to_category_threshold"):
        GBMScorer(names, random_state=42)


def test_gbm_when_feature_name_absent_from_registry_then_scoring_error():
    # Arrange
    names = (*_NAMES, "unknown_feature")

    # Act / Assert
    with pytest.raises(ScoringError, match="unknown_feature"):
        GBMScorer(names, random_state=42)


def test_gbm_when_trained_on_separable_data_then_positive_class_scores_higher():
    # Arrange
    x, y = _separable()
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act
    scores = scorer.fit(x, y, dates=_dates()).score(x)

    # Assert
    assert scores[y == 1].mean() > scores[y == 0].mean()


def test_gbm_when_scored_then_values_are_probabilities():
    # Arrange
    x, y = _separable()
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act
    scores = scorer.fit(x, y, dates=_dates()).score(x)

    # Assert
    assert scores.shape == (_ROWS,) and float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0


def test_gbm_when_same_random_state_then_scores_identical():
    # Arrange
    x, y = _separable()
    first = GBMScorer(_NAMES, random_state=42).fit(x, y, dates=_dates())
    second = GBMScorer(_NAMES, random_state=42).fit(x, y, dates=_dates())

    # Act
    scores_first, scores_second = first.score(x), second.score(x)

    # Assert
    assert np.array_equal(scores_first, scores_second)


def test_gbm_when_fit_called_then_returns_self():
    # Arrange
    x, y = _separable()
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act
    fitted = scorer.fit(x, y, dates=_dates())

    # Assert
    assert fitted is scorer


def test_gbm_when_earliest_date_equals_min_train_date_then_fit_succeeds():
    # Arrange: межа включно - 19.10.2022 належить навчальному вікну.
    x, y = _separable()
    dates = [_MIN_TRAIN_DATE, *_dates(n_rows=_ROWS - 1)]
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act
    scores = scorer.fit(x, y, dates=dates).score(x)

    # Assert
    assert scores.shape == (_ROWS,)


def test_gbm_when_one_row_predates_min_train_date_then_scoring_error():
    # Arrange: один рядок на день раніше межі - решта вибірки валідна.
    x, y = _separable()
    dates = [date(2022, 10, 18), *_dates(n_rows=_ROWS - 1)]
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act / Assert
    with pytest.raises(ScoringError, match="2022-10-18"):
        scorer.fit(x, y, dates=dates)


def test_gbm_when_labels_missing_then_scoring_error():
    # Arrange
    x, _ = _separable()
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(x, None, dates=_dates())


def test_gbm_when_dates_shorter_than_matrix_then_scoring_error():
    # Arrange
    x, y = _separable()
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(x, y, dates=_dates(n_rows=_ROWS - 1))


def test_gbm_when_fit_matrix_has_extra_column_then_scoring_error():
    # Arrange
    _, y = _separable()
    wide = np.zeros((_ROWS, len(_NAMES) + 1), dtype=np.float64)
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(wide, y, dates=_dates())


# ── параметризація гіперпараметрів і вбудованих пріорів (переоцінка ваг скорингу) ─────────────


def test_gbm_when_new_kwargs_omitted_then_scores_match_previous_default_constants():
    # Arrange: дефолти конструктора мають дорівнювати константам модуля до переоцінки ваг скорингу - інакше
    # прогони до і після параметризації непорівнянні між собою.
    x, y = _separable()
    implicit = GBMScorer(_NAMES, random_state=42).fit(x, y, dates=_dates())
    explicit = GBMScorer(
        _NAMES,
        random_state=42,
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        reg_alpha=0.0,
        reg_lambda=0.0,
        scale_pos_weight=None,
        monotone_constraints=None,
    ).fit(x, y, dates=_dates())

    # Act
    implicit_scores, explicit_scores = implicit.score(x), explicit.score(x)

    # Assert
    assert np.array_equal(implicit_scores, explicit_scores)


def test_gbm_default_params_when_read_as_data_then_equal_constructor_defaults():
    # Arrange: коли підбір гіперпараметрів пропущено (замало мічених рядків для стратифікованої CV),
    # сервісний шар звітує GBM_DEFAULT_PARAMS як фактично використані значення фінального фіту.
    # Розбіжність із дефолтами конструктора зробила б звіт невідтворюваним, не зламавши жодного прогону.
    signature_defaults = {name: param.default for name, param in inspect.signature(GBMScorer).parameters.items()}

    # Act
    declared = dict(GBM_DEFAULT_PARAMS)

    # Assert
    assert declared == {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
    }
    assert declared == {name: signature_defaults[name] for name in declared}


def test_gbm_when_monotone_constraint_is_negative_then_scores_do_not_rise_with_feature():
    # Arrange: мітка зростає з першою колонкою, а обмеження задає протилежний напрям -
    # LightGBM зобов'язаний віддати немонотонно спадний відгук, попри сигнал у даних.
    x, y = _separable()
    scorer = GBMScorer(_NAMES, random_state=42, monotone_constraints=(-1, 0, 0))

    # Act
    scores = scorer.fit(x, y, dates=_dates()).score(_ascending_grid())

    # Assert
    assert np.all(np.diff(scores) <= 0.0)


def test_gbm_when_monotone_constraint_is_positive_then_scores_do_not_fall_with_feature():
    # Arrange
    x, y = _separable()
    scorer = GBMScorer(_NAMES, random_state=42, monotone_constraints=(1, 0, 0))

    # Act
    scores = scorer.fit(x, y, dates=_dates()).score(_ascending_grid())

    # Assert
    assert np.all(np.diff(scores) >= 0.0)


def test_gbm_when_scale_pos_weight_raised_then_positive_class_probability_grows():
    # Arrange: 10 % позитивного класу; вага класу має підняти ймовірність, не змінюючи порядку
    x, y = _imbalanced()
    plain = GBMScorer(_NAMES, random_state=42).fit(x, y, dates=_dates())
    weighted = GBMScorer(_NAMES, random_state=42, scale_pos_weight=9.0).fit(x, y, dates=_dates())

    # Act
    plain_scores, weighted_scores = plain.score(x), weighted.score(x)

    # Assert
    assert weighted_scores.mean() > plain_scores.mean()


def test_gbm_when_train_rows_permuted_then_scores_bitwise_identical():
    # Arrange: та сама навчальна вибірка у трьох перестановках, конфігурація як у продакшн-фіті
    # (scale_pos_weight + monotone_constraints). n_jobs=1 і deterministic=True роблять модель
    # порядково незалежною, тому сортування входу в сервісному шарі потрібне не заради GBM,
    # а заради IsolationForestScorer (test_scoring_isolation.py) - рев'ю переоцінки ваг скорингу, третій раунд.
    x, y = _imbalanced()
    config = {"scale_pos_weight": 9.0, "monotone_constraints": (1, 1, 1)}
    baseline = GBMScorer(_NAMES, random_state=42, **config).fit(x, y, dates=_dates()).score(x)

    # Act
    permuted = [
        GBMScorer(_NAMES, random_state=42, **config)
        .fit(x[order], y[order], dates=[_dates()[i] for i in order])
        .score(x)
        for order in (np.random.default_rng(seed).permutation(_ROWS) for seed in (1, 2, 3))
    ]

    # Assert
    for scores in permuted:
        assert np.array_equal(baseline, scores)


def test_gbm_when_regularisation_and_search_params_given_then_model_fits_and_returns_probabilities():
    # Arrange: повний набір нових kwargs разом - перевірка, що всі прокидаються в LGBMClassifier
    x, y = _separable()
    scorer = GBMScorer(
        _NAMES,
        random_state=42,
        n_estimators=100,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=10,
        reg_alpha=1.0,
        reg_lambda=0.1,
        scale_pos_weight=2.0,
        monotone_constraints=(1, 0, 0),
    )

    # Act
    scores = scorer.fit(x, y, dates=_dates()).score(x)

    # Assert
    assert scores.shape == (_ROWS,) and float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0


def test_gbm_when_monotone_constraints_length_differs_from_features_then_scoring_error():
    # Arrange: вектор обмежень позиційний - зайвий елемент зсуває напрям усіх наступних ознак
    with pytest.raises(ScoringError):
        GBMScorer(_NAMES, random_state=42, monotone_constraints=(1, 0))


def test_gbm_when_score_matrix_has_missing_column_then_scoring_error():
    # Arrange
    x, y = _separable()
    scorer = GBMScorer(_NAMES, random_state=42).fit(x, y, dates=_dates())
    narrow = np.zeros((5, len(_NAMES) - 1), dtype=np.float64)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.score(narrow)


# ── early stopping на inner-фолді (заморожений протокол оцінки моделей) ──────────────────────────────────


def test_gbm_early_stopping_when_validation_auc_saturates_then_best_iteration_is_second_tree():
    # Arrange: num_leaves=2 робить кожне дерево пеньком на одній ознаці. Перший пеньок ранжує групу
    # першої ознаки вище, але всередині неї позитивні не відокремлені - AUC менший за 1,0. Другий
    # бере другу ознаку кон'юнкції й дає рівно 1,0, далі покращуватись нікуди. Отже, найкраща
    # ітерація - друга, а зупинка настає на 2 + 5 раундах без покращення.
    x, y = _conjunction()
    val_x, val_y = _conjunction(40)
    scorer = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS, num_leaves=2)

    # Act
    fitted = scorer.fit(
        x,
        y,
        dates=_dates(n_rows=80),
        eval_X=val_x,
        eval_y=val_y,
        eval_dates=_dates(n_rows=40),
        early_stopping_rounds=_ES_ROUNDS,
    )

    # Assert
    assert fitted.best_iteration_ == 2


def test_gbm_early_stopping_when_enabled_then_scores_stay_probabilities_ranking_positive_class_higher():
    # Arrange
    x, y = _separable()
    val_x, val_y = _holdout()
    scorer = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS)

    # Act
    scores = scorer.fit(
        x,
        y,
        dates=_dates(),
        eval_X=val_x,
        eval_y=val_y,
        eval_dates=_dates(n_rows=_VAL_ROWS),
        early_stopping_rounds=_ES_ROUNDS,
    ).score(x)

    # Assert
    assert scores.shape == (_ROWS,) and float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0
    assert scores[y == 1].mean() > scores[y == 0].mean()


def test_gbm_early_stopping_when_same_random_state_then_scores_identical():
    # Arrange: зупинка не має вносити недетермінованості - протокол порівнює прогони між собою.
    x, y = _separable()
    val_x, val_y = _holdout()
    es = {"eval_X": val_x, "eval_y": val_y, "eval_dates": _dates(n_rows=_VAL_ROWS), "early_stopping_rounds": _ES_ROUNDS}
    first = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS).fit(x, y, dates=_dates(), **es)
    second = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS).fit(x, y, dates=_dates(), **es)

    # Act
    scores_first, scores_second = first.score(x), second.score(x)

    # Assert
    assert np.array_equal(scores_first, scores_second)
    assert first.best_iteration_ == second.best_iteration_


def test_gbm_early_stopping_when_fit_completes_then_returns_self_with_best_iteration_for_protocol_log():
    # Arrange: протокол логує фактичну кількість дерев, тож вона має бути читабельною після fit().
    x, y = _separable()
    val_x, val_y = _holdout()
    scorer = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS)

    # Act
    fitted = scorer.fit(
        x,
        y,
        dates=_dates(),
        eval_X=val_x,
        eval_y=val_y,
        eval_dates=_dates(n_rows=_VAL_ROWS),
        early_stopping_rounds=_ES_ROUNDS,
    )

    # Assert
    assert fitted is scorer
    assert fitted.best_iteration_ is not None and 1 <= fitted.best_iteration_ <= _ES_N_ESTIMATORS


def test_gbm_early_stopping_when_validation_given_then_monotone_constraints_stay_from_constructor():
    # Arrange: напрям ознаки - вбудований пріор конструктора; валідаційний набір вирішує лише
    # момент зупинки й не може його переважити, попри протилежний сигнал у даних.
    x, y = _separable()
    val_x, val_y = _holdout()
    scorer = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS, monotone_constraints=(-1, 0, 0))

    # Act
    scores = scorer.fit(
        x,
        y,
        dates=_dates(),
        eval_X=val_x,
        eval_y=val_y,
        eval_dates=_dates(n_rows=_VAL_ROWS),
        early_stopping_rounds=_ES_ROUNDS,
    ).score(_ascending_grid())

    # Assert
    assert np.all(np.diff(scores) <= 0.0)


def test_gbm_early_stopping_when_validation_given_then_scale_pos_weight_stays_from_constructor():
    # Arrange: вага класу рахується зовні на навчальній вибірці; поява валідаційного набору
    # не переобчислює її, тому ефект ваги має лишитися тим самим, що й без зупинки.
    x, y = _separable()
    val_x, val_y = _holdout()
    es = {"eval_X": val_x, "eval_y": val_y, "eval_dates": _dates(n_rows=_VAL_ROWS), "early_stopping_rounds": _ES_ROUNDS}
    plain = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS).fit(x, y, dates=_dates(), **es)
    weighted = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS, scale_pos_weight=9.0).fit(
        x, y, dates=_dates(), **es
    )

    # Act
    plain_scores, weighted_scores = plain.score(x), weighted.score(x)

    # Assert
    assert weighted_scores.mean() > plain_scores.mean()


def test_gbm_early_stopping_when_validation_labels_inverted_then_train_signal_still_learned():
    # Arrange: валідаційні мітки не входять у градієнт, тому їх інверсія може змінити лише момент
    # зупинки, але не напрям вивченого сигналу.
    x, y = _separable()
    val_x, val_y = _holdout()
    scorer = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS)

    # Act
    scores = scorer.fit(
        x,
        y,
        dates=_dates(),
        eval_X=val_x,
        eval_y=(1 - val_y).astype(np.int8),
        eval_dates=_dates(n_rows=_VAL_ROWS),
        early_stopping_rounds=_ES_ROUNDS,
    ).score(x)

    # Assert
    assert scores[y == 1].mean() > scores[y == 0].mean()


def test_gbm_when_validation_row_predates_min_train_date_then_scoring_error():
    # Arrange: валідація від межі застосовності моделі не звільнена - законодавчий артефакт зіпсував би
    # рішення про зупинку, а через нього й кількість дерев у фінальній моделі.
    x, y = _separable()
    val_x, val_y = _holdout()
    val_dates = [date(2022, 10, 18), *_dates(n_rows=_VAL_ROWS - 1)]
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act / Assert
    with pytest.raises(ScoringError, match="2022-10-18"):
        scorer.fit(
            x, y, dates=_dates(), eval_X=val_x, eval_y=val_y, eval_dates=val_dates, early_stopping_rounds=_ES_ROUNDS
        )


def test_gbm_when_early_stopping_rounds_given_without_validation_set_then_scoring_error():
    # Arrange: половинчаста конфігурація мовчки навчила б модель на всіх n_estimators деревах.
    x, y = _separable()
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(x, y, dates=_dates(), early_stopping_rounds=_ES_ROUNDS)


def test_gbm_when_validation_set_given_without_early_stopping_rounds_then_scoring_error():
    # Arrange
    x, y = _separable()
    val_x, val_y = _holdout()
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(x, y, dates=_dates(), eval_X=val_x, eval_y=val_y, eval_dates=_dates(n_rows=_VAL_ROWS))


def test_gbm_when_validation_dates_shorter_than_validation_matrix_then_scoring_error():
    # Arrange: неповний перелік дат лишив би частину валідаційних рядків без перевірки межі.
    x, y = _separable()
    val_x, val_y = _holdout()
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(
            x,
            y,
            dates=_dates(),
            eval_X=val_x,
            eval_y=val_y,
            eval_dates=_dates(n_rows=_VAL_ROWS - 1),
            early_stopping_rounds=_ES_ROUNDS,
        )


def test_gbm_when_validation_matrix_has_extra_column_then_scoring_error():
    # Arrange: валідація живе в тому самому просторі ознак, що й навчання
    x, y = _separable()
    _, val_y = _holdout()
    wide = np.zeros((_VAL_ROWS, len(_NAMES) + 1), dtype=np.float64)
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(
            x,
            y,
            dates=_dates(),
            eval_X=wide,
            eval_y=val_y,
            eval_dates=_dates(n_rows=_VAL_ROWS),
            early_stopping_rounds=_ES_ROUNDS,
        )


def test_gbm_when_early_stopping_rounds_is_zero_then_scoring_error():
    # Arrange: нуль як «вимкнено» - конфігураційна пастка, зупинка з нульовим терпінням не має сенсу
    x, y = _separable()
    val_x, val_y = _holdout()
    scorer = GBMScorer(_NAMES, random_state=42)

    # Act / Assert
    with pytest.raises(ScoringError):
        scorer.fit(
            x,
            y,
            dates=_dates(),
            eval_X=val_x,
            eval_y=val_y,
            eval_dates=_dates(n_rows=_VAL_ROWS),
            early_stopping_rounds=0,
        )


def test_gbm_early_stopping_when_earliest_validation_date_equals_min_train_date_then_fit_succeeds():
    # Arrange: межа включно - 19.10.2022 належить і валідаційному вікну.
    x, y = _separable()
    val_x, val_y = _holdout()
    val_dates = [_MIN_TRAIN_DATE, *_dates(n_rows=_VAL_ROWS - 1)]
    scorer = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS)

    # Act
    scores = scorer.fit(
        x, y, dates=_dates(), eval_X=val_x, eval_y=val_y, eval_dates=val_dates, early_stopping_rounds=_ES_ROUNDS
    ).score(x)

    # Assert
    assert scores.shape == (_ROWS,)


def test_gbm_when_early_stopping_kwargs_omitted_then_fit_identical_to_explicit_none():
    # Arrange: без параметрів зупинки n_estimators лишається фіксованою кількістю дерев -
    # інакше прогони до і після замороженого протоколу оцінки моделей непорівнянні між собою.
    x, y = _separable()
    implicit = GBMScorer(_NAMES, random_state=42).fit(x, y, dates=_dates())
    explicit = GBMScorer(_NAMES, random_state=42).fit(
        x, y, dates=_dates(), eval_X=None, eval_y=None, eval_dates=None, early_stopping_rounds=None
    )

    # Act
    implicit_scores, explicit_scores = implicit.score(x), explicit.score(x)

    # Assert
    assert np.array_equal(implicit_scores, explicit_scores)
    assert implicit.best_iteration_ is None and explicit.best_iteration_ is None


# ── категорійні ознаки, вага класу й часткова монотонність ──────────────────


def test_gbm_when_column_declared_categorical_then_single_stump_separates_non_ordinal_subset():
    # Arrange: мітка - непарний код; один числовий поріг таку підмножину виділити не може,
    # а категорійний спліт групує коди довільно, тому одного пенька досить.
    x, y = _dictionary_codes()
    scorer = GBMScorer(
        _CAT_NAMES,
        random_state=42,
        n_estimators=1,
        num_leaves=2,
        feature_set_version=FeatureSetVersion.V2,
        categorical_features=("cpv2_code",),
    )

    # Act
    scores = scorer.fit(x, y, dates=_dates(n_rows=_CODE_ROWS)).score(x)

    # Assert
    assert float(scores[y == 1].min()) > float(scores[y == 0].max())


def test_gbm_when_column_left_ordinal_then_single_stump_does_not_separate_non_ordinal_subset():
    # Arrange: негативний контроль до попереднього тесту - відрізняється лише оголошенням колонки
    x, y = _dictionary_codes()
    scorer = GBMScorer(
        _CAT_NAMES, random_state=42, n_estimators=1, num_leaves=2, feature_set_version=FeatureSetVersion.V2
    )

    # Act
    scores = scorer.fit(x, y, dates=_dates(n_rows=_CODE_ROWS)).score(x)

    # Assert
    assert float(scores[y == 1].min()) <= float(scores[y == 0].max())


def test_gbm_when_declared_categorical_then_names_readable_for_run_manifest():
    # Arrange: перелік категорійних колонок іде у звіт прогону, інакше метрики невідтворювані
    names = _CAT_NAMES

    # Act
    scorer = GBMScorer(
        names, random_state=42, feature_set_version=FeatureSetVersion.V2, categorical_features=("cpv2_code",)
    )

    # Assert
    assert scorer.categorical_features == ("cpv2_code",)


def test_gbm_when_categorical_feature_absent_from_feature_names_then_scoring_error():
    # Arrange: ознака є в реєстрі, але не в матриці цього прогону
    names = _CAT_NAMES

    # Act / Assert
    with pytest.raises(ScoringError, match="month"):
        GBMScorer(names, random_state=42, feature_set_version=FeatureSetVersion.V2, categorical_features=("month",))


def test_gbm_when_continuous_feature_declared_categorical_then_scoring_error():
    # Arrange: неперервну величину LightGBM розбив би на категорії-значення, тобто на шум
    names = _CAT_NAMES

    # Act / Assert
    with pytest.raises(ScoringError, match="distance_to_salient_threshold"):
        GBMScorer(
            names,
            random_state=42,
            feature_set_version=FeatureSetVersion.V2,
            categorical_features=("distance_to_salient_threshold",),
        )


def test_gbm_when_categorical_feature_carries_monotone_constraint_then_scoring_error():
    # Arrange: напрям для коду словника змісту не має; LightGBM падає на цьому вже під час fit
    names = _CAT_NAMES

    # Act / Assert
    with pytest.raises(ScoringError, match="cpv2_code"):
        GBMScorer(
            names,
            random_state=42,
            feature_set_version=FeatureSetVersion.V2,
            categorical_features=("cpv2_code",),
            monotone_constraints=(0, 1, 0),
        )


def test_gbm_when_categorical_features_omitted_then_scores_match_explicit_empty_tuple():
    # Arrange: без оголошених категорій модель має лишитися тією самою, що й до появи параметра
    x, y = _separable()
    implicit = GBMScorer(_NAMES, random_state=42).fit(x, y, dates=_dates())
    explicit = GBMScorer(_NAMES, random_state=42, categorical_features=()).fit(x, y, dates=_dates())

    # Act
    implicit_scores, explicit_scores = implicit.score(x), explicit.score(x)

    # Assert
    assert np.array_equal(implicit_scores, explicit_scores)


def test_gbm_early_stopping_when_column_declared_categorical_then_separation_preserved():
    # Arrange: гілка з валідаційним набором має передавати той самий перелік категорійних колонок
    x, y = _dictionary_codes()
    val_x, val_y = _dictionary_codes(n_rows_per_code=10)
    scorer = GBMScorer(
        _CAT_NAMES,
        random_state=42,
        n_estimators=_ES_N_ESTIMATORS,
        num_leaves=2,
        feature_set_version=FeatureSetVersion.V2,
        categorical_features=("cpv2_code",),
    )

    # Act
    scores = scorer.fit(
        x,
        y,
        dates=_dates(n_rows=_CODE_ROWS),
        eval_X=val_x,
        eval_y=val_y,
        eval_dates=_dates(n_rows=_N_CODES * 10),
        early_stopping_rounds=_ES_ROUNDS,
    ).score(x)

    # Assert
    assert float(scores[y == 1].min()) > float(scores[y == 0].max())


def test_balanced_scale_pos_weight_when_one_positive_in_ten_then_ratio_of_classes():
    # Arrange: 12 позитивних на 120 рядків, отже 108/12
    _, y = _one_positive_in_ten()

    # Act
    weight = balanced_scale_pos_weight(y)

    # Assert
    assert weight == 9.0


def test_balanced_scale_pos_weight_when_all_labels_negative_then_neutral_one():
    # Arrange: однокласову вибірку зупиняє fit моделі, тут вона лише не ділиться на нуль
    y = np.zeros(_ROWS, dtype=np.int8)

    # Act
    weight = balanced_scale_pos_weight(y)

    # Assert
    assert weight == 1.0


def test_balanced_scale_pos_weight_when_all_labels_positive_then_neutral_one():
    # Arrange
    y = np.ones(_ROWS, dtype=np.int8)

    # Act
    weight = balanced_scale_pos_weight(y)

    # Assert
    assert weight == 1.0


def test_gbm_when_class_weight_balanced_then_scores_match_manually_computed_scale_pos_weight():
    # Arrange: balanced - не окремий механізм, а той самий scale_pos_weight, порахований із y_train
    x, y = _one_positive_in_ten()
    balanced = GBMScorer(_NAMES, random_state=42, class_weight=ClassWeight.BALANCED).fit(x, y, dates=_dates())
    manual = GBMScorer(_NAMES, random_state=42, scale_pos_weight=9.0).fit(x, y, dates=_dates())

    # Act
    balanced_scores, manual_scores = balanced.score(x), manual.score(x)

    # Assert
    assert np.array_equal(balanced_scores, manual_scores)


def test_gbm_when_class_weight_omitted_then_scores_match_unweighted_fit():
    # Arrange: дефолт режиму ваги не має змінювати попередні прогони
    x, y = _one_positive_in_ten()
    implicit = GBMScorer(_NAMES, random_state=42).fit(x, y, dates=_dates())
    explicit = GBMScorer(_NAMES, random_state=42, class_weight=ClassWeight.NONE).fit(x, y, dates=_dates())

    # Act
    implicit_scores, explicit_scores = implicit.score(x), explicit.score(x)

    # Assert
    assert np.array_equal(implicit_scores, explicit_scores)
    assert implicit.scale_pos_weight_ is None and explicit.scale_pos_weight_ is None


def test_gbm_when_class_weight_balanced_then_effective_weight_readable_after_fit():
    # Arrange: фактичну вагу звітує манифест прогону, тож після fit вона має бути читабельною
    x, y = _one_positive_in_ten()
    scorer = GBMScorer(_NAMES, random_state=42, class_weight=ClassWeight.BALANCED)

    # Act
    fitted = scorer.fit(x, y, dates=_dates())

    # Assert
    assert fitted.scale_pos_weight_ == 9.0


def test_gbm_when_class_weight_balanced_then_positive_class_probability_grows():
    # Arrange
    x, y = _one_positive_in_ten()
    plain = GBMScorer(_NAMES, random_state=42).fit(x, y, dates=_dates())
    balanced = GBMScorer(_NAMES, random_state=42, class_weight=ClassWeight.BALANCED).fit(x, y, dates=_dates())

    # Act
    plain_scores, balanced_scores = plain.score(x), balanced.score(x)

    # Assert
    assert balanced_scores.mean() > plain_scores.mean()


def test_gbm_when_class_weight_balanced_and_scale_pos_weight_given_then_scoring_error():
    # Arrange: два джерела однієї величини - мовчазна розбіжність між звітованим і застосованим
    names = _NAMES

    # Act / Assert
    with pytest.raises(ScoringError):
        GBMScorer(names, random_state=42, class_weight=ClassWeight.BALANCED, scale_pos_weight=9.0)


def test_gbm_when_class_weight_balanced_with_validation_then_weight_computed_from_train_labels_only():
    # Arrange: валідаційний зріз поділений порівну, тож вага з нього дорівнювала б 1,0
    x, y = _one_positive_in_ten()
    val_x, val_y = _balanced_holdout()
    scorer = GBMScorer(_NAMES, random_state=42, n_estimators=_ES_N_ESTIMATORS, class_weight=ClassWeight.BALANCED)

    # Act
    fitted = scorer.fit(
        x,
        y,
        dates=_dates(),
        eval_X=val_x,
        eval_y=val_y,
        eval_dates=_dates(n_rows=_VAL_ROWS),
        early_stopping_rounds=_ES_ROUNDS,
    )

    # Assert
    assert fitted.scale_pos_weight_ == 9.0


def test_gbm_when_constraint_given_for_one_feature_then_remaining_feature_stays_unconstrained():
    # Arrange: обмеження задано лише для першої ознаки, друга має U-подібний зв'язок із міткою
    x, y = _mixed_direction()
    scorer = GBMScorer(_NAMES, random_state=42, monotone_constraints=(1, 0, 0))

    # Act
    fitted = scorer.fit(x, y, dates=_dates(n_rows=x.shape[0]))
    constrained_scores, free_scores = fitted.score(_constrained_feature_grid()), fitted.score(_free_feature_grid())

    # Assert
    assert np.all(np.diff(constrained_scores) >= 0.0)
    assert bool((np.diff(free_scores) > 0.0).any()) and bool((np.diff(free_scores) < 0.0).any())
