import inspect
from datetime import date

import numpy as np
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, LabelProvenance, feature_space
from varta.domain.scoring.gbm import GBM_DEFAULT_PARAMS, GBMScorer

_EXTERNAL = feature_space(LabelProvenance.EXTERNAL, registry=FEATURES)
_NAMES = _EXTERNAL[:3]

# ADR-010: навчальне вікно починається 19.10.2022 - та сама дата, що захардкоджена в gbm.py
# як _ADR_010_TRAIN_FLOOR (не параметр конструктора, рев'ю SCR-1: межу, яку можна передати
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


# ── параметризація гіперпараметрів і вбудованих пріорів (SCR-1c) ─────────────


def test_gbm_when_new_kwargs_omitted_then_scores_match_previous_default_constants():
    # Arrange: дефолти конструктора мають дорівнювати константам модуля до SCR-1c - інакше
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
    # а заради IsolationForestScorer (test_scoring_isolation.py) - рев'ю SCR-1c, третій раунд.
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


# ── early stopping на inner-фолді (SCR-1e) ──────────────────────────────────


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
    # Arrange: валідація від межі ADR-010 не звільнена - законодавчий артефакт зіпсував би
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
    # інакше прогони до і після SCR-1e непорівнянні між собою.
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
