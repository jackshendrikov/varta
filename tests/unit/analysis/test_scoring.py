import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from varta.core.exceptions import IngestError, ScoringError
from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    LabelProvenance,
    RobustScalerParams,
    feature_space,
    fit_robust_scaler,
    robust_scaler_to_dict,
)
from varta.domain.scoring.gbm import GBM_DEFAULT_PARAMS
from varta.domain.scoring.weighted_index import WeightedIndexScorer
from varta.services.analysis import scoring as scoring_module
from varta.services.analysis.scoring import (
    _average_precision,
    _bootstrap_auc_ci,
    _build_scores_frame,
    _impute_and_scale,
    _monotone_constraints,
    _scale_pos_weight,
    _search_gbm_params,
    _time_block_splits,
    binary_labels_from_monitoring,
    compute_scoring,
    load_scoring_weights,
)

_FEATURE_NAMES = feature_space(LabelProvenance.EXTERNAL, registry=FEATURES)
_SCALED_FEATURES = (
    "distance_to_salient_threshold",
    "series_length",
    "buyer_hhi_window",
    "top_supplier_share_window",
    "top_supplier_share_cpv5_window",
    "december_weight",
    "q4_weight",
    "days_to_award",
    "supplier_age_days",
)
_REAL_WEIGHTS_CSV = Path(__file__).resolve().parents[3] / "config" / "scoring_weights_v1.csv"
_REAL_WEIGHTS_V2_CSV = Path(__file__).resolve().parents[3] / "config" / "scoring_weights_v2.csv"

_TRAIN_START = date(2022, 10, 19)
_TRAIN_END = date(2024, 12, 31)
_TEST_YEAR = 2025


def _indicators_schema() -> dict[str, pl.DataType | type[pl.DataType]]:
    schema: dict[str, pl.DataType | type[pl.DataType]] = {"tender_id": pl.String}
    for name in _FEATURE_NAMES:
        spec = FEATURES[name]
        if spec.dtype is FeatureDtype.BINARY:
            schema[name] = pl.Int8
        elif spec.dtype is FeatureDtype.COUNT:
            schema[name] = pl.Int64
        else:
            schema[name] = pl.Float64
    return schema


def _indicator_row(tender_id: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"tender_id": tender_id}
    for name in _FEATURE_NAMES:
        spec = FEATURES[name]
        row[name] = 0 if spec.dtype in (FeatureDtype.BINARY, FeatureDtype.COUNT) else 0.0
    row.update(overrides)
    return row


def _write_indicators(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=_indicators_schema()).write_parquet(path)


def _write_silver(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = {"id": pl.String, "segment": pl.String, "regime_date": pl.Date}
    pl.DataFrame(rows, schema=schema).write_parquet(path)


def _write_monitoring(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = {"monitoring_id": pl.String, "tender_id": pl.String, "status": pl.String}
    pl.DataFrame(rows, schema=schema).write_parquet(path)


def _write_scaler(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    params = fit_robust_scaler([], _SCALED_FEATURES, version="v1")
    path.write_text(json.dumps(robust_scaler_to_dict(params), ensure_ascii=False), encoding="utf-8")


# ── імпутація й скейлінг збагачених ознак (SCR-1 review fix) ────────────────


def test_impute_and_scale_when_enrichment_feature_missing_then_uses_scaler_center_not_frame_median() -> None:
    # Arrange: скейлер центрує days_to_award на 500.0/10.0 - навмисно далеко від медіани самого frame (1000.0),
    # щоб тест ловив регрес, якщо хтось поверне стару гілку "медіана на льоту по frame"
    scaler = RobustScalerParams(
        version="v1",
        feature_names=("days_to_award",),
        centers={"days_to_award": 500.0},
        scales={"days_to_award": 10.0},
        n_observed={"days_to_award": 3},
        n_fit_rows=3,
    )
    frame = pl.DataFrame({"days_to_award": [None, 0.0, 2000.0]})

    matrix = _impute_and_scale(frame, ("days_to_award",), scaler)

    # Стара гілка дала б (1000.0 - 0) без масштабування; коректна - 0.0 (нейтральний центр скейлера)
    assert matrix[0, 0] == pytest.approx(0.0)


def _scaled(values: list[float], *, center: float = 500.0, scale: float = 10.0) -> npt.NDArray[np.float64]:
    """Проганяє сирі значення однієї скейленої ознаки через _impute_and_scale із заданим центром і масштабом."""
    scaler = RobustScalerParams(
        version="v1",
        feature_names=("days_to_award",),
        centers={"days_to_award": center},
        scales={"days_to_award": scale},
        n_observed={"days_to_award": len(values)},
        n_fit_rows=len(values),
    )
    return _impute_and_scale(pl.DataFrame({"days_to_award": values}), ("days_to_award",), scaler)


def test_impute_and_scale_when_scaled_value_within_knee_then_transform_is_identity() -> None:
    # Arrange: центр 500.0, масштаб 10.0 -> сирі 501.0, 500.1, 530.0 і 470.0 дають z=0,1, z=0,01, z=3 і z=-3.
    # Коліно на |z|=3 (_SCALED_KNEE): увесь типовий діапазон робастно відскейленої ознаки лишається
    # тотожністю. Softsign 5z/(5+|z|) стискав тут же: z=1 -> 0,833 (-16,7 %), z=3 -> 1,875 (-37,5 %) -
    # деформація типового діапазону заради патологічного хвоста (рев'ю SCR-1c).
    matrix = _scaled([501.0, 500.1, 530.0, 470.0])

    assert matrix[0, 0] == pytest.approx(0.1, abs=1e-12)
    assert matrix[1, 0] == pytest.approx(0.01, abs=1e-12)
    assert matrix[2, 0] == pytest.approx(3.0, abs=1e-12)
    assert matrix[3, 0] == pytest.approx(-3.0, abs=1e-12)


def test_impute_and_scale_when_scaled_value_crosses_knee_then_transform_is_continuous_and_smooth() -> None:
    # Arrange: сирі 529.99 і 530.01 -> z=2,999 і z=3,001, по різні боки коліна. Обидві гілки зшиті:
    # значення 3,001 -> 5 - 2/(1+0,0005) = 5 - 1,999000499750125 = 3,000999500249875, тобто відхилення
    # від тотожності 5,0e-7 при кроці 1e-3 - похідна другої гілки в коліні дорівнює 1 (як і в тотожності),
    # тому зламу немає. Жорсткий clip дав би тут стрибок нахилу з 1 на 0.
    matrix = _scaled([529.99, 530.01])

    assert matrix[0, 0] == pytest.approx(2.999, abs=1e-12)
    assert matrix[1, 0] == pytest.approx(3.000999500249875, abs=1e-12)
    # C¹: значення за колiном нижче тотожності, але рівно на другий порядок кроку, не стрибком
    assert 0.0 < 3.001 - matrix[1, 0] < 1e-6


def test_impute_and_scale_when_scaled_value_in_tail_then_values_remain_distinct() -> None:
    # Arrange: центр 500.0, масштаб 10.0 -> сирі 550.0, 560.0 і 600.0 дають z=5, z=6 і z=10, усі за колiном.
    # Жорсткий clip зробив би z=6 і z=10 тотожними 5.0 (SCR-1: 146 967 рядків, 4,6 % тестової популяції
    # 2025, дістали нерозрізненний бал у хвості). Soft-knee: u=(|z|-3)/2, f=5-2/(1+u).
    # z=5 -> u=1, 5-2/2 = 4,0; z=6 -> u=1,5, 5-2/2,5 = 4,2; z=10 -> u=3,5, 5-2/4,5 = 4,5555555556.
    matrix = _scaled([550.0, 560.0, 600.0, 440.0])

    assert matrix[0, 0] == pytest.approx(4.0)
    assert matrix[1, 0] == pytest.approx(4.2)
    assert matrix[2, 0] == pytest.approx(4.5555555556)
    assert matrix[0, 0] < matrix[1, 0] < matrix[2, 0] < 5.0
    # симетрія: z=-6 дає дзеркальне значення, стеля знизу теж не досягається
    assert matrix[3, 0] == pytest.approx(-4.2)


def test_impute_and_scale_when_scaler_is_degenerate_and_tail_extreme_then_values_stay_distinct() -> None:
    # Arrange: реальні параметри series_length з models/scaler_v2.json - center=1.0, scale=1.0 (вироджений
    # міжквартильний розмах), тож z = series_length - 1. Сирі 96 і 483 дають z=95 і z=482; експоненційна
    # стеля 5*tanh(z/5) у float64 обидва округлює до 5.0 (tanh(x)==1.0 вже при x≈18,7), тобто 213 різних
    # сирих значень хвоста лишаються нерозрізненними. Soft-knee: z=95 -> u=46, 5-2/47 = 4,9574468085;
    # z=482 -> u=239,5, 5-2/240,5 = 4,9916839917.
    scaler = RobustScalerParams(
        version="v2",
        feature_names=("series_length",),
        centers={"series_length": 1.0},
        scales={"series_length": 1.0},
        n_observed={"series_length": 2},
        n_fit_rows=2,
    )
    frame = pl.DataFrame({"series_length": [96.0, 483.0]})

    matrix = _impute_and_scale(frame, ("series_length",), scaler)

    assert matrix[0, 0] == pytest.approx(4.9574468085)
    assert matrix[1, 0] == pytest.approx(4.9916839917)
    assert matrix[0, 0] < matrix[1, 0] < 5.0
    # різниця на 10 порядків більша за машинний епсилон - це впорядкований хвіст, а не артефакт округлення
    assert abs(matrix[1, 0] - matrix[0, 0]) > 1e-6


def test_impute_and_scale_when_tail_values_are_adjacent_then_order_is_strict() -> None:
    # Arrange: суміжні значення виродженої ознаки по всьому хвості, від коліна до максимуму реального
    # series_length. Наближення до стелі поліноміальне (~1/u), тому точних зв'язків у float64 немає
    # ніде: попереднє tanh-насичення саме тут давало 213 нерозрізненних значень.
    scaler = RobustScalerParams(
        version="v2",
        feature_names=("series_length",),
        centers={"series_length": 1.0},
        scales={"series_length": 1.0},
        n_observed={"series_length": 2},
        n_fit_rows=2,
    )
    raw = [float(v) for v in range(1, 484)]
    frame = pl.DataFrame({"series_length": raw})

    column = _impute_and_scale(frame, ("series_length",), scaler)[:, 0]

    assert np.all(np.diff(column) > 0.0)
    assert len(np.unique(column)) == len(raw)


def test_impute_and_scale_when_feature_neither_scaled_nor_binary_then_scoring_error() -> None:
    # Arrange: розрив простору ознак і _SCALED_FEATURES - явний захист, а не мовчазна медіана
    scaler = RobustScalerParams(version="v1", feature_names=(), centers={}, scales={}, n_observed={}, n_fit_rows=0)
    frame = pl.DataFrame({"days_to_award": [1.0]})

    with pytest.raises(ScoringError):
        _impute_and_scale(frame, ("days_to_award",), scaler)


# ── правило побудови бінарної мітки ─────────────────────────────────────────


def test_binary_labels_when_declined_and_active_then_row_excluded() -> None:
    monitoring = pl.DataFrame(
        {"monitoring_id": ["m1", "m2"], "tender_id": ["t1", "t1"], "status": ["declined", "active"]}
    )

    labels = binary_labels_from_monitoring(monitoring)

    assert "t1" not in labels


def test_binary_labels_when_addressed_and_active_then_label_is_one() -> None:
    monitoring = pl.DataFrame(
        {"monitoring_id": ["m1", "m2"], "tender_id": ["t1", "t1"], "status": ["addressed", "active"]}
    )

    labels = binary_labels_from_monitoring(monitoring)

    assert labels["t1"] == 1


def test_binary_labels_when_declined_alone_then_label_is_zero() -> None:
    monitoring = pl.DataFrame({"monitoring_id": ["m1"], "tender_id": ["t1"], "status": ["declined"]})

    labels = binary_labels_from_monitoring(monitoring)

    assert labels["t1"] == 0


def test_binary_labels_when_completed_alone_then_row_excluded() -> None:
    monitoring = pl.DataFrame({"monitoring_id": ["m1"], "tender_id": ["t1"], "status": ["completed"]})

    labels = binary_labels_from_monitoring(monitoring)

    assert "t1" not in labels


def test_binary_labels_when_conclusion_target_present_then_never_infers_status() -> None:
    labels = binary_labels_from_monitoring(
        pl.DataFrame(
            {
                "tender_id": ["t1", "t2"],
                # Deliberately opposite statuses: the versioned conclusion target must win.
                "status": ["declined", "addressed"],
                "primary_label": [1, None],
                "label_available_at": [datetime(2026, 8, 1, tzinfo=UTC), None],
            },
            schema={
                "tender_id": pl.String,
                "status": pl.String,
                "primary_label": pl.Int8,
                "label_available_at": pl.Datetime("us", "UTC"),
            },
        )
    )

    assert labels == {"t1": 1}


# ── завантажувач ваг CRI ─────────────────────────────────────────────────────


def test_load_scoring_weights_when_file_is_valid_then_returns_signed_weights_and_version() -> None:
    version, signed = load_scoring_weights(_REAL_WEIGHTS_CSV)

    assert version == "v1"
    assert signed["distance_to_salient_threshold"] == pytest.approx(-0.60)
    assert signed["in_salient_band_1pct"] == pytest.approx(0.40)
    assert set(signed) == set(_FEATURE_NAMES)


def test_load_scoring_weights_when_version_two_then_weight_moved_from_always_null_features() -> None:
    # Arrange/Act: v2 перерозподіляє номінальну вагу за покриттям НАВЧАЛЬНОГО вікна
    # (reports/metrics/scoring_models.json:feature_null_share_train, 7 114 715 рядків 19.10.2022-31.12.2024)
    version, signed = load_scoring_weights(_REAL_WEIGHTS_V2_CSV)

    # Assert
    assert version == "v2"
    assert set(signed) == set(_FEATURE_NAMES)
    # days_to_award: пропуск 0,9980 -> з 0.35 до 0.05 на користь december_weight/q4_weight (пропуск 0,0145)
    assert signed["days_to_award"] == pytest.approx(-0.05)
    assert signed["december_weight"] == pytest.approx(0.55)
    assert signed["q4_weight"] == pytest.approx(0.40)
    # top_supplier_share_cpv5_window: пропуск 0,9492 -> з 0.30 до 0.10 на користь двох портфельних
    assert signed["top_supplier_share_cpv5_window"] == pytest.approx(0.10)
    assert signed["buyer_hhi_window"] == pytest.approx(0.45)
    assert signed["top_supplier_share_window"] == pytest.approx(0.45)


def test_load_scoring_weights_when_version_two_then_threshold_and_splitting_blocks_unchanged() -> None:
    # Arrange/Act: обидва блоки визначені майже скрізь на навчальному вікні (пропуск 0,0053 і 0,0050),
    # підстав рухати ваги немає
    _, signed = load_scoring_weights(_REAL_WEIGHTS_V2_CSV)

    # Assert
    assert signed["distance_to_salient_threshold"] == pytest.approx(-0.60)
    assert signed["in_salient_band_1pct"] == pytest.approx(0.40)
    assert signed["series_length"] == pytest.approx(0.40)
    assert signed["series_sum_crosses_threshold"] == pytest.approx(0.60)
    # counterparty: обидві ознаки ≥99,7 % пропуску на навчальному вікні, компенсувати всередині блоку нема ким
    assert signed["supplier_age_days"] == pytest.approx(-0.50)
    assert signed["is_cross_region"] == pytest.approx(0.50)


def test_load_scoring_weights_when_group_sum_is_not_one_then_scoring_error(tmp_path: Path) -> None:
    frame = pl.read_csv(_REAL_WEIGHTS_CSV)
    corrupted = frame.with_columns(
        pl.when(pl.col("feature_name") == "distance_to_salient_threshold")
        .then(pl.lit(0.50))
        .otherwise(pl.col("weight"))
        .alias("weight")
    )
    path = tmp_path / "scoring_weights_v1.csv"
    corrupted.write_csv(path)

    with pytest.raises(ScoringError):
        load_scoring_weights(path)


def test_load_scoring_weights_when_feature_name_missing_then_scoring_error(tmp_path: Path) -> None:
    frame = pl.read_csv(_REAL_WEIGHTS_CSV)
    incomplete = frame.filter(pl.col("feature_name") != "is_cross_region")
    path = tmp_path / "scoring_weights_v1.csv"
    incomplete.write_csv(path)

    with pytest.raises(ScoringError):
        load_scoring_weights(path)


def test_load_scoring_weights_when_file_missing_then_scoring_error(tmp_path: Path) -> None:
    with pytest.raises(ScoringError):
        load_scoring_weights(tmp_path / "absent.csv")


# ── пріори GBM: напрям ознаки й вага класу (SCR-1c) ──────────────────────────


def test_monotone_constraints_when_weight_sign_known_then_direction_vector_follows_order() -> None:
    # Arrange: підписана вага вже несе напрям - від'ємна означає lower_is_riskier
    names = ("distance_to_salient_threshold", "in_salient_band_1pct", "series_length")
    signed = {"distance_to_salient_threshold": -0.60, "in_salient_band_1pct": 0.40, "series_length": 0.40}

    constraints = _monotone_constraints(names, signed)

    assert constraints == (-1, 1, 1)


def test_monotone_constraints_when_weight_is_zero_then_direction_is_unconstrained() -> None:
    # Arrange: нульова вага не задає напряму - обмеження 0 означає «без обмеження» в LightGBM
    names = ("series_length",)
    signed = {"series_length": 0.0}

    constraints = _monotone_constraints(names, signed)

    assert constraints == (0,)


def test_monotone_constraints_when_built_from_real_v2_weights_then_covers_every_feature() -> None:
    # Arrange
    _, signed = load_scoring_weights(_REAL_WEIGHTS_V2_CSV)

    constraints = _monotone_constraints(_FEATURE_NAMES, signed)

    assert len(constraints) == 12
    assert set(constraints) == {-1, 1}
    assert constraints[_FEATURE_NAMES.index("distance_to_salient_threshold")] == -1
    assert constraints[_FEATURE_NAMES.index("december_weight")] == 1


def test_monotone_constraints_when_feature_absent_from_weights_then_scoring_error() -> None:
    # Arrange: розрив простору ознак і довідника ваг має зупинити прогін, а не дати мовчазний 0
    names = ("series_length",)

    with pytest.raises(ScoringError):
        _monotone_constraints(names, {})


def test_scale_pos_weight_when_negatives_outnumber_positives_then_ratio_returned() -> None:
    # Arrange: 4 негативні на 2 позитивні -> 2.0
    labels = np.array([1, 1, 0, 0, 0, 0], dtype=np.int8)

    weight = _scale_pos_weight(labels)

    assert weight == pytest.approx(2.0)


def test_scale_pos_weight_when_class_is_single_then_neutral_one() -> None:
    # Arrange: однокласова вибірка - вага класу невизначена, рішення лишається за fit моделі
    labels = np.array([1, 1, 1], dtype=np.int8)

    weight = _scale_pos_weight(labels)

    assert weight == pytest.approx(1.0)


# ── довірчий інтервал AUC і AUC-PR (SCR-1c) ──────────────────────────────────


def test_bootstrap_auc_ci_when_labels_have_both_classes_then_interval_brackets_point_estimate() -> None:
    # Arrange: 5 негативних (бали 1..5) і 5 позитивних (3.5, 6, 7, 8, 9). Пар 25, позитивний бал 3.5
    # перемагає три негативні -> точкова AUC = 23/25 = 0.92
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int8)
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 3.5, 6.0, 7.0, 8.0, 9.0], dtype=np.float64)

    interval = _bootstrap_auc_ci(y_true, scores, random_state=42)

    assert interval is not None
    # n_bootstrap - фактично використані ресемпли, не запитані 2000: при seed=42 і 10 рядках 5 з
    # 2000 ресемплів однокласові, AUC на них не визначений, і в перцентиль вони не входять
    assert interval["n_bootstrap"] == 1995
    assert interval["low"] <= 0.92 <= interval["high"]
    assert 0.0 <= interval["low"] <= interval["high"] <= 1.0


def test_bootstrap_auc_ci_when_labels_are_single_class_then_none() -> None:
    # Arrange: жоден ресемпл не буде двокласовим - інтервал не існує, а не дорівнює NaN
    y_true = np.array([1, 1, 1, 1], dtype=np.int8)
    scores = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)

    interval = _bootstrap_auc_ci(y_true, scores, random_state=42)

    assert interval is None


def test_bootstrap_auc_ci_when_same_random_state_then_interval_reproducible() -> None:
    # Arrange
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int8)
    scores = np.array([0.1, 0.4, 0.2, 0.9, 0.3, 0.8], dtype=np.float64)

    first = _bootstrap_auc_ci(y_true, scores, random_state=7)
    second = _bootstrap_auc_ci(y_true, scores, random_state=7)

    assert first == second


def test_average_precision_when_ranking_is_imperfect_then_matches_hand_computed_value() -> None:
    # Arrange: ранжування 0.9(поз), 0.5(нег), 0.1(поз) -> AP = (1/1 + 2/3)/2 = 0.8333333
    y_true = np.array([1, 0, 1], dtype=np.int8)
    scores = np.array([0.9, 0.5, 0.1], dtype=np.float64)

    value = _average_precision(y_true, scores)

    assert value == pytest.approx(0.8333333333)


def test_average_precision_when_labels_are_single_class_then_none() -> None:
    # Arrange: те саме правило, що й для auc_roc - метрика невизначена, у звіт іде None, не NaN
    y_true = np.array([1, 1, 1], dtype=np.int8)
    scores = np.array([0.9, 0.5, 0.1], dtype=np.float64)

    value = _average_precision(y_true, scores)

    assert value is None


# ── повний прогін compute_scoring ────────────────────────────────────────────


def _seed(tmp_path: Path) -> dict[str, Path]:
    indicators_path = tmp_path / "gold" / "indicators.parquet"
    silver_path = tmp_path / "silver" / "tenders.parquet"
    monitoring_path = tmp_path / "bronze" / "audit" / "monitoring_index.parquet"
    scaler_path = tmp_path / "models" / "scaler_v1.json"
    _write_scaler(scaler_path)
    return {"indicators": indicators_path, "silver": silver_path, "monitoring": monitoring_path, "scaler": scaler_path}


def test_compute_scoring_when_indicator_row_has_no_silver_pair_then_join_mismatch_counted(tmp_path: Path) -> None:
    paths = _seed(tmp_path)
    _write_indicators(
        paths["indicators"],
        [_indicator_row("t1"), _indicator_row("t1b"), _indicator_row("t2"), _indicator_row("orphan")],
    )
    _write_silver(
        paths["silver"],
        [
            {"id": "t1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "t1b", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "t2", "segment": "A", "regime_date": date(2025, 5, 1)},
        ],
    )
    # два промоніторені рядки навчального вікна - LGBM вимагає щонайменше два семпли для fit
    _write_monitoring(
        paths["monitoring"],
        [
            {"monitoring_id": "m1", "tender_id": "t1", "status": "declined"},
            {"monitoring_id": "m2", "tender_id": "t1b", "status": "addressed"},
        ],
    )

    report = compute_scoring(
        paths["indicators"],
        paths["silver"],
        paths["monitoring"],
        _REAL_WEIGHTS_CSV,
        paths["scaler"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
    )

    assert report.join_mismatches == 1
    assert report.noncompetitive_test_population == 1


def test_compute_scoring_when_inputs_valid_then_report_holds_three_models(tmp_path: Path) -> None:
    paths = _seed(tmp_path)
    _write_indicators(
        paths["indicators"],
        [
            _indicator_row("train1", distance_to_salient_threshold=0.1),
            _indicator_row("train2", distance_to_salient_threshold=0.9),
            _indicator_row("test1", distance_to_salient_threshold=0.2),
            _indicator_row("test2", distance_to_salient_threshold=0.8),
        ],
    )
    _write_silver(
        paths["silver"],
        [
            {"id": "train1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "train2", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "test1", "segment": "A", "regime_date": date(2025, 3, 1)},
            {"id": "test2", "segment": "A", "regime_date": date(2025, 4, 1)},
        ],
    )
    _write_monitoring(
        paths["monitoring"],
        [
            {"monitoring_id": "m1", "tender_id": "train1", "status": "addressed"},
            {"monitoring_id": "m2", "tender_id": "train2", "status": "declined"},
            {"monitoring_id": "m3", "tender_id": "test1", "status": "addressed"},
            {"monitoring_id": "m4", "tender_id": "test2", "status": "declined"},
        ],
    )

    report = compute_scoring(
        paths["indicators"],
        paths["silver"],
        paths["monitoring"],
        _REAL_WEIGHTS_CSV,
        paths["scaler"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
    )

    assert set(report.models) == {"weighted_index", "isolation_forest", "gbm"}
    assert report.noncompetitive_test_population == 2
    gbm = report.models["gbm"].as_dict()
    assert gbm["n_train_rows"] == 2
    assert gbm["n_labeled_train"] == 2
    assert gbm["n_labeled_test"] == 2
    assert "100" not in gbm["precision_at_k"]  # k=100 перевищує розмір міченої тестової вибірки (2)


def test_compute_scoring_when_train_and_test_populations_differ_then_isolation_forest_fits_on_train_only(
    tmp_path: Path,
) -> None:
    # Arrange: три рядки навчального вікна, два тестового - розміри мають розійтися в звіті, інакше
    # n_train_rows == n_test_rows за випадковим збігом, і регрес (IsolationForest, фітований на
    # тестовій популяції замість навчальної - рев'ю SCR-1) непомітний жодним assert
    paths = _seed(tmp_path)
    _write_indicators(
        paths["indicators"],
        [
            _indicator_row("train1"),
            _indicator_row("train2"),
            _indicator_row("train3"),
            _indicator_row("test1"),
            _indicator_row("test2"),
        ],
    )
    _write_silver(
        paths["silver"],
        [
            {"id": "train1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "train2", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "train3", "segment": "A", "regime_date": date(2023, 7, 1)},
            {"id": "test1", "segment": "A", "regime_date": date(2025, 3, 1)},
            {"id": "test2", "segment": "A", "regime_date": date(2025, 4, 1)},
        ],
    )
    _write_monitoring(
        paths["monitoring"],
        [
            {"monitoring_id": "m1", "tender_id": "train1", "status": "addressed"},
            {"monitoring_id": "m2", "tender_id": "train2", "status": "declined"},
        ],
    )

    report = compute_scoring(
        paths["indicators"],
        paths["silver"],
        paths["monitoring"],
        _REAL_WEIGHTS_CSV,
        paths["scaler"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
    )

    forest = report.models["isolation_forest"].as_dict()
    assert forest["n_train_rows"] == 3
    assert forest["n_test_rows"] == 2

    # WeightedIndexScorer нічого не підбирає - n_train_rows=0, не розмір тестової популяції
    assert report.models["weighted_index"].as_dict()["n_train_rows"] == 0


def test_compute_scoring_when_null_share_differs_between_windows_then_train_and_test_reported_apart(
    tmp_path: Path,
) -> None:
    # Arrange: buyer_hhi_window порожній у 1 з 4 рядків навчального вікна і в 1 з 2 рядків тестового.
    # Ваги v2 обґрунтовуються покриттям НАВЧАЛЬНОГО вікна (інакше вибір ваги зроблено за тією самою
    # популяцією, на якій модель оцінюється), а покриття тестового лишається діагностикою прогону.
    paths = _seed(tmp_path)
    _write_indicators(
        paths["indicators"],
        [
            _indicator_row("train1", buyer_hhi_window=None),
            _indicator_row("train2"),
            _indicator_row("train3"),
            _indicator_row("train4"),
            _indicator_row("test1", buyer_hhi_window=None),
            _indicator_row("test2"),
        ],
    )
    _write_silver(
        paths["silver"],
        [
            {"id": "train1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "train2", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "train3", "segment": "A", "regime_date": date(2023, 7, 1)},
            {"id": "train4", "segment": "A", "regime_date": date(2023, 8, 1)},
            {"id": "test1", "segment": "A", "regime_date": date(2025, 3, 1)},
            {"id": "test2", "segment": "A", "regime_date": date(2025, 4, 1)},
        ],
    )
    _write_monitoring(
        paths["monitoring"],
        [
            {"monitoring_id": "m1", "tender_id": "train1", "status": "addressed"},
            {"monitoring_id": "m2", "tender_id": "train2", "status": "declined"},
        ],
    )

    report = _run(paths)

    # 1/4 навчального вікна проти 1/2 тестового - різні числа з різних популяцій, не одне й те саме
    assert report.feature_null_share_train["buyer_hhi_window"] == pytest.approx(0.25)
    assert report.feature_null_share["buyer_hhi_window"] == pytest.approx(0.5)
    assert report.feature_null_share_train["december_weight"] == pytest.approx(0.0)
    assert report.as_metrics()["feature_null_share_train"]["buyer_hhi_window"] == pytest.approx(0.25)


def test_compute_scoring_when_segment_is_competitive_then_row_excluded_from_population(tmp_path: Path) -> None:
    paths = _seed(tmp_path)
    _write_indicators(
        paths["indicators"],
        [_indicator_row("train1"), _indicator_row("train2"), _indicator_row("t1"), _indicator_row("t2")],
    )
    _write_silver(
        paths["silver"],
        [
            {"id": "train1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "train2", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "t1", "segment": "A", "regime_date": date(2025, 5, 1)},
            {"id": "t2", "segment": "C", "regime_date": date(2025, 5, 1)},
        ],
    )
    _write_monitoring(
        paths["monitoring"],
        [
            {"monitoring_id": "m1", "tender_id": "train1", "status": "declined"},
            {"monitoring_id": "m2", "tender_id": "train2", "status": "addressed"},
        ],
    )

    report = compute_scoring(
        paths["indicators"],
        paths["silver"],
        paths["monitoring"],
        _REAL_WEIGHTS_CSV,
        paths["scaler"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
    )

    assert report.noncompetitive_test_population == 1


# ── підбір гіперпараметрів, довірчий інтервал, відтворюваність (SCR-1c) ──────


def _seed_searchable(paths: dict[str, Path], test_rows: list[tuple[str, float, str]]) -> None:
    """20 мічених рядків навчального вікна (10/10) - менший клас 10 >= 5 блоків, тож пошук не пропускається.

    Фікстура призначена лише для перевірок на рівні compute_scoring: чи не зазирає підбір у тестове
    вікно і чи відтворюваний прогін. Сам CV на ній вироджений - продакшн-сітка містить
    min_child_samples=40 при 16 рядках на навчальну частину блоку, тож усі кандидати дають константну
    модель і mean_auc = 0,5. Поведінку підбору перевіряють тести на _drifting_search_fixture.
    """
    indicators: list[dict[str, Any]] = []
    silver: list[dict[str, Any]] = []
    monitoring: list[dict[str, Any]] = []
    for i in range(20):
        positive = i % 2 == 0
        tender_id = f"train{i}"
        distance = 0.05 + 0.01 * i if positive else 0.60 + 0.01 * i
        indicators.append(_indicator_row(tender_id, distance_to_salient_threshold=distance, series_length=i))
        silver.append({"id": tender_id, "segment": "A", "regime_date": date(2023, 1, 1) + timedelta(days=7 * i)})
        monitoring.append(
            {"monitoring_id": f"m{i}", "tender_id": tender_id, "status": "addressed" if positive else "declined"}
        )
    for j, (tender_id, distance, status) in enumerate(test_rows):
        indicators.append(_indicator_row(tender_id, distance_to_salient_threshold=distance, series_length=j))
        silver.append({"id": tender_id, "segment": "A", "regime_date": date(2025, 3, 1)})
        monitoring.append({"monitoring_id": f"mt{j}", "tender_id": tender_id, "status": status})

    _write_indicators(paths["indicators"], indicators)
    _write_silver(paths["silver"], silver)
    _write_monitoring(paths["monitoring"], monitoring)


def _run(paths: dict[str, Path], weights: Path = _REAL_WEIGHTS_V2_CSV) -> Any:
    return compute_scoring(
        paths["indicators"],
        paths["silver"],
        paths["monitoring"],
        weights,
        paths["scaler"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
    )


def test_compute_scoring_when_train_rows_below_cv_minimum_then_hyperparameter_search_skipped(tmp_path: Path) -> None:
    # Arrange: два мічені навчальні рядки - StratifiedKFold(5) неможливий, пошук має бути пропущений,
    # а GBM усе одно навчений на дефолтних гіперпараметрах
    paths = _seed(tmp_path)
    _write_indicators(
        paths["indicators"], [_indicator_row("train1"), _indicator_row("train2"), _indicator_row("test1")]
    )
    _write_silver(
        paths["silver"],
        [
            {"id": "train1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "train2", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "test1", "segment": "A", "regime_date": date(2025, 3, 1)},
        ],
    )
    _write_monitoring(
        paths["monitoring"],
        [
            {"monitoring_id": "m1", "tender_id": "train1", "status": "addressed"},
            {"monitoring_id": "m2", "tender_id": "train2", "status": "declined"},
        ],
    )

    report = _run(paths)

    gbm = report.models["gbm"].as_dict()
    assert gbm["hyperparameter_search"]["skipped"] is True
    assert gbm["hyperparameter_search"]["reason"]
    # пропуск пошуку не означає невідомих гіперпараметрів: фінальний фіт усе одно робиться з
    # конкретними значеннями, і саме вони йдуть у звіт, інакше прогін невідтворюваний
    assert gbm["hyperparameter_search"]["selected"] == {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
    }
    assert gbm["hyperparameter_search"]["duration_s"] == 0.0  # жодного фіту не зроблено
    assert gbm["n_train_rows"] == 2  # модель усе одно навчена


def test_compute_scoring_when_test_population_differs_then_selected_params_stay_identical(tmp_path: Path) -> None:
    # Arrange: те саме навчальне вікно, дві протилежні тестові популяції. Якщо підбір гіперпараметрів
    # хоч якось зазирає в test, обрані параметри розійдуться між прогонами.
    first_paths = _seed(tmp_path / "a")
    second_paths = _seed(tmp_path / "b")
    _seed_searchable(first_paths, [("test1", 0.02, "addressed"), ("test2", 0.90, "declined")])
    _seed_searchable(second_paths, [("test1", 0.02, "declined"), ("test2", 0.90, "addressed")])

    first = _run(first_paths).models["gbm"].as_dict()["hyperparameter_search"]
    second = _run(second_paths).models["gbm"].as_dict()["hyperparameter_search"]

    assert first["skipped"] is False
    assert first["selected"] == second["selected"]
    assert set(first["selected"]) == {
        "n_estimators",
        "learning_rate",
        "num_leaves",
        "min_child_samples",
        "reg_alpha",
        "reg_lambda",
    }
    assert first["best_in_time_cv_auc_roc"] == second["best_in_time_cv_auc_roc"]


def test_compute_scoring_when_train_rows_written_in_reverse_order_then_search_result_identical(tmp_path: Path) -> None:
    # Arrange: ті самі рядки навчального вікна, у другому прогоні записані у зворотному порядку.
    # Перевірка стосується блоку hyperparameter_search: блок CV - відрізок поданого порядку рядків,
    # тож підбір має бачити їх у порядку дати незалежно від порядку читання parquet. Поведінку самого
    # підбору при неупорядкованому вході перевіряє test_search_gbm_params_when_rows_arrive_unsorted_...
    # на недегенеративній фікстурі, а відтворюваність балів лісу - тест на _seed_tied_dates нижче.
    straight = _seed(tmp_path / "a")
    reversed_paths = _seed(tmp_path / "b")
    _seed_searchable(straight, [("test1", 0.02, "addressed"), ("test2", 0.90, "declined")])
    _seed_searchable(reversed_paths, [("test1", 0.02, "addressed"), ("test2", 0.90, "declined")])
    for key in ("indicators", "silver"):
        pl.read_parquet(reversed_paths[key]).reverse().write_parquet(reversed_paths[key])

    first = _run(straight).models["gbm"].as_dict()["hyperparameter_search"]
    second = _run(reversed_paths).models["gbm"].as_dict()["hyperparameter_search"]

    assert first["skipped"] is False
    assert first["selected"] == second["selected"]
    assert first["best_in_time_cv_auc_roc"] == second["best_in_time_cv_auc_roc"]


def _seed_tied_dates(paths: dict[str, Path]) -> None:
    """300 навчальних рядків на 60 датах (по 5 на дату) і 20 тестових рядків 2025 року.

    Розмір підібраний під IsolationForestScorer: max_samples="auto" дає min(256, n), тож порядкова
    чутливість семплінгу проявляється лише при n_train > 256. Дати навмисно з повторами - сортування
    самою лише датою стабільне й усередині дати лишає порядок читання parquet як є.
    """
    indicators: list[dict[str, Any]] = []
    silver: list[dict[str, Any]] = []
    for i in range(300):
        tender_id = f"train{i:03d}"
        indicators.append(
            _indicator_row(
                tender_id,
                distance_to_salient_threshold=0.002 * (i % 97),
                series_length=i % 13,
                buyer_hhi_window=0.01 * (i % 51),
                top_supplier_share_window=0.005 * (i % 41),
                december_weight=0.02 * (i % 29),
            )
        )
        silver.append({"id": tender_id, "segment": "A", "regime_date": date(2023, 1, 2) + timedelta(days=7 * (i // 5))})
    for j in range(20):
        tender_id = f"test{j:02d}"
        indicators.append(
            _indicator_row(
                tender_id,
                distance_to_salient_threshold=0.03 * j,
                series_length=j % 7,
                buyer_hhi_window=0.02 * j,
                top_supplier_share_window=0.01 * j,
                december_weight=0.05 * j,
            )
        )
        silver.append({"id": tender_id, "segment": "A", "regime_date": date(2025, 3, 1) + timedelta(days=j)})

    _write_indicators(paths["indicators"], indicators)
    _write_silver(paths["silver"], silver)
    # Двох мічених рядків досить для фіту GBM; підбір на них пропускається, предмет тесту - ліс
    _write_monitoring(
        paths["monitoring"],
        [
            {"monitoring_id": "m1", "tender_id": "train000", "status": "addressed"},
            {"monitoring_id": "m2", "tender_id": "train299", "status": "declined"},
        ],
    )


def test_compute_scoring_when_train_rows_read_in_reverse_order_then_isolation_forest_scores_identical(
    tmp_path: Path,
) -> None:
    # Arrange: та сама навчальна популяція на 300 рядків, у другому прогоні прочитана у зворотному
    # порядку. IsolationForest семплить ПОЗИЦІЇ рядків (max_samples=256 < 300), тому без повного
    # упорядкування входу той самий набір рядків дає інші дерева й інші бали.
    straight = _seed(tmp_path / "a")
    reversed_paths = _seed(tmp_path / "b")
    _seed_tied_dates(straight)
    _seed_tied_dates(reversed_paths)
    for key in ("indicators", "silver"):
        pl.read_parquet(reversed_paths[key]).reverse().write_parquet(reversed_paths[key])

    first = _run(straight).models["isolation_forest"].as_dict()
    second = _run(reversed_paths).models["isolation_forest"].as_dict()

    assert first["n_train_rows"] == 300
    for key in ("score_min", "score_q25", "score_median", "score_q75", "score_max"):
        assert first[key] == second[key], key


def _seed_bootstrap_ci(paths: dict[str, Path]) -> None:
    """30/30 мічених навчальних рядків із чистим сигналом і 60 мічених тестових рядків із шумом.

    Шум потрібен, щоб AUC вийшов проміжним (не 1,0): на виродженому AUC бутстреп-інтервал сходиться
    в точку й перестає розрізняти порядок рядків, заради якого фікстура й будується.
    """
    indicators: list[dict[str, Any]] = []
    silver: list[dict[str, Any]] = []
    monitoring: list[dict[str, Any]] = []
    for i in range(60):
        tender_id = f"train{i:03d}"
        positive = i % 2 == 0
        # distance_to_salient_threshold - lower_is_riskier, тож мітка 1 лежить на малих відстанях
        distance = 0.004 * (i % 25) if positive else 0.5 + 0.004 * (i % 25)
        indicators.append(_indicator_row(tender_id, distance_to_salient_threshold=distance, series_length=i % 11))
        silver.append({"id": tender_id, "segment": "A", "regime_date": date(2023, 1, 2) + timedelta(days=7 * i)})
        monitoring.append(
            {"monitoring_id": f"m{i}", "tender_id": tender_id, "status": "addressed" if positive else "declined"}
        )
    for j in range(60):
        tender_id = f"test{j:03d}"
        risky = j % 2 == 0
        # кожен четвертий тестовий рядок навмисно суперечить сигналу відстані -> AUC 0,7, а не 1,0
        positive = risky != (j % 4 == 3)
        distance = 0.01 * (j % 20) if risky else 0.4 + 0.01 * (j % 20)
        indicators.append(_indicator_row(tender_id, distance_to_salient_threshold=distance, series_length=j % 7))
        silver.append({"id": tender_id, "segment": "A", "regime_date": date(2025, 2, 1) + timedelta(days=j)})
        monitoring.append(
            {"monitoring_id": f"mt{j}", "tender_id": tender_id, "status": "addressed" if positive else "declined"}
        )

    _write_indicators(paths["indicators"], indicators)
    _write_silver(paths["silver"], silver)
    _write_monitoring(paths["monitoring"], monitoring)


def test_compute_scoring_when_test_rows_read_in_reverse_order_then_bootstrap_auc_ci_identical(tmp_path: Path) -> None:
    # Arrange: та сама мічена тестова вибірка, у другому прогоні прочитана у зворотному порядку.
    # _bootstrap_auc_ci ресемплить ПОЗИЦІЇ рядків, тому межі інтервалу залежать від порядку вибірки,
    # тоді як точкові AUC і average_precision - ні. Без сортування тестової популяції той самий
    # вхід давав різні межі між прогонами (рев'ю SCR-1c: 0,5806858 проти 0,5795881).
    straight = _seed(tmp_path / "a")
    reversed_paths = _seed(tmp_path / "b")
    _seed_bootstrap_ci(straight)
    _seed_bootstrap_ci(reversed_paths)
    for key in ("indicators", "silver"):
        pl.read_parquet(reversed_paths[key]).reverse().write_parquet(reversed_paths[key])

    first = _run(straight).models["gbm"].as_dict()
    second = _run(reversed_paths).models["gbm"].as_dict()

    # інтервал має бути невиродженим, інакше рівність меж нічого не доводить
    assert first["auc_roc_ci"]["low"] < first["auc_roc_ci"]["high"]
    assert first["auc_roc"] == second["auc_roc"]
    assert first["average_precision"] == second["average_precision"]
    assert first["auc_roc_ci"] == second["auc_roc_ci"]


def test_time_block_splits_when_rows_are_time_ordered_then_validation_folds_are_contiguous_blocks() -> None:
    # Arrange: 20 рядків у порядку зростання дати. Ознаки - віконні агрегати, спільні для сусідніх
    # рядків того самого замовника чи серії, тому випадкове перемішування розкидає рядки-побратими
    # між навчальною і валідаційною частинами фолду й завищує CV. Розбиття на послідовні відрізки
    # дає суцільні календарні блоки за побудовою: {0..3}, {4..7}, {8..11}, {12..15}, {16..19}.
    splits = _time_block_splits(20, n_splits=5)

    valid_blocks = [[int(i) for i in valid_index] for _, valid_index in splits]
    assert valid_blocks == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15], [16, 17, 18, 19]]


def test_time_block_splits_when_row_count_is_not_divisible_then_leading_blocks_take_the_remainder() -> None:
    # Arrange: 23 рядки на 5 блоків - 23 = 5*4 + 3, тож перші три блоки дістають по 5 рядків, решта по 4.
    # Навчальна частина фолду - доповнення його блоку, у зростаючому порядку індексів обабіч блоку.
    splits = _time_block_splits(23, n_splits=5)

    valid_blocks = [[int(i) for i in valid_index] for _, valid_index in splits]
    assert valid_blocks == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14], [15, 16, 17, 18], [19, 20, 21, 22]]
    train_second = [int(i) for i in splits[1][0]]
    assert train_second == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]


def test_time_block_splits_when_class_drifts_in_time_then_blocks_ignore_labels() -> None:
    # Arrange: 12 позитивних, далі 8 негативних - частка позитивного класу дрейфує в часі (SCR-1:
    # positive_rate_test = 0,8123 на 2025 році, сталою в 2022-2024 її вважати нема підстав).
    # StratifiedKFold(shuffle=False) різав КОЖЕН клас окремо і склеював шматки: перший фолд діставав
    # {0,1,2} з голови позитивних і {12,13} з голови негативних - два календарні уривки замість блоку,
    # а валідаційні вікна різних фолдів перекривалися в часі. Блоки не дивляться на мітку взагалі.
    y = np.array([1] * 12 + [0] * 8, dtype=np.int8)

    splits = _time_block_splits(len(y), n_splits=5)

    valid_blocks = [[int(i) for i in valid_index] for _, valid_index in splits]
    assert valid_blocks == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15], [16, 17, 18, 19]]
    # наслідок для класів: за повного розділення в часі кожен блок однокласовий - це очікуваний
    # дрейф, а не помилка; AUC на такому блоці невизначений і блок випадає з усереднення
    assert [sorted({int(v) for v in y[block]}) for _, block in splits] == [[1], [1], [1], [0], [0]]


def test_time_block_splits_when_fold_is_imbalanced_then_local_class_weight_differs_from_global() -> None:
    # Arrange: 12 позитивних і 8 негативних. Глобально 8/12 = 0,6667. Фолд із суто позитивним блоком
    # (0-2) лишає на навчання 8 позитивних і 8 негативних -> 8/8 = 1,0; фолд із суто негативним
    # блоком (3-4) лишає 12 і 4 -> 4/12 = 0,3333. Жодне з п'яти значень не дорівнює глобальному:
    # вага класу має рахуватися на навчальній частині КОЖНОГО фолду, інакше баланс валідаційної
    # частини просочується у вагу, з якою її ж і прогнозують.
    y = np.array([1] * 12 + [0] * 8, dtype=np.int8)

    splits = _time_block_splits(len(y), n_splits=5)

    fold_weights = [_scale_pos_weight(y[train_index]) for train_index, _ in splits]
    assert _scale_pos_weight(y) == pytest.approx(0.6666666667)
    assert fold_weights == pytest.approx([1.0, 1.0, 1.0, 0.3333333333, 0.3333333333])


# Недегенеративна фікстура підбору (рев'ю SCR-1c, другий раунд). Продакшн-сітка містить
# min_child_samples=40, а 20 мічених рядків _seed_searchable дають 16 на навчальну частину фолду:
# жоден вузол не ділиться, усі кандидати вироджуються в константу і mean_auc == 0,5 тотожно,
# незалежно від даних. На такій фікстурі тести сортування й ваги класу проходили б і після
# вилучення обох фіксів. Тут - 400 рядків, чотири часові блоки по 100 і сітка, у якій
# min_child_samples менший за розмір блоку, тож CV справді розрізняє кандидатів.
_SEARCH_FEATURES: tuple[str, ...] = ("distance_to_salient_threshold", "series_length")
_SEARCH_CONSTRAINTS: tuple[int, ...] = (-1, 1)  # відстань - lower_is_riskier, довжина серії - higher
_BASE_GRID: dict[str, Any] = {"learning_rate": (0.05,), "num_leaves": (2,), "min_child_samples": (5,)}
_WEAK_GRID = _BASE_GRID | {"n_estimators": (10,)}
_STRONG_GRID = _BASE_GRID | {"n_estimators": (200,)}


def _drifting_search_fixture(
    pos_per_ten: tuple[int, ...] = (9, 7, 3, 1), n_per_block: int = 100, seed: int = 7
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int8], list[date]]:
    """400 рядків у порядку дати; частка позитивного класу дрейфує по чотирьох часових блоках.

    Дрейф навмисний: саме він робить склад блоку значущим (порядок рядків впливає на результат)
    і розводить вагу класу навчальної частини кожного фолду з глобальною.
    """
    rng = np.random.default_rng(seed)
    labels = [1 if (i % 10) < pos else 0 for pos in pos_per_ten for i in range(n_per_block)]
    y = np.array(labels, dtype=np.int8)
    distance = 0.50 - 0.30 * y + rng.normal(0.0, 0.22, len(y))
    series = np.clip(np.rint(2.0 + 6.0 * y + rng.normal(0.0, 4.0, len(y))), 0.0, None)
    matrix = np.column_stack([distance, series]).astype(np.float64)
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(len(y))]
    return matrix, y, dates


def _run_search(
    matrix: npt.NDArray[np.float64],
    y: npt.NDArray[np.int8],
    dates: list[date],
    grid: dict[str, Any],
    *,
    n_iter: int = 1,
    n_splits: int = 4,
) -> dict[str, Any]:
    return _search_gbm_params(
        matrix,
        y,
        dates,
        feature_names=_SEARCH_FEATURES,
        random_state=42,
        monotone_constraints=_SEARCH_CONSTRAINTS,
        param_grid=grid,
        n_splits=n_splits,
        n_iter=n_iter,
    )


def test_search_gbm_params_when_candidates_differ_in_capacity_then_cross_validation_separates_them() -> None:
    # Arrange: два кандидати, що відрізняються лише кількістю дерев (10 проти 200). Якщо CV вироджена,
    # обидва дали б тотожний mean_auc і тест на вибір найкращого нічого б не доводив.
    matrix, y, dates = _drifting_search_fixture()

    weak = _run_search(matrix, y, dates, _WEAK_GRID)["best_in_time_cv_auc_roc"]
    strong = _run_search(matrix, y, dates, _STRONG_GRID)["best_in_time_cv_auc_roc"]
    both = _run_search(matrix, y, dates, _BASE_GRID | {"n_estimators": (10, 200)}, n_iter=2)

    # премиса недегенеративності: сусідні кандидати дають різний CV-результат, і він не 0,5
    assert weak == pytest.approx(0.9116269841, abs=1e-3)
    assert strong == pytest.approx(0.9396031746, abs=1e-3)
    assert weak < strong
    # наслідок: пошук обирає кращого з двох, а не першого-ліпшого
    assert both["selected"]["n_estimators"] == 200
    assert both["best_in_time_cv_auc_roc"] == strong
    assert both["n_iter"] == 2
    assert both["n_splits"] == 4


def test_search_gbm_params_when_rows_arrive_unsorted_then_result_matches_time_ordered_input() -> None:
    # Arrange: ті самі 400 рядків, подані перемішаними. Блоки CV - відрізки поданого порядку, тому без
    # сортування за датою всередині підбору блок перестає бути календарним: дрейф частки позитивного
    # класу розмазується по всіх чотирьох блоках, і CV дає інше число (виміряно: 0,9266 проти 0,9396).
    matrix, y, dates = _drifting_search_fixture()
    order = np.random.default_rng(3).permutation(len(y))
    shuffled = (matrix[order], y[order], [dates[int(i)] for i in order])

    straight = _run_search(matrix, y, dates, _STRONG_GRID)
    scrambled = _run_search(*shuffled, _STRONG_GRID)

    assert straight["best_in_time_cv_auc_roc"] == scrambled["best_in_time_cv_auc_roc"]
    assert straight["selected"] == scrambled["selected"]


def test_search_gbm_params_when_class_balance_drifts_then_each_fold_uses_its_own_class_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: частки позитивного класу по блоках 90/70/30/10 зі 100 -> глобально 200/200, тобто
    # scale_pos_weight = 1,0 рівно. Навчальна частина кожного фолду - три інші блоки: 110 поз. і
    # 190 нег. -> 1,7273; 130/170 -> 1,3077; 170/130 -> 0,7647; 190/110 -> 0,5789. Жодне не дорівнює
    # глобальному, тож підміна ваги на глобальну помітна. GBMScorer тут - точка інтеграції з LightGBM,
    # а не доменна абстракція: spy на конструктор лише фіксує передане значення й делегує справжньому.
    captured: list[float | None] = []
    real_scorer = scoring_module.GBMScorer

    def _spy(*args: Any, **kwargs: Any) -> Any:
        captured.append(kwargs.get("scale_pos_weight"))
        return real_scorer(*args, **kwargs)

    monkeypatch.setattr(scoring_module, "GBMScorer", _spy)
    matrix, y, dates = _drifting_search_fixture()

    _run_search(matrix, y, dates, _STRONG_GRID)

    assert _scale_pos_weight(y) == pytest.approx(1.0)
    assert captured == pytest.approx([1.7272727273, 1.3076923077, 0.7647058824, 0.5789473684])


def test_search_gbm_params_when_one_time_block_is_single_class_then_block_drops_from_average() -> None:
    # Arrange: перший блок суто позитивний (10 з 10), решта змішані. AUC на однокласовій валідаційній
    # частині невизначений - такий блок має випасти з усереднення, а не дати NaN на весь кандидат.
    matrix, y, dates = _drifting_search_fixture(pos_per_ten=(10, 7, 3, 1))

    search = _run_search(matrix, y, dates, _STRONG_GRID)

    assert search["skipped"] is False
    assert search["n_blocks_scored"] == 3  # з чотирьох блоків
    assert search["best_in_time_cv_auc_roc"] == pytest.approx(0.9282539683, abs=1e-3)


def test_search_gbm_params_when_every_time_block_is_single_class_then_search_skipped() -> None:
    # Arrange: класи повністю розділені в часі (200 позитивних, далі 200 негативних) - кожен часовий
    # блок однокласовий, жоден не дає визначеного AUC. Меншого класу вистачає на чотири блоки, тож
    # guard малої вибірки не спрацьовує, і без окремої гілки середнє по порожньому списку дало б NaN
    # у звіті. Стратифікована CV цього випадку не мала: вона роздавала обидва класи в кожен фолд,
    # чим і фрагментувала час (рев'ю SCR-1c, другий раунд).
    matrix, y, dates = _drifting_search_fixture(pos_per_ten=(10, 10, 0, 0))

    search = _run_search(matrix, y, dates, _STRONG_GRID)

    assert search["skipped"] is True
    assert "AUC" in search["reason"]
    assert search["n_blocks_scored"] == 0
    assert search["best_in_time_cv_auc_roc"] is None
    assert search["selected"] == dict(GBM_DEFAULT_PARAMS)  # фінальний фіт усе одно з відомими значеннями
    assert search["n_splits"] == 4  # пошук справді відбувся, на відміну від guard малої вибірки
    assert search["duration_s"] > 0.0


def test_search_gbm_params_when_test_split_or_global_class_weight_passed_then_type_error() -> None:
    # Arrange: конструктивна межа витоку. Тестове вікно подати нікуди - параметра не існує, тож
    # виклик не доходить до тіла функції. Те саме для глобальної ваги класу: єдиний scale_pos_weight,
    # який може потрапити в модель фолду, - порахований усередині на навчальній частині цього фолду.
    # Вибірка навмисно мала: пошук у ній пропускається, тож жодного фіту тест не запускає.
    x = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    y = np.array([1, 0, 1, 0], dtype=np.int8)
    dates = [date(2023, 5, 1)] * 4
    common: dict[str, Any] = {"feature_names": ("series_length",), "random_state": 42, "monotone_constraints": (1,)}

    # Act / Assert
    assert _search_gbm_params(x, y, dates, **common)["skipped"] is True
    with pytest.raises(TypeError):
        _search_gbm_params(x, y, dates, **common, x_test=x, y_test=y)
    with pytest.raises(TypeError):
        _search_gbm_params(x, y, dates, **common, scale_pos_weight=1.0)


def test_search_gbm_params_when_test_features_differ_then_selection_is_identical(tmp_path: Path) -> None:
    # Arrange: те саме навчальне вікно, ті самі тестові МІТКИ, але протилежні значення ознак тестових
    # рядків. Попередній тест підміняв лише мітки й не ловив би підглядання в ознаки тестової популяції.
    first_paths = _seed(tmp_path / "a")
    second_paths = _seed(tmp_path / "b")
    _seed_searchable(first_paths, [("test1", 0.02, "addressed"), ("test2", 0.90, "declined")])
    _seed_searchable(second_paths, [("test1", 0.88, "addressed"), ("test2", 0.11, "declined")])

    first = _run(first_paths)
    second = _run(second_paths)

    # премиса: ознаки тестових рядків справді розійшлися - детермінований зважений індекс, який
    # рахується прямо з них, дає інший розподіл балів
    assert first.models["weighted_index"].score_min != second.models["weighted_index"].score_min
    first_search = first.models["gbm"].as_dict()["hyperparameter_search"]
    second_search = second.models["gbm"].as_dict()["hyperparameter_search"]
    assert first_search["selected"] == second_search["selected"]
    assert first_search["best_in_time_cv_auc_roc"] == second_search["best_in_time_cv_auc_roc"]


def test_compute_scoring_when_labeled_test_absent_then_interval_and_average_precision_are_none(tmp_path: Path) -> None:
    # Arrange: моніторинг охопив лише навчальне вікно - метрик на тестовому році не існує
    paths = _seed(tmp_path)
    _write_indicators(
        paths["indicators"], [_indicator_row("train1"), _indicator_row("train2"), _indicator_row("test1")]
    )
    _write_silver(
        paths["silver"],
        [
            {"id": "train1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "train2", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "test1", "segment": "A", "regime_date": date(2025, 3, 1)},
        ],
    )
    _write_monitoring(
        paths["monitoring"],
        [
            {"monitoring_id": "m1", "tender_id": "train1", "status": "addressed"},
            {"monitoring_id": "m2", "tender_id": "train2", "status": "declined"},
        ],
    )

    gbm = _run(paths).models["gbm"].as_dict()

    assert gbm["auc_roc"] is None
    assert gbm["auc_roc_ci"] is None
    assert gbm["average_precision"] is None


def test_compute_scoring_when_labeled_test_is_single_class_then_auc_and_average_precision_are_none(
    tmp_path: Path,
) -> None:
    # Arrange: обидва мічені тестові рядки з тією самою міткою - обидві метрики ранжування невизначені
    paths = _seed(tmp_path)
    _write_indicators(
        paths["indicators"],
        [_indicator_row("train1"), _indicator_row("train2"), _indicator_row("test1"), _indicator_row("test2")],
    )
    _write_silver(
        paths["silver"],
        [
            {"id": "train1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "train2", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "test1", "segment": "A", "regime_date": date(2025, 3, 1)},
            {"id": "test2", "segment": "A", "regime_date": date(2025, 4, 1)},
        ],
    )
    _write_monitoring(
        paths["monitoring"],
        [
            {"monitoring_id": "m1", "tender_id": "train1", "status": "addressed"},
            {"monitoring_id": "m2", "tender_id": "train2", "status": "declined"},
            {"monitoring_id": "m3", "tender_id": "test1", "status": "addressed"},
            {"monitoring_id": "m4", "tender_id": "test2", "status": "addressed"},
        ],
    )

    gbm = _run(paths).models["gbm"].as_dict()

    assert gbm["n_labeled_test"] == 2
    assert gbm["auc_roc"] is None
    assert gbm["auc_roc_ci"] is None
    assert gbm["average_precision"] is None


def test_compute_scoring_when_metrics_serialised_then_carry_config_version_and_gbm_priors(tmp_path: Path) -> None:
    # Arrange: відтворюваність прогону - версія довідника ваг, вага класу й вектор напрямів у звіті
    paths = _seed(tmp_path)
    _seed_searchable(paths, [("test1", 0.02, "addressed"), ("test2", 0.90, "declined")])

    metrics = _run(paths).as_metrics()

    assert metrics["config_version"] == "v2"
    assert metrics["weights_version"] == "v2"
    gbm = metrics["models"]["gbm"]
    # 10 позитивних на 10 негативних у навчальній вибірці -> вага класу 1.0
    assert gbm["scale_pos_weight"] == pytest.approx(1.0)
    assert len(gbm["monotone_constraints"]) == len(metrics["feature_names"])
    # мічених тестових рядків лише два (1 і 0), тож половина ресемплів однокласова: 998 з 2000
    # придатних при seed=42. У звіт іде саме ця кількість - на ній порахований перцентиль
    assert gbm["auc_roc_ci"]["n_bootstrap"] == 998
    # ціна підбору (125 фітів) не входить у fit_duration_s фінальної моделі - інакше числа прогону
    # в журналі занижені на порядки
    assert gbm["hyperparameter_search"]["duration_s"] > 0.0
    assert json.dumps(metrics)  # звіт має лишатися серіалізовним


# ── per-tender зріз скорингу -> gold/scores.parquet (CORE-8) ─────────────────

_SCORES_COLUMNS: list[str] = ["tender_id", "score_final", "score_isolation", "score_gbm", "indicators"]
# Порядок ознак навмисно неалфавітний: ключі indicators мають виходити відсортованими незалежно від нього
_SCORES_FEATURES: tuple[str, ...] = ("series_length", "distance_to_salient_threshold")
_SCORES_WEIGHTS: dict[str, float] = {"series_length": 0.4, "distance_to_salient_threshold": -0.6}


def _two_row_scores(scaled: npt.NDArray[np.float64], weights: dict[str, float] = _SCORES_WEIGHTS) -> pl.DataFrame:
    """Зріз скорингу двох рядків: бал індексу рахує доменний скорер, бали лісу й GBM - фіксовані числа."""
    population = pl.DataFrame({"tender_id": ["t1", "t2"]})
    weighted = WeightedIndexScorer(_SCORES_FEATURES, weights).fit(scaled).score(scaled)
    return _build_scores_frame(
        population,
        scaled,
        _SCORES_FEATURES,
        weights,
        weighted,
        np.array([-0.12, 0.07], dtype=np.float64),
        np.array([0.31, 0.62], dtype=np.float64),
    )


def test_build_scores_frame_when_weights_and_scaled_values_known_then_scores_match_hand_computed_sum() -> None:
    # Arrange: ваги 0,4 (series_length) і -0,6 (distance). Рядок 1: 2,0*0,4 + 0,5*(-0,6) = 0,8 - 0,3 = 0,5;
    # рядок 2: 3,0*0,4 + (-1,0)*(-0,6) = 1,2 + 0,6 = 1,8
    scaled = np.array([[2.0, 0.5], [3.0, -1.0]], dtype=np.float64)

    frame = _two_row_scores(scaled)

    assert frame.columns == _SCORES_COLUMNS
    assert frame.get_column("tender_id").to_list() == ["t1", "t2"]
    assert frame.get_column("score_final").to_list() == pytest.approx([0.5, 1.8])
    # бали двох інших моделей ідуть окремими колонками і в score_final не змішуються
    assert frame.get_column("score_isolation").to_list() == pytest.approx([-0.12, 0.07])
    assert frame.get_column("score_gbm").to_list() == pytest.approx([0.31, 0.62])
    assert frame.schema["indicators"] == pl.String
    assert frame.schema["score_final"] == pl.Float64


def test_build_scores_frame_when_row_decomposed_then_indicators_hold_value_weight_and_contribution() -> None:
    # Arrange: той самий перший рядок - розкладка має містити обидві ознаки з ключами у алфавітному порядку
    scaled = np.array([[2.0, 0.5], [3.0, -1.0]], dtype=np.float64)

    frame = _two_row_scores(scaled)

    first: dict[str, dict[str, float]] = json.loads(frame.get_column("indicators")[0])
    assert list(first) == ["distance_to_salient_threshold", "series_length"]
    assert first["series_length"] == pytest.approx({"value": 2.0, "weight": 0.4, "contribution": 0.8})
    assert first["distance_to_salient_threshold"] == pytest.approx({"value": 0.5, "weight": -0.6, "contribution": -0.3})


def test_build_scores_frame_when_contributions_summed_then_equal_score_final() -> None:
    # Arrange: інваріант контракту indicators - сума внесків має відтворювати бал, інакше розкладка
    # у вітрині пояснює не той бал, який показано користувачеві
    scaled = np.array([[2.0, 0.5], [3.0, -1.0]], dtype=np.float64)

    frame = _two_row_scores(scaled)

    for row_indicators, score in zip(
        frame.get_column("indicators").to_list(), frame.get_column("score_final").to_list(), strict=True
    ):
        parsed: dict[str, dict[str, float]] = json.loads(row_indicators)
        assert abs(sum(item["contribution"] for item in parsed.values()) - score) < 1e-9


def test_build_scores_frame_when_feature_weight_is_zero_then_contribution_zero_and_feature_kept() -> None:
    # Arrange: нульова вага не виключає ознаку з розкладки - інакше склад JSON залежав би від довідника ваг
    scaled = np.array([[2.0, 0.5], [3.0, -1.0]], dtype=np.float64)
    weights = {"series_length": 0.0, "distance_to_salient_threshold": -0.6}

    frame = _two_row_scores(scaled, weights)

    first: dict[str, dict[str, float]] = json.loads(frame.get_column("indicators")[0])
    assert set(first) == {"series_length", "distance_to_salient_threshold"}
    assert first["series_length"] == pytest.approx({"value": 2.0, "weight": 0.0, "contribution": 0.0})
    assert frame.get_column("score_final").to_list() == pytest.approx([-0.3, 0.6])


def _seed_two_test_rows(paths: dict[str, Path]) -> None:
    """Дві неконкурентні процедури тестового року й дві навчальні - мінімум для фіту всіх трьох моделей."""
    _write_indicators(
        paths["indicators"],
        [
            _indicator_row("train1", distance_to_salient_threshold=0.1),
            _indicator_row("train2", distance_to_salient_threshold=0.9),
            _indicator_row("test1", distance_to_salient_threshold=0.2),
            _indicator_row("test2", distance_to_salient_threshold=0.8),
        ],
    )
    _write_silver(
        paths["silver"],
        [
            {"id": "train1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "train2", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "test1", "segment": "A", "regime_date": date(2025, 3, 1)},
            {"id": "test2", "segment": "A", "regime_date": date(2025, 4, 1)},
        ],
    )
    _write_monitoring(
        paths["monitoring"],
        [
            {"monitoring_id": "m1", "tender_id": "train1", "status": "addressed"},
            {"monitoring_id": "m2", "tender_id": "train2", "status": "declined"},
        ],
    )


def test_compute_scoring_when_scores_output_path_given_then_parquet_holds_row_per_test_tender(tmp_path: Path) -> None:
    # Arrange: скорується лише неконкурентна популяція тестового року - два рядки з чотирьох
    paths = _seed(tmp_path)
    _seed_two_test_rows(paths)
    scores_path = tmp_path / "gold" / "scores.parquet"

    report = compute_scoring(
        paths["indicators"],
        paths["silver"],
        paths["monitoring"],
        _REAL_WEIGHTS_CSV,
        paths["scaler"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
        scores_output_path=scores_path,
    )

    frame = pl.read_parquet(scores_path)
    assert frame.columns == _SCORES_COLUMNS
    assert frame.height == report.noncompetitive_test_population == 2
    assert sorted(frame.get_column("tender_id").to_list()) == ["test1", "test2"]
    # score_final - бал зваженого індексу, ансамблювання з рештою моделей не робиться
    assert sorted(frame.get_column("score_final").to_list()) == pytest.approx(
        [report.models["weighted_index"].score_min, report.models["weighted_index"].score_max]
    )
    for row_indicators, score in zip(
        frame.get_column("indicators").to_list(), frame.get_column("score_final").to_list(), strict=True
    ):
        parsed: dict[str, dict[str, float]] = json.loads(row_indicators)
        assert set(parsed) == set(_FEATURE_NAMES)
        assert abs(sum(item["contribution"] for item in parsed.values()) - score) < 1e-9


def test_compute_scoring_when_scores_output_path_absent_then_nothing_written(tmp_path: Path) -> None:
    # Arrange: за замовчуванням крок лишається суто аналітичним - файл per-tender балів не з'являється
    paths = _seed(tmp_path)
    _seed_two_test_rows(paths)

    report = compute_scoring(
        paths["indicators"],
        paths["silver"],
        paths["monitoring"],
        _REAL_WEIGHTS_CSV,
        paths["scaler"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
    )

    assert not (tmp_path / "gold" / "scores.parquet").exists()
    assert list((tmp_path / "gold").glob("*.parquet")) == [paths["indicators"]]
    assert set(report.models) == {"weighted_index", "isolation_forest", "gbm"}


def test_compute_scoring_when_input_file_missing_then_ingest_error(tmp_path: Path) -> None:
    paths = _seed(tmp_path)
    _write_indicators(paths["indicators"], [_indicator_row("t1")])
    # silver навмисно не записаний

    with pytest.raises(IngestError):
        compute_scoring(
            paths["indicators"],
            paths["silver"],
            paths["monitoring"],
            _REAL_WEIGHTS_CSV,
            paths["scaler"],
            train_start=_TRAIN_START,
            train_end=_TRAIN_END,
            test_year=_TEST_YEAR,
            random_state=42,
        )
