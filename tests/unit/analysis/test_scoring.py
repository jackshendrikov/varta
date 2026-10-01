import hashlib
import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from varta.core.exceptions import IngestError, SchemaError, ScoringError
from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
    LabelProvenance,
    RobustScalerParams,
    category_vocabulary_to_dict,
    feature_space,
    fit_category_vocabulary,
    fit_robust_scaler,
    robust_scaler_to_dict,
)
from varta.domain.scoring.artifact import ScorerArtifact, replay_scores
from varta.domain.scoring.gbm import _TRAIN_WINDOW_FLOOR, GBM_DEFAULT_PARAMS, ClassWeight, balanced_scale_pos_weight
from varta.services.analysis import scoring as scoring_module
from varta.services.analysis.scoring import (
    PRACTICAL_DEV_DELTA_AUC,
    EvaluationBlock,
    FoldSpec,
    ModelEvaluation,
    PairedDelta,
    ProtocolReport,
    TuningGrid,
    UnifiedMetrics,
    _average_precision,
    _bootstrap_auc_ci,
    _bootstrap_auc_ci_by_buyer,
    _build_scores_frame,
    _buyer_disjoint_split,
    _forward_block_splits,
    _impute_and_scale,
    _labeled_intersection,
    _monotone_constraints,
    _noncompetitive_population,
    _precision_at_k,
    _search_gbm_params,
    _select_protocol_gbm_params,
    _unified_metrics,
    binary_labels_from_monitoring,
    build_evaluation_protocol_report,
    build_split_manifest,
    compute_scoring,
    development_folds,
    fit_logistic_preprocessor,
    load_scorer_artifact,
    load_scoring_weights,
    load_tuning_grid,
    paired_delta,
    persist_scorer_artifact,
    preprocessor_from_artifact,
    render_evaluation_protocol_markdown,
    render_split_manifest_json,
    render_tuning_fingerprint_json,
    run_evaluation_protocol,
    training_labels_for_fold,
    tuning_fingerprint,
)

_FEATURE_NAMES = feature_space(LabelProvenance.EXTERNAL, registry=FEATURES)
# Простір, який пише фікстура ind_tender: V1-моделі порівняння плюс контекстний блок замороженого
# скорера. Останній живе лише у версійному наборі V2, тому в V1-просторі його колонок немає.
_WRITTEN_FEATURES = feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V2, registry=FEATURES)
_CONTEXT_FEATURES = tuple(name for name in _WRITTEN_FEATURES if FEATURES[name].group is FeatureGroup.CONTEXT)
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
_REAL_TUNING_GRID_CSV = Path(__file__).resolve().parents[3] / "config" / "gbm_tuning_grid_v1.csv"

_TRAIN_START = date(2022, 10, 19)
_TRAIN_END = date(2024, 12, 31)
# Тестовий рік фікстур збігається з вікном оцінювання фолду reused_2025, тому кожен виклик
# compute_scoring тут іде з confirm_reused_test=True: на синтетичних рядках підтвердження нічого не
# витрачає, а в продукті це і є той явний жест, якого вимагає одноразовий фінальний benchmark.
_TEST_YEAR = 2025


def _indicators_schema() -> dict[str, pl.DataType | type[pl.DataType]]:
    schema: dict[str, pl.DataType | type[pl.DataType]] = {"tender_id": pl.String}
    for name in _WRITTEN_FEATURES:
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
    for name in _WRITTEN_FEATURES:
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


# Два словники категорій ind_tender з однієї ознаки: у другому з'явилося значення "1000", яке
# лексикографічно стає перед "4500", тож код "4500" зсувається на одиницю. Саме цей зсув робить
# one-hot колонку артефакта "cpv4_code==<код>" вагою для іншого CPV.
_VOCABULARY_A: Final = ("0913", "4500")
_VOCABULARY_B: Final = ("0913", "1000", "4500")


def _write_category_vocabulary(path: Path, values: tuple[str, ...]) -> Path:
    """Словник категорій у тому ж вигляді, що пише збірка ind_tender; коди призначає домен."""
    vocabulary = fit_category_vocabulary(values, feature_name="cpv4_code", version="v1")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"cpv4_code": category_vocabulary_to_dict(vocabulary)}, ensure_ascii=False, indent=2)
    path.write_text(payload, encoding="utf-8", newline="\n")
    return path


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


# ── імпутація й скейлінг збагачених ознак (прогону скорингу review fix) ────────────────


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
    # деформація типового діапазону заради патологічного хвоста (рев'ю переоцінки ваг скорингу).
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
    # Жорсткий clip зробив би z=6 і z=10 тотожними 5.0 (прогін скорингу: 146 967 рядків, 4,6 % тестової популяції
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


# ── пріори GBM: напрям ознаки й вага класу (переоцінка ваг скорингу) ──────────────────────────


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


# ── довірчий інтервал AUC і AUC-PR (переоцінка ваг скорингу) ──────────────────────────────────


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


# ── заморожений скорер: препроцесор з артефакту й артефакт на диску ─────────


def _context_frame() -> pl.DataFrame:
    """Дві процедури з усіма контекстними ознаками: словник категорій і скейлер на ній не вироджені."""
    return pl.DataFrame({name: [0.0, 3.0] for name in _CONTEXT_FEATURES})


def _frozen_artifact(
    intercept: float = 0.0,
    *,
    category_vocabulary_sha256: str = "d" * 64,
    train_end: date = _TRAIN_END,
    **coefficients: float,
) -> ScorerArtifact:
    preprocessor = fit_logistic_preprocessor(_context_frame(), _CONTEXT_FEATURES, block_id="test")
    weights = dict.fromkeys(preprocessor.output_feature_names, 0.0)
    weights.update(coefficients)
    return ScorerArtifact(
        model_id="additive_context",
        version="v1",
        feature_names=_CONTEXT_FEATURES,
        feature_set_version="v2",
        feature_scope="context",
        numeric_feature_names=preprocessor.numeric_feature_names,
        categorical_feature_names=preprocessor.categorical_feature_names,
        category_levels=dict(preprocessor.category_levels),
        output_feature_names=preprocessor.output_feature_names,
        scaler=preprocessor.scaler,
        coefficients=weights,
        intercept=intercept,
        c=0.01,
        train_start=_TRAIN_START,
        train_end=train_end,
        registry_fingerprint="0f1e2d3c4b5a6978",
        feature_fingerprint="a" * 64,
        input_sha256={"indicators": "b" * 64},
        category_vocabulary_sha256=category_vocabulary_sha256,
        git_sha="c" * 40,
        fitted_at=datetime(2026, 1, 15, 9, 30, tzinfo=UTC),
    )


def _write_scorer_artifact(path: Path, **kwargs: Any) -> None:
    persist_scorer_artifact(_frozen_artifact(**kwargs), path)


def test_preprocessor_from_artifact_when_frame_transformed_then_matrix_matches_fitted_preprocessor() -> None:
    frame = _context_frame()
    fitted = fit_logistic_preprocessor(frame, _CONTEXT_FEATURES, block_id="test")

    replayed = preprocessor_from_artifact(_frozen_artifact())

    assert replayed.transform(frame).tolist() == fitted.transform(frame).tolist()


def test_preprocessor_from_artifact_when_category_levels_contradict_columns_then_scoring_error() -> None:
    artifact = _frozen_artifact()
    broken = replace(artifact, category_levels=dict.fromkeys(artifact.categorical_feature_names, (0,)))

    with pytest.raises(ScoringError, match="іншою версією препроцесора"):
        preprocessor_from_artifact(broken)


def test_persist_scorer_artifact_when_reloaded_then_artifact_identical(tmp_path: Path) -> None:
    artifact = _frozen_artifact(intercept=-1.25, log_amount=0.75)
    path = tmp_path / "models" / "scorer_additive_context_v1.json"

    persist_scorer_artifact(artifact, path)

    assert load_scorer_artifact(path) == artifact


def test_persist_scorer_artifact_when_written_twice_then_bytes_identical(tmp_path: Path) -> None:
    artifact = _frozen_artifact(intercept=-1.25)
    first_path, second_path = tmp_path / "first.json", tmp_path / "second.json"

    persist_scorer_artifact(artifact, first_path)
    persist_scorer_artifact(load_scorer_artifact(first_path), second_path)

    assert first_path.read_bytes() == second_path.read_bytes()


def test_load_scorer_artifact_when_file_absent_then_ingest_error(tmp_path: Path) -> None:
    path = tmp_path / "models" / "missing.json"

    with pytest.raises(IngestError, match="артефакт"):
        load_scorer_artifact(path)


# ── повний прогін compute_scoring ────────────────────────────────────────────


def _seed(tmp_path: Path, **artifact_fields: Any) -> dict[str, Path]:
    indicators_path = tmp_path / "gold" / "indicators.parquet"
    silver_path = tmp_path / "silver" / "tenders.parquet"
    monitoring_path = tmp_path / "bronze" / "audit" / "monitoring_index.parquet"
    scaler_path = tmp_path / "models" / "scaler_v1.json"
    scorer_path = tmp_path / "models" / "scorer_additive_context_v1.json"
    vocabulary_path = _write_category_vocabulary(tmp_path / "models" / "category_vocabulary_v1_v2.json", _VOCABULARY_A)
    _write_scaler(scaler_path)
    _write_scorer_artifact(
        scorer_path,
        intercept=-1.0,
        log_amount=0.5,
        category_vocabulary_sha256=_sha256(vocabulary_path),
        **artifact_fields,
    )
    return {
        "indicators": indicators_path,
        "silver": silver_path,
        "monitoring": monitoring_path,
        "scaler": scaler_path,
        "scorer": scorer_path,
        "vocabulary": vocabulary_path,
    }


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
        paths["scorer"],
        paths["vocabulary"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
        confirm_reused_test=True,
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
        paths["scorer"],
        paths["vocabulary"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
        confirm_reused_test=True,
    )

    assert set(report.models) == {"additive_context", "weighted_index", "isolation_forest", "gbm"}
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
    # тестовій популяції замість навчальної - рев'ю прогону скорингу) непомітний жодним assert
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
        paths["scorer"],
        paths["vocabulary"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
        confirm_reused_test=True,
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
        paths["scorer"],
        paths["vocabulary"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
        confirm_reused_test=True,
    )

    assert report.noncompetitive_test_population == 1


# ── ворота прогону: словник категорій, in-sample вікно, одноразовий тест ─────


def _guard_paths(tmp_path: Path, **artifact_fields: Any) -> dict[str, Path]:
    """Мінімальні входи compute_scoring: дві навчальні процедури й дві тестові, обидва класи міток."""
    paths = _seed(tmp_path, **artifact_fields)
    _seed_two_test_rows(paths)
    return paths


def _run_guarded(
    paths: dict[str, Path],
    *,
    train_end: date = _TRAIN_END,
    test_year: int = _TEST_YEAR,
    confirm_reused_test: bool = True,
) -> Any:
    return compute_scoring(
        paths["indicators"],
        paths["silver"],
        paths["monitoring"],
        _REAL_WEIGHTS_CSV,
        paths["scaler"],
        paths["scorer"],
        paths["vocabulary"],
        train_start=_TRAIN_START,
        train_end=train_end,
        test_year=test_year,
        random_state=42,
        confirm_reused_test=confirm_reused_test,
    )


def test_compute_scoring_when_category_vocabulary_matches_artifact_then_scoring_runs(tmp_path: Path) -> None:
    # Arrange: артефакт заморожений на тому самому словнику, що стоїть за ind_tender - позитивний контроль
    # до двох наступних тестів, інакше ScoringError у них не відрізнити від будь-якої іншої причини
    paths = _guard_paths(tmp_path)

    report = _run_guarded(paths)

    assert report.noncompetitive_test_population == 2


def test_compute_scoring_when_vocabulary_rebuilt_under_same_version_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: та сама версія скейлера в імені файлу, інший вміст - "4500" дістає код 4 замість 3,
    # і one-hot колонка артефакта починає важити інший CPV. Рядок версії цього не показує.
    paths = _guard_paths(tmp_path)
    _write_category_vocabulary(paths["vocabulary"], _VOCABULARY_B)

    with pytest.raises(ScoringError, match="словник категорій"):
        _run_guarded(paths)


def test_compute_scoring_when_vocabulary_of_another_scaler_version_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: словник іншої версії скейлера - інший файл, інші коди; артефакт заморожений не на ньому
    paths = _guard_paths(tmp_path)
    paths["vocabulary"] = _write_category_vocabulary(
        tmp_path / "models" / "category_vocabulary_v2_v2.json", _VOCABULARY_B
    )

    with pytest.raises(ScoringError, match="словник категорій"):
        _run_guarded(paths)


def test_compute_scoring_when_vocabulary_file_absent_then_ingest_error(tmp_path: Path) -> None:
    paths = _guard_paths(tmp_path)
    paths["vocabulary"].unlink()

    with pytest.raises(IngestError, match="category_vocabulary"):
        _run_guarded(paths)


def test_compute_scoring_when_training_window_covers_test_year_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: артефакт навчений по 2025-06-30, а скорується 2025 рік - половина тестової популяції
    # лежить у вікні навчання, тобто бал був би in-sample і жодного прапорця це не виправдовує
    paths = _guard_paths(tmp_path, train_end=date(2025, 6, 30))

    with pytest.raises(ScoringError, match="in-sample"):
        _run_guarded(paths)


def test_compute_scoring_when_training_window_ends_on_test_year_start_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: межа вікна - 1 січня тестового року. Рядок цієї дати вже в навчанні, тож "передує"
    # означає строго раніше за 1 січня, а не "не пізніше"
    paths = _guard_paths(tmp_path, train_end=date(2025, 1, 1))

    with pytest.raises(ScoringError, match="in-sample"):
        _run_guarded(paths)


def test_compute_scoring_when_reused_test_year_without_confirmation_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: 2025 рік - вікно оцінювання фолду reused_2025, одноразовий фінальний benchmark
    paths = _guard_paths(tmp_path)

    with pytest.raises(ScoringError, match="reused_2025"):
        _run_guarded(paths, confirm_reused_test=False)


def test_compute_scoring_when_development_test_year_then_confirmation_not_required(tmp_path: Path) -> None:
    # Arrange: 2024 рік лежить у вікнах оцінювання development-фолдів, а вікно навчання артефакта
    # закінчується 2023-12-31 - прогін має пройти без жодного підтвердження
    paths = _guard_paths(tmp_path, train_end=date(2023, 12, 31))
    _write_silver(
        paths["silver"],
        [
            {"id": "train1", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "train2", "segment": "A", "regime_date": date(2023, 6, 1)},
            {"id": "test1", "segment": "A", "regime_date": date(2024, 3, 1)},
            {"id": "test2", "segment": "A", "regime_date": date(2024, 4, 1)},
        ],
    )

    report = _run_guarded(paths, train_end=date(2023, 12, 31), test_year=2024, confirm_reused_test=False)

    assert report.test_year == 2024
    assert report.noncompetitive_test_population == 2


# ── підбір гіперпараметрів, довірчий інтервал, відтворюваність (переоцінка ваг скорингу) ──────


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
        paths["scorer"],
        paths["vocabulary"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
        confirm_reused_test=True,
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
    # вхід давав різні межі між прогонами (рев'ю переоцінки ваг скорингу: 0,5806858 проти 0,5795881).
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


def _ordered_dates(n_rows: int, start: date = date(2023, 1, 1)) -> list[date]:
    """n_rows дат у зростаючому порядку по одній на добу - вхідна умова _forward_block_splits."""
    return [start + timedelta(days=i) for i in range(n_rows)]


def test_forward_block_splits_when_rows_are_time_ordered_then_train_is_strictly_earlier_prefix() -> None:
    # Arrange: 20 рядків у порядку зростання дати, 5 блоків по 4. Forward-семантика: валідація фолду -
    # черговий блок, навчання - усе, що було раніше. Перший блок валідаційним не буває (навчати нема на
    # чому), тому фолдів чотири, а не п'ять. Блокована CV натомість брала в навчання й пізніші блоки,
    # тобто оцінювала модель, яка бачила майбутнє (refactoring_plan §14.2 п.4).
    splits = _forward_block_splits(_ordered_dates(20), n_splits=5)

    valid_blocks = [[int(i) for i in valid_index] for _, valid_index in splits]
    train_blocks = [[int(i) for i in train_index] for train_index, _ in splits]
    assert valid_blocks == [[4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15], [16, 17, 18, 19]]
    assert train_blocks == [list(range(4)), list(range(8)), list(range(12)), list(range(16))]


def test_forward_block_splits_when_row_count_is_not_divisible_then_leading_blocks_take_the_remainder() -> None:
    # Arrange: 23 рядки на 5 блоків - 23 = 5*4 + 3, тож перші три блоки дістають по 5 рядків, решта по 4.
    # Навчальна частина фолду лишається суцільним префіксом, що зростає разом із номером фолду.
    splits = _forward_block_splits(_ordered_dates(23), n_splits=5)

    valid_blocks = [[int(i) for i in valid_index] for _, valid_index in splits]
    assert valid_blocks == [[5, 6, 7, 8, 9], [10, 11, 12, 13, 14], [15, 16, 17, 18], [19, 20, 21, 22]]
    assert [int(train_index[-1]) for train_index, _ in splits] == [4, 9, 14, 18]


def test_forward_block_splits_when_boundary_date_repeats_then_tied_rows_leave_the_train_part() -> None:
    # Arrange: дати [d0, d1, d1, d2] на 2 блоки -> валідація {2,3} починається з d1, а рядок 1 має ту
    # саму дату. Залишити його в навчанні означало б max(train) == min(validation): межа фолду
    # перестає бути часовою, бо порядок усередині доби беруть із порядку читання parquet.
    d0, d1, d2 = date(2023, 1, 1), date(2023, 2, 1), date(2023, 3, 1)
    dates = [d0, d1, d1, d2]

    splits = _forward_block_splits(dates, n_splits=2)

    train_index, valid_index = splits[0]
    assert [int(i) for i in train_index] == [0]
    assert [int(i) for i in valid_index] == [2, 3]
    assert max(dates[int(i)] for i in train_index) < min(dates[int(i)] for i in valid_index)


def test_forward_block_splits_when_all_rows_share_one_date_then_no_fold_is_produced() -> None:
    # Arrange: усі 12 рядків однією датою - жоден блок не має строго ранішої навчальної частини,
    # тож forward-фолду не існує. Порожній перелік - коректна відповідь, підбір її окремо обробляє.
    splits = _forward_block_splits([date(2023, 5, 1)] * 12, n_splits=4)

    assert splits == []


def test_forward_block_splits_when_class_drifts_in_time_then_fold_weight_uses_only_earlier_blocks() -> None:
    # Arrange: 12 позитивних, далі 8 негативних; 5 блоків по 4. Глобально 8/12 = 0,6667. Навчальні
    # префікси фолдів: {0..3}, {0..7}, {0..11} - суто позитивні, вага вироджена в 1,0; {0..15} містить
    # 12 позитивних і 4 негативні -> 4/12 = 0,3333. Жоден фолд не дорівнює глобальному значенню:
    # вага класу має рахуватися на навчальній частині фолду, інакше в неї заходить баланс майбутнього.
    y = np.array([1] * 12 + [0] * 8, dtype=np.int8)

    splits = _forward_block_splits(_ordered_dates(len(y)), n_splits=5)

    fold_weights = [balanced_scale_pos_weight(y[train_index]) for train_index, _ in splits]
    assert balanced_scale_pos_weight(y) == pytest.approx(0.6666666667)
    assert fold_weights == pytest.approx([1.0, 1.0, 1.0, 0.3333333333])


# Недегенеративна фікстура підбору (рев'ю переоцінки ваг скорингу, другий раунд). Продакшн-сітка містить
# min_child_samples=40, а 20 мічених рядків _seed_searchable дають 16 на навчальну частину фолду:
# жоден вузол не ділиться, усі кандидати вироджуються в константу і mean_auc == 0,5 тотожно,
# незалежно від даних. На такій фікстурі тести сортування й ваги класу проходили б і після
# вилучення обох фіксів. Тут - 400 рядків, чотири часові блоки по 100 і сітка, у якій
# min_child_samples менший за розмір блоку, тож CV справді розрізняє кандидатів.
_SEARCH_FEATURES: tuple[str, ...] = ("distance_to_salient_threshold", "series_length")
_SEARCH_CONSTRAINTS: tuple[int, ...] = (-1, 1)  # відстань - lower_is_riskier, довжина серії - higher
_BASE_GRID: dict[str, Any] = {"learning_rate": (0.05,), "num_leaves": (2,)}
# Кандидат, який не може розділити жодного вузла: min_child_samples більший за навчальну частину
# будь-якого фолду, тож модель константна і AUC на кожному фолді рівно 0,5.
_BLOCKED_GRID = _BASE_GRID | {"min_child_samples": (1000,)}
_FLEXIBLE_GRID = _BASE_GRID | {"min_child_samples": (5,)}
_SEARCH_MAX_ESTIMATORS = 50
_SEARCH_ES_ROUNDS = 5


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


def _grid(params: dict[str, Any], *, version: str = "fixture", source: str = "fixture") -> TuningGrid:
    """Сітка підбору з фікстури: version/source потрібні лише для fingerprint у звіті."""
    return TuningGrid(version=version, params=params, source=source)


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
        grid=_grid(grid),
        n_splits=n_splits,
        n_iter=n_iter,
        max_estimators=_SEARCH_MAX_ESTIMATORS,
        early_stopping_rounds=_SEARCH_ES_ROUNDS,
    )


def test_search_gbm_params_when_candidate_cannot_split_then_forward_cv_separates_it_from_flexible_one() -> None:
    # Arrange: 400 рядків, чотири часові блоки по 100 -> три forward-фолди. min_child_samples=1000
    # перевищує навчальну частину будь-якого фолду, тож жоден вузол не ділиться: бали константні і
    # AUC на кожному фолді рівно 0,5. Гнучкий кандидат бачить сигнал, тож CV недегенеративна.
    matrix, y, dates = _drifting_search_fixture()

    blocked = _run_search(matrix, y, dates, _BLOCKED_GRID)
    flexible = _run_search(matrix, y, dates, _FLEXIBLE_GRID)
    both = _run_search(matrix, y, dates, _BASE_GRID | {"min_child_samples": (5, 1000)}, n_iter=2)

    assert blocked["best_in_time_cv_auc_roc"] == 0.5
    assert flexible["best_in_time_cv_auc_roc"] > 0.5
    # наслідок: пошук обирає кращого з двох, а не першого-ліпшого
    assert both["selected"]["min_child_samples"] == 5
    assert both["best_in_time_cv_auc_roc"] == flexible["best_in_time_cv_auc_roc"]
    assert both["n_iter"] == 2
    assert both["n_splits"] == 4
    assert both["n_folds"] == 3  # п'ять блоків дали б чотири фолди, чотири блоки - три


def test_search_gbm_params_when_validation_auc_never_improves_then_selected_trees_is_first_iteration() -> None:
    # Arrange: константна модель (див. _BLOCKED_GRID) не покращує AUC після першого дерева, тому
    # найкраща ітерація - перша, а зупинка настає через _SEARCH_ES_ROUNDS раундів без покращення.
    # Кількість дерев у звіті - результат зупинки на inner-фолді, а не значення з сітки.
    matrix, y, dates = _drifting_search_fixture()

    search = _run_search(matrix, y, dates, _BLOCKED_GRID)

    assert search["selected"]["n_estimators"] == 1
    assert search["n_estimators_cap"] == _SEARCH_MAX_ESTIMATORS
    assert search["early_stopping_rounds"] == _SEARCH_ES_ROUNDS


def test_search_gbm_params_when_grid_contains_tree_count_then_scoring_error() -> None:
    # Arrange: кількість дерев не підбирається сіткою - її визначає early stopping на inner-фолді.
    # Мовчазне прийняття такої сітки дало б два джерела одного числа, що розходяться між собою.
    matrix, y, dates = _drifting_search_fixture(n_per_block=10)

    with pytest.raises(ScoringError):
        _run_search(matrix, y, dates, _FLEXIBLE_GRID | {"n_estimators": (10,)})


def test_search_gbm_params_when_grid_exceeds_budget_then_at_most_24_configurations_evaluated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: сітка на 27 комбінацій (3x3x3) при бюджеті протоколу ≤24 конфігурації (§14.5). Лічильник -
    # унікальні набори гіперпараметрів, з якими створювався скорер: кандидат створюється раз на фолд.
    # n_iter навмисно не передається - перевіряється саме продакшн-бюджет.
    matrix, y, dates = _drifting_search_fixture(n_per_block=20)
    captured: list[tuple[tuple[str, Any], ...]] = []
    real_scorer = scoring_module.GBMScorer
    tunable = ("learning_rate", "num_leaves", "min_child_samples")

    def _spy(*args: Any, **kwargs: Any) -> Any:
        captured.append(tuple(sorted((name, kwargs[name]) for name in tunable if name in kwargs)))
        return real_scorer(*args, **kwargs)

    monkeypatch.setattr(scoring_module, "GBMScorer", _spy)
    params: dict[str, Any] = {
        "learning_rate": (0.03, 0.05, 0.1),
        "num_leaves": (2, 3, 4),
        "min_child_samples": (3, 5, 7),
    }

    search = _search_gbm_params(
        matrix,
        y,
        dates,
        feature_names=_SEARCH_FEATURES,
        random_state=42,
        monotone_constraints=_SEARCH_CONSTRAINTS,
        grid=_grid(params),
        n_splits=4,
        max_estimators=_SEARCH_MAX_ESTIMATORS,
        early_stopping_rounds=_SEARCH_ES_ROUNDS,
    )

    assert len(set(captured)) == 24
    assert search["n_configurations"] == 24
    assert search["n_iter"] == 24


def test_search_gbm_params_when_rows_arrive_unsorted_then_result_matches_time_ordered_input() -> None:
    # Arrange: ті самі 400 рядків, подані перемішаними. Блоки фолдів - відрізки поданого порядку, тому
    # без сортування за датою всередині підбору блок перестає бути календарним: дрейф частки
    # позитивного класу розмазується по всіх блоках, і CV дає інше число.
    matrix, y, dates = _drifting_search_fixture()
    order = np.random.default_rng(3).permutation(len(y))
    shuffled = (matrix[order], y[order], [dates[int(i)] for i in order])

    straight = _run_search(matrix, y, dates, _FLEXIBLE_GRID)
    scrambled = _run_search(*shuffled, _FLEXIBLE_GRID)

    assert straight["best_in_time_cv_auc_roc"] == scrambled["best_in_time_cv_auc_roc"]
    assert straight["selected"] == scrambled["selected"]


def test_search_gbm_params_when_class_balance_drifts_then_each_fold_uses_its_own_class_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: частки позитивного класу по блоках 90/70/30/10 зі 100 -> глобально 200/200, тобто
    # scale_pos_weight = 1,0 рівно. Навчальна частина forward-фолду - лише ранішi блоки: 90/10 ->
    # 0,1111; 160/40 -> 0,25; 190/110 -> 0,5789. Жодне не дорівнює глобальному, тож підміна ваги на
    # глобальну помітна. GBMScorer тут - точка інтеграції з LightGBM, а не доменна абстракція:
    # spy на конструктор лише фіксує передане значення й делегує справжньому.
    captured: list[float | None] = []
    real_scorer = scoring_module.GBMScorer

    def _spy(*args: Any, **kwargs: Any) -> Any:
        captured.append(kwargs.get("scale_pos_weight"))
        return real_scorer(*args, **kwargs)

    monkeypatch.setattr(scoring_module, "GBMScorer", _spy)
    matrix, y, dates = _drifting_search_fixture()

    _run_search(matrix, y, dates, _FLEXIBLE_GRID)

    assert balanced_scale_pos_weight(y) == pytest.approx(1.0)
    assert captured == pytest.approx([0.1111111111, 0.25, 0.5789473684])


def test_search_gbm_params_when_inner_folds_built_then_training_dates_precede_validation_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: предмет перевірки - заборона майбутнього в тюнінгу. Мітка рядка, що лежить пізніше за
    # навчальне вікно фолду, не може вплинути на вибір гіперпараметрів цього фолду, бо такий рядок
    # у його навчальну частину не потрапляє. Spy фіксує дати, з якими справді викликано fit.
    captured: list[tuple[list[date], list[date]]] = []
    real_scorer = scoring_module.GBMScorer

    def _spy(*args: Any, **kwargs: Any) -> Any:
        scorer = real_scorer(*args, **kwargs)
        real_fit = scorer.fit

        def _fit(*fit_args: Any, **fit_kwargs: Any) -> Any:
            captured.append((list(fit_kwargs["dates"]), list(fit_kwargs["eval_dates"])))
            return real_fit(*fit_args, **fit_kwargs)

        scorer.fit = _fit
        return scorer

    monkeypatch.setattr(scoring_module, "GBMScorer", _spy)
    matrix, y, dates = _drifting_search_fixture()

    _run_search(matrix, y, dates, _FLEXIBLE_GRID)

    assert len(captured) == 3
    for train_dates, valid_dates in captured:
        assert max(train_dates) < min(valid_dates)
        # навчальна частина не містить жодного рядка з дати валідаційного вікна або пізнішої
        assert not [moment for moment in train_dates if moment >= min(valid_dates)]


def test_search_gbm_params_when_label_published_after_inner_train_then_row_is_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Мітка ранньої процедури може з'явитися пізно: сама дата процедури не доводить,
    # що висновок був відомий на момент навчання внутрішнього фолду.
    matrix, y, dates = _drifting_search_fixture(n_per_block=20)
    matrix[:, 0] = np.arange(len(y), dtype=np.float64)
    available_at = [
        datetime(2025, 1, 1, tzinfo=UTC) if index % 5 == 0 else datetime.combine(day, datetime.min.time(), UTC)
        for index, day in enumerate(dates)
    ]
    captured: list[tuple[npt.NDArray[np.float64], list[date]]] = []
    real_scorer = scoring_module.GBMScorer

    def spy(*args: Any, **kwargs: Any) -> Any:
        scorer = real_scorer(*args, **kwargs)
        real_fit = scorer.fit

        def fit(*fit_args: Any, **fit_kwargs: Any) -> Any:
            captured.append((fit_args[0].copy(), list(fit_kwargs["dates"])))
            return real_fit(*fit_args, **fit_kwargs)

        scorer.fit = fit
        return scorer

    monkeypatch.setattr(scoring_module, "GBMScorer", spy)
    _search_gbm_params(
        matrix,
        y,
        dates,
        available_at=available_at,
        feature_names=_SEARCH_FEATURES,
        random_state=42,
        monotone_constraints=_SEARCH_CONSTRAINTS,
        grid=_grid(_FLEXIBLE_GRID),
        n_splits=4,
        n_iter=1,
        max_estimators=_SEARCH_MAX_ESTIMATORS,
        early_stopping_rounds=_SEARCH_ES_ROUNDS,
    )

    assert captured
    for train_matrix, train_dates in captured:
        cutoff = scoring_module._fit_cutoff(max(train_dates))
        assert all(available_at[int(index)] < cutoff for index in train_matrix[:, 0])
        assert not any(int(index) % 5 == 0 for index in train_matrix[:, 0])


def test_search_gbm_params_when_validation_block_is_single_class_then_fold_drops_from_average() -> None:
    # Arrange: другий блок суто позитивний (10 з 10), решта змішані. AUC на однокласовій валідаційній
    # частині невизначений - такий фолд має випасти з усереднення, а не дати NaN на весь кандидат.
    matrix, y, dates = _drifting_search_fixture(pos_per_ten=(9, 10, 3, 1))

    search = _run_search(matrix, y, dates, _FLEXIBLE_GRID)

    assert search["skipped"] is False
    assert search["n_folds"] == 3
    assert search["n_folds_scored"] == 2


def test_search_gbm_params_when_every_validation_block_is_single_class_then_search_skipped() -> None:
    # Arrange: класи повністю розділені в часі (200 позитивних, далі 200 негативних) - валідаційна
    # частина кожного forward-фолду однокласова, жодна не дає визначеного AUC. Меншого класу вистачає
    # на чотири блоки, тож guard малої вибірки не спрацьовує, і без окремої гілки середнє по
    # порожньому списку дало б NaN у звіті замість причини.
    matrix, y, dates = _drifting_search_fixture(pos_per_ten=(10, 10, 0, 0))

    search = _run_search(matrix, y, dates, _FLEXIBLE_GRID)

    assert search["skipped"] is True
    assert "AUC" in search["reason"]
    assert search["n_folds_scored"] == 0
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
    common: dict[str, Any] = {
        "feature_names": ("series_length",),
        "random_state": 42,
        "monotone_constraints": (1,),
        "grid": _grid({"learning_rate": (0.05,)}),
    }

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


# ── per-tender зріз скорингу -> gold/scores.parquet ──────────────────────────

_SCORES_COLUMNS: list[str] = [
    "tender_id",
    "score_final",
    "score_weighted_index",
    "score_isolation",
    "score_gbm",
    "indicators",
]
_EXPLANATION_KEYS = ["base_value", "contributions", "explanation_space", "model_id", "output_link", "raw_score"]


def _two_row_scores(scores: npt.NDArray[np.float64] | None = None) -> pl.DataFrame:
    """Зріз двох процедур замороженим скорером; бали моделей порівняння - фіксовані числа.

    Скейлер артефакту підібраний на тому самому вікні [0,0; 3,0], тому log_amount дає рівно -1,0 і
    +1,0, а бал рахується руками: -1,0 + 0,5*(±1,0).
    """
    artifact = _frozen_artifact(intercept=-1.0, log_amount=0.5)
    matrix = preprocessor_from_artifact(artifact).transform(_context_frame())
    return _build_scores_frame(
        pl.DataFrame({"tender_id": ["t1", "t2"]}),
        artifact,
        matrix,
        replay_scores(artifact, matrix) if scores is None else scores,
        np.array([0.5, 1.8], dtype=np.float64),
        np.array([-0.12, 0.07], dtype=np.float64),
        np.array([0.31, 0.62], dtype=np.float64),
    )


def test_build_scores_frame_when_artifact_applied_then_score_final_matches_hand_computed_sigmoid() -> None:
    # Arrange: raw = -1,5 і -0,5 -> сигмоїда 0,182425523806 і 0,377540668798
    frame = _two_row_scores()

    scores = frame.get_column("score_final").to_list()

    assert scores == pytest.approx([0.18242552380635632, 0.37754066879814546], abs=1e-12)


def test_build_scores_frame_when_artifact_applied_then_comparison_models_stay_in_own_columns() -> None:
    frame = _two_row_scores()

    columns = frame.columns

    assert columns == _SCORES_COLUMNS
    assert frame.get_column("score_weighted_index").to_list() == pytest.approx([0.5, 1.8])
    assert frame.get_column("score_isolation").to_list() == pytest.approx([-0.12, 0.07])
    assert frame.get_column("score_gbm").to_list() == pytest.approx([0.31, 0.62])
    assert frame.schema["score_final"] == pl.Float64
    assert frame.schema["indicators"] == pl.String


def test_build_scores_frame_when_row_decomposed_then_indicators_hold_explanation_contract() -> None:
    frame = _two_row_scores()

    first: dict[str, Any] = json.loads(frame.get_column("indicators")[0])

    assert list(first) == _EXPLANATION_KEYS
    assert first["model_id"] == "additive_context"
    assert first["explanation_space"] == "log_odds"
    assert first["output_link"] == "sigmoid"
    assert first["base_value"] == pytest.approx(-1.0)
    assert first["raw_score"] == pytest.approx(-1.5)


def test_build_scores_frame_when_row_decomposed_then_contributions_cover_every_feature_sorted() -> None:
    frame = _two_row_scores()

    first: dict[str, Any] = json.loads(frame.get_column("indicators")[0])

    contributions = first["contributions"]
    assert list(contributions) == sorted(_CONTEXT_FEATURES)
    assert contributions["log_amount"] == pytest.approx({"value": -1.0, "contribution": -0.5, "observed": True})


def test_build_scores_frame_when_categorical_code_is_reserved_state_then_feature_not_observed() -> None:
    # Arrange: перший рядок несе код 0 (невідоме значення), другий - підібраний код 3
    frame = _two_row_scores()

    first: dict[str, Any] = json.loads(frame.get_column("indicators")[0])
    second: dict[str, Any] = json.loads(frame.get_column("indicators")[1])

    assert first["contributions"]["cpv2_code"]["observed"] is False
    assert second["contributions"]["cpv2_code"]["observed"] is True


def test_build_scores_frame_when_contributions_summed_then_equal_raw_score() -> None:
    # Інваріант контракту: розкладка пояснює саме той бал, який показано у вітрині
    frame = _two_row_scores()

    for payload in frame.get_column("indicators").to_list():
        parsed: dict[str, Any] = json.loads(payload)
        total = parsed["base_value"] + sum(item["contribution"] for item in parsed["contributions"].values())
        assert total == pytest.approx(parsed["raw_score"], abs=1e-9)


def test_build_scores_frame_when_score_disagrees_with_explanation_then_scoring_error() -> None:
    # Arrange: бали, не пов'язані з матрицею - ворота мають зупинити запис, а не пояснити чужий бал
    with pytest.raises(ScoringError, match="посилан"):
        _two_row_scores(np.array([0.5, 0.5], dtype=np.float64))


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
        paths["scorer"],
        paths["vocabulary"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
        confirm_reused_test=True,
        scores_output_path=scores_path,
    )

    frame = pl.read_parquet(scores_path)
    assert frame.columns == _SCORES_COLUMNS
    assert frame.height == report.noncompetitive_test_population == 2
    assert sorted(frame.get_column("tender_id").to_list()) == ["test1", "test2"]
    # score_final - бал замороженого скорера; експертний індекс лишається окремою колонкою порівняння
    assert sorted(frame.get_column("score_final").to_list()) == pytest.approx(
        [report.models["additive_context"].score_min, report.models["additive_context"].score_max]
    )
    assert sorted(frame.get_column("score_weighted_index").to_list()) == pytest.approx(
        [report.models["weighted_index"].score_min, report.models["weighted_index"].score_max]
    )
    for row_indicators, score in zip(
        frame.get_column("indicators").to_list(), frame.get_column("score_final").to_list(), strict=True
    ):
        parsed: dict[str, Any] = json.loads(row_indicators)
        assert set(parsed["contributions"]) == set(_CONTEXT_FEATURES)
        total = parsed["base_value"] + sum(item["contribution"] for item in parsed["contributions"].values())
        assert abs(total - parsed["raw_score"]) < 1e-9
        assert abs(1.0 / (1.0 + math.exp(-parsed["raw_score"])) - score) < 1e-9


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
        paths["scorer"],
        paths["vocabulary"],
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        test_year=_TEST_YEAR,
        random_state=42,
        confirm_reused_test=True,
    )

    assert not (tmp_path / "gold" / "scores.parquet").exists()
    assert list((tmp_path / "gold").glob("*.parquet")) == [paths["indicators"]]
    assert set(report.models) == {"additive_context", "weighted_index", "isolation_forest", "gbm"}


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
            paths["scorer"],
            paths["vocabulary"],
            train_start=_TRAIN_START,
            train_end=_TRAIN_END,
            test_year=_TEST_YEAR,
            random_state=42,
            confirm_reused_test=True,
        )


# ── єдиний tie-break рангу (score, tender_id) ───────────────────────────────

_TIE_SCORES = np.array([0.5, 0.5, 0.5, 0.1], dtype=np.float64)
_TIE_LABELS = np.array([0, 0, 1, 1], dtype=np.int8)
_TIE_IDS = ["a", "b", "c", "d"]


def test_precision_at_k_when_scores_tie_then_top_k_takes_smallest_tender_ids() -> None:
    # Arrange: три рядки з однаковим балом 0,5 при k=2 - від порядку в зв'язці залежить сама множина
    # топу. Зростання tender_id дає {a, b} з мітками 0 і 0 -> точність 0,0; будь-який інший порядок
    # затягнув би в топ c (мітка 1) і дав 0,5. np.argsort(-scores) - нестабільний quicksort, тож
    # раніше результат залежав від порядку читання parquet.
    result = _precision_at_k(_TIE_LABELS, _TIE_SCORES, _TIE_IDS, (2,))

    assert result == {"2": 0.0}


def test_precision_at_k_when_rows_permuted_then_result_is_identical() -> None:
    # Arrange: ті самі чотири рядки у трьох порядках подання - ранг не має залежати від порядку рядків
    baseline = _precision_at_k(_TIE_LABELS, _TIE_SCORES, _TIE_IDS, (2, 3))

    permuted = [
        _precision_at_k(_TIE_LABELS[list(order)], _TIE_SCORES[list(order)], [_TIE_IDS[i] for i in order], (2, 3))
        for order in ((3, 2, 1, 0), (2, 0, 3, 1), (1, 3, 0, 2))
    ]

    assert baseline == {"2": 0.0, "3": pytest.approx(1 / 3)}
    assert permuted == [baseline, baseline, baseline]


def test_precision_at_k_when_k_exceeds_labeled_rows_then_key_absent() -> None:
    # Arrange: k більший за мічену вибірку означав би ділення на k при меншій кількості рядків
    result = _precision_at_k(_TIE_LABELS, _TIE_SCORES, _TIE_IDS, (2, 4, 10))

    assert set(result) == {"2", "4"}


def test_precision_at_k_when_identifiers_do_not_cover_rows_then_scoring_error() -> None:
    # Arrange: без ідентифікатора на кожен рядок tie-break не визначений, тож ранг рахувати нема з чого
    with pytest.raises(ScoringError):
        _precision_at_k(_TIE_LABELS, _TIE_SCORES, _TIE_IDS[:2], (2,))


# ── сітка підбору з довідника і відбиток конфігурації (заморожений протокол оцінки моделей) ──────────────


def test_load_tuning_grid_when_real_config_read_then_version_and_values_match_file() -> None:
    # Arrange: продакшн-довідник config/gbm_tuning_grid_v1.csv - єдине джерело простору пошуку
    grid = load_tuning_grid(_REAL_TUNING_GRID_CSV)

    assert grid.version == "v1"
    assert set(grid.params) == {"learning_rate", "num_leaves", "min_child_samples", "reg_alpha", "reg_lambda"}
    assert grid.params["num_leaves"] == (15, 31, 63)
    assert grid.params["learning_rate"] == (0.03, 0.05, 0.1)
    # цілі лишаються цілими: num_leaves=31.0 LightGBM не приймає
    assert all(isinstance(value, int) for value in grid.params["num_leaves"])
    assert grid.source.startswith("param,values,note")


def test_load_tuning_grid_when_real_config_read_then_space_exceeds_tuning_budget() -> None:
    # Arrange: 3^5 = 243 комбінації проти бюджету ≤24 (§14.5) - бюджет має справді обмежувати простір,
    # інакше "випадковий пошук" вироджується у повний перебір і обмеження нічого не означає
    grid = load_tuning_grid(_REAL_TUNING_GRID_CSV)

    combinations = 1
    for values in grid.params.values():
        combinations *= len(values)

    assert combinations == 243


def _write_grid(path: Path, rows: list[tuple[str, str]]) -> Path:
    path.write_text(
        "param,values,note\n" + "".join(f"{param},{values},нотатка\n" for param, values in rows), encoding="utf-8"
    )
    return path


def test_load_tuning_grid_when_file_missing_then_scoring_error(tmp_path: Path) -> None:
    with pytest.raises(ScoringError):
        load_tuning_grid(tmp_path / "gbm_tuning_grid_v1.csv")


def test_load_tuning_grid_when_parameter_unknown_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: невідомий параметр мовчки не діяв би - GBMScorer його не приймає, а сітка б звітувалася
    path = _write_grid(tmp_path / "gbm_tuning_grid_v9.csv", [("subsample", "0.5 1.0")])

    with pytest.raises(ScoringError):
        load_tuning_grid(path)


def test_load_tuning_grid_when_tree_count_listed_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: кількість дерев визначає early stopping на inner-фолді, тому в сітці її бути не може
    path = _write_grid(tmp_path / "gbm_tuning_grid_v9.csv", [("n_estimators", "100 200")])

    with pytest.raises(ScoringError):
        load_tuning_grid(path)


def test_load_tuning_grid_when_parameter_repeated_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: другий рядок того самого параметра тихо перекрив би перший
    path = _write_grid(tmp_path / "gbm_tuning_grid_v9.csv", [("num_leaves", "15 31"), ("num_leaves", "63")])

    with pytest.raises(ScoringError):
        load_tuning_grid(path)


def test_load_tuning_grid_when_every_row_holds_single_value_then_integers_stay_integers(tmp_path: Path) -> None:
    # Arrange: колонку values з єдиним числом у кожному рядку polars типізує як f64, і num_leaves=2
    # мовчки стає 2.0 - LightGBM такий тип відхиляє вже на фіті ("should be of type int, got 2.0")
    path = _write_grid(tmp_path / "gbm_tuning_grid_v9.csv", [("num_leaves", "2"), ("learning_rate", "0.2")])

    grid = load_tuning_grid(path)

    assert grid.params["num_leaves"] == (2,)
    assert all(isinstance(value, int) for value in grid.params["num_leaves"])
    assert grid.params["learning_rate"] == (0.2,)


def test_load_tuning_grid_when_value_not_numeric_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: нечислове значення дійшло б до LightGBM і впало там без згадки про довідник
    path = _write_grid(tmp_path / "gbm_tuning_grid_v9.csv", [("num_leaves", "15 auto")])

    with pytest.raises(ScoringError):
        load_tuning_grid(path)


_FINGERPRINT_CONFIGS: list[dict[str, Any]] = [
    {"learning_rate": 0.05, "num_leaves": 31},
    {"learning_rate": 0.1, "num_leaves": 15},
]


def test_tuning_fingerprint_when_inputs_repeat_then_value_is_stable() -> None:
    # Arrange: відбиток - ідентифікатор бюджету підбору у звіті; за незмінного входу він має збігатися
    # між прогонами, інакше протокол не можна звірити з журналом
    first = tuning_fingerprint("param,values\nnum_leaves,15 31", seed=42, configurations=_FINGERPRINT_CONFIGS)
    second = tuning_fingerprint("param,values\nnum_leaves,15 31", seed=42, configurations=_FINGERPRINT_CONFIGS)

    assert first == second
    assert len(first) == 16
    assert set(first) <= set("0123456789abcdef")


def test_tuning_fingerprint_when_configurations_permuted_then_value_is_identical() -> None:
    # Arrange: порядок кандидатів - деталь реалізації семплера, а не частина конфігурації
    straight = tuning_fingerprint("grid", seed=42, configurations=_FINGERPRINT_CONFIGS)

    reversed_order = tuning_fingerprint("grid", seed=42, configurations=list(reversed(_FINGERPRINT_CONFIGS)))

    assert straight == reversed_order


def test_tuning_fingerprint_when_grid_value_changes_then_fingerprint_differs() -> None:
    # Arrange: зміна одного значення сітки - інший простір пошуку, тож і інший відбиток
    baseline = tuning_fingerprint("param,values\nnum_leaves,15 31", seed=42, configurations=_FINGERPRINT_CONFIGS)

    changed_grid = tuning_fingerprint("param,values\nnum_leaves,15 63", seed=42, configurations=_FINGERPRINT_CONFIGS)
    changed_seed = tuning_fingerprint("param,values\nnum_leaves,15 31", seed=7, configurations=_FINGERPRINT_CONFIGS)
    changed_config = tuning_fingerprint(
        "param,values\nnum_leaves,15 31",
        seed=42,
        configurations=[{"learning_rate": 0.05, "num_leaves": 31}, {"learning_rate": 0.1, "num_leaves": 63}],
    )

    assert len({baseline, changed_grid, changed_seed, changed_config}) == 4


# ── незмінний split/cohort-маніфест (заморожений протокол оцінки моделей, §14.5) ─────────────────────────

_MANIFEST_POPULATION_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "regime_date": pl.Date,
}
_MANIFEST_LABEL_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "primary_label": pl.Int8,
    "label_available_at": pl.Datetime("us", "UTC"),
}
# Дві дати на кожне вікно протоколу: навчальне 2022-2023, оцінювання 2024H1, 2024H2 і 2025 рік
_MANIFEST_DATES: tuple[date, ...] = (
    date(2022, 11, 1),
    date(2023, 6, 1),
    date(2024, 2, 1),
    date(2024, 3, 1),
    date(2024, 8, 1),
    date(2024, 9, 1),
    date(2025, 2, 1),
    date(2025, 3, 1),
)


def _manifest_frames(
    *, labels: dict[str, int] | None = None, available_at: dict[str, datetime] | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Популяція з позитивної й негативної процедури на кожній даті протоколу; мітка зріла через 30 днів."""
    population_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    for index, regime_date in enumerate(_MANIFEST_DATES):
        for label in (1, 0):
            tender_id = f"t{index}{label}"
            published = datetime(regime_date.year, regime_date.month, regime_date.day, tzinfo=UTC) + timedelta(days=30)
            population_rows.append({"tender_id": tender_id, "regime_date": regime_date})
            label_rows.append(
                {
                    "tender_id": tender_id,
                    "primary_label": (labels or {}).get(tender_id, label),
                    "label_available_at": (available_at or {}).get(tender_id, published),
                }
            )
    return (
        pl.DataFrame(population_rows, schema=_MANIFEST_POPULATION_SCHEMA),
        pl.DataFrame(label_rows, schema=_MANIFEST_LABEL_SCHEMA),
    )


def test_build_split_manifest_when_every_fold_supported_then_boundaries_match_protocol() -> None:
    # Arrange: §14.5 фіксує два forward outer-фолди development-вікна (train≤2023-12-31 -> 2024H1 і
    # train≤2024-06-30 -> 2024H2) та 2025 рік окремим фолдом. Межі - частина протоколу, не параметр
    # прогону, тому звіряються літералами.
    population, labels = _manifest_frames()

    manifest = build_split_manifest(population, labels)

    assert [fold.fold_id for fold in manifest] == ["dev_2024h1", "dev_2024h2", "reused_2025"]
    assert [(fold.train_end, fold.eval_start, fold.eval_end) for fold in manifest] == [
        (date(2023, 12, 31), date(2024, 1, 1), date(2024, 6, 30)),
        (date(2024, 6, 30), date(2024, 7, 1), date(2024, 12, 31)),
        (date(2024, 12, 31), date(2025, 1, 1), date(2025, 12, 31)),
    ]


def test_build_split_manifest_when_protocol_frozen_then_2025_is_reused_test_and_rest_development() -> None:
    # Arrange: 2025 рік уже багаторазово переглядався (§14.3), тому лишається benchmark із позначкою
    # повторного використання; вибір ваг, ознак і порогів робиться лише на development-фолдах
    population, labels = _manifest_frames()

    manifest = build_split_manifest(population, labels)

    assert [fold.cohort_status for fold in manifest] == ["development", "development", "reused_test"]
    assert {fold.train_start for fold in manifest} == {_TRAIN_WINDOW_FLOOR}
    assert manifest[-1].as_dict() == {
        "fold_id": "reused_2025",
        "train_start": "2022-10-19",
        "train_end": "2024-12-31",
        "eval_start": "2025-01-01",
        "eval_end": "2025-12-31",
        "cohort_status": "reused_test",
    }


def test_build_split_manifest_when_called_twice_then_manifests_are_equal_by_value() -> None:
    # Arrange: маніфест входить у fingerprint конфігурації, тому два виклики на тому самому вході
    # мають давати рівні за значенням об'єкти, а не той самий об'єкт із випадковим станом
    population, labels = _manifest_frames()

    first = build_split_manifest(population, labels)
    second = build_split_manifest(population, labels)

    assert first == second
    assert first[0] is not second[0]


def test_build_split_manifest_when_evaluation_window_has_one_class_then_scoring_error() -> None:
    # Arrange: обидві процедури 2024H1 позитивні - AUC на такому вікні невизначений. Мовчазна
    # підстановка 0,5 зробила б непридатний фолд схожим на випадкову модель (§14.5).
    population, labels = _manifest_frames(labels={"t20": 1, "t21": 1, "t30": 1, "t31": 1})

    with pytest.raises(ScoringError, match="dev_2024h1"):
        build_split_manifest(population, labels)


def test_build_split_manifest_when_train_window_has_one_class_then_scoring_error() -> None:
    # Arrange: усі мічені процедури навчального вікна першого фолду позитивні - модель нема з чим
    # порівнювати, а вага класу вироджується
    population, labels = _manifest_frames(labels={"t00": 1, "t01": 1, "t10": 1, "t11": 1})

    with pytest.raises(ScoringError, match="dev_2024h1"):
        build_split_manifest(population, labels)


def test_build_split_manifest_when_labels_published_after_train_end_then_scoring_error() -> None:
    # Arrange: висновки за процедурами навчального вікна опубліковані у травні 2024 - на 31.12.2023
    # жодна мітка ще не відома, тож зрілість фолду нульова і фолд непридатний
    late = datetime(2024, 5, 1, tzinfo=UTC)
    population, labels = _manifest_frames(available_at={"t00": late, "t01": late, "t10": late, "t11": late})

    with pytest.raises(ScoringError, match="зріл"):
        build_split_manifest(population, labels)


def test_build_split_manifest_when_label_matures_on_last_kyiv_day_then_fold_accepted() -> None:
    # Arrange: межа зрілості - кінець доби train_end за київським часом (бюджетний рік локальний).
    # 31.12.2023 Київ = UTC+2, тож 21:59:59Z - ще 23:59:59 31 грудня, а 22:00:00Z - уже 1 січня.
    on_time = datetime(2023, 12, 31, 21, 59, 59, tzinfo=UTC)
    population, labels = _manifest_frames(available_at={"t00": on_time, "t01": on_time, "t10": on_time, "t11": on_time})

    manifest = build_split_manifest(population, labels)

    assert len(manifest) == 3


def test_build_split_manifest_when_label_matures_after_last_kyiv_day_then_scoring_error() -> None:
    # Arrange: та сама мітка на секунду пізніше - 22:00:00Z це вже 00:00 1 січня за Києвом
    too_late = datetime(2023, 12, 31, 22, 0, 0, tzinfo=UTC)
    population, labels = _manifest_frames(
        available_at={"t00": too_late, "t01": too_late, "t10": too_late, "t11": too_late}
    )

    with pytest.raises(ScoringError, match="зріл"):
        build_split_manifest(population, labels)


def test_build_split_manifest_when_availability_column_absent_then_schema_error() -> None:
    # Arrange: без label_available_at зрілість не рахується, а мовчазне припущення "усе відоме одразу"
    # повернуло б ретроспективну постановку під виглядом прогнозної
    population, labels = _manifest_frames()

    with pytest.raises(SchemaError):
        build_split_manifest(population, labels.drop("label_available_at"))


# ── мітки навчання, уніфіковані метрики й sensitivity-блоки (заморожений протокол оцінки моделей) ────────


def _planned_fold(fold_id: str) -> FoldSpec:
    """Фолд протоколу з маніфесту, побудованого на підтримувальній фікстурі."""
    population, labels = _manifest_frames()
    return next(fold for fold in build_split_manifest(population, labels) if fold.fold_id == fold_id)


def test_training_labels_for_fold_when_conclusion_published_after_train_end_then_tender_absent() -> None:
    # Arrange: висновок за t01 опубліковано 2024-01-02, тобто через день після кінця навчального вікна
    # першого фолду. На момент фіту мітки не існувало - процедура має зникнути з навчання, а не
    # отримати 0 ("порушень не знайдено")
    _, labels = _manifest_frames(available_at={"t01": datetime(2024, 1, 2, tzinfo=UTC)})
    fold = _planned_fold("dev_2024h1")

    training = training_labels_for_fold(labels, fold)

    assert "t01" not in training
    assert training["t00"] == 0
    assert "t20" not in training  # процедура 2024 року взагалі поза навчальним вікном за датою


def test_training_labels_for_fold_when_conclusion_published_on_last_kyiv_second_then_tender_present() -> None:
    # Arrange: межа зрілості інклюзивна й локальна - 31.12.2023 Київ = UTC+2, тож 21:59:59Z це ще
    # 23:59:59 31 грудня, а 22:00:00Z уже 1 січня. Та сама межа, що й у guard маніфесту
    on_time = datetime(2023, 12, 31, 21, 59, 59, tzinfo=UTC)
    too_late = datetime(2023, 12, 31, 22, 0, 0, tzinfo=UTC)
    _, labels = _manifest_frames(available_at={"t01": on_time, "t00": too_late})

    training = training_labels_for_fold(labels, _planned_fold("dev_2024h1"))

    assert training["t01"] == 1
    assert "t00" not in training


def test_unified_metrics_when_ranking_is_known_then_values_match_hand_computed() -> None:
    # Arrange: 8 мічених рядків, 2 позитивні (ранги 1 і 3 за спадним балом). Узгоджених пар 11 із 12
    # (бал 0.7 програє лише 0.8), частка позитивного класу 0.25, у топ-2 і топ-4 по одному й по два
    # позитивні відповідно
    y_true = np.array([1, 0, 1, 0, 0, 0, 0, 0], dtype=np.int8)
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2], dtype=np.float64)
    tender_ids = ["a", "b", "c", "d", "e", "f", "g", "h"]

    metrics = _unified_metrics(y_true, scores, tender_ids, random_state=7, bootstrap_repeats=50, ks=(2, 4))

    assert (metrics.n_labeled, metrics.n_positive) == (8, 2)
    assert metrics.positive_rate == 0.25
    assert metrics.auc_roc == pytest.approx(0.9166666666666666)
    assert metrics.average_precision == pytest.approx(0.8333333333333333)
    assert metrics.precision_at_k == {"2": 0.5, "4": 0.5}
    assert metrics.lift_at_k == {"2": 2.0, "4": 2.0}


def test_labeled_intersection_when_one_model_score_is_not_finite_then_row_drops_for_every_model() -> None:
    # Arrange: рядок 2 має визначений бал у зваженого індексу, але NaN у GBM, рядок 3 - без мітки.
    # Порівнювати AUC на різних підмножинах не можна, тож перетин має бути спільним для всіх моделей
    labels: list[int | None] = [1, 0, 1, None]
    scores = {
        "weighted_index": np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64),
        "gbm": np.array([0.4, 0.3, np.nan, 0.1], dtype=np.float64),
    }

    keep = _labeled_intersection(labels, scores)

    assert keep.tolist() == [0, 1]


_CLUSTER_LABELS = np.array([1] * 30 + [0] * 30, dtype=np.int8)
_CLUSTER_SCORES = np.array([0.9] * 10 + [0.8] * 10 + [0.4] * 10 + [0.6] * 10 + [0.2] * 10 + [0.1] * 10)
_CLUSTER_BUYERS = [f"0000000{index // 10}" for index in range(60)]


def test_bootstrap_auc_ci_by_buyer_when_rows_are_clustered_then_interval_wider_than_row_resampling() -> None:
    # Arrange: 6 замовників по 10 тотожних рядків - уся інформація насправді в 6 спостереженнях.
    # Рядковий ресемпл трактує їх як 60 незалежних і звужує інтервал; кластерний бере замовника цілком
    rows = _bootstrap_auc_ci(_CLUSTER_LABELS, _CLUSTER_SCORES, random_state=7, repeats=400)
    clusters = _bootstrap_auc_ci_by_buyer(
        _CLUSTER_LABELS, _CLUSTER_SCORES, _CLUSTER_BUYERS, random_state=7, repeats=400
    )

    assert rows is not None and clusters is not None
    assert clusters["n_clusters"] == 6
    assert float(clusters["high"]) - float(clusters["low"]) > float(rows["high"]) - float(rows["low"])


def test_bootstrap_auc_ci_by_buyer_when_labels_are_single_class_then_none() -> None:
    # Arrange: AUC невизначений на будь-якому ресемплі - інтервалу не існує, а не дорівнює 0,5
    y_true = np.array([1, 1, 1, 1], dtype=np.int8)
    scores = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)

    interval = _bootstrap_auc_ci_by_buyer(y_true, scores, ["a", "a", "b", "b"], random_state=7, repeats=100)

    assert interval is None


def test_buyer_disjoint_split_when_split_built_then_buyers_do_not_intersect() -> None:
    # Arrange: 6 замовників по 5 рядків. Перевірка переносу на нових замовників має сенс лише тоді,
    # коли жоден buyer_id не опинився по обидва боки розбиття
    buyer_ids = [f"0000000{index % 6}" for index in range(30)]

    train_index, eval_index = _buyer_disjoint_split(buyer_ids, random_state=7)

    train_buyers = {buyer_ids[i] for i in train_index}
    eval_buyers = {buyer_ids[i] for i in eval_index}
    assert train_buyers & eval_buyers == set()
    assert sorted([*train_index.tolist(), *eval_index.tolist()]) == list(range(30))
    assert len(eval_index) >= 9  # eval_share=0.3 від 30 рядків, округлення цілими замовниками


def test_buyer_disjoint_split_when_population_has_one_buyer_then_scoring_error() -> None:
    # Arrange: розбиття без другого замовника неможливе - переносити нема на кого
    with pytest.raises(ScoringError, match="замовник"):
        _buyer_disjoint_split(["00000001"] * 10, random_state=7)


_DELTA_LABELS = np.array([1] * 10 + [0] * 10, dtype=np.int8)
# 10x10 = 100 пар, тож одна інверсія коштує рівно 0,01 AUC
_DELTA_NEGATIVES = [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
_DELTA_ONE_INVERSION = np.array([20.0, 19.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0, 12.0, 9.5, *_DELTA_NEGATIVES])
_DELTA_TWO_INVERSIONS = np.array([20.0, 19.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0, 12.0, 8.5, *_DELTA_NEGATIVES])
_DELTA_THREE_INVERSIONS = np.array([20.0, 19.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0, 12.0, 7.5, *_DELTA_NEGATIVES])
_DELTA_IDS = [f"t{index:02d}" for index in range(20)]


def test_paired_delta_when_gap_below_practical_threshold_then_not_flagged() -> None:
    # Arrange: найслабший позитивний бал програє одному негативному в моделі A і двом у моделі B,
    # тобто AUC 0,99 проти 0,98 - різниця 0,01 менша за робочий поріг користі 0,02
    delta = paired_delta(
        _DELTA_LABELS, _DELTA_ONE_INVERSION, _DELTA_TWO_INVERSIONS, _DELTA_IDS, model_a="gbm", model_b="weighted_index"
    )

    assert (delta.auc_a, delta.auc_b) == pytest.approx((0.99, 0.98))
    assert delta.delta_auc == pytest.approx(0.01)
    assert delta.exceeds_practical_threshold is False


def test_paired_delta_when_gap_reaches_practical_threshold_then_flagged() -> None:
    # Arrange: три інверсії проти однієї - рівно 0,02, тобто межа робочого порога. Поріг інклюзивний
    # і залишається твердженням про практичну користь, а не про статистичну значущість
    delta = paired_delta(
        _DELTA_LABELS,
        _DELTA_ONE_INVERSION,
        _DELTA_THREE_INVERSIONS,
        _DELTA_IDS,
        model_a="gbm",
        model_b="weighted_index",
    )

    assert PRACTICAL_DEV_DELTA_AUC == 0.02
    assert (delta.auc_a, delta.auc_b) == pytest.approx((0.99, 0.97))
    assert delta.delta_auc == pytest.approx(0.02)
    assert delta.exceeds_practical_threshold is True


# ── повний прогін протоколу оцінювання ───────────────────────────────────────

_PROTOCOL_FEATURES: tuple[str, ...] = ("distance_to_salient_threshold", "series_length")
# Той самий простір плюс контекстний блок V2: лише на ньому існують продуктовий скорер
# (feature_scope=context) і опорна лінія за відношенням суми до порога
_PROTOCOL_V2_FEATURES: tuple[str, ...] = (*_PROTOCOL_FEATURES, "log_amount", "amount_to_threshold_ratio")
_PROTOCOL_WEIGHTS: dict[str, float] = {"series_length": 0.7, "distance_to_salient_threshold": -0.3}
# Сила регуляризації й вага класу приходять із довідника замороженого скорера, а не з коду протоколу
_PROTOCOL_ADDITIVE_C = 0.01
_PROTOCOL_ADDITIVE_BALANCED = True
_PROTOCOL_BUYERS: tuple[str, ...] = ("00000001", "00000002", "00000003", "00000004", "00000005", "00000006")
_PROTOCOL_ROWS_PER_DATE = 10
# Три дати навчального вікна першого фолду, по дві на кожне вікно оцінювання протоколу
_PROTOCOL_DATES: tuple[date, ...] = (
    date(2022, 11, 1),
    date(2023, 6, 1),
    date(2023, 12, 1),
    date(2024, 2, 1),
    date(2024, 5, 1),
    date(2024, 8, 1),
    date(2024, 11, 1),
    date(2025, 3, 1),
    date(2025, 6, 1),
)
_PROTOCOL_POPULATION_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "regime_date": pl.Date,
    "buyer_id": pl.String,
    "distance_to_salient_threshold": pl.Float64,
    "series_length": pl.Int64,
    "log_amount": pl.Float64,
    "amount_to_threshold_ratio": pl.Float64,
}
# Дефолтний min_child_samples=20 на 30 навчальних рядках першого фолду блокує будь-який поділ:
# усі кандидати дали б константну модель і тест перевіряв би вироджений артефакт (той самий довід,
# що й для _FLEXIBLE_GRID у тестах підбору)
_PROTOCOL_GBM_PARAMS: dict[str, Any] = {
    "n_estimators": 40,
    "learning_rate": 0.2,
    "num_leaves": 2,
    "min_child_samples": 5,
}
# Бутстреп тут не предмет перевірки, а 2000 ресемплів на 3 моделі x 4 блоки x 2 схеми - десятки секунд
_PROTOCOL_BOOTSTRAP = 50


def _threshold_ratio(row_index: int) -> float:
    """Відношення суми до порога у фікстурі: 6 позитивних вище, 4 нижче за всі негативні -> AUC 0,6.

    Значення підібране так, щоб опорна лінія за однією ознакою була частково інформативною і її
    AUC читався з рахунку пар руками, а не збігався з 0,5 чи 1,0, де помилку не видно.
    """
    if row_index < 3:
        return 2.0
    return 0.0 if row_index < _PROTOCOL_ROWS_PER_DATE // 2 else 1.0


def _protocol_frames(
    *, available_at: dict[str, datetime] | None = None, buyer_by_label: bool = False, extra_dates: tuple[date, ...] = ()
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Сукупність із розділеним сигналом: series_length 10-14 у позитивних і 0-4 у негативних.

    Розрив між класами ширший за внесок шумової ознаки distance_to_salient_threshold (0/1 за
    парністю рядка), тому правильне впорядкування зваженого індексу відоме наперед.
    """
    population_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    for day_index, regime_date in enumerate((*_PROTOCOL_DATES, *extra_dates)):
        for row_index in range(_PROTOCOL_ROWS_PER_DATE):
            label = 1 if row_index < _PROTOCOL_ROWS_PER_DATE // 2 else 0
            tender_id = f"p{day_index}{row_index}"
            published = datetime(regime_date.year, regime_date.month, regime_date.day, tzinfo=UTC) + timedelta(days=30)
            rotating = _PROTOCOL_BUYERS[(day_index * _PROTOCOL_ROWS_PER_DATE + row_index) % len(_PROTOCOL_BUYERS)]
            population_rows.append(
                {
                    "tender_id": tender_id,
                    "regime_date": regime_date,
                    "buyer_id": _PROTOCOL_BUYERS[label] if buyer_by_label else rotating,
                    "distance_to_salient_threshold": float(row_index % 2),
                    "series_length": 10 + row_index if label else row_index - _PROTOCOL_ROWS_PER_DATE // 2,
                    "log_amount": 15.0 + float(label) + 0.05 * row_index,
                    "amount_to_threshold_ratio": _threshold_ratio(row_index),
                }
            )
            label_rows.append(
                {
                    "tender_id": tender_id,
                    "primary_label": label,
                    "label_available_at": (available_at or {}).get(tender_id, published),
                }
            )
    return (
        pl.DataFrame(population_rows, schema=_PROTOCOL_POPULATION_SCHEMA),
        pl.DataFrame(label_rows, schema=_MANIFEST_LABEL_SCHEMA),
    )


def _run_protocol(
    population: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    feature_names: tuple[str, ...] = _PROTOCOL_FEATURES,
    feature_set_version: FeatureSetVersion = FeatureSetVersion.V1,
) -> ProtocolReport:
    return run_evaluation_protocol(
        population,
        labels,
        feature_names=feature_names,
        signed_weights=_PROTOCOL_WEIGHTS,
        random_state=7,
        gbm_params=_PROTOCOL_GBM_PARAMS,
        bootstrap_repeats=_PROTOCOL_BOOTSTRAP,
        additive_c=_PROTOCOL_ADDITIVE_C,
        additive_balanced=_PROTOCOL_ADDITIVE_BALANCED,
        feature_set_version=feature_set_version,
    )


def _run_protocol_v2(population: pl.DataFrame, labels: pl.DataFrame) -> ProtocolReport:
    return _run_protocol(
        population, labels, feature_names=_PROTOCOL_V2_FEATURES, feature_set_version=FeatureSetVersion.V2
    )


@pytest.fixture(scope="module")
def protocol_report() -> ProtocolReport:
    population, labels = _protocol_frames()
    return _run_protocol(population, labels)


@pytest.fixture(scope="module")
def protocol_report_v2() -> ProtocolReport:
    population, labels = _protocol_frames()
    return _run_protocol_v2(population, labels)


def test_run_evaluation_protocol_when_signal_is_separable_then_every_fold_beats_random_ranking(
    protocol_report: ProtocolReport,
) -> None:
    # Arrange: класи розведені за series_length без перетину, тож контрольоване впорядкування має бути
    # помітно кращим за випадкове (0,5) на кожному з трьох хронологічних фолдів
    folds = [block for block in protocol_report.blocks if block.block_kind == "chronological_fold"]

    aucs = [
        (block.block_id, model, block.models[model].metrics.auc_roc)
        for block in folds
        for model in ("weighted_index", "gbm")
    ]

    assert len(aucs) == 6
    assert all(auc is not None and auc >= 0.9 for _, _, auc in aucs), aucs


def test_run_evaluation_protocol_when_blocks_built_then_cohort_status_follows_manifest(
    protocol_report: ProtocolReport,
) -> None:
    # Arrange: кожен блок метрик несе статус когорти зі свого FoldSpec, а sensitivity-блок за
    # замовниками лишається в development-вікні, а навчальні мітки зрілі на його кінець
    blocks = protocol_report.blocks

    identity = [(block.block_id, block.block_kind, block.cohort_status) for block in blocks]

    assert identity == [
        ("dev_2024h1", "chronological_fold", "development"),
        ("dev_2024h2", "chronological_fold", "development"),
        ("reused_2025", "chronological_fold", "reused_test"),
        ("dev_buyer_disjoint", "buyer_disjoint", "development"),
    ]
    assert blocks[0].train_label_cutoff == datetime(2023, 12, 31, 21, 59, 59, 999999, tzinfo=UTC)
    assert blocks[3].train_label_cutoff == datetime(2024, 12, 31, 21, 59, 59, 999999, tzinfo=UTC)


def test_run_evaluation_protocol_when_metrics_unified_then_every_model_reports_same_keys_and_rows(
    protocol_report: ProtocolReport,
) -> None:
    # Arrange: порівнювати можна лише однаково пораховані числа на однакових рядках - набір метрик і
    # розмір міченого перетину мають збігатися для всіх трьох моделей у кожному блоці
    blocks = protocol_report.blocks

    shapes = [
        (
            {model: tuple(sorted(block.models[model].metrics.as_dict())) for model in block.models},
            {model: block.models[model].metrics.n_labeled for model in block.models},
            block.n_labeled_intersection,
        )
        for block in blocks
    ]

    for keys, rows, intersection in shapes:
        assert len(set(keys.values())) == 1, keys
        assert set(rows.values()) == {intersection}
    # V1-простір не містить контекстного блоку й відношення до порога, тому продуктовий скорер і
    # порогова опорна лінія на ньому не існують; випадкова опорна лінія ознак не потребує
    assert set(blocks[0].models) == {"weighted_index", "isolation_forest", "gbm", "random_baseline"}
    # Склад набору зафіксовано літералом: зникнення інтервалу чи prevalence з одного з кандидатів
    # інакше лишилося б непоміченим, бо всі три однаково втратили б те саме поле
    assert tuple(sorted(blocks[0].models["weighted_index"].metrics.as_dict())) == (
        "auc_roc",
        "auc_roc_ci",
        "average_precision",
        "lift_at_k",
        "n_labeled",
        "n_positive",
        "positive_rate",
        "precision_at_k",
        "precision_at_k_ci",
    )
    assert [(delta.model_a, delta.model_b) for delta in blocks[0].paired_deltas] == [
        ("gbm", "weighted_index"),
        ("gbm", "isolation_forest"),
        ("isolation_forest", "weighted_index"),
    ]


# ── продуктовий скорер і дві опорні лінії в тому самому протоколі ────────────


def test_protocol_models_when_context_block_absent_then_additive_and_threshold_baseline_skipped() -> None:
    # Arrange: V1-простір не містить ані контекстних ознак, ані відношення суми до порога - кандидати,
    # визначені лише на них, мають зникнути зі складу, а не рахуватися на порожній матриці
    v1_models = scoring_module._protocol_models(_PROTOCOL_FEATURES, cohort_status="development")

    v2_models = scoring_module._protocol_models(_PROTOCOL_V2_FEATURES, cohort_status="development")

    assert v1_models == ("weighted_index", "isolation_forest", "gbm", "random_baseline")
    assert v2_models == (
        "additive_context",
        "weighted_index",
        "isolation_forest",
        "gbm",
        "random_baseline",
        "amount_threshold_rank",
    )


def test_protocol_models_when_cohort_is_reused_test_then_production_scorer_excluded() -> None:
    # Arrange: 2025 рік лишається закритим до окремої конфірмаційної задачі, тому продуктовий скорер
    # не отримує на ньому жодного числа. Решта кандидатів там рахуються й далі - їхня оцінка на цій
    # когорті вже прийнята як report_only
    development = scoring_module._protocol_models(_PROTOCOL_V2_FEATURES, cohort_status="development")

    reused = scoring_module._protocol_models(_PROTOCOL_V2_FEATURES, cohort_status="reused_test")

    assert "additive_context" in development
    assert reused == ("weighted_index", "isolation_forest", "gbm", "random_baseline", "amount_threshold_rank")


def test_amount_threshold_rank_scores_when_ratio_missing_then_row_sinks_to_bottom_of_rank() -> None:
    # Arrange: поріг не застосовний -> відношення порожнє. Такий рядок має лишитися в міченому
    # перетині (інакше він випав би для ВСІХ кандидатів), але стати низом рангу
    frame = pl.DataFrame(
        {"amount_to_threshold_ratio": [2.0, None, 0.5]}, schema={"amount_to_threshold_ratio": pl.Float64}
    )

    scores = scoring_module._amount_threshold_rank_scores(frame)

    assert scores.tolist() == [2.0, 0.0, 0.5]
    assert scoring_module._rank_order(scores, ["a", "b", "c"]).tolist() == [0, 2, 1]


def test_random_baseline_scores_when_seed_and_block_repeat_then_values_identical() -> None:
    # Arrange: опорна лінія має бути відтворюваною між прогонами при тому самому pipeline_seed,
    # інакше її AUC гуляв би від запуску до запуску й не був би контрольною точкою
    first = scoring_module._random_baseline_scores(8, random_state=7, block_id="dev_2024h1")

    second = scoring_module._random_baseline_scores(8, random_state=7, block_id="dev_2024h1")

    assert first.tolist() == second.tolist()
    assert len(first) == 8
    assert all(0.0 <= value < 1.0 for value in first.tolist())


def test_random_baseline_scores_when_block_differs_then_values_differ() -> None:
    # Arrange: спільний ряд на всі блоки дав би однакове впорядкування там, де рядки збігаються,
    # і різниця між блоками читалася б як властивість даних
    first = scoring_module._random_baseline_scores(8, random_state=7, block_id="dev_2024h1")

    second = scoring_module._random_baseline_scores(8, random_state=7, block_id="dev_2024h2")

    assert first.tolist() != second.tolist()


def test_run_evaluation_protocol_when_context_space_given_then_six_candidates_share_metric_keys(
    protocol_report_v2: ProtocolReport,
) -> None:
    # Arrange: на V2-просторі порівнюються шість кандидатів; порівнювати їх можна лише за однаково
    # порахованими числами на однакових рядках. На повторно використаному тесті продуктовий скорер
    # зі складу вибуває, тому там кандидатів п'ять
    blocks = protocol_report_v2.blocks

    keys = {model: tuple(sorted(block.models[model].metrics.as_dict())) for block in blocks for model in block.models}

    assert len(set(keys.values())) == 1, keys
    rivals = {"weighted_index", "isolation_forest", "gbm", "random_baseline", "amount_threshold_rank"}
    for block in blocks:
        expected = rivals if block.cohort_status == "reused_test" else rivals | {"additive_context"}
        assert set(block.models) == expected, block.block_id
        assert {block.models[model].metrics.n_labeled for model in block.models} == {block.n_labeled_intersection}
        assert all(block.models[model].buyer_cluster_auc_ci is not None for model in block.models)


def test_run_evaluation_protocol_when_cohort_is_reused_test_then_production_scorer_absent_from_block(
    protocol_report_v2: ProtocolReport,
) -> None:
    # Arrange: до окремої конфірмаційної задачі 2025 рік лишається закритим саме для продуктового
    # скорера. Виключення має стояти на складі кандидатів блоку, а не бути фільтром виводу, тому
    # перевіряється і склад моделей, і склад парних різниць
    by_block = {block.block_id: block for block in protocol_report_v2.blocks}

    reused = by_block["reused_2025"]

    assert "additive_context" not in reused.models
    assert {"weighted_index", "isolation_forest", "gbm", "random_baseline", "amount_threshold_rank"} <= set(
        reused.models
    )
    assert all("additive_context" not in (delta.model_a, delta.model_b) for delta in reused.paired_deltas)
    for block_id in ("dev_2024h1", "dev_2024h2", "dev_buyer_disjoint"):
        assert "additive_context" in by_block[block_id].models, block_id


def test_run_evaluation_protocol_when_context_space_given_then_production_scorer_paired_with_every_rival(
    protocol_report_v2: ProtocolReport,
) -> None:
    # Arrange: парні різниці потрібні саме продуктового скорера проти трьох моделей
    # порівняння та проти обох опорних ліній
    pairs = [(delta.model_a, delta.model_b) for delta in protocol_report_v2.blocks[0].paired_deltas]

    assert pairs == [
        ("additive_context", "gbm"),
        ("additive_context", "weighted_index"),
        ("additive_context", "isolation_forest"),
        ("additive_context", "random_baseline"),
        ("additive_context", "amount_threshold_rank"),
        ("gbm", "weighted_index"),
        ("gbm", "isolation_forest"),
        ("isolation_forest", "weighted_index"),
    ]


def test_run_evaluation_protocol_when_amount_threshold_rank_used_then_auc_matches_hand_counted_pairs(
    protocol_report_v2: ProtocolReport,
) -> None:
    # Arrange: вікно оцінювання dev_2024h1 - дві дати по 10 рядків, 10 позитивних і 10 негативних.
    # amount_to_threshold_ratio дає 6 позитивних зі значенням 2,0 (вище за всі негативні 1,0) і
    # 4 позитивних зі значенням 0,0 (нижче за всі) -> конкордантних пар 60 зі 100
    block = protocol_report_v2.blocks[0]

    metrics = block.models["amount_threshold_rank"].metrics

    assert block.n_labeled_intersection == 20
    assert metrics.n_positive == 10
    assert metrics.auc_roc == pytest.approx(0.6)


def test_run_evaluation_protocol_when_random_baseline_measured_then_auc_stays_reproducible(
    protocol_report_v2: ProtocolReport,
) -> None:
    # Arrange: два прогони на тих самих даних і тому самому seed мають дати той самий AUC опорної
    # лінії; інакше вона не є контрольною точкою для решти кандидатів
    population, labels = _protocol_frames()

    repeated = _run_protocol_v2(population, labels)

    first = [block.models["random_baseline"].metrics.auc_roc for block in protocol_report_v2.blocks]
    second = [block.models["random_baseline"].metrics.auc_roc for block in repeated.blocks]
    assert first == second


def test_run_evaluation_protocol_when_future_rows_appended_then_forward_block_metrics_unchanged(
    protocol_report_v2: ProtocolReport,
) -> None:
    # Arrange: продуктовий скорер фітиться заново на train кожного блоку. Якщо він бачив би всю
    # сукупність (як заморожений артефакт, навчений до 2024-12-31), дописані пізніші рядки змінили б
    # метрики forward-фолдів - append-future інваріант це й ловить
    population, labels = _protocol_frames(extra_dates=(date(2025, 9, 1), date(2025, 11, 1)))

    extended = _run_protocol_v2(population, labels)

    forward = {"dev_2024h1", "dev_2024h2"}
    before = {
        (block.block_id, model): block.models[model].metrics.auc_roc
        for block in protocol_report_v2.blocks
        if block.block_id in forward
        for model in block.models
    }
    after = {
        (block.block_id, model): block.models[model].metrics.auc_roc
        for block in extended.blocks
        if block.block_id in forward
        for model in block.models
    }
    assert before == after


def test_run_evaluation_protocol_when_additive_fitted_then_training_rows_come_from_block_train_only(
    protocol_report_v2: ProtocolReport,
) -> None:
    # Arrange: продуктовий скорер має бути навченим на тому самому train, що й решта кандидатів
    # блоку; якщо мітка дозріває після межі доступності, він її не бачить
    population, labels = _protocol_frames(available_at={"p20": datetime(2024, 1, 2, tzinfo=UTC)})

    shifted = _run_protocol_v2(population, labels)

    assert (protocol_report_v2.blocks[0].n_train_labeled, shifted.blocks[0].n_train_labeled) == (30, 29)
    assert (
        protocol_report_v2.blocks[0].models["additive_context"].metrics.auc_roc
        != shifted.blocks[0].models["additive_context"].metrics.auc_roc
        or protocol_report_v2.blocks[0].n_labeled_intersection == shifted.blocks[0].n_labeled_intersection
    )


def test_run_evaluation_protocol_when_report_serialised_then_names_additive_regularisation(
    protocol_report_v2: ProtocolReport,
) -> None:
    # Arrange: сила регуляризації й вага класу продуктового скорера - параметри довідника, і прогін
    # має назвати ті, з якими він насправді рахувався
    payload = protocol_report_v2.as_dict()

    serialised = json.loads(json.dumps(payload, ensure_ascii=False))

    assert serialised["additive_logistic_c"] == pytest.approx(0.01)
    assert serialised["additive_class_weight"] == "balanced"
    # Склад прогону - об'єднання блоків: additive_context лишається названим, бо на трьох блоках із
    # чотирьох він порахований, попри виключення саме на reused_test
    assert serialised["models"] == [
        "additive_context",
        "weighted_index",
        "isolation_forest",
        "gbm",
        "random_baseline",
        "amount_threshold_rank",
    ]


def test_run_evaluation_protocol_when_group_block_built_then_buyers_split_without_overlap(
    protocol_report: ProtocolReport,
) -> None:
    # Arrange: development-вікно фікстури - 7 дат по 10 рядків і 6 замовників. Розбиття за
    # замовниками покриває всі рядки й не лишає жодного buyer_id по обидва боки
    group = protocol_report.blocks[3]

    parts = (group.n_train_rows, group.n_evaluation_rows, group.n_train_buyers, group.n_evaluation_buyers)

    assert parts[0] + parts[1] == 70
    assert parts[2] + parts[3] == len(_PROTOCOL_BUYERS)
    assert group.n_labeled_intersection == group.n_evaluation_rows


def test_run_evaluation_protocol_when_train_label_matures_after_cutoff_then_absent_from_training_only(
    protocol_report: ProtocolReport,
) -> None:
    # Arrange: висновок за p20 (навчальне вікно першого фолду) з'явився 2024-01-02, за p30 (вікно
    # оцінювання того самого фолду) - аж 2026 року. Перший має зникнути з навчання, другий лишитися
    # в оцінюванні: ретроспективна оцінка користується фінальними мітками
    population, labels = _protocol_frames(
        available_at={"p20": datetime(2024, 1, 2, tzinfo=UTC), "p30": datetime(2026, 1, 1, tzinfo=UTC)}
    )

    shifted = _run_protocol(population, labels)

    assert (protocol_report.blocks[0].n_train_labeled, shifted.blocks[0].n_train_labeled) == (30, 29)
    assert (protocol_report.blocks[0].n_labeled_intersection, shifted.blocks[0].n_labeled_intersection) == (20, 20)


def test_run_evaluation_protocol_when_buyer_column_absent_then_schema_error() -> None:
    # Arrange: без buyer_id неможливі ні кластерний бутстреп, ні перевірка переносу на нових
    # замовників - мовчазний пропуск обох перевірок гірший за зупинку
    population, labels = _protocol_frames()

    with pytest.raises(SchemaError, match="buyer_id"):
        _run_protocol(population.drop("buyer_id"), labels)


def test_run_evaluation_protocol_when_report_serialised_then_carries_threshold_and_label_basis(
    protocol_report: ProtocolReport,
) -> None:
    # Arrange: звіт іде в markdown-таблицю наступним кроком, тому має бути придатним до серіалізації
    # й нести робочий поріг користі та природу міток оцінювання
    payload = protocol_report.as_dict()

    serialised = json.loads(json.dumps(payload, ensure_ascii=False))

    assert serialised["practical_delta_auc"] == 0.02
    assert serialised["evaluation_label_basis"] == "retrospective_final"
    assert [fold["fold_id"] for fold in serialised["manifest"]] == ["dev_2024h1", "dev_2024h2", "reused_2025"]
    assert [block["block_id"] for block in serialised["blocks"]][-1] == "dev_buyer_disjoint"
    assert serialised["blocks"][0]["models"]["gbm"]["buyer_cluster_auc_ci"]["n_clusters"] >= 1


def test_run_evaluation_protocol_when_buyer_disjoint_part_has_one_class_then_scoring_error() -> None:
    # Arrange: замовник збігається з класом (один купує лише "чисті" процедури, другий лише з
    # порушенням), тому будь-яке розбиття за замовниками дає однокласову частину. AUC на ній
    # невизначений, і блок має явно впасти, а не повернути 0,5 (§14.5). Хронологічні фолди при цьому
    # лишаються придатними: у кожному вікні обидва замовники присутні
    population, labels = _protocol_frames(buyer_by_label=True)

    with pytest.raises(ScoringError, match="dev_buyer_disjoint"):
        _run_protocol(population, labels)


def test_fold_spec_when_constructed_then_windows_are_immutable() -> None:
    # Arrange: маніфест має лишатися незмінним для всіх кандидатів порівняння (§14.5)
    fold = FoldSpec(
        fold_id="dev_2024h1",
        train_start=date(2022, 10, 19),
        train_end=date(2023, 12, 31),
        eval_start=date(2024, 1, 1),
        eval_end=date(2024, 6, 30),
        cohort_status="development",
    )

    with pytest.raises(AttributeError):
        fold.train_end = date(2024, 12, 31)  # type: ignore[misc]


# ── спільне читання сукупності для скорингу й протоколу (заморожений протокол оцінки моделей) ────────────


def test_noncompetitive_population_when_segment_or_pair_missing_then_row_dropped_and_mismatch_counted(
    tmp_path: Path,
) -> None:
    # Arrange: чотири рядки indicators - неконкурентний із датою, конкурентний, неконкурентний без
    # дати режиму і без пари в silver. Лишитися має лише перший, а втрата join - окремим числом
    paths = _seed(tmp_path)
    _write_indicators(
        paths["indicators"], [_indicator_row("a"), _indicator_row("b"), _indicator_row("c"), _indicator_row("orphan")]
    )
    _write_silver(
        paths["silver"],
        [
            {"id": "a", "segment": "A", "regime_date": date(2023, 5, 1)},
            {"id": "b", "segment": "B", "regime_date": date(2023, 5, 1)},
            {"id": "c", "segment": "A", "regime_date": None},
        ],
    )

    population, mismatches = _noncompetitive_population(paths["indicators"], paths["silver"], _FEATURE_NAMES)

    assert population.get_column("tender_id").to_list() == ["a"]
    assert mismatches == 1


def test_noncompetitive_population_when_extra_column_requested_then_buyer_joined_from_silver(tmp_path: Path) -> None:
    # Arrange: протоколу потрібен buyer_id, скорингу - ні. Колонка приходить із того самого silver,
    # тож перелік має розширюватися параметром, а не другим читанням файлу
    paths = _seed(tmp_path)
    _write_indicators(paths["indicators"], [_indicator_row("a")])
    _write_protocol_silver(
        paths["silver"],
        pl.DataFrame(
            [{"tender_id": "a", "regime_date": date(2023, 5, 1), "buyer_id": "00000007"}],
            schema={"tender_id": pl.String, "regime_date": pl.Date, "buyer_id": pl.String},
        ),
    )

    population, _ = _noncompetitive_population(
        paths["indicators"], paths["silver"], _FEATURE_NAMES, extra_columns=("buyer_id",)
    )

    assert population.get_column("buyer_id").to_list() == ["00000007"]


def test_noncompetitive_population_when_extra_column_absent_in_silver_then_schema_error(tmp_path: Path) -> None:
    # Arrange: мовчазний пропуск buyer_id лишив би протокол без кластерного інтервалу й без
    # перевірки переносу на нових замовників
    paths = _seed(tmp_path)
    _write_indicators(paths["indicators"], [_indicator_row("a")])
    _write_silver(paths["silver"], [{"id": "a", "segment": "A", "regime_date": date(2023, 5, 1)}])

    with pytest.raises(SchemaError, match="buyer_id"):
        _noncompetitive_population(paths["indicators"], paths["silver"], _FEATURE_NAMES, extra_columns=("buyer_id",))


# ── повний вхід протоколу оцінювання з диска (заморожений протокол оцінки моделей) ───────────────────────

# Одна комбінація в сітці: підбір тоді має повернути саме її, і вибір GBM перевіряється літералом,
# а не "щось не None". n_iter=1 обов'язковий - ParameterSampler попереджає, коли бюджет більший за
# простір, а pytest перетворює попередження на помилку
_PROTOCOL_GRID_ROWS: list[tuple[str, str]] = [("learning_rate", "0.2"), ("num_leaves", "2"), ("min_child_samples", "5")]
_PROTOCOL_SELECTED: dict[str, Any] = {"learning_rate": 0.2, "num_leaves": 2, "min_child_samples": 5}


def _write_protocol_silver(path: Path, population: pl.DataFrame) -> None:
    """Silver-зріз протокольної фікстури: сегмент A, дата режиму і замовник."""
    path.parent.mkdir(parents=True, exist_ok=True)
    population.select(
        pl.col("tender_id").alias("id"), pl.lit("A").alias("segment"), pl.col("regime_date"), pl.col("buyer_id")
    ).write_parquet(path)


def _seed_protocol_inputs(tmp_path: Path) -> dict[str, Path]:
    """Ті самі дані, що й у _protocol_frames, але на диску: indicators, silver, мітки, сітка підбору."""
    population, labels = _protocol_frames()
    paths = {
        "indicators": tmp_path / "gold" / "indicators.parquet",
        "silver": tmp_path / "silver" / "tenders.parquet",
        "labels": tmp_path / "accepted" / "monitoring_labels.parquet",
        "grid": tmp_path / "gbm_tuning_grid_v9.csv",
    }
    _write_indicators(
        paths["indicators"],
        [
            _indicator_row(
                row["tender_id"],
                series_length=row["series_length"],
                distance_to_salient_threshold=row["distance_to_salient_threshold"],
            )
            for row in population.iter_rows(named=True)
        ],
    )
    _write_protocol_silver(paths["silver"], population)
    paths["labels"].parent.mkdir(parents=True, exist_ok=True)
    labels.write_parquet(paths["labels"])
    _write_grid(paths["grid"], _PROTOCOL_GRID_ROWS)
    return paths


def _build_from_disk(paths: dict[str, Path]) -> ProtocolReport:
    return build_evaluation_protocol_report(
        paths["indicators"],
        paths["silver"],
        paths["labels"],
        _REAL_WEIGHTS_V2_CSV,
        paths["grid"],
        random_state=7,
        bootstrap_repeats=_PROTOCOL_BOOTSTRAP,
        tuning_n_iter=1,
        additive_c=_PROTOCOL_ADDITIVE_C,
        additive_balanced=_PROTOCOL_ADDITIVE_BALANCED,
    )


@pytest.fixture(scope="module")
def protocol_io_paths(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return _seed_protocol_inputs(tmp_path_factory.mktemp("protocol_io"))


@pytest.fixture(scope="module")
def protocol_io_report(protocol_io_paths: dict[str, Path]) -> ProtocolReport:
    return _build_from_disk(protocol_io_paths)


def test_build_evaluation_protocol_report_when_inputs_valid_then_blocks_follow_frozen_manifest(
    protocol_io_report: ProtocolReport,
) -> None:
    # Arrange: вхід із диска має давати ту саму структуру, що й прогін над готовою сукупністю -
    # три хронологічні фолди маніфесту плюс sensitivity-блок за замовниками
    report = protocol_io_report

    identity = [(block.block_id, block.block_kind, block.cohort_status) for block in report.blocks]

    assert [fold.fold_id for fold in report.manifest] == ["dev_2024h1", "dev_2024h2", "reused_2025"]
    assert identity == [
        ("dev_2024h1", "chronological_fold", "development"),
        ("dev_2024h2", "chronological_fold", "development"),
        ("reused_2025", "chronological_fold", "reused_test"),
        ("dev_buyer_disjoint", "buyer_disjoint", "development"),
    ]
    assert report.feature_names == tuple(_FEATURE_NAMES)
    assert report.practical_delta_auc == 0.02
    assert report.evaluation_label_basis == "retrospective_final"
    assert report.blocks[0].n_labeled_intersection == 20
    assert set(report.tuning_by_block) == {"dev_2024h1", "dev_2024h2", "reused_2025", "dev_buyer_disjoint"}
    assert set(report.input_sha256) == {
        "indicators",
        "silver",
        "monitoring_index",
        "weights",
        "tuning_grid",
        "protocol_spec",
    }
    assert all(len(digest) == 64 for digest in report.input_sha256.values())


def test_build_evaluation_protocol_report_when_grid_has_one_candidate_then_gbm_takes_selected_configuration(
    protocol_io_paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: сітка з єдиною комбінацією, тож результат підбору відомий наперед. Спостерігач навколо
    # run_evaluation_protocol (виклик проходить наскрізь) показує, з чим справді фітяться кандидати:
    # інакше підміна гіперпараметрів дефолтами GBMScorer лишилася б непомітною в самому звіті
    captured: dict[str, Any] = {}
    original = scoring_module.run_evaluation_protocol

    def spy(*args: Any, **kwargs: Any) -> ProtocolReport:
        captured.update(kwargs["tuning_by_block"])
        return original(*args, **kwargs)

    monkeypatch.setattr(scoring_module, "run_evaluation_protocol", spy)

    _build_from_disk(protocol_io_paths)

    assert set(captured) == {"dev_2024h1", "dev_2024h2", "reused_2025", "dev_buyer_disjoint"}
    for search in captured.values():
        selected = search["selected"]
        assert {name: selected[name] for name in _PROTOCOL_SELECTED} == _PROTOCOL_SELECTED
        assert selected["num_leaves"] != GBM_DEFAULT_PARAMS["num_leaves"]
        # Кількість дерев визначається early stopping на inner-фолдах свого блоку.
        assert set(selected) == {*_PROTOCOL_SELECTED, "n_estimators"}
        assert selected["n_estimators"] >= 1


def test_build_evaluation_protocol_report_when_tuning_then_each_block_uses_only_its_train(
    protocol_io_paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Раніше один пошук на всьому development-вікні передавав параметри й у 2024H1.
    # Тепер кожен виклик отримує лише train свого блоку; buyer-блок теж не бачить eval-групи.
    captured: list[tuple[date, pl.DataFrame]] = []

    def fake_search(
        population: pl.DataFrame, labels: pl.DataFrame, *, train_end: date, **kwargs: Any
    ) -> dict[str, Any]:
        captured.append((train_end, population))
        return {
            "selected": dict(GBM_DEFAULT_PARAMS),
            "n_folds": 0,
            "n_folds_scored": 0,
            "config_fingerprint": "fixture",
        }

    monkeypatch.setattr(scoring_module, "_select_protocol_gbm_params", fake_search)
    _build_from_disk(protocol_io_paths)

    assert [end for end, _ in captured] == [
        date(2023, 12, 31),
        date(2024, 6, 30),
        date(2024, 12, 31),
        date(2024, 12, 31),
    ]
    assert all(frame.get_column("regime_date").max() <= end for end, frame in captured)
    assert captured[0][1].get_column("regime_date").max() < date(2024, 1, 1)
    assert captured[1][1].get_column("regime_date").max() < date(2024, 7, 1)
    assert captured[3][1].height < captured[2][1].height


def test_select_protocol_gbm_params_when_reused_test_year_present_then_tuning_result_unchanged() -> None:
    # Arrange: 2025 рік не бере участі у виборі конфігурації (§14.5). Негативний контроль - та сама
    # сукупність без 2025 року: якби рядки тестового року заходили в inner-фолди, блоки CV змінилися б
    # разом із вибором. Одна комбінація в сітці не робить тест вирожденим: порівнюються n_folds і CV-AUC
    population, labels = _protocol_frames()
    grid = _grid({"learning_rate": (0.2,), "num_leaves": (2,), "min_child_samples": (5,)})
    shared: dict[str, Any] = {
        "feature_names": _PROTOCOL_FEATURES,
        "signed_weights": _PROTOCOL_WEIGHTS,
        "grid": grid,
        "random_state": 7,
        "n_iter": 1,
    }

    full = _select_protocol_gbm_params(population, labels, **shared)
    development_only = _select_protocol_gbm_params(
        population.filter(pl.col("regime_date") <= date(2024, 12, 31)), labels, **shared
    )

    assert full["skipped"] is False
    assert full["selected"] == development_only["selected"]
    assert full["best_in_time_cv_auc_roc"] == development_only["best_in_time_cv_auc_roc"]
    assert full["n_folds"] == development_only["n_folds"]


def test_build_evaluation_protocol_report_when_input_file_missing_then_ingest_error(tmp_path: Path) -> None:
    # Arrange: відсутній довідник ваг має називатися у помилці, а не падати десь у polars
    paths = _seed_protocol_inputs(tmp_path)

    with pytest.raises(IngestError, match="weights"):
        build_evaluation_protocol_report(
            paths["indicators"],
            paths["silver"],
            paths["labels"],
            tmp_path / "absent_weights.csv",
            paths["grid"],
            random_state=7,
            bootstrap_repeats=_PROTOCOL_BOOTSTRAP,
            tuning_n_iter=1,
            additive_c=_PROTOCOL_ADDITIVE_C,
            additive_balanced=_PROTOCOL_ADDITIVE_BALANCED,
        )


def test_build_evaluation_protocol_report_when_labels_lack_availability_then_schema_error(tmp_path: Path) -> None:
    # Arrange: без label_available_at навчальні мітки фолду не обрізати часом, і ретроспективна
    # постановка мовчки видала б себе за прогнозну
    paths = _seed_protocol_inputs(tmp_path)
    pl.read_parquet(paths["labels"]).drop("label_available_at").write_parquet(paths["labels"])

    with pytest.raises(SchemaError, match="label_available_at"):
        _build_from_disk(paths)


# ── markdown-звіт протоколу (заморожений протокол оцінки моделей) ────────────────────────────────────────


def _golden_metrics(
    *,
    n_positive: int,
    auc: float | None,
    ci: dict[str, float | int] | None,
    average_precision: float | None,
    precision_at_k: dict[str, float],
    lift_at_k: dict[str, float],
    n_labeled: int = 18,
) -> UnifiedMetrics:
    return UnifiedMetrics(
        n_labeled=n_labeled,
        n_positive=n_positive,
        positive_rate=n_positive / n_labeled,
        auc_roc=auc,
        auc_roc_ci=ci,
        average_precision=average_precision,
        precision_at_k=precision_at_k,
        lift_at_k=lift_at_k,
    )


def _golden_report() -> ProtocolReport:
    """Малий синтетичний звіт: development-фолд і повторно використаний тест, дві моделі, одна пара."""
    manifest = (
        FoldSpec(
            fold_id="dev_2024h1",
            train_start=date(2022, 10, 19),
            train_end=date(2023, 12, 31),
            eval_start=date(2024, 1, 1),
            eval_end=date(2024, 6, 30),
            cohort_status="development",
        ),
        FoldSpec(
            fold_id="reused_2025",
            train_start=date(2022, 10, 19),
            train_end=date(2024, 12, 31),
            eval_start=date(2025, 1, 1),
            eval_end=date(2025, 12, 31),
            cohort_status="reused_test",
        ),
    )
    development = EvaluationBlock(
        block_id="dev_2024h1",
        block_kind="chronological_fold",
        cohort_status="development",
        train_label_cutoff=datetime(2023, 12, 31, 21, 59, 59, 999999, tzinfo=UTC),
        n_train_rows=30,
        n_train_labeled=28,
        n_train_buyers=6,
        n_evaluation_rows=20,
        n_evaluation_buyers=5,
        n_labeled_intersection=18,
        models={
            "weighted_index": ModelEvaluation(
                model="weighted_index",
                metrics=_golden_metrics(
                    n_positive=6,
                    auc=0.75,
                    ci={"low": 0.5, "high": 0.9, "n_bootstrap": 400},
                    average_precision=0.5,
                    precision_at_k={"2": 0.5},
                    lift_at_k={"2": 1.5},
                ),
                buyer_cluster_auc_ci=None,
            ),
            "gbm": ModelEvaluation(
                model="gbm",
                metrics=_golden_metrics(
                    n_positive=6,
                    auc=0.8,
                    ci={"low": 0.6, "high": 0.95, "n_bootstrap": 390},
                    average_precision=0.6,
                    precision_at_k={"2": 1.0},
                    lift_at_k={"2": 3.0},
                ),
                buyer_cluster_auc_ci={"low": 0.4, "high": 0.99, "n_bootstrap": 380, "n_clusters": 5},
            ),
        },
        paired_deltas=(
            PairedDelta(
                model_a="gbm",
                model_b="weighted_index",
                n_labeled=18,
                auc_a=0.8,
                auc_b=0.75,
                delta_auc=0.05,
                exceeds_practical_threshold=True,
                delta_precision_at_k={"2": 0.5},
            ),
        ),
    )
    reused = EvaluationBlock(
        block_id="reused_2025",
        block_kind="chronological_fold",
        cohort_status="reused_test",
        train_label_cutoff=datetime(2024, 12, 31, 21, 59, 59, 999999, tzinfo=UTC),
        n_train_rows=50,
        n_train_labeled=45,
        n_train_buyers=6,
        n_evaluation_rows=20,
        n_evaluation_buyers=4,
        n_labeled_intersection=20,
        models={
            "weighted_index": ModelEvaluation(
                model="weighted_index",
                metrics=_golden_metrics(
                    n_labeled=20,
                    n_positive=8,
                    auc=0.62,
                    ci={"low": 0.45, "high": 0.78, "n_bootstrap": 400},
                    average_precision=0.5,
                    precision_at_k={},
                    lift_at_k={},
                ),
                buyer_cluster_auc_ci=None,
            ),
            "gbm": ModelEvaluation(
                model="gbm",
                metrics=_golden_metrics(
                    n_labeled=20,
                    n_positive=8,
                    auc=0.63,
                    ci={"low": 0.46, "high": 0.79, "n_bootstrap": 398},
                    average_precision=0.51,
                    precision_at_k={},
                    lift_at_k={},
                ),
                buyer_cluster_auc_ci={"low": 0.3, "high": 0.9, "n_bootstrap": 395, "n_clusters": 4},
            ),
        },
        paired_deltas=(
            PairedDelta(
                model_a="gbm",
                model_b="weighted_index",
                n_labeled=20,
                auc_a=0.63,
                auc_b=0.62,
                delta_auc=0.01,
                exceeds_practical_threshold=False,
                delta_precision_at_k={},
            ),
        ),
    )
    return ProtocolReport(
        feature_names=("series_length", "distance_to_salient_threshold"),
        manifest=manifest,
        blocks=(development, reused),
        practical_delta_auc=PRACTICAL_DEV_DELTA_AUC,
        evaluation_label_basis="retrospective_final",
        additive_logistic_c=0.01,
        additive_class_weight="balanced",
    )


_GOLDEN_MARKDOWN_LINES: list[str] = [
    "# Протокол розвитку та оцінки моделей",
    "",
    "Протокол зафіксовано до порівняння кандидатів: межі фолдів, склад метрик і робочий поріг "
    "користі не переглядаються за результатами прогону.",
    "",
    "- Простір ознак (2): `series_length`, `distance_to_salient_threshold`",
    "- Кандидати (2): `weighted_index`, `gbm`. Контекстний baseline `additive_context` перенавчається "
    "на train кожного блоку (C = 0.010, вага класу `balanced`) і на когорту «повторно використаний "
    "тест» не виходить; опорні лінії - випадковий ранг від pipeline_seed і назви блоку та ранг за "
    "єдиною ознакою `amount_to_threshold_ratio`",
    "- GBM цього протоколу навчається на повному зазначеному feature space; "
    "GBM у scoring_models.json є окремим V1-сумісним baseline. Їх не об'єднувати в одну серію.",
    "- Мітки вікна оцінювання: `retrospective_final` - фінальні висновки незалежно від дати появи; "
    "навчальні мітки кожного блоку обрізані його межею доступності",
    "- GBM підбирається окремо на train кожного блоку; inner train містить лише мітки, "
    "доступні на кінець його власного часового вікна",
    "- Робочий поріг практичної користі: ΔAUC = 0.020. Межу узгоджено до прогону, і вона фіксує лише "
    "те, яку різницю визнано вартою зміни моделі. Це не критерій статистичної значущості: поріг не "
    "контролює помилку першого роду й не робить різницю значущою. Довірчі інтервали читаються окремо "
    "від цього прапорця.",
    "",
    "## Маніфест фолдів",
    "",
    "| Фолд | Навчання | Оцінювання | Статус когорти |",
    "|---|---|---|---|",
    "| `dev_2024h1` | 2022-10-19 - 2023-12-31 | 2024-01-01 - 2024-06-30 | розробка (`development`) |",
    "| `reused_2025` | 2022-10-19 - 2024-12-31 | 2025-01-01 - 2025-12-31 "
    "| повторно використаний тест (`reused_test`) |",
    "",
    "Фолди зі статусом `reused_test`: `reused_2025`. Вікно вже переглядалося, тому воно лишається "
    "контрольною точкою: жоден вибір ваг, ознак, підтипів чи порогів на ньому не робиться. Без "
    "окремої, жодного разу не переглянутої когорти сила висновку обмежена.",
    "",
    "## Блок `dev_2024h1` (хронологічний фолд, розробка)",
    "",
    "- Навчання: 30 рядків, мічених 28, замовників 6",
    "- Оцінювання: 20 рядків, замовників 5; мічений перетин 18 рядків",
    "- Межа доступності навчальних міток: 2023-12-31T21:59:59.999999+00:00",
    "",
    "| Модель | Мічених | Позитивних | Частка | AUC-ROC | ДІ 95 % (рядки) | ДІ 95 % (замовники) "
    "| AUC-PR | P@k | Ліфт@k |",
    "|---|---:|---:|---:|---:|---|---|---:|---|---|",
    "| `weighted_index` | 18 | 6 | 0.3333 | 0.7500 | [0.5000; 0.9000] n=400 | — | 0.5000 | 2: 0.5000 | 2: 1.5000 |",
    "| `gbm` | 18 | 6 | 0.3333 | 0.8000 | [0.6000; 0.9500] n=390 "
    "| [0.4000; 0.9900] n=380, кластерів 5 | 0.6000 | 2: 1.0000 | 2: 3.0000 |",
    "",
    "### Парні різниці AUC",
    "",
    "| Порівняння | Мічених | AUC A | AUC B | ΔAUC | Робочий поріг | ΔP@k |",
    "|---|---:|---:|---:|---:|---|---|",
    "| `gbm` проти `weighted_index` | 18 | 0.8000 | 0.7500 | +0.0500 | перевищено | 2: +0.5000 |",
    "",
    "## Блок `reused_2025` (хронологічний фолд, повторно використаний тест)",
    "",
    "- Навчання: 50 рядків, мічених 45, замовників 6",
    "- Оцінювання: 20 рядків, замовників 4; мічений перетин 20 рядків",
    "- Межа доступності навчальних міток: 2024-12-31T21:59:59.999999+00:00",
    "",
    "Когорта повторно використаного тесту: рішення на цьому блоці не ухвалюються, він лишається контрольною точкою.",
    "",
    "| Модель | Мічених | Позитивних | Частка | AUC-ROC | ДІ 95 % (рядки) | ДІ 95 % (замовники) "
    "| AUC-PR | P@k | Ліфт@k |",
    "|---|---:|---:|---:|---:|---|---|---:|---|---|",
    "| `weighted_index` | 20 | 8 | 0.4000 | 0.6200 | [0.4500; 0.7800] n=400 | — | 0.5000 | — | — |",
    "| `gbm` | 20 | 8 | 0.4000 | 0.6300 | [0.4600; 0.7900] n=398 "
    "| [0.3000; 0.9000] n=395, кластерів 4 | 0.5100 | — | — |",
    "",
    "### Парні різниці AUC",
    "",
    "| Порівняння | Мічених | AUC A | AUC B | ΔAUC | Робочий поріг | ΔP@k |",
    "|---|---:|---:|---:|---:|---|---|",
    "| `gbm` проти `weighted_index` | 20 | 0.6300 | 0.6200 | +0.0100 | не перевищено | — |",
]


def test_render_evaluation_protocol_markdown_when_report_small_then_text_matches_golden() -> None:
    # Arrange: синтетичний звіт із наперед відомими числами - формат таблиці є частиною артефакту
    # reports/tables/model_evaluation_protocol.md, тож звіряється дослівно, а не за наявністю підрядків
    report = _golden_report()

    text = render_evaluation_protocol_markdown(report)

    assert text == "\n".join(_GOLDEN_MARKDOWN_LINES) + "\n"


def test_render_evaluation_protocol_markdown_when_called_twice_then_output_is_byte_identical() -> None:
    # Arrange: артефакт потрапляє в git, тому два прогони на рівних за значенням звітах мають давати
    # той самий текст - інакше діф показував би перестановку рядків замість зміни результату
    first = render_evaluation_protocol_markdown(_golden_report())

    second = render_evaluation_protocol_markdown(_golden_report())

    assert first == second


def test_render_evaluation_protocol_markdown_when_cohort_is_reused_test_then_block_carries_warning() -> None:
    # Arrange: повторно використаний тест має бути позначений у тексті, інакше його числа читаються
    # як незалежна перевірка
    report = _golden_report()

    text = render_evaluation_protocol_markdown(report)

    assert "повторно використаний тест (`reused_test`)" in text
    assert "Когорта повторно використаного тесту: рішення на цьому блоці не ухвалюються" in text


def test_render_evaluation_protocol_markdown_when_no_reused_cohort_then_warning_absent() -> None:
    # Arrange: негативний контроль до попереднього тесту - попередження не має бути постійним текстом
    # шаблону, інакше воно нічого не позначає
    report = _golden_report()
    development_only = ProtocolReport(
        feature_names=report.feature_names,
        manifest=(report.manifest[0],),
        blocks=(report.blocks[0],),
        practical_delta_auc=report.practical_delta_auc,
        evaluation_label_basis=report.evaluation_label_basis,
        additive_logistic_c=report.additive_logistic_c,
        additive_class_weight=report.additive_class_weight,
    )

    text = render_evaluation_protocol_markdown(development_only)

    assert "reused_test" not in text
    assert "повторно використаний" not in text


def test_render_evaluation_protocol_markdown_when_threshold_reported_then_text_denies_statistical_claim() -> None:
    # Arrange: ΔAUC=0,02 - робочий поріг користі, а не статистична гарантія (§14.5). Формулювання
    # входить в артефакт дисертації, тому перевіряється прямо
    report = _golden_report()

    text = render_evaluation_protocol_markdown(report)

    assert "ΔAUC = 0.020" in text
    assert "Це не критерій статистичної значущості" in text
    assert "не контролює помилку першого роду" in text


# ── артефакти маніфесту й відбитка конфігурації (заморожений протокол оцінки моделей) ────────────────────


def test_render_split_manifest_json_when_report_given_then_folds_and_block_counts_serialised() -> None:
    # Arrange: артефакт маніфесту несе межі фолдів і фактичні обсяги блоків, але не метрики -
    # інакше він дублює markdown-звіт і розходиться з ним при першій же зміні
    report = _golden_report()

    payload = json.loads(render_split_manifest_json(report))

    assert payload["folds"][1] == {
        "fold_id": "reused_2025",
        "train_start": "2022-10-19",
        "train_end": "2024-12-31",
        "eval_start": "2025-01-01",
        "eval_end": "2025-12-31",
        "cohort_status": "reused_test",
    }
    assert payload["blocks"][0] == {
        "block_id": "dev_2024h1",
        "block_kind": "chronological_fold",
        "cohort_status": "development",
        "train_label_cutoff": "2023-12-31T21:59:59.999999+00:00",
        "n_train_rows": 30,
        "n_train_labeled": 28,
        "n_train_buyers": 6,
        "n_evaluation_rows": 20,
        "n_evaluation_buyers": 5,
        "n_labeled_intersection": 18,
    }
    assert payload["practical_delta_auc"] == 0.02
    assert payload["evaluation_label_basis"] == "retrospective_final"


def test_render_split_manifest_json_when_called_twice_then_text_is_byte_identical() -> None:
    # Arrange: JSON-артефакт кладеться в reports/, тому порядок ключів має бути детермінованим
    first = render_split_manifest_json(_golden_report())

    second = render_split_manifest_json(_golden_report())

    assert first == second


def test_render_tuning_fingerprint_json_when_seed_and_grid_fixed_then_matches_search_record() -> None:
    # Arrange: відбиток артефакту має збігатися з тим, що записав сам підбір на тій самій сітці й
    # тому самому seed - інакше звіт звіряється не з тим прогоном
    matrix, y, dates = _drifting_search_fixture()
    record = _run_search(matrix, y, dates, _FLEXIBLE_GRID)

    payload = json.loads(render_tuning_fingerprint_json(_grid(_FLEXIBLE_GRID), seed=42, n_iter=1))

    assert payload["config_fingerprint"] == record["config_fingerprint"]
    assert payload["n_configurations"] == record["n_configurations"] == 1
    assert payload["grid_version"] == "fixture"
    assert (payload["seed"], payload["n_iter"]) == (42, 1)


def test_render_tuning_fingerprint_json_when_hyperparameters_change_then_fingerprint_differs() -> None:
    # Arrange: інший простір пошуку - інший бюджет підбору, і відбиток має це показувати; за
    # незмінного входу він лишається тим самим рядком
    baseline = render_tuning_fingerprint_json(_grid(_FLEXIBLE_GRID), seed=42, n_iter=1)

    repeated = render_tuning_fingerprint_json(_grid(_FLEXIBLE_GRID), seed=42, n_iter=1)
    changed_values = render_tuning_fingerprint_json(_grid(_BASE_GRID | {"min_child_samples": (7,)}), seed=42, n_iter=1)
    changed_seed = render_tuning_fingerprint_json(_grid(_FLEXIBLE_GRID), seed=7, n_iter=1)

    assert baseline == repeated
    fingerprints = {json.loads(text)["config_fingerprint"] for text in (baseline, changed_values, changed_seed)}
    assert len(fingerprints) == 3


# ── розширення підбору під порівняння кандидатів ───────────────────


def test_development_folds_when_manifest_checked_then_reused_test_fold_excluded() -> None:
    # Arrange: вибір кандидата робиться лише на development-вікні, тому 2025 рік у перелік не входить
    population, labels = _manifest_frames()

    folds = development_folds(population, labels)

    assert [fold.fold_id for fold in folds] == ["dev_2024h1", "dev_2024h2"]
    assert {fold.cohort_status for fold in folds} == {"development"}


def test_development_folds_when_evaluation_window_has_one_class_then_scoring_error() -> None:
    # Arrange: однокласове вікно оцінювання зупиняє прогін так само, як у замороженому маніфесті
    population, labels = _manifest_frames(labels={"t21": 0, "t31": 0})

    with pytest.raises(ScoringError, match="dev_2024h1"):
        development_folds(population, labels)


def test_development_folds_when_only_2025_is_broken_then_folds_still_returned() -> None:
    # Arrange: повторно використаний тест у розвитку не бере участі, тому його придатність нічого
    # не вирішує; build_split_manifest на тих самих даних зупинився б
    population, labels = _manifest_frames(labels={"t61": 0, "t71": 0})

    folds = development_folds(population, labels)

    assert [fold.fold_id for fold in folds] == ["dev_2024h1", "dev_2024h2"]
    with pytest.raises(ScoringError, match="reused_2025"):
        build_split_manifest(population, labels)


def test_search_gbm_params_when_trials_collected_then_every_configuration_recorded() -> None:
    # Arrange: два кандидати сітки; журнал trial потрібен артефакту порівняння кандидатів, тому в записі мають
    # бути обидва, а не лише переможець
    matrix, y, dates = _drifting_search_fixture()

    record = _search_gbm_params(
        matrix,
        y,
        dates,
        feature_names=_SEARCH_FEATURES,
        random_state=42,
        monotone_constraints=_SEARCH_CONSTRAINTS,
        grid=_grid(_BASE_GRID | {"min_child_samples": (5, 1000)}),
        n_splits=4,
        n_iter=2,
        max_estimators=_SEARCH_MAX_ESTIMATORS,
        early_stopping_rounds=_SEARCH_ES_ROUNDS,
        collect_trials=True,
    )

    trials = record["trials"]
    assert len(trials) == 2
    assert {trial["params"]["min_child_samples"] for trial in trials} == {5, 1000}
    assert max(trial["mean_inner_forward_roc_auc"] for trial in trials) == record["best_in_time_cv_auc_roc"]
    assert all(trial["n_folds_scored"] == 3 for trial in trials)


def test_search_gbm_params_when_trials_not_requested_then_record_has_no_trials_key() -> None:
    # Arrange: заморожений протокол пише той самий запис, що й раніше - зайвого ключа в ньому нема
    matrix, y, dates = _drifting_search_fixture()

    record = _run_search(matrix, y, dates, _FLEXIBLE_GRID)

    assert "trials" not in record


def test_search_gbm_params_when_class_weight_none_then_fold_weight_not_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: кандидат без зважування класів має отримати scale_pos_weight=None, а не вагу фолду
    captured: list[float | None] = []
    real_scorer = scoring_module.GBMScorer

    def _spy(*args: Any, **kwargs: Any) -> Any:
        captured.append(kwargs.get("scale_pos_weight"))
        return real_scorer(*args, **kwargs)

    monkeypatch.setattr(scoring_module, "GBMScorer", _spy)
    matrix, y, dates = _drifting_search_fixture()

    _search_gbm_params(
        matrix,
        y,
        dates,
        feature_names=_SEARCH_FEATURES,
        random_state=42,
        monotone_constraints=_SEARCH_CONSTRAINTS,
        grid=_grid(_FLEXIBLE_GRID),
        n_splits=4,
        n_iter=1,
        max_estimators=_SEARCH_MAX_ESTIMATORS,
        early_stopping_rounds=_SEARCH_ES_ROUNDS,
        class_weight=ClassWeight.NONE,
    )

    assert captured == [None, None, None]


def test_search_gbm_params_when_validation_holds_code_absent_from_inner_train_then_mapped_to_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: категорійна колонка, у якій кожен часовий блок має власний код (3,4,5,6,7). Глобальний
    # словник підібраний на всьому development, тому без fold-local зведення валідація кожного
    # inner-фолду отримала б код, якого на момент навчання цього фолду ще не існувало.
    names = ("series_length", "cpv2_code")
    rng = np.random.default_rng(11)
    n = 200
    y = np.array([i % 2 for i in range(n)], dtype=np.int8)
    series = 2.0 + 6.0 * y + rng.normal(0.0, 1.0, n)
    codes = np.array([3.0 + (i // 40) for i in range(n)], dtype=np.float64)
    matrix = np.column_stack([series, codes])
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(n)]
    seen: list[tuple[set[float], set[float]]] = []
    real_scorer = scoring_module.GBMScorer

    class _Spy(real_scorer):  # type: ignore[valid-type, misc] # spy лише фіксує подані матриці
        def fit(self, X, y=None, **kwargs):  # noqa: ANN001, ANN003, ANN201, N803
            seen.append((set(X[:, 1].tolist()), set(kwargs["eval_X"][:, 1].tolist())))
            return super().fit(X, y, **kwargs)

    monkeypatch.setattr(scoring_module, "GBMScorer", _Spy)

    record = _search_gbm_params(
        matrix,
        y,
        dates,
        feature_names=names,
        random_state=42,
        monotone_constraints=(0, 0),
        grid=_grid(_FLEXIBLE_GRID),
        n_splits=5,
        n_iter=1,
        max_estimators=_SEARCH_MAX_ESTIMATORS,
        early_stopping_rounds=_SEARCH_ES_ROUNDS,
        feature_set_version=FeatureSetVersion.V2,
        categorical_features=("cpv2_code",),
    )

    assert record["categorical_features"] == ["cpv2_code"]
    assert len(seen) == 4
    # Кожен фолд: у валідації лишаються тільки коди його власного train плюс UNKNOWN=0
    assert all(validation <= train | {0.0} for train, validation in seen)
    assert any(0.0 in validation for _, validation in seen)
