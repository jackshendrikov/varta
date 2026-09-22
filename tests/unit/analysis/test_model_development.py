import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.features import (
    FEATURES,
    FeatureDtype,
    FeatureGroup,
    FeatureSetVersion,
    LabelProvenance,
    feature_space,
)
from varta.domain.scoring.gbm import ClassWeight
from varta.services.analysis.model_development import (
    MODEL_DEVELOPMENT_REGISTRY_PATH,
    CandidateFamily,
    CandidateSpec,
    FeatureScope,
    MonotoneMode,
    ScopeSelection,
    ScopeStep,
    _delta_auc_ci,
    _gbm_matrices,
    _go_no_go,
    _scope_selection,
    _search_logistic_c,
    candidate_feature_names,
    load_candidate_registry,
    render_model_ablation_markdown,
    render_model_development_trials_json,
    run_model_development,
)
from varta.services.analysis.scoring import (
    PRACTICAL_DEV_DELTA_AUC,
    TuningGrid,
    fit_logistic_preprocessor,
    load_scoring_weights,
)

_V3 = FeatureSetVersion.V3
_V3_NAMES = feature_space(LabelProvenance.EXTERNAL, version=_V3, registry=FEATURES)
_WEIGHTS_PATH = Path(__file__).resolve().parents[3] / "config" / "scoring_weights_v2.csv"
_SEED = 42


# ── синтетична development-матриця ──────────────────────────────────────────


def _schema() -> dict[str, pl.DataType | type[pl.DataType]]:
    dtypes: dict[str, pl.DataType | type[pl.DataType]] = {
        "tender_id": pl.String,
        "regime_date": pl.Date,
        "buyer_id": pl.String,
    }
    for name in _V3_NAMES:
        spec = FEATURES[name]
        if spec.dtype is FeatureDtype.CATEGORICAL:
            dtypes[name] = pl.Int32
        elif spec.dtype is FeatureDtype.BINARY:
            dtypes[name] = pl.Int8
        elif spec.dtype is FeatureDtype.COUNT:
            dtypes[name] = pl.Int64
        else:
            dtypes[name] = pl.Float64
    return dtypes


def _feature_values(label: int, rng: np.random.Generator, *, informative: bool) -> dict[str, Any]:
    """Ознаки одного рядка: сигнал живе лише в log_amount, решта - шум, не пов'язаний із міткою.

    informative=False лишає всі ознаки, крім сигнальної, сталими: колонка без жодної варіації не
    може нести інформації, тому приріст над опорним кандидатом на ній був би артефактом протоколу.
    """
    values: dict[str, Any] = {}
    for name in _V3_NAMES:
        spec = FEATURES[name]
        if spec.dtype is FeatureDtype.CATEGORICAL:
            values[name] = 3 + int(rng.integers(0, 4)) if informative else 3
        elif spec.dtype is FeatureDtype.BINARY:
            values[name] = int(rng.integers(0, 2)) if informative else 1
        elif spec.dtype is FeatureDtype.COUNT:
            values[name] = int(rng.integers(0, 12)) if informative else 4
        else:
            values[name] = float(rng.normal(0.0, 1.0)) if informative else 0.5
    values["log_amount"] = float(rng.normal(0.0, 1.0)) + 2.5 * label
    return values


def _population_and_labels(*, informative: bool = True) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Сукупність 2023-2025 з обома класами в кожному вікні протоколу й мітками, зрілими через 30 днів."""
    rng = np.random.default_rng(_SEED)
    windows = ((date(2023, 1, 10), 120), (date(2024, 1, 10), 60), (date(2024, 7, 10), 60), (date(2025, 1, 10), 20))
    population_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    counter = 0
    for start, count in windows:
        for index in range(count):
            label = index % 2
            regime_date = start + timedelta(days=index)
            tender_id = f"t{counter:04d}"
            counter += 1
            population_rows.append(
                {
                    "tender_id": tender_id,
                    "regime_date": regime_date,
                    "buyer_id": f"b{index % 6}",
                    **_feature_values(label, rng, informative=informative),
                }
            )
            available = datetime(regime_date.year, regime_date.month, regime_date.day, tzinfo=UTC) + timedelta(days=30)
            label_rows.append({"tender_id": tender_id, "primary_label": label, "label_available_at": available})
    labels_schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "tender_id": pl.String,
        "primary_label": pl.Int8,
        "label_available_at": pl.Datetime("us", "UTC"),
    }
    return pl.DataFrame(population_rows, schema=_schema()), pl.DataFrame(label_rows, schema=labels_schema)


_TEST_REGISTRY: dict[str, Any] = {
    "version": "test",
    "reference_candidate": "context_only",
    "importance_candidate": "package_ab",
    "practical_delta_auc": PRACTICAL_DEV_DELTA_AUC,
    "excluded_cohorts": ["reused_2025"],
    "logistic_c_grid": [0.1, 1.0],
    "extra_pairs": [["package_ab", "context_only"]],
    "candidates": [
        {
            "name": "random",
            "family": "random",
            "feature_scope": "none",
            "variant": "native",
            "monotone": "none",
            "class_weight": "none",
            "categorical": False,
            "requires_version": "v2",
            "note": "Негативний контроль.",
        },
        {
            "name": "context_only",
            "family": "gbm",
            "feature_scope": "context",
            "variant": "native",
            "monotone": "none",
            "class_weight": "balanced",
            "categorical": True,
            "requires_version": "v2",
            "note": "Опорний кандидат.",
        },
        {
            "name": "package_ab",
            "family": "gbm",
            "feature_scope": "v3",
            "variant": "native",
            "monotone": "reference",
            "class_weight": "balanced",
            "categorical": True,
            "requires_version": "v3",
            "note": "Повний набір.",
        },
        {
            "name": "missingness_only",
            "family": "gbm_missingness",
            "feature_scope": "v3_without_context_not_enriched",
            "variant": "native",
            "monotone": "none",
            "class_weight": "balanced",
            "categorical": False,
            "requires_version": "v2",
            "note": "Лише матриця заповненості.",
        },
        {
            "name": "weighted_index_native",
            "family": "weighted_index",
            "feature_scope": "v1",
            "variant": "native",
            "monotone": "reference",
            "class_weight": "none",
            "categorical": False,
            "requires_version": "v2",
            "note": "Експертний індекс.",
        },
        {
            "name": "package_c",
            "family": "gbm",
            "feature_scope": "v3",
            "variant": "native",
            "monotone": "none",
            "class_weight": "balanced",
            "categorical": True,
            "requires_version": "v3",
            "implemented": False,
            "note": "Ознаки пакета C не реалізовані.",
        },
    ],
}


_LADDER: tuple[str, str, str] = ("additive_context", "additive_v2", "additive_v3")


def _additive_row(name: str, scope: str, *, family: str = "logistic") -> dict[str, Any]:
    """Щабель драбини для тестового реєстру: той самий клас моделі на різних наборах ознак."""
    return {
        "name": name,
        "family": family,
        "feature_scope": scope,
        "variant": "common",
        "monotone": "none",
        "class_weight": "balanced",
        "categorical": False,
        "requires_version": "v2",
        "note": "Щабель драбини scope.",
    }


def _write_registry(path: Path, **overrides: Any) -> Path:
    payload = {**_TEST_REGISTRY, **overrides}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _grid() -> TuningGrid:
    """Одна конфігурація: тест перевіряє протокол порівняння, а не якість підбору."""
    return TuningGrid(
        version="fixture", params={"learning_rate": (0.1,), "num_leaves": (4,), "min_child_samples": (5,)}, source="f"
    )


def _run(tmp_path: Path, *, informative: bool = True) -> Any:
    population, labels = _population_and_labels(informative=informative)
    _, signed_weights = load_scoring_weights(_WEIGHTS_PATH)
    return run_model_development(
        population,
        labels,
        registry=load_candidate_registry(_write_registry(tmp_path / "registry.json")),
        feature_names=_V3_NAMES,
        signed_weights=signed_weights,
        grid=_grid(),
        random_state=_SEED,
        bootstrap_repeats=40,
        tuning_n_iter=1,
        feature_set_version=_V3,
    )


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return _run(tmp_path_factory.mktemp("development"))


# ── реєстр кандидатів ───────────────────────────────────────────────────────


def test_load_candidate_registry_when_shipped_config_read_then_reference_and_threshold_match_code() -> None:
    # Arrange: робочий поріг має одне джерело - константу протоколу; довідник лише повторює її
    registry = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)

    assert registry.reference_candidate == "context_only"
    assert registry.practical_delta_auc == PRACTICAL_DEV_DELTA_AUC
    assert {spec.name for spec in registry.candidates} >= {"random", "threshold_only", "context_only", "current12"}


def test_load_candidate_registry_when_shipped_config_read_then_every_family_and_scope_known() -> None:
    registry = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)

    assert {spec.family for spec in registry.candidates} <= set(CandidateFamily)
    assert {spec.scope for spec in registry.candidates} <= set(FeatureScope)
    assert {spec.monotone for spec in registry.candidates} <= set(MonotoneMode)


def test_load_candidate_registry_when_threshold_differs_from_code_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: два джерела робочого порога розійшлися б при першій же зміні константи
    path = _write_registry(tmp_path / "r.json", practical_delta_auc=0.05)

    with pytest.raises(ScoringError, match="0.02"):
        load_candidate_registry(path)


def test_load_candidate_registry_when_candidate_name_repeats_then_scoring_error(tmp_path: Path) -> None:
    duplicated = [*_TEST_REGISTRY["candidates"], _TEST_REGISTRY["candidates"][0]]
    path = _write_registry(tmp_path / "r.json", candidates=duplicated)

    with pytest.raises(ScoringError, match="random"):
        load_candidate_registry(path)


def test_load_candidate_registry_when_reference_absent_from_candidates_then_scoring_error(tmp_path: Path) -> None:
    path = _write_registry(tmp_path / "r.json", reference_candidate="no_such_candidate")

    with pytest.raises(ScoringError, match="no_such_candidate"):
        load_candidate_registry(path)


def test_load_candidate_registry_when_shipped_config_read_then_scope_ladder_is_logistic_and_ordered() -> None:
    # Arrange: драбина порівнює той самий клас моделі на вкладених наборах ознак, тому сімейство одне
    registry = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)
    by_name = {spec.name: spec for spec in registry.candidates}

    assert registry.scope_ladder == _LADDER
    assert {by_name[name].family for name in registry.scope_ladder} == {CandidateFamily.LOGISTIC}
    assert [by_name[name].scope for name in registry.scope_ladder] == [
        FeatureScope.CONTEXT,
        FeatureScope.V2,
        FeatureScope.V3,
    ]
    assert "learned_additive_index" not in by_name


def test_load_candidate_registry_when_shipped_config_read_then_every_ladder_pair_is_saved() -> None:
    # Arrange: рішення драбини читає різниці з ДІ, тому кожна пара щаблів має бути виміряна явно
    registry = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)

    assert set(registry.extra_pairs) == {
        ("package_ab", "package_a"),
        ("additive_v2", "additive_context"),
        ("additive_v3", "additive_v2"),
        ("additive_v3", "additive_context"),
    }


def test_load_candidate_registry_when_ladder_names_unknown_candidate_then_scoring_error(tmp_path: Path) -> None:
    path = _write_registry(tmp_path / "r.json", scope_ladder=["no_such_candidate"])

    with pytest.raises(ScoringError, match="no_such_candidate"):
        load_candidate_registry(path)


def test_load_candidate_registry_when_ladder_rung_is_not_logistic_then_scoring_error(tmp_path: Path) -> None:
    # Arrange: щабель із сімейством gbm змішав би різницю наборів ознак із різницею класів моделей
    path = _write_registry(tmp_path / "r.json", scope_ladder=["context_only", "package_ab"])

    with pytest.raises(ScoringError, match="context_only"):
        load_candidate_registry(path)


def test_load_candidate_registry_when_ladder_pair_absent_from_extra_pairs_then_scoring_error(tmp_path: Path) -> None:
    candidates = [
        *_TEST_REGISTRY["candidates"],
        _additive_row("additive_context", "context"),
        _additive_row("additive_v2", "v2"),
    ]
    path = _write_registry(tmp_path / "r.json", candidates=candidates, scope_ladder=["additive_context", "additive_v2"])

    with pytest.raises(ScoringError, match="additive_v2"):
        load_candidate_registry(path)


def test_load_candidate_registry_when_ladder_pairs_declared_then_registry_keeps_order(tmp_path: Path) -> None:
    candidates = [
        *_TEST_REGISTRY["candidates"],
        _additive_row("additive_context", "context"),
        _additive_row("additive_v2", "v2"),
    ]
    path = _write_registry(
        tmp_path / "r.json",
        candidates=candidates,
        scope_ladder=["additive_context", "additive_v2"],
        extra_pairs=[["package_ab", "context_only"], ["additive_v2", "additive_context"]],
    )

    registry = load_candidate_registry(path)

    assert registry.scope_ladder == ("additive_context", "additive_v2")


def test_candidate_features_when_ladder_read_then_context_nested_in_v2_nested_in_v3() -> None:
    # Arrange: щаблі мають бути вкладеними, інакше різниця між ними не є різницею обсягу набору
    registry = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)
    by_name = {spec.name: spec for spec in registry.candidates}

    context = set(candidate_feature_names(by_name["additive_context"], _V3_NAMES))
    v2 = set(candidate_feature_names(by_name["additive_v2"], _V3_NAMES))
    v3 = set(candidate_feature_names(by_name["additive_v3"], _V3_NAMES))

    assert context < v2 < v3
    assert len(v3 - v2) == 16
    assert {FEATURES[name].group for name in v3 - v2} == {FeatureGroup.PAIR_HISTORY}


def test_candidate_features_when_scope_drops_dead_date_then_contract_signed_features_absent() -> None:
    registry = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)
    spec = next(item for item in registry.candidates if item.name == "drop_dead_date")

    names = candidate_feature_names(spec, _V3_NAMES)

    assert "days_to_award" not in names
    assert "supplier_age_days" not in names
    assert len(names) == len(_V3_NAMES) - 2


def test_candidate_features_when_scope_drops_concentration_then_hhi_and_shares_absent() -> None:
    registry = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)
    spec = next(item for item in registry.candidates if item.name == "no_concentration")

    names = candidate_feature_names(spec, _V3_NAMES)

    assert not {"buyer_hhi_window", "top_supplier_share_window", "top_supplier_share_cpv5_window"} & set(names)
    assert "log_amount" in names


def test_candidate_features_when_scope_is_context_then_only_context_block_returned() -> None:
    registry = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)
    spec = next(item for item in registry.candidates if item.name == "context_only")

    names = candidate_feature_names(spec, _V3_NAMES)

    assert set(names) == {name for name in _V3_NAMES if FEATURES[name].group.value == "context"}


def test_candidate_features_when_scope_is_context_audit_history_then_union_of_two_blocks() -> None:
    # Arrange: блок історії моніторингу лежить поза простором ind_tender, тому подається окремо
    audit = tuple(name for name, spec in FEATURES.items() if spec.group is FeatureGroup.AUDIT_HISTORY)
    available = (*_V3_NAMES, *audit)
    spec = CandidateSpec(
        name="additive_context_audit_history",
        family=CandidateFamily.LOGISTIC,
        scope=FeatureScope.CONTEXT_AUDIT_HISTORY,
        variant="common",
        monotone=MonotoneMode.NONE,
        class_weight=ClassWeight.BALANCED,
        categorical=False,
        requires_version=_V3,
        monotone_features=(),
        implemented=True,
        note="",
    )

    # Act
    names = candidate_feature_names(spec, available)

    # Assert
    context = {name for name in _V3_NAMES if FEATURES[name].group is FeatureGroup.CONTEXT}
    assert set(names) == context | set(audit)
    assert len(audit) == 7


def test_candidate_features_when_scope_is_context_then_audit_block_not_added() -> None:
    # Arrange: наявний заморожений кандидат не повинен змінити складу від появи нового блоку в реєстрі
    audit = tuple(name for name, spec in FEATURES.items() if spec.group is FeatureGroup.AUDIT_HISTORY)
    registry = load_candidate_registry(MODEL_DEVELOPMENT_REGISTRY_PATH)
    spec = next(item for item in registry.candidates if item.name == "additive_context")

    # Act
    names = candidate_feature_names(spec, (*_V3_NAMES, *audit))

    # Assert
    assert set(names) == {name for name in _V3_NAMES if FEATURES[name].group is FeatureGroup.CONTEXT}


# ── парна різниця AUC з довірчим інтервалом ─────────────────────────────────


def test_delta_auc_ci_when_one_ranking_is_perfect_and_other_reversed_then_delta_is_exactly_one() -> None:
    # Arrange: 2 негативні, 2 позитивні. Ідеальне впорядкування дає AUC = 1,0, дзеркальне - 0,0,
    # тому різниця дорівнює 1,0 на кожному двокласовому ресемплі, а інтервал вироджується в точку.
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    perfect = np.array([1.0, 2.0, 3.0, 4.0])
    reversed_scores = np.array([4.0, 3.0, 2.0, 1.0])

    interval = _delta_auc_ci(y, perfect, reversed_scores, random_state=_SEED, repeats=50)

    assert interval is not None
    assert (interval["low"], interval["high"]) == (1.0, 1.0)
    assert interval["n_bootstrap"] > 0


def test_delta_auc_ci_when_scores_identical_then_interval_is_zero() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([1.0, 4.0, 2.0, 3.0])

    interval = _delta_auc_ci(y, scores, scores, random_state=_SEED, repeats=50)

    assert interval is not None
    assert (interval["low"], interval["high"]) == (0.0, 0.0)


def test_delta_auc_ci_when_known_half_point_gap_then_interval_brackets_it() -> None:
    # Arrange: бали a дають AUC 0,5 (пари 2 з 4 правильні), бали b - 0,0; різниця рівно 0,5
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    scores_a = np.array([1.0, 4.0, 2.0, 3.0])
    scores_b = np.array([4.0, 3.0, 2.0, 1.0])

    interval = _delta_auc_ci(y, scores_a, scores_b, random_state=_SEED, repeats=200)

    assert interval is not None
    assert interval["low"] <= 0.5 <= interval["high"]


def test_delta_auc_ci_when_clusters_given_then_resample_unit_is_buyer() -> None:
    # Arrange: усі рядки належать одному замовнику, тому кластерний ресемпл повертає ту саму вибірку
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    perfect = np.array([1.0, 2.0, 3.0, 4.0])
    reversed_scores = np.array([4.0, 3.0, 2.0, 1.0])

    interval = _delta_auc_ci(
        y, perfect, reversed_scores, random_state=_SEED, repeats=30, buyer_ids=["b0", "b0", "b0", "b0"]
    )

    assert interval is not None
    assert interval["n_clusters"] == 1


def test_delta_auc_ci_when_labels_single_class_then_none() -> None:
    y = np.array([1, 1, 1], dtype=np.int8)

    assert (
        _delta_auc_ci(y, np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0]), random_state=_SEED, repeats=10) is None
    )


# ── правило go/no-go ────────────────────────────────────────────────────────


def test_go_no_go_when_candidate_clears_threshold_on_both_folds_then_decision_is_go() -> None:
    deltas = {"dev_2024h1": {"package_ab": 0.03, "random": -0.1}, "dev_2024h2": {"package_ab": 0.025, "random": -0.2}}

    decision = _go_no_go(deltas, reference="context_only", practical_delta_auc=PRACTICAL_DEV_DELTA_AUC)

    assert decision.decision == "go"
    assert decision.qualifying == ("package_ab",)


def test_go_no_go_when_candidate_clears_threshold_on_one_fold_only_then_decision_is_no_go() -> None:
    # Arrange: виграш лише на одному з двох фолдів - нестійкий, і правило його не приймає
    deltas = {"dev_2024h1": {"package_ab": 0.08}, "dev_2024h2": {"package_ab": 0.004}}

    decision = _go_no_go(deltas, reference="context_only", practical_delta_auc=PRACTICAL_DEV_DELTA_AUC)

    assert decision.decision == "no_go"
    assert decision.qualifying == ()


def test_go_no_go_when_delta_is_undefined_on_a_fold_then_candidate_does_not_qualify() -> None:
    deltas = {"dev_2024h1": {"package_ab": 0.5}, "dev_2024h2": {"package_ab": None}}

    decision = _go_no_go(deltas, reference="context_only", practical_delta_auc=PRACTICAL_DEV_DELTA_AUC)

    assert decision.qualifying == ()
    assert decision.decision == "no_go"


# ── драбина feature scope ───────────────────────────────────────────────────


def _ladder_deltas(
    pairs: dict[tuple[str, str], tuple[float | None, float | None]],
) -> dict[str, dict[tuple[str, str], float | None]]:
    """Різниці двох хронологічних фолдів у форматі, який читає правило драбини."""
    return {
        "dev_2024h1": {pair: values[0] for pair, values in pairs.items()},
        "dev_2024h2": {pair: values[1] for pair, values in pairs.items()},
    }


def test_scope_selection_when_gain_below_threshold_on_one_fold_then_smaller_scope_kept() -> None:
    # Arrange: +0,0300 на першому фолді, +0,0190 на другому; правило вимагає 0,020 на обох
    deltas = _ladder_deltas({("additive_v2", "additive_context"): (0.03, 0.019)})

    selection = _scope_selection(
        deltas, ladder=("additive_context", "additive_v2"), practical_delta_auc=PRACTICAL_DEV_DELTA_AUC
    )

    assert selection is not None
    assert selection.selected == "additive_context"
    assert [step.accepted for step in selection.steps] == [False]


def test_scope_selection_when_gain_equals_threshold_on_both_folds_then_larger_scope_accepted() -> None:
    # Arrange: рівно 0,0200 на обох фолдах - межа правила включна
    deltas = _ladder_deltas({("additive_v2", "additive_context"): (0.02, 0.02)})

    selection = _scope_selection(
        deltas, ladder=("additive_context", "additive_v2"), practical_delta_auc=PRACTICAL_DEV_DELTA_AUC
    )

    assert selection is not None
    assert selection.selected == "additive_v2"
    assert [step.accepted for step in selection.steps] == [True]


def test_scope_selection_when_middle_rung_rejected_then_top_is_compared_with_current_choice() -> None:
    # Arrange: v2 не дає приросту над контекстом, тому наступний щабель міряється проти контексту, а
    # не проти відхиленого v2: різниця з v2 (+0,0010) тут у рішення не входить
    deltas = _ladder_deltas(
        {
            ("additive_v2", "additive_context"): (0.01, 0.05),
            ("additive_v3", "additive_context"): (0.04, 0.03),
            ("additive_v3", "additive_v2"): (0.001, 0.001),
        }
    )

    selection = _scope_selection(deltas, ladder=_LADDER, practical_delta_auc=PRACTICAL_DEV_DELTA_AUC)

    assert selection is not None
    assert selection.selected == "additive_v3"
    assert [(step.candidate, step.incumbent, step.accepted) for step in selection.steps] == [
        ("additive_v2", "additive_context", False),
        ("additive_v3", "additive_context", True),
    ]


def test_scope_selection_when_both_rungs_clear_threshold_then_ladder_climbs_step_by_step() -> None:
    deltas = _ladder_deltas(
        {
            ("additive_v2", "additive_context"): (0.05, 0.04),
            ("additive_v3", "additive_v2"): (0.03, 0.06),
            ("additive_v3", "additive_context"): (0.08, 0.1),
        }
    )

    selection = _scope_selection(deltas, ladder=_LADDER, practical_delta_auc=PRACTICAL_DEV_DELTA_AUC)

    assert selection is not None
    assert selection.selected == "additive_v3"
    assert [step.incumbent for step in selection.steps] == ["additive_context", "additive_v2"]


def test_scope_selection_when_delta_undefined_on_a_fold_then_rung_is_rejected() -> None:
    # Arrange: невизначена різниця (однокласовий перетин) нулем не замінюється й прийняттям не є
    deltas = _ladder_deltas({("additive_v2", "additive_context"): (0.09, None)})

    selection = _scope_selection(
        deltas, ladder=("additive_context", "additive_v2"), practical_delta_auc=PRACTICAL_DEV_DELTA_AUC
    )

    assert selection is not None
    assert selection.selected == "additive_context"
    assert selection.steps[0].delta_auc_by_block["dev_2024h2"] is None


def test_scope_selection_when_no_chronological_block_given_then_nothing_is_accepted() -> None:
    # Arrange: порожній перелік фолдів не є виконаним правилом, інакше щабель приймався б без вимірювання
    selection = _scope_selection({}, ladder=_LADDER, practical_delta_auc=PRACTICAL_DEV_DELTA_AUC)

    assert selection is not None
    assert selection.selected == "additive_context"
    assert [step.accepted for step in selection.steps] == [False, False]


def test_scope_selection_when_ladder_is_empty_then_no_selection() -> None:
    assert _scope_selection(_ladder_deltas({}), ladder=(), practical_delta_auc=PRACTICAL_DEV_DELTA_AUC) is None


# ── fold-local невідомі коди ────────────────────────────────────────────────


def test_gbm_matrices_when_evaluation_code_absent_from_block_train_then_mapped_to_unknown() -> None:
    # Arrange: код 9 трапляється лише у вікні оцінювання; словник підібраний на всьому development,
    # тому без зведення до UNKNOWN модель отримала б значення, якого на момент навчання не існувало
    names = ("cpv2_code", "series_length")
    train = pl.DataFrame({"cpv2_code": pl.Series([3, 4], dtype=pl.Int32), "series_length": [1, 2]})
    evaluation = pl.DataFrame({"cpv2_code": pl.Series([4, 9], dtype=pl.Int32), "series_length": [3, 4]})

    train_matrix, evaluation_matrix = _gbm_matrices(train, evaluation, names, ("cpv2_code",))

    assert train_matrix[:, 0].tolist() == [3.0, 4.0]
    assert evaluation_matrix[:, 0].tolist() == [4.0, 0.0]


def test_logistic_preprocessor_when_category_unseen_then_unknown_one_hot_without_ordinal_code() -> None:
    # Arrange: код 9 з evaluation не входить до train-словника; число 9 не може потрапити в модель
    # як величина, бо коди категорій номінальні й відстань 9-3 не має предметного змісту.
    names = ("cpv2_code", "series_length")
    train = pl.DataFrame({"cpv2_code": [3, 4], "series_length": [1, 2]})
    evaluation = pl.DataFrame({"cpv2_code": [4, 9], "series_length": [3, 4]})
    preprocessor = fit_logistic_preprocessor(train, names, block_id="test")

    matrix = preprocessor.transform(evaluation)
    columns = {name: matrix[:, index] for index, name in enumerate(preprocessor.output_feature_names)}

    assert "cpv2_code" not in columns
    assert columns["cpv2_code==4"].tolist() == [1.0, 0.0]
    assert columns["cpv2_code==0"].tolist() == [0.0, 1.0]


def test_search_logistic_c_when_inner_forward_then_preprocessor_never_sees_later_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: перехоплюємо дати, на яких фітується preprocessing. Старий код фітував scaler один
    # раз на всьому outer-train і тим самим бачив майбутню inner-validation частину.
    dates = [date(2023, month, 1) for month in range(1, 13)]
    frame = pl.DataFrame(
        {
            "tender_id": [f"t-{index:02d}" for index in range(len(dates))],
            "regime_date": dates,
            "label": [index % 2 for index in range(len(dates))],
            "label_available_at": [datetime.combine(day, datetime.min.time(), tzinfo=UTC) for day in dates],
            "series_length": list(range(len(dates))),
        }
    )
    seen_max_dates: list[date] = []

    def recording_fit(train: pl.DataFrame, feature_names: Any, *, block_id: str) -> Any:
        maximum = train.get_column("regime_date").max()
        assert isinstance(maximum, date)
        seen_max_dates.append(maximum)
        return fit_logistic_preprocessor(train, feature_names, block_id=block_id)

    monkeypatch.setattr("varta.services.analysis.model_development.fit_logistic_preprocessor", recording_fit)

    result = _search_logistic_c(frame, feature_names=("series_length",), c_grid=(0.1,), balanced=True, n_splits=3)

    assert result["n_folds_scored"] > 0
    assert result["preprocessing"]["fit_scope"] == "inner_train"
    assert result["preprocessing"]["categorical"] == "one_hot_train_vocabulary_unseen_to_unknown"
    assert seen_max_dates
    assert all(day < max(dates) for day in seen_max_dates)


# ── прогін порівняння кандидатів ────────────────────────────────────────────


def test_run_model_development_when_manifest_built_then_reused_test_absent_from_blocks(report: Any) -> None:
    # Arrange: 2025 рік не бере участі ні у виборі конфігурації, ні в порівнянні кандидатів (§14.3)
    assert [fold.fold_id for fold in report.manifest] == ["dev_2024h1", "dev_2024h2"]
    assert [block.block_id for block in report.blocks] == ["dev_2024h1", "dev_2024h2", "dev_buyer_disjoint"]
    assert report.excluded_cohorts == ("reused_2025",)


def test_run_model_development_when_blocks_evaluated_then_no_row_of_2025_is_scored(report: Any) -> None:
    scored = report.predictions.get_column("tender_id").unique().to_list()
    population, _ = _population_and_labels()
    year_2025 = set(population.filter(pl.col("regime_date") >= date(2025, 1, 1)).get_column("tender_id").to_list())

    assert year_2025
    assert not year_2025 & set(scored)


def test_run_model_development_when_chronological_block_then_train_dates_precede_evaluation(report: Any) -> None:
    chronological = [block for block in report.blocks if block.block_kind == "chronological_fold"]

    assert chronological
    assert all(block.train_max_date < block.evaluation_min_date for block in chronological)


def test_run_model_development_when_extra_features_have_no_variation_then_no_gain_over_reference(
    tmp_path: Path,
) -> None:
    # Arrange: сигнал лишається тільки в контекстній ознаці опорного кандидата, решта простору -
    # сталі колонки. Кандидат на повному наборі не може виграти на тому, що не змінюється, тому
    # правило зупинки має дати чесний негативний результат, а не розширення підбору
    flat = _run(tmp_path, informative=False)

    deltas = [
        delta.delta_auc
        for block in flat.blocks
        for delta in block.paired_deltas
        if delta.candidate == "package_ab" and delta.reference == "context_only"
    ]
    assert deltas == [0.0, 0.0, 0.0]
    assert flat.go_no_go.decision == "no_go"
    assert flat.go_no_go.qualifying == ()


def test_run_model_development_when_missingness_candidate_then_same_labeled_rows_as_reference(report: Any) -> None:
    block = report.blocks[0]

    missingness = block.candidates["missingness_only"]
    reference = block.candidates["context_only"]

    assert missingness.metrics.n_labeled == reference.metrics.n_labeled
    assert missingness.metrics.n_positive == reference.metrics.n_positive


def test_run_model_development_when_missingness_candidate_then_enrichment_flag_not_supplied(report: Any) -> None:
    # Arrange: context_not_enriched сам є маркером збагачення, тому в матрицю заповненості не подається
    block = report.blocks[0]

    names = block.candidates["missingness_only"].feature_names

    assert "context_not_enriched" not in names
    assert "log_amount" in names


def test_run_model_development_when_categorical_candidate_then_declared_columns_saved_in_report(report: Any) -> None:
    block = report.blocks[0]

    categorical = block.candidates["package_ab"].categorical_features

    assert "cpv2_code" in categorical
    assert set(categorical) <= {name for name in _V3_NAMES if FEATURES[name].dtype is FeatureDtype.CATEGORICAL}


def test_run_model_development_when_candidate_not_implemented_then_reported_without_metrics(report: Any) -> None:
    skipped = {item.name: item for item in report.skipped}

    assert "package_c" in skipped
    assert skipped["package_c"].reason
    assert all(item.name not in report.blocks[0].candidates for item in report.skipped)


def test_run_model_development_when_labeled_block_smaller_than_k_then_that_k_is_absent(report: Any) -> None:
    # Arrange: вікно оцінювання фолду має 60 рядків, тому P@100 і P@500 не визначені
    metrics = report.blocks[0].candidates["context_only"].metrics

    assert metrics.n_labeled < 100
    assert metrics.precision_at_k == {}


def test_run_model_development_when_deltas_computed_then_reference_is_not_compared_with_itself(report: Any) -> None:
    block = report.blocks[0]

    compared = {delta.candidate for delta in block.paired_deltas if delta.reference == "context_only"}

    assert "context_only" not in compared
    assert {"package_ab", "random", "missingness_only", "weighted_index_native"} <= compared


def test_run_model_development_when_delta_reported_then_row_and_cluster_intervals_present(report: Any) -> None:
    delta = next(item for item in report.blocks[0].paired_deltas if item.candidate == "package_ab")

    assert delta.delta_auc_ci is not None
    assert delta.delta_auc_ci_by_buyer is not None
    assert delta.delta_auc_ci_by_buyer["n_clusters"] >= 2


def test_run_model_development_when_group_importance_computed_then_packages_named(report: Any) -> None:
    groups = {item.group for item in report.blocks[0].group_importance}

    assert {"package_a", "package_b"} <= groups


def test_run_model_development_when_trials_recorded_then_every_configuration_present(report: Any) -> None:
    payload = json.loads(render_model_development_trials_json(report))

    trials = payload["blocks"]["dev_2024h1"]["package_ab"]["trials"]
    assert len(trials) == 1
    assert payload["registry_fingerprint"] == report.registry_fingerprint


def test_run_model_development_when_run_twice_then_metrics_are_identical(tmp_path: Path) -> None:
    first = _run(tmp_path)
    second = _run(tmp_path)

    assert json.dumps(first.as_metrics(), sort_keys=True) == json.dumps(second.as_metrics(), sort_keys=True)


def test_run_model_development_when_predictions_written_then_columns_match_contract(report: Any) -> None:
    frame = report.predictions

    assert frame.columns == ["tender_id", "block", "candidate", "score", "label"]
    assert frame.height == sum(block.n_labeled_intersection * len(block.candidates) for block in report.blocks)


def test_run_model_development_when_stability_reported_then_auc_per_dev_fold_listed(report: Any) -> None:
    stability = report.as_metrics()["stability"]["package_ab"]

    assert set(stability["auc_roc_by_block"]) == {"dev_2024h1", "dev_2024h2"}


def test_render_model_ablation_markdown_when_candidate_not_evaluated_then_reason_without_numbers(report: Any) -> None:
    text = render_model_ablation_markdown(report)

    row = next(line for line in text.splitlines() if "`package_c`" in line and "не оцінювалось" in line)
    assert "0,0" not in row
    assert "0.0" not in row


def test_render_model_ablation_markdown_when_rendered_twice_then_text_identical(report: Any) -> None:
    assert render_model_ablation_markdown(report) == render_model_ablation_markdown(report)


def _selection_fixture() -> ScopeSelection:
    """Готове рішення драбини: середній щабель відхилено, верхній прийнято проти контексту."""
    return ScopeSelection(
        selected="additive_v3",
        ladder=_LADDER,
        practical_delta_auc=PRACTICAL_DEV_DELTA_AUC,
        blocks=("dev_2024h1", "dev_2024h2"),
        steps=(
            ScopeStep(
                candidate="additive_v2",
                incumbent="additive_context",
                delta_auc_by_block={"dev_2024h1": 0.01, "dev_2024h2": 0.05},
                accepted=False,
            ),
            ScopeStep(
                candidate="additive_v3",
                incumbent="additive_context",
                delta_auc_by_block={"dev_2024h1": 0.04, "dev_2024h2": 0.03},
                accepted=True,
            ),
        ),
        rule="ΔAUC ≥ 0.020 над поточним щаблем на кожному з фолдів dev_2024h1, dev_2024h2",
    )


def test_run_model_development_when_registry_has_no_ladder_then_scope_selection_absent(report: Any) -> None:
    assert report.scope_selection is None
    assert report.as_metrics()["scope_selection"] is None


def test_run_model_development_when_scope_selected_then_metrics_carry_rule_and_steps(report: Any) -> None:
    metrics = replace(report, scope_selection=_selection_fixture()).as_metrics()

    payload = metrics["scope_selection"]
    assert payload["selected"] == "additive_v3"
    assert payload["practical_delta_auc"] == PRACTICAL_DEV_DELTA_AUC
    assert [step["accepted"] for step in payload["steps"]] == [False, True]
    assert payload["steps"][1]["incumbent"] == "additive_context"
    assert payload["blocks"] == ["dev_2024h1", "dev_2024h2"]


def test_render_model_ablation_markdown_when_scope_selected_then_ladder_steps_listed(report: Any) -> None:
    text = render_model_ablation_markdown(replace(report, scope_selection=_selection_fixture()))

    assert "## Вибір feature scope" in text
    rejected = next(line for line in text.splitlines() if "`additive_v2`" in line and "відхилено" in line)
    accepted = next(line for line in text.splitlines() if "`additive_v3`" in line and "прийнято" in line)
    assert "dev_2024h1: +0.0100" in rejected
    assert "`additive_context`" in accepted
    assert "+0.0400" in accepted
