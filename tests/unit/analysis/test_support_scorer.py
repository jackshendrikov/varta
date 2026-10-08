import json
import math
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, FeatureDtype
from varta.domain.scoring.support import ModelSupport, score_unavailable_reason
from varta.domain.scoring.support_artifact import serialize_support_artifact
from varta.services.analysis.audit_history_features import build_audit_history_features
from varta.services.analysis.model_development.support import (
    SUPPORT_CANDIDATES_PATH,
    PopulationSource,
    SupportCandidateConfig,
    file_sha256,
    in_support_expr,
    load_support_candidates,
    required_feature_columns,
)
from varta.services.analysis.scoring import _planned_folds, training_labels_for_fold
from varta.services.analysis.support_scorer import (
    SupportScorerPaths,
    SupportScorerReport,
    SupportScoringReport,
    freeze_is_current,
    load_support_bootstrap,
    persist_support_artifact,
    persist_support_bootstrap,
    score_support_population,
    support_preprocessor_from_artifact,
    support_scorer_paths,
    unavailable_reason_expr,
)
from varta.services.analysis.support_scorer._freeze import fit_support_scorer

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SEED = 7
_SELECTED = "c2_no_enrichment_context"
_KNEE, _BOUND = 3.0, 5.0
_DIGESTS = {
    "silver": "1" * 64,
    "indicators": "2" * 64,
    "labels": "3" * 64,
    "audit_history_details": "4" * 64,
    "audit_violation_mapping": "5" * 64,
    "candidates_config": "6" * 64,
    "category_vocabulary": "7" * 64,
    "reference_category_vocabulary": "7" * 64,
}
_LABEL_SCHEMA: dict[str, Any] = {
    "tender_id": pl.String,
    "primary_label": pl.Int8,
    "label_available_at": pl.Datetime("us", "UTC"),
}
_CONCLUSION_SCHEMA: dict[str, Any] = {
    "tender_id": pl.String,
    "buyer_id": pl.String,
    "published_date": pl.Date,
    "outcome": pl.Int8,
}


def _config() -> SupportCandidateConfig:
    return load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)


def _dtype(name: str) -> Any:
    spec = FEATURES[name]
    if spec.dtype is FeatureDtype.CATEGORICAL:
        return pl.Int32
    if spec.dtype is FeatureDtype.BINARY:
        return pl.Int8
    if spec.dtype is FeatureDtype.COUNT:
        return pl.Int64
    return pl.Float64


def _features(label: int, value_kop: int | None, rng: np.random.Generator, columns: tuple[str, ...]) -> dict[str, Any]:
    """Ознаки одного рядка: сигнал у частці найбільшого постачальника, решта - шум; частину значень пропущено."""
    values: dict[str, Any] = {}
    for name in columns:
        dtype = FEATURES[name].dtype
        if dtype is FeatureDtype.CATEGORICAL:
            values[name] = int(rng.integers(0, 7))
        elif dtype is FeatureDtype.BINARY:
            values[name] = int(rng.integers(0, 2))
        elif dtype is FeatureDtype.COUNT:
            values[name] = int(rng.integers(0, 9))
        else:
            values[name] = None if rng.random() < 0.1 else float(rng.normal(0.0, 1.0))
    values["top_supplier_share_window"] = float(rng.normal(0.4 + 0.3 * label, 0.2))
    return values


def _row(
    tender_id: str, day: date, value: int | None, rng: np.random.Generator, columns: tuple[str, ...], **extra: Any
) -> dict[str, Any]:
    base = {
        "tender_id": tender_id,
        "regime_date": day,
        "buyer_id": f"{int(rng.integers(0, 14)):08d}",
        "tender_value_kop": value,
        "currency": "UAH",
        "disclosure": "mandatory",
    }
    return {**base, **_features(int(rng.integers(0, 2)), value, rng, columns), **extra}


def _schema(columns: tuple[str, ...]) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "tender_id": pl.String,
        "regime_date": pl.Date,
        "buyer_id": pl.String,
        "tender_value_kop": pl.Int64,
        "currency": pl.String,
        "disclosure": pl.String,
    }
    schema.update({name: _dtype(name) for name in columns})
    return schema


def _training(columns: tuple[str, ...]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Мічені рядки вікна 2022-11..2024-11: частина добровільних, у валюті й на хвостах сум, мітки зрілі за 30 днів."""
    rng = np.random.default_rng(_SEED)
    rows: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    for index in range(700):
        day = date(2022, 11, 1) + timedelta(days=index)
        label = index % 2
        value = int(math.exp(rng.normal(11.3 + 0.8 * label, 0.6)) * 100)
        extra: dict[str, Any] = {}
        if index % 13 == 0:
            extra["disclosure"] = "voluntary"
        if index % 29 == 0:
            extra["currency"] = "USD"
        row = _row(f"t{index:04d}", day, value, rng, columns, **extra)
        row["top_supplier_share_window"] = float(rng.normal(0.4 + 0.3 * label, 0.2))
        rows.append(row)
        available = datetime(day.year, day.month, day.day, tzinfo=UTC) + timedelta(days=30)
        labels.append({"tender_id": f"t{index:04d}", "primary_label": label, "label_available_at": available})
    return pl.DataFrame(rows, schema=_schema(columns)), pl.DataFrame(labels, schema=_LABEL_SCHEMA)


def _conclusions() -> pl.DataFrame:
    rows = [
        {
            "tender_id": f"x{index}",
            "buyer_id": f"{index % 14:08d}",
            "published_date": date(2022, 12, 1) + timedelta(days=30 * index),
            "outcome": index % 2,
        }
        for index in range(24)
    ]
    return pl.DataFrame(rows, schema=_CONCLUSION_SCHEMA)


@pytest.fixture(scope="module")
def columns() -> tuple[str, ...]:
    return required_feature_columns(_config())


@pytest.fixture(scope="module")
def training(columns: tuple[str, ...]) -> tuple[pl.DataFrame, pl.DataFrame]:
    return _training(columns)


@pytest.fixture(scope="module")
def report(training: tuple[pl.DataFrame, pl.DataFrame]) -> SupportScorerReport:
    population, labels = training
    return fit_support_scorer(
        PopulationSource(population.lazy(), _conclusions()),
        labels,
        config=_config(),
        selected=_SELECTED,
        digests=_DIGESTS,
        development_metrics_sha256="8" * 64,
        fitted_at=datetime(2026, 10, 7, 12, 0, tzinfo=UTC),
        git_sha="a" * 40,
    )


# ── заморожування ───────────────────────────────────────────────────────────


def test_fit_when_selected_candidate_then_artifact_has_registered_identity_and_feature_set(report: SupportScorerReport):
    # Arrange
    config = _config()
    scorer = report.artifact.scorer

    # Act / Assert
    assert scorer.model_id == "additive_context_support_v2"
    assert scorer.feature_set_version == "v4"
    assert scorer.registry_fingerprint == config.fingerprint
    assert set(scorer.feature_names) == set(config.candidate(_SELECTED).feature_names)
    assert (scorer.train_start, scorer.train_end) == (date(2022, 10, 19), date(2024, 12, 31))
    assert set(scorer.output_feature_names) == set(scorer.coefficients)


def test_fit_when_support_computed_then_bounds_are_lower_quantiles_of_mature_mandatory_uah_rows(
    report: SupportScorerReport, training: tuple[pl.DataFrame, pl.DataFrame]
):
    # Arrange: незалежний підрахунок: зрілі на кінець вікна мітки, обов'язкове розкриття, гривня
    population, labels = training
    fold = next(item for item in _planned_folds() if item.fold_id == "reused_2025")
    mature = set(training_labels_for_fold(labels, fold))
    eligible = population.filter(
        pl.col("tender_id").is_in(list(mature)),
        pl.col("disclosure") == "mandatory",
        pl.col("currency") == "UAH",
        pl.col("regime_date").is_between(fold.train_start, fold.train_end),
    )
    values = eligible.get_column("tender_value_kop").to_numpy()

    # Act
    support = report.artifact.support

    # Assert
    assert support.min_value_kop == int(np.quantile(values, 0.01, method="lower"))
    assert support.max_value_kop == int(np.quantile(values, 0.99, method="lower"))
    assert support.min_value_kop in values.tolist()


def test_fit_when_trained_then_counts_equal_independent_filter_of_mature_in_support_rows(
    report: SupportScorerReport, training: tuple[pl.DataFrame, pl.DataFrame]
):
    # Arrange
    population, labels = training
    fold = next(item for item in _planned_folds() if item.fold_id == "reused_2025")
    mature = training_labels_for_fold(labels, fold)
    labeled = population.filter(pl.col("tender_id").is_in(list(mature)))
    inside = labeled.filter(in_support_expr(report.artifact.support))

    # Act / Assert
    assert report.n_labeled_rows == labeled.height
    assert report.n_train_rows == inside.height
    assert report.n_train_positive == sum(mature[tender] for tender in inside.get_column("tender_id").to_list())
    assert 0 < report.n_train_rows < report.n_labeled_rows


def test_fit_when_replayed_from_artifact_then_matrix_and_scores_identical(report: SupportScorerReport):
    # Arrange / Act / Assert
    assert report.converged
    assert report.replay_raw_max_abs_diff <= 1e-12
    assert report.replay_score_max_abs_diff <= 1e-12
    assert report.vocabulary_matches_reference


def test_fit_when_manifest_built_then_required_keys_present_and_money_in_integer_kopiyky(report: SupportScorerReport):
    # Arrange / Act
    manifest = report.as_manifest()

    # Assert
    for key in (
        "model_id",
        "feature_names",
        "training_window",
        "n_train_rows",
        "n_train_positive",
        "registry_fingerprint",
        "spec_fingerprint",
        "feature_fingerprint",
        "input_sha256",
        "replay_score_max_abs_diff",
    ):
        assert key in manifest
    assert manifest["selection"]["status"] == "selected"
    assert type(manifest["support"]["min_value_kop"]) is int
    json.dumps(manifest)


def test_fit_when_labels_of_2025_flipped_then_artifact_identical(
    report: SupportScorerReport, training: tuple[pl.DataFrame, pl.DataFrame], columns: tuple[str, ...]
):
    # Arrange: рядки 2025 року з протилежними мітками; навчання їх не бачить
    population, labels = training
    rng = np.random.default_rng(99)
    extra = pl.DataFrame(
        [
            _row(f"n{index}", date(2025, 2, 1) + timedelta(days=index % 60), 8_000_000, rng, columns)
            for index in range(80)
        ],
        schema=_schema(columns),
    )
    extra_labels = pl.DataFrame(
        [
            {
                "tender_id": f"n{index}",
                "primary_label": index % 2,
                "label_available_at": datetime(2025, 3, 1, tzinfo=UTC),
            }
            for index in range(80)
        ],
        schema=_LABEL_SCHEMA,
    )

    # Act
    again = fit_support_scorer(
        PopulationSource(pl.concat([population, extra]).lazy(), _conclusions()),
        pl.concat([labels, extra_labels]),
        config=_config(),
        selected=_SELECTED,
        digests=_DIGESTS,
        development_metrics_sha256="8" * 64,
        fitted_at=datetime(2026, 10, 7, 12, 0, tzinfo=UTC),
        git_sha="a" * 40,
    )

    # Assert
    assert serialize_support_artifact(again.artifact) == serialize_support_artifact(report.artifact)
    assert again.bootstrap == report.bootstrap


def test_fit_when_frozen_then_bootstrap_refits_registered_count_with_registered_seed(report: SupportScorerReport):
    # Arrange
    config = _config()
    scorer = report.artifact.scorer

    # Act
    bootstrap = report.bootstrap

    # Assert
    assert (bootstrap.seed, bootstrap.n_requested) == (config.random_state, config.topk_refits)
    assert len(bootstrap.replicas) + len(bootstrap.skipped_draws) == config.topk_refits
    assert [item.replicate_id for item in bootstrap.replicas] == list(range(1, len(bootstrap.replicas) + 1))
    assert bootstrap.model_id == scorer.model_id
    assert bootstrap.output_feature_names == scorer.output_feature_names
    assert bootstrap.n_train_rows == report.n_train_rows
    assert all(set(item.coefficients) == set(scorer.output_feature_names) for item in bootstrap.replicas)
    # Репліка - перенавчання на іншій вибірці рядків, а не копія основної моделі
    assert len({item.intercept for item in bootstrap.replicas} | {scorer.intercept}) == len(bootstrap.replicas) + 1


def test_bootstrap_when_persisted_then_loads_identical_only_beside_its_own_artifact(
    report: SupportScorerReport, tmp_path: Path
):
    # Arrange
    artifact = tmp_path / "scorer.json"
    persist_support_artifact(report.artifact, artifact)
    path = tmp_path / "bootstrap.json"
    persist_support_bootstrap(report.bootstrap, path, artifact_sha256=file_sha256(artifact))
    other = tmp_path / "other.json"
    other.write_text("{}", encoding="utf-8")

    # Act
    loaded = load_support_bootstrap(path, artifact_path=artifact)

    # Assert
    assert loaded == report.bootstrap
    with pytest.raises(ScoringError, match="freeze-support"):
        load_support_bootstrap(path, artifact_path=other)


def test_fit_when_fitted_at_naive_then_scoring_error(training: tuple[pl.DataFrame, pl.DataFrame]):
    # Arrange
    population, labels = training

    # Act / Assert
    with pytest.raises(ScoringError):
        fit_support_scorer(
            PopulationSource(population.lazy(), _conclusions()),
            labels,
            config=_config(),
            selected=_SELECTED,
            digests=_DIGESTS,
            development_metrics_sha256="8" * 64,
            fitted_at=datetime(2026, 10, 7, 12, 0),  # noqa: DTZ001 - naive навмисно
            git_sha="a" * 40,
        )


def test_fit_when_candidate_unregistered_then_scoring_error(training: tuple[pl.DataFrame, pl.DataFrame]):
    # Arrange
    population, labels = training

    # Act / Assert
    with pytest.raises(ScoringError):
        fit_support_scorer(
            PopulationSource(population.lazy(), _conclusions()),
            labels,
            config=_config(),
            selected="c9_unknown",
            digests=_DIGESTS,
            development_metrics_sha256="8" * 64,
            fitted_at=datetime(2026, 10, 7, 12, 0, tzinfo=UTC),
            git_sha="a" * 40,
        )


# ── скорування сукупності ───────────────────────────────────────────────────


def _scoring_population(
    report: SupportScorerReport, columns: tuple[str, ...]
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, str]]:
    """Сукупність 2025: рядки в підтримці й граничні випадки; повертає ознаки, silver і очікувані причини."""
    support = report.artifact.support
    rng = np.random.default_rng(31)
    inside = math.isqrt(support.min_value_kop * support.max_value_kop)
    rows = [
        _row(f"s{index:03d}", date(2025, 1, 3) + timedelta(days=index * 3), inside + index * 1_000, rng, columns)
        for index in range(40)
    ]
    special: list[tuple[str, int | None, dict[str, Any]]] = [
        ("s_min", support.min_value_kop, {}),
        ("s_max", support.max_value_kop, {}),
        ("s_below", support.min_value_kop - 1, {}),
        ("s_above", support.max_value_kop + 1, {}),
        ("s_vol", inside, {"disclosure": "voluntary"}),
        ("s_usd", inside, {"currency": "USD"}),
        ("s_nodisc", inside, {"disclosure": None}),
        ("s_novalue", None, {}),
        ("s_other_month", inside, {"regime_date": date(2025, 7, 15)}),
    ]
    for tender_id, value, extra in special:
        rows.append(_row(tender_id, extra.pop("regime_date", date(2025, 2, 10)), value, rng, columns, **extra))
    features = pl.DataFrame(rows, schema=_schema(columns))
    silver = features.select(
        pl.col("tender_id").alias("id"),
        pl.lit("A").alias("segment"),
        "regime_date",
        "tender_value_kop",
        "currency",
        "disclosure",
    )
    # Процедура в підтримці, якої немає в ознаках: без ознак бал не обчислюється
    silver = pl.concat(
        [
            silver,
            pl.DataFrame(
                {
                    "id": ["s_absent"],
                    "segment": ["A"],
                    "regime_date": [date(2025, 2, 11)],
                    "tender_value_kop": [inside],
                    "currency": ["UAH"],
                    "disclosure": ["mandatory"],
                },
                schema=silver.schema,
            ),
            pl.DataFrame(
                {
                    "id": ["s_segment_b"],
                    "segment": ["B"],
                    "regime_date": [date(2025, 2, 12)],
                    "tender_value_kop": [inside],
                    "currency": ["UAH"],
                    "disclosure": ["mandatory"],
                },
                schema=silver.schema,
            ),
        ]
    )
    expected = {
        "s_below": "outside_model_support",
        "s_above": "outside_model_support",
        "s_vol": "outside_model_support",
        "s_usd": "outside_model_support",
        "s_nodisc": "insufficient_inputs",
        "s_novalue": "insufficient_inputs",
        "s_absent": "insufficient_inputs",
    }
    return features, silver, expected


@pytest.fixture(scope="module")
def scored(
    report: SupportScorerReport, columns: tuple[str, ...], tmp_path_factory: pytest.TempPathFactory
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path]:
    features, silver, expected = _scoring_population(report, columns)
    root = tmp_path_factory.mktemp("scoring")
    silver_path = root / "silver.parquet"
    silver.write_parquet(silver_path)
    output = root / "gold" / "support_scores.parquet"
    summary = score_support_population(
        PopulationSource(features.lazy(), _conclusions()),
        silver_path,
        report.artifact,
        output,
        diagnostics=output.parent / "support_diagnostics.parquet",
        replicas=output.parent / "support_replicas.parquet",
        bootstrap=report.bootstrap,
        batch_rows=16,
    )
    return features, pl.read_parquet(output), expected, summary, output


def test_score_when_population_scored_then_every_segment_a_procedure_appears_exactly_once(
    scored: tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path],
):
    # Arrange
    features, output, _, summary, _ = scored

    # Act
    ids = output.get_column("tender_id").to_list()

    # Assert: сегмент B не входить, процедура без ознак входить із причиною
    assert len(ids) == len(set(ids)) == summary.n_population == features.height + 1
    assert "s_segment_b" not in ids
    assert "s_absent" in ids


def test_score_when_outside_support_or_inputs_missing_then_score_null_with_reason(
    scored: tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path],
):
    # Arrange
    _, output, expected, _, _ = scored
    by_id = {row["tender_id"]: row for row in output.iter_rows(named=True)}

    # Act / Assert: NULL, а не 0, і причина із закритого переліку
    for tender_id, reason in expected.items():
        assert by_id[tender_id]["score_final"] is None
        assert by_id[tender_id]["indicators"] is None
        assert by_id[tender_id]["score_unavailable_reason"] == reason


def test_score_when_inside_support_including_both_bounds_then_scored_without_reason(
    scored: tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path],
):
    # Arrange
    _, output, expected, _, _ = scored
    inside = output.filter(~pl.col("tender_id").is_in(list(expected)))

    # Act / Assert
    assert inside.height > 40
    assert inside.get_column("score_final").null_count() == 0
    assert inside.get_column("score_unavailable_reason").null_count() == inside.height
    assert {"s_min", "s_max"} <= set(inside.get_column("tender_id").to_list())
    assert inside.get_column("score_final").is_between(0.0, 1.0).all()


def test_score_when_explanation_parsed_then_contributions_sum_to_raw_and_sigmoid_equals_score(
    scored: tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path], report: SupportScorerReport
):
    # Arrange
    _, output, _, _, _ = scored
    names = report.artifact.scorer.feature_names

    for row in output.filter(pl.col("score_final").is_not_null()).iter_rows(named=True):
        # Act
        payload = json.loads(row["indicators"])
        total = payload["base_value"] + math.fsum(item["contribution"] for item in payload["contributions"].values())

        # Assert
        assert set(payload["contributions"]) == set(names)
        assert payload["explanation_space"] == "log_odds"
        assert payload["output_link"] == "sigmoid"
        assert payload["model_id"] == "additive_context_support_v2"
        assert total == pytest.approx(payload["raw_score"], abs=1e-12)
        assert 1.0 / (1.0 + math.exp(-payload["raw_score"])) == pytest.approx(row["score_final"], abs=1e-12)
        assert set(next(iter(payload["contributions"].values()))) == {"value", "contribution", "observed"}


def _numpy_scores(
    features: pl.DataFrame,
    report: SupportScorerReport,
    *,
    coefficients: Mapping[str, float] | None = None,
    intercept: float | None = None,
) -> dict[str, float]:
    """Незалежний розрахунок: масштаб із м'яким колінном, one-hot за рівнями, лінійна комбінація й сигмоїда."""
    scorer = report.artifact.scorer
    if coefficients is not None and intercept is not None:
        scorer = replace(scorer, coefficients=dict(coefficients), intercept=intercept)
    support = report.artifact.support
    frame = features.filter(in_support_expr(support))
    columns: list[np.ndarray] = []
    for name in scorer.output_feature_names:
        if "==" in name:
            feature, code = name.split("==")
            raw = frame.get_column(feature).cast(pl.Int64).fill_null(0).to_numpy()
            columns.append((raw == int(code)).astype(np.float64))
            continue
        if name == "log_amount":
            values = frame.get_column("tender_value_kop").to_numpy().astype(np.float64)
            clipped = np.clip(values, support.min_value_kop, support.max_value_kop)
            raw = np.log1p(clipped / 100.0)
        else:
            raw = frame.get_column(name).cast(pl.Float64).to_numpy()
        if name in scorer.scaler.centers:
            scaled = (raw - scorer.scaler.centers[name]) / scorer.scaler.scales[name]
            magnitude = np.abs(scaled)
            excess = np.clip(magnitude - _KNEE, 0.0, None) / (_BOUND - _KNEE)
            saturated = _BOUND - (_BOUND - _KNEE) / (1.0 + excess)
            raw = np.where(magnitude <= _KNEE, scaled, np.sign(scaled) * saturated)
        columns.append(np.nan_to_num(raw, nan=0.0))
    matrix = np.column_stack(columns)
    coefficients = np.array([scorer.coefficients[name] for name in scorer.output_feature_names])
    scores = 1.0 / (1.0 + np.exp(-(matrix @ coefficients + scorer.intercept)))
    return dict(zip(frame.get_column("tender_id").to_list(), scores.tolist(), strict=True))


def test_score_when_compared_with_independent_numpy_then_scores_equal_where_audit_history_absent(
    scored: tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path], report: SupportScorerReport
):
    # Arrange: ознаки історії аудитів додає сервіс, тож порівнюємо на поданому наборі ознак із нею
    features, output, _, _, _ = scored
    enriched = features.join(
        build_audit_history_features(features.select("tender_id", "buyer_id", "regime_date"), _conclusions()),
        on="tender_id",
        how="left",
    )
    expected = _numpy_scores(enriched, report)

    # Act
    actual = dict(
        zip(
            output.filter(pl.col("score_final").is_not_null()).get_column("tender_id"),
            output.filter(pl.col("score_final").is_not_null()).get_column("score_final"),
            strict=True,
        )
    )

    # Assert
    assert set(actual) == set(expected)
    for tender_id, score in expected.items():
        assert actual[tender_id] == pytest.approx(score, abs=1e-12)


def _history(features: pl.DataFrame) -> pl.DataFrame:
    """Незалежний розрахунок ознак історії аудитів на дату кожної процедури."""
    return build_audit_history_features(features.select("tender_id", "buyer_id", "regime_date"), _conclusions())


def test_score_when_population_scored_then_diagnostics_hold_audit_flags_of_scored_rows_on_procedure_date(
    scored: tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path],
):
    # Arrange
    features, output, _, summary, path = scored
    flags = ["audit_no_prior_audit", "audit_history_365d_censored"]
    scored_ids = set(output.filter(pl.col("score_final").is_not_null()).get_column("tender_id").to_list())
    expected = _history(features).filter(pl.col("tender_id").is_in(list(scored_ids))).select("tender_id", *flags)

    # Act
    diagnostics = pl.read_parquet(path.parent / "support_diagnostics.parquet")

    # Assert: діагностика лише для оцінених процедур, без жодної ознаки моделі
    assert diagnostics.columns == ["tender_id", *flags]
    assert diagnostics.schema["audit_no_prior_audit"] == pl.Int8
    assert diagnostics.height == len(scored_ids) == summary.n_scored
    assert diagnostics.sort("tender_id").equals(expected.sort("tender_id"))
    assert diagnostics.get_column("audit_no_prior_audit").n_unique() == 2
    missing = diagnostics.filter(pl.all_horizontal(pl.col(name) == 1 for name in flags))
    assert summary.n_no_prior_and_censored == missing.height


def test_score_when_bootstrap_given_then_replicas_hold_refit_scores_of_scored_rows_only(
    scored: tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path], report: SupportScorerReport
):
    # Arrange
    features, output, _, summary, path = scored
    scored_ids = set(output.filter(pl.col("score_final").is_not_null()).get_column("tender_id").to_list())
    enriched = features.join(_history(features), on="tender_id", how="left")

    # Act
    replicas = pl.read_parquet(path.parent / "support_replicas.parquet")

    # Assert
    assert replicas.columns == ["replicate_id", "tender_id", "score"]
    assert replicas.height == len(scored_ids) * len(report.bootstrap.replicas)
    assert summary.n_replicas == len(report.bootstrap.replicas)
    for replica in report.bootstrap.replicas[:3]:
        expected = _numpy_scores(enriched, report, coefficients=replica.coefficients, intercept=replica.intercept)
        part = replicas.filter(pl.col("replicate_id") == replica.replicate_id)
        actual = dict(zip(part.get_column("tender_id").to_list(), part.get_column("score").to_list(), strict=True))
        assert set(actual) == scored_ids
        for tender_id, score in expected.items():
            assert actual[tender_id] == pytest.approx(score, abs=1e-12)


def test_score_when_summary_built_then_counts_reasons_and_money_consistent(
    scored: tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path],
):
    # Arrange
    _, output, expected, summary, _ = scored

    # Act
    metrics = summary.as_metrics()

    # Assert
    assert summary.n_scored == output.get_column("score_final").drop_nulls().len()
    assert sum(summary.n_by_reason.values()) == summary.n_population - summary.n_scored
    assert summary.n_by_reason == {
        "insufficient_inputs": sum(value == "insufficient_inputs" for value in expected.values()),
        "outside_model_support": sum(value == "outside_model_support" for value in expected.values()),
    }
    assert 0 < summary.scored_value_kop <= summary.population_value_kop
    assert 0.0 < metrics["scored_share"] < 1.0
    assert summary.peak_memory_bytes > 0


@pytest.mark.parametrize(("batch_rows", "exact"), [(16, True), (7, False)])
def test_score_when_run_again_then_output_identical_and_batch_size_changes_only_rounding(
    scored: tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path],
    report: SupportScorerReport,
    tmp_path: Path,
    batch_rows: int,
    exact: bool,
):
    # Arrange
    features, output, _, _, _ = scored
    silver_path = tmp_path / "silver.parquet"
    features.select(
        pl.col("tender_id").alias("id"),
        pl.lit("A").alias("segment"),
        "regime_date",
        "tender_value_kop",
        "currency",
        "disclosure",
    ).write_parquet(silver_path)
    target = tmp_path / "gold" / "support_scores.parquet"

    # Act
    score_support_population(
        PopulationSource(features.lazy(), _conclusions()),
        silver_path,
        report.artifact,
        target,
        diagnostics=target.parent / "d.parquet",
        replicas=target.parent / "r.parquet",
        bootstrap=report.bootstrap,
        batch_rows=batch_rows,
    )
    again = pl.read_parquet(target).sort("tender_id")

    # Assert: s_absent у цьому silver немає; решта збігається, а інший пакет може змінити лише останній знак
    common = output.filter(pl.col("tender_id").is_in(again.get_column("tender_id").implode())).sort("tender_id")
    if exact:
        assert again.equals(common)
    else:
        assert again.get_column("tender_id").to_list() == common.get_column("tender_id").to_list()
        assert (
            again.get_column("score_unavailable_reason").to_list()
            == common.get_column("score_unavailable_reason").to_list()
        )
        scores = again.get_column("score_final").drop_nulls().to_numpy()
        assert scores == pytest.approx(common.get_column("score_final").drop_nulls().to_numpy(), abs=1e-12)


def test_score_when_artifact_bounds_narrowed_then_more_rows_leave_support(
    scored: tuple[pl.DataFrame, pl.DataFrame, dict[str, str], SupportScoringReport, Path],
    report: SupportScorerReport,
    tmp_path: Path,
):
    # Arrange: звужені межі - інша модель області, тому рядки поза нею дістають NULL
    features, output, _, _, _ = scored
    middle = (report.artifact.support.min_value_kop + report.artifact.support.max_value_kop) // 2
    narrow = replace(report.artifact, support=ModelSupport(middle, middle + 1))
    silver_path = tmp_path / "silver.parquet"
    features.select(
        pl.col("tender_id").alias("id"),
        pl.lit("A").alias("segment"),
        "regime_date",
        "tender_value_kop",
        "currency",
        "disclosure",
    ).write_parquet(silver_path)

    gold = tmp_path / "gold"

    # Act
    summary = score_support_population(
        PopulationSource(features.lazy(), _conclusions()),
        silver_path,
        narrow,
        gold / "s.parquet",
        diagnostics=gold / "d.parquet",
        replicas=gold / "r.parquet",
        bootstrap=report.bootstrap,
    )

    # Assert
    assert summary.n_scored < output.get_column("score_final").drop_nulls().len()


# ── winsorize ───────────────────────────────────────────────────────────────


def test_transform_when_amount_beyond_bounds_then_log_amount_clipped_to_boundary_value(
    report: SupportScorerReport, columns: tuple[str, ...]
):
    # Arrange
    support = report.artifact.support
    rng = np.random.default_rng(5)
    rows = [
        _row(f"w{index}", date(2025, 3, 1), value, rng, columns)
        for index, value in enumerate(
            [support.min_value_kop - 1, support.min_value_kop, support.max_value_kop, support.max_value_kop + 1]
        )
    ]
    # Спільні решта ознак, щоб різнилася лише сума
    shared = {name: rows[0][name] for name in columns if name != "log_amount"}
    frame = pl.DataFrame([{**row, **shared} for row in rows], schema=_schema(columns))
    frame = frame.join(
        build_audit_history_features(frame.select("tender_id", "buyer_id", "regime_date"), _conclusions()),
        on="tender_id",
        how="left",
    )
    preprocessor = support_preprocessor_from_artifact(report.artifact)
    index = preprocessor.output_feature_names.index("log_amount")

    # Act
    matrix = preprocessor.transform(frame)

    # Assert
    assert matrix[0, index] == matrix[1, index]
    assert matrix[2, index] == matrix[3, index]
    assert matrix[1, index] < matrix[2, index]


# ── причини: векторний вираз проти доменного предиката ─────────────────────


@pytest.mark.parametrize("value", [None, 0, 4_999_999, 5_000_000, 100_000_000, 2_000_000_000, 2_000_000_001])
@pytest.mark.parametrize("currency", ["UAH", "USD", None])
@pytest.mark.parametrize("disclosure", ["mandatory", "voluntary", "deferred", None])
def test_reason_expr_when_compared_with_domain_then_same_reason_and_insufficient_for_unscored_inside(
    value: int | None, currency: str | None, disclosure: str | None
):
    # Arrange
    support = ModelSupport(5_000_000, 2_000_000_000)
    frame = pl.DataFrame(
        {"tender_value_kop": [value], "currency": [currency], "disclosure": [disclosure]},
        schema={"tender_value_kop": pl.Int64, "currency": pl.String, "disclosure": pl.String},
    )

    # Act
    vectorized = frame.select(unavailable_reason_expr(support)).item()
    domain = score_unavailable_reason(value, currency, disclosure, support)

    # Assert: рядок в підтримці, якого немає серед оцінених, - нестача ознак
    assert vectorized == (domain.value if domain is not None else "insufficient_inputs")


# ── захист записів ──────────────────────────────────────────────────────────


def test_paths_when_built_then_no_output_equals_a_frozen_artifact_and_gold_is_separate(tmp_path: Path):
    # Arrange
    paths = support_scorer_paths(tmp_path / "models", tmp_path / "reports", tmp_path / "data" / "gold")
    frozen = {
        "scorer_additive_context_audit_history_v1.json",
        "accepted_scorer_manifest.json",
        "final_run_manifest.json",
        "scoring_models.json",
        "gold.json",
        "scores.parquet",
        "mart_tender.parquet",
        "fact_tender.parquet",
    }

    # Act
    names = {path.name for path in (*paths.freeze_outputs(), *paths.scoring_outputs())}

    # Assert
    assert not names & frozen
    assert paths.artifact.name == "scorer_additive_context_support_v2.json"
    assert paths.bootstrap == tmp_path / "models" / "scorer_additive_context_support_v2_bootstrap.json"
    assert paths.scorer_manifest.name == "support_scorer_manifest.json"
    assert paths.gold_dir != tmp_path / "data" / "gold"
    assert paths.gold_dir.parent == tmp_path / "data" / "gold"
    assert paths.scores.parent == paths.gold_dir
    assert paths.diagnostics == paths.gold_dir / "support_diagnostics.parquet"
    assert paths.replicas == paths.gold_dir / "support_replicas.parquet"
    assert {paths.bootstrap, paths.diagnostics, paths.replicas} <= {*paths.freeze_outputs(), *paths.scoring_outputs()}


@pytest.mark.parametrize("field", ["artifact", "scorer_manifest", "scores", "scoring_metrics", "run_manifest"])
def test_paths_when_an_output_points_to_frozen_name_then_scoring_error(tmp_path: Path, field: str):
    # Arrange
    good = support_scorer_paths(tmp_path / "m", tmp_path / "r", tmp_path / "g")
    gold = good.gold_dir
    clash = {
        "artifact": "scorer_additive_context_audit_history_v1.json",
        "scorer_manifest": "accepted_scorer_manifest.json",
        "scores": "scores.parquet",
        "scoring_metrics": "scoring_models.json",
        "run_manifest": "final_run_manifest.json",
    }
    target = (gold if field == "scores" else tmp_path) / clash[field]

    # Act / Assert
    with pytest.raises(ScoringError):
        replace(good, **{field: target})


def test_paths_when_gold_dir_is_the_gold_root_then_scoring_error(tmp_path: Path):
    # Arrange
    good = support_scorer_paths(tmp_path / "m", tmp_path / "r", tmp_path / "g")

    # Act / Assert
    with pytest.raises(ScoringError):
        SupportScorerPaths(
            artifact=good.artifact,
            bootstrap=good.bootstrap,
            scorer_manifest=good.scorer_manifest,
            gold_dir=tmp_path / "g",
            scores=tmp_path / "g" / "support_scores.parquet",
            diagnostics=tmp_path / "g" / "support_diagnostics.parquet",
            replicas=tmp_path / "g" / "support_replicas.parquet",
            scoring_metrics=good.scoring_metrics,
            run_manifest=good.run_manifest,
        )


@pytest.mark.parametrize("field", ["diagnostics", "replicas"])
def test_paths_when_acceptance_input_outside_support_gold_dir_then_scoring_error(tmp_path: Path, field: str):
    # Arrange
    good = support_scorer_paths(tmp_path / "m", tmp_path / "r", tmp_path / "g")

    # Act / Assert
    with pytest.raises(ScoringError):
        replace(good, **{field: tmp_path / "g" / f"{field}.parquet"})


# ── ідемпотентність заморожування ───────────────────────────────────────────


def _frozen_files(tmp_path: Path, inputs: dict[str, str], *, with_bootstrap: bool) -> tuple[Path, Path, Path]:
    """Артефакт, бутстреп і маніфест, що записує крок заморожування."""
    artifact = tmp_path / "scorer.json"
    bootstrap = tmp_path / "bootstrap.json"
    manifest = tmp_path / "manifest.json"
    artifact.write_text("{}", encoding="utf-8")
    bootstrap.write_text("[]", encoding="utf-8")
    recorded = {"freeze_inputs_sha256": inputs, "artifact_sha256": file_sha256(artifact)}
    if with_bootstrap:
        recorded["bootstrap_sha256"] = file_sha256(bootstrap)
    manifest.write_text(json.dumps(recorded), encoding="utf-8")
    return artifact, bootstrap, manifest


def test_freeze_is_current_when_manifest_matches_then_true_and_when_absent_then_false(tmp_path: Path):
    # Arrange
    inputs = {"silver": "a" * 64}
    artifact, bootstrap, manifest = _frozen_files(tmp_path, inputs, with_bootstrap=True)

    # Act / Assert
    assert freeze_is_current(artifact, manifest, inputs, bootstrap=bootstrap) is True
    # Артефакт без маніфесту - перерваний запуск
    manifest.unlink()
    assert freeze_is_current(artifact, manifest, inputs, bootstrap=bootstrap) is False


def test_freeze_is_current_when_frozen_before_bootstrap_existed_then_false_to_refreeze(tmp_path: Path):
    # Arrange
    inputs = {"silver": "a" * 64}
    artifact, bootstrap, manifest = _frozen_files(tmp_path, inputs, with_bootstrap=False)

    # Act / Assert
    assert freeze_is_current(artifact, manifest, inputs, bootstrap=bootstrap) is False


def test_freeze_is_current_when_bootstrap_changed_after_freeze_then_refuses_to_overwrite(tmp_path: Path):
    # Arrange
    inputs = {"silver": "a" * 64}
    artifact, bootstrap, manifest = _frozen_files(tmp_path, inputs, with_bootstrap=True)
    bootstrap.write_text("[1]", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ScoringError, match="бутстреп"):
        freeze_is_current(artifact, manifest, inputs, bootstrap=bootstrap)


def test_freeze_is_current_when_inputs_changed_then_refuses_to_overwrite(tmp_path: Path):
    # Arrange
    artifact, bootstrap, manifest = _frozen_files(tmp_path, {"silver": "a" * 64}, with_bootstrap=True)

    # Act / Assert
    with pytest.raises(ScoringError):
        freeze_is_current(artifact, manifest, {"silver": "b" * 64}, bootstrap=bootstrap)
