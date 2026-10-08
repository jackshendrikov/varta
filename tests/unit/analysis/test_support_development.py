import builtins
import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from varta.core.exceptions import ScoringError
from varta.domain.features import FEATURES, FeatureDtype, FeatureGroup
from varta.domain.scoring.support import SUPPORT_MODEL_FEATURES, ModelSupport
from varta.services.analysis.model_development.support import (
    SUPPORT_CANDIDATES_PATH,
    PopulationSource,
    RunInfo,
    SupportCandidateConfig,
    SupportDevelopmentReport,
    ensure_development_allowed,
    ensure_reused_not_evaluated,
    load_support_candidates,
    require_selected_candidate,
    required_feature_columns,
    run_reused_evaluation,
    run_support_development,
    select_support_candidate,
    support_output_paths,
    write_development_outputs,
    write_reused_outputs,
)
from varta.services.analysis.scoring import _planned_folds, training_labels_for_fold

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SEED = 42
_AUDIT = frozenset(name for name, spec in FEATURES.items() if spec.group is FeatureGroup.AUDIT_HISTORY)
_CONCLUSION_SCHEMA: dict[str, Any] = {
    "tender_id": pl.String,
    "buyer_id": pl.String,
    "published_date": pl.Date,
    "outcome": pl.Int8,
}
_LABEL_SCHEMA: dict[str, Any] = {
    "tender_id": pl.String,
    "primary_label": pl.Int8,
    "label_available_at": pl.Datetime("us", "UTC"),
}
_COMPETITION_SCHEMA: dict[str, Any] = {
    "tender_id": pl.String,
    "competition_core": pl.Boolean,
    "competition_extended": pl.Boolean,
}
# Вікна: навчання до 2023, два вікна оцінювання 2024 і заборонений для вибору 2025 рік.
_WINDOWS = ((date(2022, 11, 1), 330), (date(2024, 1, 3), 170), (date(2024, 7, 3), 170), (date(2025, 1, 5), 120))
_UNLABELED = ((date(2024, 1, 4), 160), (date(2024, 7, 4), 160), (date(2025, 1, 6), 160))


def _config() -> SupportCandidateConfig:
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)
    return replace(config, bootstrap_repeats=25, topk_refits=3, topk_ks=(50, 1000))


def _dtype(name: str) -> Any:
    spec = FEATURES[name]
    if spec.dtype is FeatureDtype.CATEGORICAL:
        return pl.Int32
    if spec.dtype is FeatureDtype.BINARY:
        return pl.Int8
    if spec.dtype is FeatureDtype.COUNT:
        return pl.Int64
    return pl.Float64


def _features(label: int, value_kop: int, rng: np.random.Generator, columns: tuple[str, ...]) -> dict[str, Any]:
    """Ознаки одного рядка: сигнал у сумі й частці найбільшого постачальника, решта - шум."""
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
    values["log_amount"] = math.log1p(value_kop / 100)
    values["top_supplier_share_window"] = float(rng.normal(0.4 + 0.3 * label, 0.2))
    return values


def _base(*, flip_2025: bool = False) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Сукупність, мітки (зрілі через 30 днів) і мітки конкуренції; частина рядків поза підтримкою."""
    columns = required_feature_columns(_config())
    rng = np.random.default_rng(_SEED)
    rows: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    competition: list[dict[str, Any]] = []
    counter = 0
    for start, count in _WINDOWS:
        for index in range(count):
            label = index % 2
            day = start + timedelta(days=index % 170)
            tender_id = f"t{counter:04d}"
            counter += 1
            value = int(math.exp(rng.normal(11.3 + 0.8 * label, 0.6)) * 100)
            disclosure = "voluntary" if index % 11 == 0 else "mandatory"
            currency = "USD" if index % 23 == 0 else "UAH"
            rows.append(
                {
                    "tender_id": tender_id,
                    "regime_date": day,
                    "buyer_id": f"{index % 14:08d}",
                    "tender_value_kop": value,
                    "currency": currency,
                    "disclosure": disclosure,
                    **_features(label, value, rng, columns),
                }
            )
            stored = 1 - label if flip_2025 and day.year == 2025 else label
            available = datetime(day.year, day.month, day.day, tzinfo=UTC) + timedelta(days=30)
            labels.append({"tender_id": tender_id, "primary_label": stored, "label_available_at": available})
            core = None if index % 7 == 0 else bool(label == 1 and index % 3 == 0)
            competition.append({"tender_id": tender_id, "competition_core": core, "competition_extended": label == 1})
    for start, count in _UNLABELED:
        for index in range(count):
            label = int(rng.integers(0, 2))
            value = int(math.exp(rng.normal(11.6, 0.6)) * 100)
            rows.append(
                {
                    "tender_id": f"u{counter:04d}",
                    "regime_date": start + timedelta(days=index % 170),
                    "buyer_id": f"{index % 14:08d}",
                    "tender_value_kop": value,
                    "currency": "UAH",
                    "disclosure": "mandatory",
                    **_features(label, value, rng, columns),
                }
            )
            counter += 1
    schema: dict[str, Any] = {
        "tender_id": pl.String,
        "regime_date": pl.Date,
        "buyer_id": pl.String,
        "tender_value_kop": pl.Int64,
        "currency": pl.String,
        "disclosure": pl.String,
    }
    schema.update({name: _dtype(name) for name in columns})
    return (
        pl.DataFrame(rows, schema=schema),
        pl.DataFrame(labels, schema=_LABEL_SCHEMA),
        pl.DataFrame(competition, schema=_COMPETITION_SCHEMA),
    )


def _conclusions() -> pl.DataFrame:
    rows = [
        {
            "tender_id": f"x{index}",
            "buyer_id": f"{index % 14:08d}",
            "published_date": date(2023, 1, 1) + timedelta(days=40 * index),
            "outcome": index % 2,
        }
        for index in range(20)
    ]
    return pl.DataFrame(rows, schema=_CONCLUSION_SCHEMA)


def _run(*, flip_2025: bool = False, config: SupportCandidateConfig | None = None) -> SupportDevelopmentReport:
    population, labels, competition = _base(flip_2025=flip_2025)
    return run_support_development(
        PopulationSource(population.lazy(), _conclusions()), labels, competition, config=config or _config()
    )


@pytest.fixture(scope="module")
def report() -> SupportDevelopmentReport:
    return _run()


def _ids_of_year(year: int) -> set[str]:
    population, _, _ = _base()
    return set(population.filter(pl.col("regime_date").dt.year() == year).get_column("tender_id").to_list())


def _run_info() -> RunInfo:
    return RunInfo(
        step="develop_support",
        git_sha="0" * 40,
        git_dirty=False,
        params={"seed": _SEED},
        duration_s=1.5,
        generated_at=datetime(2026, 10, 7, 12, 0, tzinfo=UTC),
    )


# ── протокол dev-фолдів ─────────────────────────────────────────────────────


def test_run_when_dev_then_selection_folds_and_buyer_disjoint_only(report: SupportDevelopmentReport):
    # Arrange / Act
    blocks = [block.block_id for block in report.blocks]

    # Assert
    assert blocks == ["dev_2024h1", "dev_2024h2", "dev_buyer_disjoint"]
    assert all(block.cohort_status == "development" for block in report.blocks)


def test_run_when_dev_then_no_row_of_2025_is_trained_or_scored(report: SupportDevelopmentReport):
    # Arrange
    forbidden = _ids_of_year(2025)

    # Act
    scored = set(report.predictions.get_column("tender_id").to_list())

    # Assert
    assert scored
    assert not scored & forbidden
    assert all(block.train_max_date <= date(2024, 12, 31) for block in report.blocks)


def test_run_when_2025_labels_flipped_then_development_report_identical(report: SupportDevelopmentReport):
    # Arrange / Act
    flipped = _run(flip_2025=True)

    # Assert: reused_2025 не впливає ні на навчання, ні на вибір
    assert flipped.as_metrics() == report.as_metrics()


def test_run_when_same_seed_twice_then_identical_metrics_and_predictions(report: SupportDevelopmentReport):
    # Arrange / Act
    again = _run()

    # Assert
    assert again.as_metrics() == report.as_metrics()
    assert again.predictions.equals(report.predictions)


def test_run_when_block_evaluated_then_every_candidate_scored_on_identical_rows(report: SupportDevelopmentReport):
    # Arrange
    config = _config()

    # Act
    for block in report.blocks:
        rows = {
            name: report.predictions.filter(pl.col("block") == block.block_id, pl.col("candidate") == name)
            .get_column("tender_id")
            .to_list()
            for name in config.candidate_names
        }

        # Assert
        reference = rows[config.reference.name]
        assert reference
        assert all(value == reference for value in rows.values())


def test_run_when_fold_evaluated_then_support_bounds_are_lower_quantiles_of_mature_train(
    report: SupportDevelopmentReport,
):
    # Arrange
    population, labels, _ = _base()
    folds = {fold.fold_id: fold for fold in _planned_folds()}

    for block in report.blocks[:2]:
        fold = folds[block.block_id]
        mature = training_labels_for_fold(labels, fold)
        values = (
            population.filter(
                pl.col("regime_date").is_between(fold.train_start, fold.train_end),
                pl.col("tender_id").is_in(list(mature)),
                pl.col("disclosure") == "mandatory",
                pl.col("currency") == "UAH",
            )
            .get_column("tender_value_kop")
            .to_list()
        )

        # Act
        support = block.support

        # Assert
        assert support.min_value_kop == int(np.quantile(values, 0.01, method="lower"))
        assert support.max_value_kop == int(np.quantile(values, 0.99, method="lower"))


def test_run_when_rows_outside_support_then_absent_from_training_and_evaluation(report: SupportDevelopmentReport):
    # Arrange
    population, _, _ = _base()
    outside = set(
        population.filter((pl.col("disclosure") != "mandatory") | (pl.col("currency") != "UAH"))
        .get_column("tender_id")
        .to_list()
    )

    # Act
    scored = set(report.predictions.get_column("tender_id").to_list())

    # Assert
    assert outside
    assert not scored & outside
    for block in report.blocks:
        counts = block.counts
        assert counts.train_in_support < counts.train_labeled
        assert counts.evaluation_in_support < counts.evaluation_labeled


def test_run_when_selection_made_then_consistent_with_rule_on_reported_evidence(report: SupportDevelopmentReport):
    # Arrange
    config = _config()

    # Act
    replayed = select_support_candidate(report.evidence, config.selection)

    # Assert
    assert replayed == report.selection
    assert report.selection.status in {"selected", "no_candidate", "tie_unresolved"}
    assert {item.name for item in report.evidence} == {candidate.name for candidate in config.candidates}


def test_run_when_evidence_built_then_lower_bound_comes_from_buyer_cluster_interval(report: SupportDevelopmentReport):
    # Arrange
    blocks = {block.block_id: block for block in report.blocks}

    # Act
    for item in report.evidence:
        for fold, low in item.delta_lower_by_fold.items():
            delta = next(entry for entry in blocks[fold].deltas if entry.candidate == item.name)

            # Assert: рішення спирається на кластерний ДІ, рядковий лише довідковий
            assert delta.delta_auc_ci_by_buyer is not None and delta.delta_auc_ci is not None
            assert low == delta.delta_auc_ci_by_buyer["low"]


def test_run_when_paired_deltas_reported_then_each_candidate_against_reference_with_two_intervals(
    report: SupportDevelopmentReport,
):
    # Arrange
    config = _config()

    # Act
    block = report.blocks[0]

    # Assert
    assert [delta.candidate for delta in block.deltas] == [candidate.name for candidate in config.candidates]
    assert all(delta.reference == config.reference.name for delta in block.deltas)
    assert all(delta.delta_auc_ci is not None and delta.delta_auc_ci_by_buyer is not None for delta in block.deltas)


def test_run_when_topk_measured_then_jaccard_in_unit_interval_and_k_beyond_population_none(
    report: SupportDevelopmentReport,
):
    # Arrange
    block = report.blocks[0]

    # Act
    stability = block.candidates["c1_full"].topk

    # Assert
    by_k = {item.k: item for item in stability}
    assert by_k[50].mean_jaccard is not None and 0.0 <= by_k[50].mean_jaccard <= 1.0
    assert by_k[50].n_refits == 3
    assert by_k[1000].mean_jaccard is None
    assert block.n_ranking == by_k[50].n_population


def test_run_when_competition_targets_then_descriptive_auc_on_non_null_labels(report: SupportDevelopmentReport):
    # Arrange
    block = report.blocks[0]

    # Act
    targets = {item.target: item for item in block.candidates["c1_full"].competition}

    # Assert
    assert set(targets) == {"competition_core", "competition_extended"}
    assert targets["competition_core"].n < targets["competition_extended"].n == block.counts.evaluation_in_support
    assert targets["competition_extended"].auc is not None


def test_run_when_stratum_reported_then_rows_from_threshold_value_up(report: SupportDevelopmentReport):
    # Arrange
    block = report.blocks[0]

    # Act
    stratum = block.candidates["c2_no_enrichment_context"].stratum

    # Assert
    assert stratum.min_value_kop == 5_000_000
    assert 0 < stratum.n <= block.counts.evaluation_in_support


def test_population_when_buyer_codes_stored_as_integers_then_labeled_frame_identical_to_padded():
    # Arrange: ЄДРПОУ з провідними нулями, збережені цілими числами з обох боків з'єднання історії
    population, labels, _ = _base()
    conclusions = _conclusions()
    integer_population = population.with_columns(pl.col("buyer_id").cast(pl.Int64))
    integer_conclusions = conclusions.with_columns(pl.col("buyer_id").cast(pl.Int64).cast(pl.String))
    ids = labels.get_column("tender_id").to_list()

    # Act
    padded = PopulationSource(population.lazy(), conclusions).labeled(
        ids, start=date(2022, 10, 19), end=date(2024, 12, 31)
    )
    restored = PopulationSource(integer_population.lazy(), integer_conclusions).labeled(
        ids, start=date(2022, 10, 19), end=date(2024, 12, 31)
    )

    # Assert: ті самі мічені рядки, ті самі восьмизначні коди й та сама історія моніторингів
    assert restored.equals(padded)
    assert set(restored.get_column("buyer_id").str.len_chars().to_list()) == {8}
    assert restored.get_column("audit_published_conclusions_365d").sum() > 0


def test_coverage_when_known_frame_then_count_and_money_shares():
    # Arrange: два рядки в підтримці з шести, 300 з 1000 гривень у гривневих рядках
    frame = pl.DataFrame(
        {
            "tender_id": ["a", "b", "c", "d", "e", "f"],
            "regime_date": [date(2024, 1, 5)] * 6,
            "buyer_id": ["00000001"] * 6,
            "tender_value_kop": [10_000, 20_000, 30_000, 40_000, 5_000, None],
            "currency": ["UAH", "UAH", "UAH", "USD", "UAH", "UAH"],
            "disclosure": ["mandatory", "mandatory", "voluntary", "mandatory", "mandatory", "mandatory"],
        },
        schema_overrides={"tender_value_kop": pl.Int64},
    )
    source = PopulationSource(frame.lazy(), pl.DataFrame(schema=_CONCLUSION_SCHEMA))

    # Act
    coverage = source.coverage(date(2024, 1, 1), date(2024, 6, 30), ModelSupport(10_000, 20_000))

    # Assert
    assert (coverage.n_total, coverage.n_in_support) == (6, 2)
    assert coverage.count_share == pytest.approx(2 / 6)
    assert (coverage.value_in_support_kop, coverage.value_total_uah_kop) == (30_000, 65_000)
    assert coverage.value_share == pytest.approx(30_000 / 65_000)
    assert coverage.n_by_disclosure == {"mandatory": 5, "voluntary": 1}


# ── повторне оцінювання на reused_2025 ──────────────────────────────────────


def test_reused_when_selected_candidate_then_single_reused_block_with_two_models():
    # Arrange
    population, labels, competition = _base()

    # Act
    reused = run_reused_evaluation(
        PopulationSource(population.lazy(), _conclusions()),
        labels,
        competition,
        config=_config(),
        selected="c2_no_enrichment_context",
    )

    # Assert
    assert [block.block_id for block in reused.blocks] == ["reused_2025"]
    block = reused.blocks[0]
    assert block.cohort_status == "reused_test"
    assert set(block.candidates) == {"c2_no_enrichment_context", "c6_frozen_reference"}
    assert block.evaluation_min_date >= date(2025, 1, 1)


def test_reused_when_candidate_unknown_then_scoring_error():
    # Arrange
    population, labels, competition = _base()

    # Act / Assert
    with pytest.raises(ScoringError, match="c9"):
        run_reused_evaluation(
            PopulationSource(population.lazy(), _conclusions()), labels, competition, config=_config(), selected="c9"
        )


def _written_metrics(tmp_path: Path, report: SupportDevelopmentReport) -> Path:
    paths = support_output_paths(tmp_path)
    write_development_outputs(report, paths, run=_run_info())
    return paths.metrics


def test_require_selected_when_report_has_selection_then_name_returned(
    tmp_path: Path, report: SupportDevelopmentReport
):
    # Arrange
    metrics = _written_metrics(tmp_path, report)
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    payload["selection"] = {**payload["selection"], "status": "selected", "selected": "c3_no_audit_history"}
    metrics.write_text(json.dumps(payload), encoding="utf-8")

    # Act
    selected = require_selected_candidate(metrics, _config())

    # Assert
    assert selected == "c3_no_audit_history"


def test_require_selected_when_report_has_no_candidate_then_scoring_error(
    tmp_path: Path, report: SupportDevelopmentReport
):
    # Arrange
    metrics = _written_metrics(tmp_path, report)
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    payload["selection"] = {**payload["selection"], "status": "no_candidate", "selected": None}
    metrics.write_text(json.dumps(payload), encoding="utf-8")

    # Act / Assert
    with pytest.raises(ScoringError, match="no_candidate"):
        require_selected_candidate(metrics, _config())


def test_require_selected_when_config_changed_after_selection_then_scoring_error(
    tmp_path: Path, report: SupportDevelopmentReport
):
    # Arrange
    metrics = _written_metrics(tmp_path, report)
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    payload["selection"] = {**payload["selection"], "status": "selected", "selected": "c1_full"}
    payload["config"]["fingerprint"] = "0" * 16
    metrics.write_text(json.dumps(payload), encoding="utf-8")

    # Act / Assert
    with pytest.raises(ScoringError, match="відбиток"):
        require_selected_candidate(metrics, _config())


def test_require_selected_when_report_absent_then_scoring_error(tmp_path: Path):
    # Arrange / Act / Assert
    with pytest.raises(ScoringError):
        require_selected_candidate(tmp_path / "absent.json", _config())


def test_reused_guard_when_already_evaluated_then_second_run_refused(tmp_path: Path):
    # Arrange
    paths = support_output_paths(tmp_path)
    paths.reused_metrics.parent.mkdir(parents=True, exist_ok=True)
    paths.reused_metrics.write_text("{}", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ScoringError):
        ensure_reused_not_evaluated(paths)


def test_development_guard_when_reused_already_evaluated_then_reselection_refused(tmp_path: Path):
    # Arrange
    paths = support_output_paths(tmp_path)
    ensure_development_allowed(paths)
    paths.reused_metrics.parent.mkdir(parents=True, exist_ok=True)
    paths.reused_metrics.write_text("{}", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ScoringError):
        ensure_development_allowed(paths)


# ── заморожені артефакти не відкриваються на запис ──────────────────────────


def _frozen_paths() -> set[str]:
    """Усі артефакти карти доказів прийнятого комплекту: вузли даних, їхні продуценти й записи."""
    evidence = json.loads((_REPO_ROOT / "config" / "thesis_evidence_v1.json").read_text(encoding="utf-8"))
    paths = {node["path"] for node in evidence["data_nodes"]} | {node["producer"] for node in evidence["data_nodes"]}
    for entry in evidence["entries"]:
        paths.update(entry["artifact"])
    paths.update({"config/frozen_scorer_v1.json", "config/auc_ceiling_v1.json", "config/frozen_inputs_v1.json"})
    return paths


def test_output_paths_when_resolved_then_new_files_outside_frozen_evidence():
    # Arrange
    paths = support_output_paths(_REPO_ROOT / "reports")

    # Act
    relative = {path.relative_to(_REPO_ROOT).as_posix() for path in paths.all()}

    # Assert
    assert not relative & _frozen_paths()
    assert all(Path(path).name.startswith("support_") for path in relative)
    assert all(path.startswith(("reports/metrics/", "reports/tables/")) for path in relative)


def test_writers_when_run_then_only_registered_outputs_opened_for_write(
    tmp_path: Path, report: SupportDevelopmentReport, monkeypatch: pytest.MonkeyPatch
):
    # Arrange
    opened: list[str] = []
    original_open = builtins.open
    original_write_parquet = pl.DataFrame.write_parquet

    def spy_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if any(flag in mode for flag in "wax+"):
            opened.append(Path(file).name)
        return original_open(file, mode, *args, **kwargs)

    def spy_parquet(frame: pl.DataFrame, file: Any, *args: Any, **kwargs: Any) -> None:
        opened.append(Path(file).name)
        original_write_parquet(frame, file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(pl.DataFrame, "write_parquet", spy_parquet)
    paths = support_output_paths(tmp_path)
    population, labels, competition = _base()
    reused = run_reused_evaluation(
        PopulationSource(population.lazy(), _conclusions()), labels, competition, config=_config(), selected="c1_full"
    )

    # Act
    write_development_outputs(report, paths, run=_run_info())
    write_reused_outputs(reused, paths, run=_run_info())

    # Assert
    allowed = {path.name for path in paths.all()}
    assert opened
    assert set(opened) <= allowed
    assert sorted(path.name for path in tmp_path.rglob("*") if path.is_file()) == sorted(allowed)


def test_guard_when_writer_targets_frozen_artifact_then_scoring_error(tmp_path: Path, report: SupportDevelopmentReport):
    # Arrange
    paths = support_output_paths(tmp_path)
    hijacked = replace(paths, metrics=tmp_path / "metrics" / "model_development_v3.json")

    # Act / Assert
    with pytest.raises(ScoringError):
        write_development_outputs(report, hijacked, run=_run_info())
    assert not (tmp_path / "metrics" / "model_development_v3.json").exists()


def test_metrics_when_written_then_required_provenance_fields_are_typed(
    tmp_path: Path, report: SupportDevelopmentReport
):
    # Arrange / Act
    payload = json.loads(_written_metrics(tmp_path, report).read_text(encoding="utf-8"))

    # Assert
    assert payload["step"] == "develop_support"
    assert isinstance(payload["input_rows"], int) and isinstance(payload["output_rows"], int)
    assert isinstance(payload["duration_s"], float)
    assert payload["generated_at"].endswith("+00:00")
    assert payload["config"]["fingerprint"] == _config().fingerprint
    assert payload["selection"]["rule"]
    assert payload["output_rows"] == report.predictions.height


def test_feature_columns_when_required_then_audit_history_is_computed_not_read():
    # Arrange / Act
    columns = set(required_feature_columns(_config()))

    # Assert
    assert not columns & _AUDIT
    assert {name for name in SUPPORT_MODEL_FEATURES if name not in _AUDIT} <= columns
    assert {"month", "context_not_enriched", "amount_to_threshold_ratio"} <= columns
