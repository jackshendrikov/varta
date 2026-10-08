import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.unit.domain.test_scoring_support_artifact import _artifact
from varta.cli import support as support_cli
from varta.cli.etl import _indicator_report_paths
from varta.cli.main import app
from varta.core.config import get_settings
from varta.domain.features import FeatureSetVersion
from varta.domain.scoring.support_artifact import SupportArtifact
from varta.services.analysis.model_development.support import (
    SupportCandidateConfig,
    file_sha256,
    load_support_candidates,
    support_output_paths,
)
from varta.services.analysis.support_scorer import (
    BootstrapReplica,
    SupportBootstrap,
    SupportFreezeInputs,
    SupportScorerReport,
    SupportScoringReport,
    freeze_input_digests,
    load_support_bootstrap,
    persist_support_artifact,
    persist_support_bootstrap,
)
from varta.services.etl.gold import GoldReport

_FREEZE = ("model", "freeze-support")
_SCORE = ("model", "score-support")
_VIEWS = ("model", "product-views-support")


def _config() -> SupportCandidateConfig:
    return load_support_candidates()


@pytest.fixture
def models_dir(cli_home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Каталог моделей у тимчасовому каркасі: крок не має змоги торкнутися справжнього models/."""
    target = cli_home / "models"
    target.mkdir()
    monkeypatch.setattr(support_cli, "_MODELS_DIR", target)
    return target


def _write(path: Path, content: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _inputs(models: Path, *, same_vocabulary: bool = True) -> SupportFreezeInputs:
    """Мінімальні файли входів: для перевірок до читання даних важливі лише їхні хеші."""
    settings = get_settings()
    paths = support_cli._input_paths(settings)
    for path in (paths.silver, paths.indicators, paths.labels, paths.label_details, paths.audit_history_details):
        _write(path, path.name)
    vocabulary = models / f"category_vocabulary_{settings.pipeline.scaler_version}_v4.json"
    reference = models / f"category_vocabulary_{settings.pipeline.scaler_version}_v3.json"
    _write(vocabulary, "codes")
    _write(reference, "codes" if same_vocabulary else "shifted")
    metrics = support_output_paths(settings.paths.reports_dir).metrics
    return SupportFreezeInputs(paths, vocabulary, reference, metrics)


def _development_report(
    inputs: SupportFreezeInputs, *, status: str, selected: str | None = "c2_no_enrichment_context", recorded: Any = None
) -> Path:
    payload = {
        "config": {"fingerprint": _config().fingerprint},
        "selection": {"status": status, "selected": selected},
        "input_sha256": recorded or {},
    }
    return _write(inputs.development_metrics, json.dumps(payload))


def _reports(root: Path) -> list[str]:
    reports = root / "reports"
    return sorted(path.name for path in reports.rglob("*") if path.is_file()) if reports.exists() else []


def _bootstrap(artifact: SupportArtifact) -> SupportBootstrap:
    """Дві репліки з коефіцієнтами для кожної колонки артефакту."""
    columns = artifact.scorer.output_feature_names
    return SupportBootstrap(
        model_id=artifact.scorer.model_id,
        output_feature_names=columns,
        seed=42,
        n_requested=3,
        n_train_rows=10,
        replicas=(
            BootstrapReplica(1, 0, 0.25, dict.fromkeys(columns, 0.5)),
            BootstrapReplica(2, 2, -0.25, dict.fromkeys(columns, -0.5)),
        ),
        skipped_draws=(1,),
    )


def _scorer_report(artifact: SupportArtifact) -> SupportScorerReport:
    """Звіт заморожування без навчання: перевіряється лише запис файлів кроку."""
    return SupportScorerReport(
        artifact=artifact,
        bootstrap=_bootstrap(artifact),
        candidate="c2_no_enrichment_context",
        config_version="v1",
        config_fingerprint=_config().fingerprint,
        development_metrics_sha256="d" * 64,
        selection_status="selected",
        training_fold_id="reused_2025",
        class_weight="balanced",
        n_labeled_rows=10,
        n_labeled_positive=5,
        n_train_rows=10,
        n_train_positive=5,
        n_model_columns=len(artifact.scorer.output_feature_names),
        n_iter=7,
        converged=True,
        replay_raw_max_abs_diff=0.0,
        replay_score_max_abs_diff=0.0,
        vocabulary_matches_reference=True,
        duration_s=0.1,
        peak_memory_bytes=1,
    )


def test_model_group_when_help_requested_then_freeze_score_and_views_commands_listed_beside_development(cli_home: Path):
    # Arrange / Act
    result = CliRunner().invoke(app, ["model", "--help"])

    # Assert
    assert result.exit_code == 0
    for command in ("develop-support", "freeze-support", "score-support", "product-views-support"):
        assert command in result.output


def test_freeze_support_when_inputs_absent_then_exit_1_and_nothing_written(cli_home: Path, models_dir: Path):
    # Arrange / Act
    result = CliRunner().invoke(app, list(_FREEZE))

    # Assert
    assert result.exit_code == 1
    assert "Не знайдено вхідних файлів" in result.output
    assert list(models_dir.iterdir()) == []
    assert _reports(cli_home) == []


@pytest.mark.parametrize("status", ["no_candidate", "tie_unresolved"])
def test_freeze_support_when_selection_not_selected_then_typed_error_and_no_artifact(
    cli_home: Path, models_dir: Path, status: str
):
    # Arrange
    inputs = _inputs(models_dir)
    _development_report(inputs, status=status, selected=None)

    # Act
    result = CliRunner().invoke(app, list(_FREEZE))

    # Assert
    assert result.exit_code == 1
    assert "не обрав кандидата" in result.output
    assert list(models_dir.glob("scorer_*")) == []
    assert _reports(cli_home) == ["support_candidates.json"]


def test_freeze_support_when_report_made_under_other_registration_then_refused(cli_home: Path, models_dir: Path):
    # Arrange
    inputs = _inputs(models_dir)
    payload = {"config": {"fingerprint": "0" * 16}, "selection": {"status": "selected", "selected": "c1_full"}}
    _write(inputs.development_metrics, json.dumps(payload))

    # Act
    result = CliRunner().invoke(app, list(_FREEZE))

    # Assert
    assert result.exit_code == 1
    assert "відбиток конфігурації" in result.output
    assert list(models_dir.glob("scorer_*")) == []


def test_freeze_support_when_category_vocabulary_of_v4_differs_from_v3_then_refused(cli_home: Path, models_dir: Path):
    # Arrange
    inputs = _inputs(models_dir, same_vocabulary=False)
    _development_report(inputs, status="selected")

    # Act
    result = CliRunner().invoke(app, list(_FREEZE))

    # Assert
    assert result.exit_code == 1
    assert "словник категорій v4 відрізняється" in result.output
    assert list(models_dir.glob("scorer_*")) == []


def test_freeze_support_when_inputs_changed_since_selection_then_refused(cli_home: Path, models_dir: Path):
    # Arrange
    inputs = _inputs(models_dir)
    _development_report(inputs, status="selected", recorded={"silver": "0" * 64})

    # Act
    result = CliRunner().invoke(app, list(_FREEZE))

    # Assert
    assert result.exit_code == 1
    assert "змінилися після вибору кандидата" in result.output
    assert list(models_dir.glob("scorer_*")) == []


def test_freeze_support_when_fitted_then_bootstrap_written_beside_unchanged_artifact_and_hashed_in_manifest(
    cli_home: Path, models_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    # Arrange
    inputs = _inputs(models_dir)
    _development_report(inputs, status="selected")
    outputs = support_cli._output_paths(get_settings())
    report = _scorer_report(_artifact())
    monkeypatch.setattr(support_cli, "_freeze_support", lambda **_: report)

    # Act
    first = CliRunner().invoke(app, list(_FREEZE))
    second = CliRunner().invoke(app, list(_FREEZE))

    # Assert: артефакт без реплік, репліки окремим файлом, прив'язаним до хешу артефакту
    assert first.exit_code == 0, first.output
    assert "replicas" not in json.loads(outputs.artifact.read_text(encoding="utf-8"))
    assert outputs.bootstrap == models_dir / "scorer_additive_context_support_v2_bootstrap.json"
    assert load_support_bootstrap(outputs.bootstrap, artifact_path=outputs.artifact) == report.bootstrap
    manifest = json.loads(outputs.scorer_manifest.read_text(encoding="utf-8"))
    assert manifest["bootstrap_sha256"] == file_sha256(outputs.bootstrap)
    assert manifest["bootstrap_path"] == str(outputs.bootstrap)
    assert manifest["bootstrap"]["n_replicas"] == 2
    assert manifest["bootstrap"]["skipped_draws"] == [1]
    assert second.exit_code == 0
    assert "уже заморожено" in second.output


def test_freeze_support_when_already_frozen_on_same_inputs_then_nothing_refitted(
    cli_home: Path, models_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    # Arrange
    inputs = _inputs(models_dir)
    _development_report(inputs, status="selected")
    outputs = support_cli._output_paths(get_settings())
    persist_support_artifact(_artifact(), outputs.artifact)
    persist_support_bootstrap(_bootstrap(_artifact()), outputs.bootstrap, artifact_sha256=file_sha256(outputs.artifact))
    manifest = {
        "freeze_inputs_sha256": freeze_input_digests(inputs),
        "artifact_sha256": file_sha256(outputs.artifact),
        "bootstrap_sha256": file_sha256(outputs.bootstrap),
    }
    _write(outputs.scorer_manifest, json.dumps(manifest))
    monkeypatch.setattr(support_cli, "_freeze_support", lambda **_: pytest.fail("перенавчання не мало б запускатися"))
    before = outputs.artifact.read_bytes()

    # Act
    result = CliRunner().invoke(app, list(_FREEZE))

    # Assert
    assert result.exit_code == 0
    assert "уже заморожено" in result.output
    assert outputs.artifact.read_bytes() == before


def test_freeze_support_when_frozen_on_other_inputs_then_refuses_to_overwrite(cli_home: Path, models_dir: Path):
    # Arrange
    inputs = _inputs(models_dir)
    _development_report(inputs, status="selected")
    outputs = support_cli._output_paths(get_settings())
    persist_support_artifact(_artifact(), outputs.artifact)
    manifest = {"freeze_inputs_sha256": {"silver": "0" * 64}, "artifact_sha256": file_sha256(outputs.artifact)}
    _write(outputs.scorer_manifest, json.dumps(manifest))
    before = outputs.artifact.read_bytes()

    # Act
    result = CliRunner().invoke(app, list(_FREEZE))

    # Assert
    assert result.exit_code == 1
    assert "уже заморожено на інших входах" in result.output
    assert outputs.artifact.read_bytes() == before


def test_freeze_support_when_failed_then_run_journaled_with_step_and_git_sha(cli_home: Path, models_dir: Path):
    # Arrange
    inputs = _inputs(models_dir)
    _development_report(inputs, status="no_candidate", selected=None)

    # Act
    CliRunner().invoke(app, list(_FREEZE))

    # Assert
    journal = cli_home / "data" / "meta" / "pipeline_runs.jsonl"
    record = json.loads(journal.read_text(encoding="utf-8").splitlines()[-1])
    assert record["step"] == "freeze_support"
    assert record["status"] == "failed"
    assert "git_sha" in record
    assert record["params"]["candidates_config"].endswith(".json")


def test_score_support_when_artifact_absent_then_exit_1_and_nothing_written(cli_home: Path, models_dir: Path):
    # Arrange / Act
    result = CliRunner().invoke(app, list(_SCORE))

    # Assert
    assert result.exit_code == 1
    assert "Не знайдено вхідних файлів" in result.output
    assert _reports(cli_home) == []
    assert not (cli_home / "data" / "gold").exists()


def test_score_support_when_inputs_differ_from_frozen_then_refused_before_scoring(cli_home: Path, models_dir: Path):
    # Arrange: артефакт заморожено на інших silver/ознаках, ніж лежать на диску
    inputs = _inputs(models_dir)
    settings = get_settings()
    outputs = support_cli._output_paths(settings)
    persist_support_artifact(_artifact(), outputs.artifact)
    persist_support_bootstrap(_bootstrap(_artifact()), outputs.bootstrap, artifact_sha256=file_sha256(outputs.artifact))
    for path in (
        settings.paths.bronze_dir / "tenders.parquet",
        settings.paths.bronze_dir / "census" / "feed_census.parquet",
        settings.paths.bronze_dir / "api" / "accepted" / "tenders.parquet",
    ):
        _write(path)
    assert inputs.paths.silver.exists()

    # Act
    result = CliRunner().invoke(app, list(_SCORE))

    # Assert
    assert result.exit_code == 1
    assert "відрізняються від тих, на яких заморожено модель" in result.output
    assert not outputs.scores.exists()
    assert not outputs.run_manifest.exists()


def test_product_views_support_when_run_manifest_absent_then_exit_1(cli_home: Path, models_dir: Path):
    # Arrange
    outputs = support_cli._output_paths(get_settings())
    persist_support_artifact(_artifact(), outputs.artifact)

    # Act
    result = CliRunner().invoke(app, list(_VIEWS))

    # Assert
    assert result.exit_code == 1
    assert "Не знайдено вхідних файлів" in result.output


def test_product_views_support_when_called_then_bounds_come_from_artifact_in_exact_hryvnias(
    cli_home: Path, models_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    # Arrange
    outputs = support_cli._output_paths(get_settings())
    base = _artifact()
    artifact = replace(base, support=replace(base.support, min_value_kop=5_000_001))
    persist_support_artifact(artifact, outputs.artifact)
    _write(outputs.run_manifest, "{}")
    calls: list[tuple[Any, ...]] = []

    def fake(*args: Any) -> Path:
        calls.append(args)
        return cli_home / "built"

    monkeypatch.setattr(support_cli, "_product_views", fake)

    # Act
    result = CliRunner().invoke(app, [*_VIEWS, "--memory-limit-mb", "512"])

    # Assert: маніфест скорування, типовий вихідний каталог, пам'ять і межі в Decimal
    assert result.exit_code == 0
    (_, manifest, output, memory, low, high) = calls[0]
    assert manifest == outputs.run_manifest
    assert output == cli_home / "data" / "products"
    assert memory == 512
    assert (low, high) == (Decimal("50000.01"), Decimal("20000000.00"))


def _frozen_workspace(models: Path) -> Any:
    """Артефакт, заморожений на файлах, що лежать у тимчасовому каркасі, і всі входи кроку скорування."""
    inputs = _inputs(models)
    settings = get_settings()
    outputs = support_cli._output_paths(settings)
    for path in (
        settings.paths.bronze_dir / "tenders.parquet",
        settings.paths.bronze_dir / "census" / "feed_census.parquet",
        settings.paths.bronze_dir / "api" / "accepted" / "tenders.parquet",
    ):
        _write(path)
    base = _artifact()
    scorer = replace(
        base.scorer,
        input_sha256={
            "silver": file_sha256(inputs.paths.silver),
            "indicators": file_sha256(inputs.paths.indicators),
            "audit_history_details": file_sha256(inputs.paths.audit_history_details),
        },
        category_vocabulary_sha256=file_sha256(inputs.vocabulary),
    )
    frozen = replace(base, scorer=scorer)
    persist_support_artifact(frozen, outputs.artifact)
    persist_support_bootstrap(_bootstrap(frozen), outputs.bootstrap, artifact_sha256=file_sha256(outputs.artifact))
    return inputs, outputs


def _fake_steps(monkeypatch: pytest.MonkeyPatch, received: dict[str, Any] | None = None) -> list[str]:
    """Підміна важких кроків: перевіряється лише оркестрація, а саме скорування й gold покриті окремо."""
    calls: list[str] = []

    def score(**kwargs: Any) -> SupportScoringReport:
        calls.append("score")
        if received is not None:
            received.update(kwargs)
        for name in ("output", "diagnostics", "replicas"):
            Path(kwargs[name]).parent.mkdir(parents=True, exist_ok=True)
            Path(kwargs[name]).write_bytes(name.encode())
        return SupportScoringReport(
            model_id="additive_context_support_v2",
            n_population=10,
            n_scored=4,
            n_by_reason={"outside_model_support": 6},
            population_value_kop=1000,
            scored_value_kop=400,
            score_min=0.2,
            score_median=0.5,
            score_max=0.9,
            n_distinct_scores=4,
            n_replicas=2,
            n_no_prior_and_censored=1,
            duration_s=0.1,
            peak_memory_bytes=1,
        )

    def gold(silver: Path, bronze: Path, scores: Path, census: Path, api: Path, ext: Path, out: Path, sql: Path) -> Any:
        calls.append("gold")
        out.mkdir(parents=True, exist_ok=True)
        (out / "mart_tender.parquet").write_bytes(b"mart")
        return GoldReport(10, 6, 0.6, 0, 0, 0, 0, 0, {}, 0.1)

    monkeypatch.setattr(support_cli, "_score_support", score)
    monkeypatch.setattr(support_cli, "_gold_support", gold)
    return calls


def test_score_support_when_run_then_set_built_beside_frozen_gold_with_manifests_and_second_run_skipped(
    cli_home: Path, models_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    # Arrange
    _, outputs = _frozen_workspace(models_dir)
    received: dict[str, Any] = {}
    calls = _fake_steps(monkeypatch, received)

    # Act
    first = CliRunner().invoke(app, list(_SCORE))
    second = CliRunner().invoke(app, list(_SCORE))

    # Assert: scores і mart лише в окремому каталозі, корінь gold не змінено, другий запуск нічого не рахує
    assert first.exit_code == 0, first.output
    assert second.exit_code == 0
    assert calls == ["score", "gold"]
    assert "без змін" in second.output
    assert sorted(path.name for path in (cli_home / "data" / "gold").iterdir()) == [
        "indicators_v4.parquet",
        "support_v2",
    ]
    assert (received["bootstrap"], received["diagnostics"], received["replicas"]) == (
        outputs.bootstrap,
        outputs.gold_dir / "support_diagnostics.parquet",
        outputs.gold_dir / "support_replicas.parquet",
    )
    metrics = json.loads(outputs.scoring_metrics.read_text(encoding="utf-8"))
    assert metrics["scoring"]["n_scored"] == 4
    assert metrics["input_sha256"]["bootstrap"] == file_sha256(outputs.bootstrap)
    assert metrics["output_sha256"].keys() == {"scores", "mart", "diagnostics", "replicas"}
    run = json.loads(outputs.run_manifest.read_text(encoding="utf-8"))
    assert run["accepted"] is True
    assert run["data_nodes"]["scorer_artifact"]["sha256"] == file_sha256(outputs.artifact)
    assert Path(run["data_nodes"]["mart_tender_parquet"]["path"]) == outputs.gold_dir / "mart_tender.parquet"


def test_score_support_when_input_changed_after_first_run_then_rescored(
    cli_home: Path, models_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    # Arrange
    _, outputs = _frozen_workspace(models_dir)
    calls = _fake_steps(monkeypatch)
    CliRunner().invoke(app, list(_SCORE))
    census = get_settings().paths.bronze_dir / "census" / "feed_census.parquet"
    census.write_text("new census", encoding="utf-8")

    # Act
    result = CliRunner().invoke(app, list(_SCORE))

    # Assert
    assert result.exit_code == 0
    assert calls == ["score", "gold", "score", "gold"]
    assert outputs.run_manifest.exists()


def test_score_support_when_acceptance_input_deleted_after_run_then_rescored(
    cli_home: Path, models_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    # Arrange
    _, outputs = _frozen_workspace(models_dir)
    calls = _fake_steps(monkeypatch)
    CliRunner().invoke(app, list(_SCORE))
    outputs.replicas.unlink()

    # Act
    result = CliRunner().invoke(app, list(_SCORE))

    # Assert
    assert result.exit_code == 0
    assert calls == ["score", "gold", "score", "gold"]
    assert outputs.replicas.exists()


def test_score_support_when_bootstrap_fitted_for_other_artifact_then_refused_before_scoring(
    cli_home: Path, models_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    # Arrange: репліки лишилися від попереднього заморожування іншого артефакту
    _, outputs = _frozen_workspace(models_dir)
    persist_support_bootstrap(_bootstrap(_artifact()), outputs.bootstrap, artifact_sha256="0" * 64)
    calls = _fake_steps(monkeypatch)

    # Act
    result = CliRunner().invoke(app, list(_SCORE))

    # Assert
    assert result.exit_code == 1
    assert "freeze-support" in result.output
    assert calls == []
    assert not outputs.scores.exists()


def test_indicator_report_paths_when_v4_then_reports_versioned_and_v3_reports_untouched(cli_home: Path):
    # Arrange
    settings = get_settings()

    # Act
    v3 = _indicator_report_paths(settings, FeatureSetVersion.V3)
    v4 = _indicator_report_paths(settings, FeatureSetVersion.V4)

    # Assert: звіти v4 лежать поруч зі звітами v3 під власними іменами
    assert [path.name for path in v3] == ["feature_coverage.json", "dating_sensitivity.json", "dating_sensitivity.md"]
    assert [path.name for path in v4] == [
        "feature_coverage_v4.json",
        "dating_sensitivity_v4.json",
        "dating_sensitivity_v4.md",
    ]
    assert not set(v3) & set(v4)
