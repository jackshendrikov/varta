import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from tests.unit.domain.test_scoring_support_artifact import _artifact
from varta.core.exceptions import ScoringError
from varta.domain.scoring.support import ModelSupport
from varta.domain.scoring.support_artifact import SupportArtifact
from varta.services.analysis.scoring.top_k_acceptance import read_support_bounds
from varta.services.analysis.support_scorer import (
    build_run_manifest,
    is_current,
    kopiyky_to_uah,
    persist_support_artifact,
    support_bounds_uah,
)
from varta.services.etl._product_models import ProductModel
from varta.services.etl.product_views import _dataset_id, inventory_product_sources

_EXTERNAL = (
    "dk021_uk.json",
    "ua_regions.json",
    "cpv_category_map.csv",
    "standards_LICENSE.txt",
    "dimension_sources.json",
    "thresholds.csv",
    "edrpou_validation.csv",
    "edrpou_placeholders.csv",
)
_NOW = datetime(2026, 10, 7, 12, 0, tzinfo=UTC)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _workspace(root: Path) -> tuple[dict[str, Path], SupportArtifact]:
    """Каталог із входами продуктової збірки й артефакт, заморожений саме на цих файлах."""
    files = {
        "silver": root / "data" / "silver" / "tenders.parquet",
        "mart": root / "data" / "gold" / "support_v2" / "mart_tender.parquet",
        "indicators": root / "data" / "gold" / "indicators_v4.parquet",
        "audit_history_details": root / "data" / "bronze" / "audit" / "details.parquet",
        "artifact": root / "models" / "scorer_additive_context_support_v2.json",
        "vocabulary": root / "models" / "category_vocabulary_v6_v4.json",
    }
    for name, path in files.items():
        if name != "artifact":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
    base = _artifact()
    scorer = replace(
        base.scorer,
        input_sha256={
            "silver": _sha(files["silver"]),
            "indicators": _sha(files["indicators"]),
            "audit_history_details": _sha(files["audit_history_details"]),
        },
        category_vocabulary_sha256=_sha(files["vocabulary"]),
    )
    artifact = SupportArtifact(scorer=scorer, support=base.support)
    persist_support_artifact(artifact, files["artifact"])
    return files, artifact


def _external(root: Path) -> None:
    external = root / "data" / "external"
    external.mkdir(parents=True, exist_ok=True)
    for name in _EXTERNAL:
        (external / name).write_text(name, encoding="utf-8")
    snapshot = root / "reports" / "metrics" / "data_snapshot_manifest.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    inputs = {f"external/{name}": _sha(external / name) for name in ("thresholds.csv", "edrpou_validation.csv")}
    snapshot.write_text(json.dumps({"identity": {"inputs": inputs}}), encoding="utf-8")


def _manifest(root: Path, files: dict[str, Path], artifact: SupportArtifact) -> Path:
    payload = build_run_manifest(
        artifact, files, git_sha="a" * 40, git_dirty=False, generated_at=_NOW, scoring={"n_scored": 1}
    )
    path = root / "reports" / "metrics" / "support_run_manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_run_manifest_when_inputs_match_artifact_then_product_inventory_accepts_it(tmp_path: Path):
    # Arrange
    files, artifact = _workspace(tmp_path)
    _external(tmp_path)

    # Act
    manifest = _manifest(tmp_path, files, artifact)
    sources = inventory_product_sources(tmp_path, manifest)

    # Assert: вузли продуктової збірки вказують на файли v4, а модель - на артефакт області підтримки
    assert sources.artifacts["model"].path == files["artifact"]
    assert sources.artifacts["model"].sha256 == _sha(files["artifact"])
    assert sources.artifacts["features"].path == files["indicators"]
    assert sources.artifacts["mart"].path == files["mart"]
    assert sources.artifacts["vocabulary"].sha256 == artifact.scorer.category_vocabulary_sha256


def test_dataset_id_when_artifact_changes_then_identity_of_product_set_changes(tmp_path: Path):
    # Arrange
    files, artifact = _workspace(tmp_path)
    _external(tmp_path)
    before = inventory_product_sources(tmp_path, _manifest(tmp_path, files, artifact))
    hashes = {name: item.sha256 for name, item in before.artifacts.items()}

    # Act: той самий склад даних, але інші коефіцієнти
    changed = replace(artifact, scorer=replace(artifact.scorer, intercept=artifact.scorer.intercept + 0.01))
    persist_support_artifact(changed, files["artifact"])
    after = inventory_product_sources(tmp_path, _manifest(tmp_path, files, changed))

    # Assert
    assert after.artifacts["model"].sha256 != before.artifacts["model"].sha256
    assert _dataset_id({name: item.sha256 for name, item in after.artifacts.items()}, "b" * 64) != _dataset_id(
        hashes, "b" * 64
    )


def test_run_manifest_when_indicators_changed_after_freeze_then_scoring_error(tmp_path: Path):
    # Arrange
    files, artifact = _workspace(tmp_path)
    files["indicators"].write_bytes(b"recomputed")

    # Act / Assert
    with pytest.raises(ScoringError, match="indicators_match_artifact"):
        build_run_manifest(artifact, files, git_sha="", git_dirty=False, generated_at=_NOW, scoring={})


def test_run_manifest_when_vocabulary_differs_from_frozen_then_scoring_error(tmp_path: Path):
    # Arrange
    files, artifact = _workspace(tmp_path)
    files["vocabulary"].write_bytes(b"shifted codes")

    # Act / Assert
    with pytest.raises(ScoringError, match="vocabulary_matches_artifact"):
        build_run_manifest(artifact, files, git_sha="", git_dirty=False, generated_at=_NOW, scoring={})


def test_artifact_file_when_read_by_product_readers_then_model_metadata_and_bounds_available(tmp_path: Path):
    # Arrange
    files, artifact = _workspace(tmp_path)

    # Act
    model = ProductModel.model_validate_json(files["artifact"].read_text(encoding="utf-8"))
    bounds = read_support_bounds(files["artifact"])

    # Assert
    assert model.model_id == "additive_context_support_v2"
    assert model.feature_names == list(artifact.scorer.feature_names)
    assert (model.training_window.start, model.training_window.end) == (
        artifact.scorer.train_start,
        artifact.scorer.train_end,
    )
    assert bounds == (artifact.support.min_value_kop, artifact.support.max_value_kop)


def test_is_current_when_hashes_match_then_true_and_when_output_changed_then_false(tmp_path: Path):
    # Arrange
    output = tmp_path / "scores.parquet"
    output.write_bytes(b"scores")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps({"input_sha256": {"silver": "a" * 64}, "output_sha256": {"scores": _sha(output)}}), encoding="utf-8"
    )

    # Act / Assert
    assert is_current(metrics, {"silver": "a" * 64}, {"scores": output}) is True
    assert is_current(metrics, {"silver": "b" * 64}, {"scores": output}) is False
    output.write_bytes(b"edited")
    assert is_current(metrics, {"silver": "a" * 64}, {"scores": output}) is False
    assert is_current(tmp_path / "absent.json", {}, {"scores": output}) is False


def test_bounds_in_uah_when_converted_from_kopiyky_then_exact_decimal_without_float():
    # Arrange
    support = ModelSupport(min_value_kop=5_000_001, max_value_kop=2_000_000_099)

    # Act
    low, high = support_bounds_uah(support)

    # Assert
    assert (low, high) == (Decimal("50000.01"), Decimal("20000000.99"))
    assert kopiyky_to_uah(1) == Decimal("0.01")
    assert isinstance(low, Decimal)
