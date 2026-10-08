from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from varta.core.exceptions import IngestError, ScoringError
from varta.domain.features import FEATURES, FeatureDtype
from varta.domain.scoring.support import THRESHOLD_BAND_FEATURES, ModelSupport
from varta.services.analysis.model_development.support import (
    SUPPORT_CANDIDATES_PATH,
    SupportInputPaths,
    build_population_source,
    build_support_development_report,
    load_support_candidates,
    required_feature_columns,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DETAIL_SCHEMA: dict[str, Any] = {
    "monitoring_id": pl.String,
    "tender_id": pl.String,
    "status": pl.String,
    "violation_occurred": pl.Boolean,
    "violation_types": pl.List(pl.String),
    "conclusion_published_at": pl.Datetime("us", "UTC"),
    "exclusion_reason": pl.String,
}


def _silver(buyer_ids: list[Any] | None = None) -> pl.DataFrame:
    """Три процедури: дві сегмента A (95 % і 130 % порога) й одна сегмента B."""
    return pl.DataFrame(
        {
            "id": ["a1", "a2", "b1"],
            "segment": ["A", "A", "B"],
            "regime_date": [date(2024, 2, 1), date(2024, 2, 2), date(2024, 2, 3)],
            "buyer_id": buyer_ids if buyer_ids is not None else ["00000001", "00000002", "00000001"],
            "tender_value_kop": [9_500_000, 13_000_000, 9_500_000],
            "currency": ["UAH", "UAH", "UAH"],
            "disclosure": ["mandatory", "mandatory", "mandatory"],
            "value_source": ["tender", "tender", "tender"],
            "n_lots": [1, 1, 1],
            "threshold_ambiguous": [False, False, False],
            "threshold_applied_kop": [10_000_000, 10_000_000, 10_000_000],
            "threshold_applicable": [True, True, True],
        },
        schema_overrides={"tender_value_kop": pl.Int64, "threshold_applied_kop": pl.Int64, "n_lots": pl.Int64},
    )


def _paths(tmp_path: Path, buyer_ids: list[Any] | None = None) -> SupportInputPaths:
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)
    columns = [name for name in required_feature_columns(config) if name not in set(THRESHOLD_BAND_FEATURES)]
    indicators = pl.DataFrame(
        {
            "tender_id": ["a1", "a2", "b1"],
            **{
                name: [3, 4, 5] if FEATURES[name].dtype is FeatureDtype.CATEGORICAL else [1.0, 2.0, 3.0]
                for name in columns
            },
        }
    )
    silver = tmp_path / "silver.parquet"
    _silver(buyer_ids).write_parquet(silver)
    indicators_path = tmp_path / "indicators_v3.parquet"
    indicators.write_parquet(indicators_path)
    details = tmp_path / "details.parquet"
    pl.DataFrame(
        [
            {
                "monitoring_id": "m1",
                "tender_id": "b1",
                "status": "addressed",
                "violation_occurred": True,
                "violation_types": ["other"],
                "conclusion_published_at": datetime(2023, 6, 1, tzinfo=UTC),
                "exclusion_reason": None,
            }
        ],
        schema=_DETAIL_SCHEMA,
    ).write_parquet(details)
    return SupportInputPaths(
        silver=silver,
        indicators=indicators_path,
        labels=tmp_path / "labels.parquet",
        label_details=details,
        audit_history_details=details,
        audit_violation_mapping=_REPO_ROOT / "config" / "audit_violation_types_v1.csv",
        competition_mapping=_REPO_ROOT / "config" / "audit_violation_types_v2.csv",
        candidates_config=SUPPORT_CANDIDATES_PATH,
    )


def test_population_when_built_from_parquet_then_segment_a_with_bands_from_silver(tmp_path: Path):
    # Arrange
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)
    source = build_population_source(_paths(tmp_path), config)

    # Act
    frame = source.ranking(date(2024, 1, 1), date(2024, 12, 31), ModelSupport(0, 10**12))

    # Assert: сегмент B не читається, смуга - точне відношення суми до порога
    assert frame.get_column("tender_id").to_list() == ["a1", "a2"]
    assert frame.get_column("threshold_band_0_90_1_00").to_list() == [1, 0]
    assert frame.get_column("threshold_band_1_25_1_50").to_list() == [0, 1]
    assert frame.select(THRESHOLD_BAND_FEATURES).sum_horizontal().to_list() == [1, 1]


def test_population_when_labeled_rows_read_then_audit_history_computed_on_procedure_date(tmp_path: Path):
    # Arrange
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)
    source = build_population_source(_paths(tmp_path), config)

    # Act
    frame = source.labeled(["a1", "a2"], start=date(2022, 10, 19), end=date(2024, 12, 31))

    # Assert: висновок щодо b1 від 2023-06-01 належить замовнику 00000001 і передує процедурі a1
    known = dict(zip(frame.get_column("tender_id"), frame.get_column("audit_published_conclusions_365d"), strict=True))
    assert known == {"a1": 1, "a2": 0}


def test_population_when_edrpou_lost_leading_zero_then_padded_and_history_still_joined(tmp_path: Path):
    # Arrange: silver зберіг ЄДРПОУ 01234567 цілим числом, тож провідний нуль загублено
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)
    source = build_population_source(_paths(tmp_path, buyer_ids=[1_234_567, 2, 1_234_567]), config)

    # Act
    frame = source.labeled(["a1", "a2"], start=date(2022, 10, 19), end=date(2024, 12, 31))

    # Assert: обидві сторони з'єднання історії мають той самий восьмизначний код
    assert frame.get_column("buyer_id").to_list() == ["01234567", "00000002"]
    known = dict(zip(frame.get_column("tender_id"), frame.get_column("audit_published_conclusions_365d"), strict=True))
    assert known == {"a1": 1, "a2": 0}


def test_build_when_frozen_input_hash_differs_then_scoring_error_before_reading(tmp_path: Path):
    # Arrange
    paths = _paths(tmp_path)
    (tmp_path / "labels.parquet").write_bytes(b"not a parquet")
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)

    # Act / Assert
    with pytest.raises(ScoringError, match="silver"):
        build_support_development_report(paths, config)


def test_build_when_input_absent_then_ingest_error(tmp_path: Path):
    # Arrange
    paths = _paths(tmp_path)
    config = load_support_candidates(SUPPORT_CANDIDATES_PATH, repo_root=_REPO_ROOT)

    # Act / Assert
    with pytest.raises(IngestError, match="labels"):
        build_support_development_report(paths, config)
