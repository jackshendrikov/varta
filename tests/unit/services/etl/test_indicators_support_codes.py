import hashlib
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from varta.domain.scoring.support import THRESHOLD_BAND_FEATURES
from varta.services.etl.indicators import _context_frame, _fit_vocabularies, _write_vocabularies

_CATEGORICAL = (
    "category_code",
    "cpv2_code",
    "cpv4_code",
    "method_code",
    "entity_kind_code",
    "disclosure_code",
    "month",
    "buyer_region_code",
)
_TRAIN = (date(2022, 10, 19), date(2024, 12, 31))


def _silver(path: Path) -> pl.LazyFrame:
    """Сім процедур із різними категоріями, регіонами й місяцями; одна не збагачена, одна без регіону."""
    rows: list[dict[str, Any]] = []
    for index in range(7):
        rows.append(
            {
                "id": f"t{index}",
                "regime_date": date(2023, 1 + index, 5),
                "currency": "UAH",
                "tender_value_kop": 9_500_000 + index * 1_000_000,
                "value_source": "tender",
                "n_lots": 1,
                "threshold_ambiguous": False,
                "threshold_applied_kop": 10_000_000,
                "threshold_applicable": True,
                "enriched": index != 3,
                "category": ["goods", "works", "services"][index % 3],
                "cpv2": [3, 45, 9][index % 3],
                "cpv4": [3_000 + index, 4_500, 900 + index][index % 3],
                "procurement_method_type": ["reporting", "negotiation"][index % 2],
                "procuring_entity_kind": ["general", "special", None][index % 3],
                "procuring_entity_region": None if index == 5 else f"region_{index % 2}",
                "disclosure": "mandatory" if index % 2 else "voluntary",
            }
        )
    frame = pl.DataFrame(rows, schema_overrides={"n_lots": pl.Int64, "tender_value_kop": pl.Int64})
    frame.write_parquet(path)
    return pl.scan_parquet(path)


def test_context_frame_when_threshold_bands_requested_then_category_codes_unchanged(tmp_path: Path):
    # Arrange
    silver_path = tmp_path / "silver.parquet"
    vocabularies = _fit_vocabularies(_silver(silver_path), *_TRAIN, "v6")

    # Act
    legacy = _context_frame(silver_path, vocabularies)
    extended = _context_frame(silver_path, vocabularies, with_threshold_bands=True)

    # Assert: смуги лише додають колонки; коди категорій v4 збігаються з v3 рядок у рядок
    assert not set(THRESHOLD_BAND_FEATURES) & set(legacy.columns)
    assert set(THRESHOLD_BAND_FEATURES) <= set(extended.columns)
    assert extended.select("tender_id", *_CATEGORICAL).equals(legacy.select("tender_id", *_CATEGORICAL))
    assert extended.select("tender_id", "log_amount", "amount_to_threshold_ratio").equals(
        legacy.select("tender_id", "log_amount", "amount_to_threshold_ratio")
    )


def test_vocabularies_when_fitted_for_either_feature_set_then_files_byte_identical(tmp_path: Path):
    # Arrange: словник залежить лише від silver, вікна навчання та версії масштабу, а не від версії набору ознак
    lazy = _silver(tmp_path / "silver.parquet")

    # Act
    for version in ("v3", "v4"):
        _write_vocabularies(tmp_path / f"vocabulary_{version}.json", _fit_vocabularies(lazy, *_TRAIN, "v6"))

    # Assert: на цій рівності тримається перевірка словників під час заморожування й скорування
    digests = {
        version: hashlib.sha256((tmp_path / f"vocabulary_{version}.json").read_bytes()).hexdigest()
        for version in ("v3", "v4")
    }
    assert digests["v3"] == digests["v4"]


def test_vocabularies_when_training_window_differs_then_files_differ(tmp_path: Path):
    # Arrange
    lazy = _silver(tmp_path / "silver.parquet")

    # Act
    _write_vocabularies(tmp_path / "full.json", _fit_vocabularies(lazy, *_TRAIN, "v6"))
    _write_vocabularies(tmp_path / "short.json", _fit_vocabularies(lazy, date(2023, 1, 1), date(2023, 2, 28), "v6"))

    # Assert: негативний контроль - збіг хешів не вироджений
    assert (tmp_path / "full.json").read_bytes() != (tmp_path / "short.json").read_bytes()
