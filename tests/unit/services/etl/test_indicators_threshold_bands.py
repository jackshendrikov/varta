import random
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import SecretStr

from varta.domain.features import FEATURES, FeatureSetVersion
from varta.domain.scoring.support import THRESHOLD_BAND_FEATURES, THRESHOLD_RATIO_BAND_EDGES, threshold_band_indicators
from varta.services.etl.indicators import (
    _emitted,
    _parquet_schema,
    build_ind_tender,
    threshold_band_exprs,
    versioned_artifact_path,
)

_ROOT = Path(__file__).resolve().parents[4]
_EXTERNAL = _ROOT / "data" / "external"
_THRESHOLD = 10_000_000
_NAMES = THRESHOLD_BAND_FEATURES
_V3 = FeatureSetVersion.V3
_V4 = FeatureSetVersion.V4

_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_value_kop": pl.Int64,
    "currency": pl.String,
    "threshold_applied_kop": pl.Int64,
    "threshold_applicable": pl.Boolean,
    "threshold_ambiguous": pl.Boolean,
    "value_source": pl.String,
    "n_lots": pl.Int64,
    "disclosure": pl.String,
}

_SILVER_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.String,
    "buyer_id": pl.String,
    "supplier_id": pl.String,
    "cpv2": pl.String,
    "cpv4": pl.String,
    "cpv5": pl.String,
    "currency": pl.String,
    "regime_date": pl.Date,
    "category": pl.String,
    "procurement_method_type": pl.String,
    "procuring_entity_kind": pl.String,
    "procuring_entity_region": pl.String,
    "tender_value_kop": pl.Int64,
    "award_value_kop": pl.Int64,
    "value_source": pl.String,
    "n_lots": pl.Int64,
    "contract_date_signed": pl.Date,
    "published_date": pl.Datetime("us", "UTC"),
    "supplier_region": pl.String,
    "segment": pl.String,
    "threshold_ambiguous": pl.Boolean,
    "threshold_applied_kop": pl.Int64,
    "threshold_applicable": pl.Boolean,
    "disclosure": pl.String,
    "enriched": pl.Boolean,
}


def _row(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "tender_value_kop": 4_000_000,
        "currency": "UAH",
        "threshold_applied_kop": _THRESHOLD,
        "threshold_applicable": True,
        "threshold_ambiguous": False,
        "value_source": "tender",
        "n_lots": 0,
        "disclosure": "mandatory",
    }
    return base | overrides


def _bands(rows: list[dict[str, Any]]) -> list[dict[str, int | None]]:
    frame = pl.DataFrame(rows, schema=_SCHEMA).select(*threshold_band_exprs())
    return frame.to_dicts()


def _expected(value: int | None, threshold: int | None, *, applicable: bool = True) -> dict[str, int]:
    return threshold_band_indicators(value, threshold, applicable=applicable)


def test_threshold_band_exprs_when_called_then_names_follow_domain_order_and_dtype_int8() -> None:
    frame = pl.DataFrame([_row()], schema=_SCHEMA).select(*threshold_band_exprs())

    assert frame.columns == list(_NAMES)
    assert all(dtype == pl.Int8 for dtype in frame.schema.values())


@pytest.mark.parametrize(
    ("value", "band"),
    [
        (0, "threshold_band_lt_0_90"),
        (8_999_999, "threshold_band_lt_0_90"),
        (9_000_000, "threshold_band_0_90_1_00"),
        (9_999_999, "threshold_band_0_90_1_00"),
        (10_000_000, "threshold_band_1_00_1_10"),
        (10_999_999, "threshold_band_1_00_1_10"),
        (11_000_000, "threshold_band_1_10_1_25"),
        (12_499_999, "threshold_band_1_10_1_25"),
        (12_500_000, "threshold_band_1_25_1_50"),
        (14_999_999, "threshold_band_1_25_1_50"),
        (15_000_000, "threshold_band_ge_1_50"),
        (999_999_999_999, "threshold_band_ge_1_50"),
    ],
)
def test_threshold_band_exprs_when_value_on_or_beside_edge_then_left_closed_band_and_matches_domain(
    value: int, band: str
) -> None:
    [actual] = _bands([_row(tender_value_kop=value)])

    assert actual == {name: int(name == band) for name in _NAMES}
    assert actual == _expected(value, _THRESHOLD)


def test_threshold_band_exprs_when_threshold_not_multiple_of_ten_then_edge_exact_without_float() -> None:
    threshold = 3
    # 0,9 * 3 = 2,7: 2 лежить нижче межі, 3 - у смузі [0,9; 1,0)
    actual = _bands(
        [
            _row(tender_value_kop=2, threshold_applied_kop=threshold),
            _row(tender_value_kop=3, threshold_applied_kop=threshold),
        ]
    )

    assert actual[0] == _expected(2, threshold)
    assert actual[1] == _expected(3, threshold)
    assert actual[0]["threshold_band_lt_0_90"] == 1
    assert actual[1]["threshold_band_1_00_1_10"] == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"threshold_applied_kop": None},
        {"threshold_applied_kop": 0},
        {"threshold_applied_kop": -1},
        {"threshold_applicable": False},
        {"threshold_applicable": None},
        {"currency": "USD"},
        {"currency": None},
        {"tender_value_kop": None},
        {"tender_value_kop": -1},
        {"threshold_ambiguous": True},
        {"value_source": "lot", "n_lots": 3},
        {"disclosure": "deferred"},
    ],
)
def test_threshold_band_exprs_when_threshold_or_amount_unusable_then_all_six_bands_zero(
    overrides: dict[str, Any],
) -> None:
    [actual] = _bands([_row(**({"tender_value_kop": 12_000_000} | overrides))])

    assert actual == dict.fromkeys(_NAMES, 0)


def test_threshold_band_exprs_when_null_flags_then_band_still_assigned_like_ratio() -> None:
    [actual] = _bands([_row(tender_value_kop=12_000_000, threshold_ambiguous=None, n_lots=None, disclosure=None)])

    assert actual == _expected(12_000_000, _THRESHOLD)


def test_threshold_band_exprs_when_lot_value_with_single_lot_then_band_assigned() -> None:
    [actual] = _bands([_row(tender_value_kop=12_000_000, value_source="lot", n_lots=1)])

    assert actual == _expected(12_000_000, _THRESHOLD)


def test_threshold_band_exprs_when_value_above_int64_headroom_then_no_overflow() -> None:
    value = 9_000_000_000_000_000_000
    [actual] = _bands([_row(tender_value_kop=value, threshold_applied_kop=1)])

    assert actual == _expected(value, 1)


def test_threshold_band_exprs_when_random_rows_then_parity_with_domain_function() -> None:
    rng = random.Random(20261007)
    edges = THRESHOLD_RATIO_BAND_EDGES
    rows: list[dict[str, Any]] = []
    expected: list[dict[str, int]] = []
    for _ in range(3000):
        threshold = rng.choice([None, 0, rng.randint(1, 50), rng.randint(1, 5_000_000_000)])
        applicable = rng.random() < 0.85
        ambiguous = rng.random() < 0.05
        lots = rng.random() < 0.05
        deferred = rng.random() < 0.05
        if threshold is not None and threshold > 0 and rng.random() < 0.6:
            edge = rng.choice(edges)
            base = threshold * edge.numerator // edge.denominator
            value: int | None = max(0, base + rng.choice([-1, 0, 0, 1]))
        else:
            value = rng.choice([None, rng.randint(0, 6_000_000_000)])
        rows.append(
            _row(
                tender_value_kop=value,
                threshold_applied_kop=threshold,
                threshold_applicable=applicable,
                threshold_ambiguous=ambiguous,
                value_source="lot" if lots else "tender",
                n_lots=3 if lots else 0,
                disclosure="deferred" if deferred else "mandatory",
            )
        )
        usable = applicable and not ambiguous and not lots and not deferred
        expected.append(_expected(value, threshold, applicable=usable))

    actual = _bands(rows)

    assert actual == expected
    assert all(sum(row.values()) <= 1 for row in actual)


def test_emitted_when_v4_then_adds_six_threshold_bands_and_v3_does_not_have_them() -> None:
    v3, v4 = set(_emitted(_V3)), set(_emitted(_V4))

    assert v4 - v3 == set(_NAMES)
    assert not v3 & set(_NAMES)
    assert all(FEATURES[name].since is _V4 for name in _NAMES)
    assert all(_parquet_schema(_V4)[name] == pl.Int8 for name in _NAMES)


def _silver_rows() -> list[dict[str, Any]]:
    rng = random.Random(11)
    rows: list[dict[str, Any]] = []
    for idx in range(60):
        rows.append(
            {
                "id": f"t{idx}",
                "buyer_id": f"{rng.randint(1, 4)}0000000",
                "supplier_id": f"2000000{rng.randint(1, 4)}",
                "cpv2": "45",
                "cpv4": "4500",
                "cpv5": "45000",
                "currency": rng.choice(["UAH", "UAH", "USD"]),
                "regime_date": date(2023, rng.randint(1, 12), rng.randint(1, 28)),
                "category": "goods",
                "procurement_method_type": "reporting",
                "procuring_entity_kind": "general",
                "procuring_entity_region": "м. Київ",
                "tender_value_kop": rng.choice([None, rng.randint(0, 20_000_000)]),
                "award_value_kop": 1_000_000,
                "value_source": "tender",
                "n_lots": 0,
                "contract_date_signed": None,
                "published_date": datetime(2023, 6, 1, 9, tzinfo=UTC),
                "supplier_region": "Львівська область",
                "segment": "A",
                "threshold_ambiguous": False,
                "threshold_applied_kop": rng.choice([None, 0, _THRESHOLD]),
                "threshold_applicable": rng.choice([True, False]),
                "disclosure": rng.choice(["mandatory", "voluntary", "deferred"]),
                "enriched": True,
            }
        )
    return rows


def _build(tmp_path: Path, silver: Path, version: FeatureSetVersion) -> pl.DataFrame:
    out = versioned_artifact_path(tmp_path / "gold" / "indicators.parquet", version)
    build_ind_tender(
        silver,
        _EXTERNAL,
        _ROOT / "sql" / "indicators_splitting.sql",
        _ROOT / "sql" / "indicators_concentration.sql",
        out,
        versioned_artifact_path(tmp_path / "models" / "scaler_t.json", version),
        tmp_path / "registry.md",
        train_start=date(2022, 10, 19),
        train_end=date(2024, 12, 31),
        concentration_window_days=365,
        scaler_version="t",
        pii_hash_pepper=SecretStr("test-pepper"),
        feature_set_version=version,
    )
    return pl.read_parquet(out).sort("tender_id")


def test_build_ind_tender_when_v4_then_bands_match_domain_and_v3_columns_are_unchanged(tmp_path: Path) -> None:
    rows = _silver_rows()
    silver = tmp_path / "silver.parquet"
    pl.DataFrame(rows, schema=_SILVER_SCHEMA).write_parquet(silver)

    v3 = _build(tmp_path, silver, _V3)
    v4 = _build(tmp_path, silver, _V4)

    assert set(v4.columns) - set(v3.columns) == set(_NAMES)
    assert v4.select(v3.columns).equals(v3)
    by_id = {row["tender_id"]: row for row in v4.iter_rows(named=True)}
    for row in rows:
        usable = row["currency"] == "UAH" and row["threshold_applicable"] and row["disclosure"] != "deferred"
        expected = _expected(row["tender_value_kop"], row["threshold_applied_kop"], applicable=usable)
        assert {name: by_id[row["id"]][name] for name in _NAMES} == expected, row["id"]
    assert all(v4.schema[name] == pl.Int8 for name in _NAMES)
    assert v4.select(_NAMES).null_count().row(0) == (0,) * len(_NAMES)
