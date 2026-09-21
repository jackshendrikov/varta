import hashlib
import hmac
import json
from datetime import UTC, date, datetime
from math import log1p
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import SecretStr

from varta.core.exceptions import IngestError, SchemaError
from varta.domain.features import FEATURES, RESERVED_CATEGORY_CODES, CategoryState, FeatureDtype, FeatureSetVersion
from varta.domain.indicators.context import amount_to_threshold_ratio
from varta.domain.indicators.supplier_history import SupplierObservation, left_censor_window, observed_history
from varta.domain.thresholds import ThresholdResolver
from varta.services.etl.external import load_threshold_rows
from varta.services.etl.indicators import (
    _emitted,
    _parquet_schema,
    build_feature_coverage,
    build_ind_tender,
    versioned_artifact_path,
)

_PEPPER_TEXT = "test-pepper"
_HASHED_ZERO = hmac.new(_PEPPER_TEXT.encode(), (b"0" * 10), hashlib.sha256).hexdigest()
_ROOT = Path(__file__).resolve().parents[4]
_EXTERNAL = _ROOT / "data" / "external"
_SPLIT_SQL = _ROOT / "sql" / "indicators_splitting.sql"
_CONC_SQL = _ROOT / "sql" / "indicators_concentration.sql"
_TRAIN_START = date(2022, 10, 19)
_TRAIN_END = date(2024, 12, 31)
_V2 = FeatureSetVersion.V2
_UNKNOWN = RESERVED_CATEGORY_CODES[CategoryState.UNKNOWN]
_NOT_ENRICHED = RESERVED_CATEGORY_CODES[CategoryState.NOT_ENRICHED]
_ABSENT = RESERVED_CATEGORY_CODES[CategoryState.ABSENT]

_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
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
        "id": "t",
        "buyer_id": "10000000",
        "supplier_id": "20000001",
        "cpv2": "45",
        "cpv4": "4500",
        "cpv5": "45000",
        "currency": "UAH",
        "regime_date": date(2023, 6, 1),
        "category": "goods",
        "procurement_method_type": "reporting",
        "procuring_entity_kind": "general",
        "procuring_entity_region": "м. Київ",
        "tender_value_kop": 4_000_000,
        "award_value_kop": 4_000_000,
        "value_source": "tender",
        "n_lots": 0,
        "contract_date_signed": None,
        "published_date": datetime(2023, 6, 1, 9, tzinfo=UTC),
        "supplier_region": "Львівська область",
        "segment": "A",
        "threshold_ambiguous": False,
        "threshold_applied_kop": 10_000_000,
        "threshold_applicable": True,
        "disclosure": "mandatory",
        "enriched": True,
    }
    return base | overrides


def _build(
    tmp_path: Path, rows: list[dict[str, Any]], *, drop: tuple[str, ...] = (), version: FeatureSetVersion = _V2
) -> tuple[Any, pl.DataFrame, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    silver_path = tmp_path / "silver.parquet"
    pl.DataFrame(rows, schema=_SCHEMA).drop(drop).write_parquet(silver_path)
    out_path = versioned_artifact_path(tmp_path / "indicators.parquet", version)
    scaler_path = versioned_artifact_path(tmp_path / "models" / "scaler_t.json", version)
    report = build_ind_tender(
        silver_path,
        _EXTERNAL,
        _SPLIT_SQL,
        _CONC_SQL,
        out_path,
        scaler_path,
        tmp_path / "registry.md",
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        concentration_window_days=365,
        scaler_version="t",
        pii_hash_pepper=SecretStr(_PEPPER_TEXT),
        feature_set_version=version,
    )
    return report, pl.read_parquet(out_path), scaler_path


def _by_id(frame: pl.DataFrame) -> dict[str, dict[str, Any]]:
    return {row["tender_id"]: row for row in frame.iter_rows(named=True)}


def test_emitted_when_v1_then_excludes_v2_and_when_v2_then_adds_fifteen() -> None:
    v1, v2 = _emitted(FeatureSetVersion.V1), _emitted(_V2)

    assert len(v2) - len(v1) == 15
    assert set(v1) < set(v2)
    assert all(FEATURES[name].since is FeatureSetVersion.V1 for name in v1)


def test_parquet_schema_when_categorical_then_int32_and_binary_stays_int8() -> None:
    schema = _parquet_schema(_V2)

    assert schema["cpv4_code"] == pl.Int32
    assert schema["supplier_left_censored"] == pl.Int8
    assert schema["supplier_history_support"] == pl.Int64
    assert schema["log_amount"] == pl.Float64
    categorical = [n for n in schema if n in FEATURES and FEATURES[n].dtype is FeatureDtype.CATEGORICAL]
    assert categorical
    assert all(schema[n] == pl.Int32 for n in categorical)


def test_versioned_artifact_path_when_v1_then_unchanged_and_v2_gets_suffix() -> None:
    base = Path("gold/indicators.parquet")

    assert versioned_artifact_path(base, FeatureSetVersion.V1) == base
    assert versioned_artifact_path(base, _V2) == Path("gold/indicators_v2.parquet")


def test_build_when_v2_columns_absent_in_silver_then_schema_error_names_them(tmp_path: Path) -> None:
    with pytest.raises(SchemaError, match="cpv4"):
        _build(tmp_path, [_row()], drop=("cpv4",))


def test_build_when_v2_out_path_without_version_suffix_then_ingest_error(tmp_path: Path) -> None:
    silver_path = tmp_path / "silver.parquet"
    pl.DataFrame([_row()], schema=_SCHEMA).write_parquet(silver_path)

    with pytest.raises(IngestError, match="v2"):
        build_ind_tender(
            silver_path,
            _EXTERNAL,
            _SPLIT_SQL,
            _CONC_SQL,
            tmp_path / "indicators.parquet",
            tmp_path / "scaler_t_v2.json",
            tmp_path / "registry.md",
            train_start=_TRAIN_START,
            train_end=_TRAIN_END,
            concentration_window_days=365,
            scaler_version="t",
            pii_hash_pepper=SecretStr(_PEPPER_TEXT),
            feature_set_version=_V2,
        )
    assert not (tmp_path / "indicators.parquet").exists()


def test_build_when_v2_then_columns_dtypes_and_v1_columns_present(tmp_path: Path) -> None:
    _, frame, _ = _build(tmp_path, [_row(id="a")])

    assert set(frame.columns) == {"tender_id", *_emitted(_V2)}
    assert frame.schema["month"] == pl.Int32
    assert frame.schema["context_not_enriched"] == pl.Int8


def test_categories_when_value_only_after_train_window_then_unknown_code(tmp_path: Path) -> None:
    rows = [
        _row(id="train", cpv4="4500", regime_date=date(2023, 3, 1)),
        _row(id="train2", cpv4="3000", regime_date=date(2023, 4, 1)),
        _row(id="future", cpv4="9999", regime_date=date(2025, 3, 1)),
    ]

    _, frame, _ = _build(tmp_path, rows)
    by_id = _by_id(frame)

    assert by_id["train2"]["cpv4_code"] == 3
    assert by_id["train"]["cpv4_code"] == 4
    assert by_id["future"]["cpv4_code"] == _UNKNOWN


def test_categories_when_not_enriched_or_null_then_reserved_codes_are_distinguished(tmp_path: Path) -> None:
    rows = [
        _row(id="rich", enriched=True),
        _row(id="rich_null", enriched=True, procuring_entity_kind=None, procuring_entity_region=None),
        _row(
            id="plain",
            enriched=False,
            procuring_entity_kind=None,
            procuring_entity_region=None,
            threshold_applicable=False,
            threshold_applied_kop=None,
            disclosure=None,
        ),
    ]

    _, frame, _ = _build(tmp_path, rows)
    by_id = _by_id(frame)

    assert by_id["rich"]["entity_kind_code"] >= 3
    assert by_id["rich_null"]["entity_kind_code"] == _ABSENT
    assert by_id["rich_null"]["buyer_region_code"] == _ABSENT
    assert by_id["plain"]["entity_kind_code"] == _NOT_ENRICHED
    assert by_id["plain"]["buyer_region_code"] == _NOT_ENRICHED
    assert by_id["plain"]["disclosure_code"] == _ABSENT
    assert by_id["plain"]["cpv2_code"] >= 3
    assert (by_id["plain"]["context_not_enriched"], by_id["rich"]["context_not_enriched"]) == (1, 0)


def test_month_when_regime_date_given_then_code_is_stable_per_calendar_month(tmp_path: Path) -> None:
    rows = [
        _row(id="a", regime_date=date(2023, 3, 1)),
        _row(id="b", regime_date=date(2023, 3, 31)),
        _row(id="c", regime_date=date(2023, 4, 1)),
    ]

    _, frame, _ = _build(tmp_path, rows)
    by_id = _by_id(frame)

    assert by_id["a"]["month"] == by_id["b"]["month"] != by_id["c"]["month"]


def test_vocabulary_file_when_rebuilt_same_then_idempotent_and_when_data_differs_then_ingest_error(
    tmp_path: Path,
) -> None:
    rows = [_row(id="a", cpv4="4500"), _row(id="b", cpv4="3000")]
    _, _, scaler_path = _build(tmp_path, rows)
    vocab_path = scaler_path.with_name("category_vocabulary_t_v2.json")
    first = vocab_path.read_text(encoding="utf-8")

    _build(tmp_path, rows)

    assert vocab_path.read_text(encoding="utf-8") == first
    assert json.loads(first)["cpv4_code"]["codes"] == {"3000": 3, "4500": 4}
    with pytest.raises(IngestError):
        _build(tmp_path, [_row(id="a", cpv4="4500"), _row(id="b", cpv4="7000")])


def test_amount_features_when_uah_then_match_domain_and_multilot_ambiguous_nonuah_are_null(tmp_path: Path) -> None:
    rows = [
        _row(id="ok", tender_value_kop=12_345_600, threshold_applied_kop=10_000_000),
        _row(id="multi", value_source="lot", n_lots=3),
        _row(id="ambiguous", threshold_ambiguous=True),
        _row(id="usd", currency="USD"),
        _row(id="not_applicable", threshold_applicable=False, threshold_applied_kop=None),
        _row(id="zero_floor", threshold_applied_kop=0),
        _row(id="deferred", disclosure="deferred", threshold_applied_kop=10_000_000),
        _row(id="none_value", tender_value_kop=None),
    ]

    _, frame, _ = _build(tmp_path, rows)
    by_id = _by_id(frame)

    assert by_id["ok"]["log_amount"] == pytest.approx(log1p(123_456.0))
    assert by_id["ok"]["amount_to_threshold_ratio"] == amount_to_threshold_ratio(
        12_345_600, 10_000_000, applicable=True
    )
    assert by_id["multi"]["log_amount"] is not None
    assert by_id["multi"]["amount_to_threshold_ratio"] is None
    assert by_id["ambiguous"]["amount_to_threshold_ratio"] is None
    assert by_id["ambiguous"]["log_amount"] is not None
    assert by_id["usd"]["log_amount"] is None
    assert by_id["usd"]["amount_to_threshold_ratio"] is None
    assert by_id["not_applicable"]["amount_to_threshold_ratio"] is None
    assert by_id["zero_floor"]["amount_to_threshold_ratio"] is None
    assert by_id["deferred"]["amount_to_threshold_ratio"] is None
    assert by_id["none_value"]["log_amount"] is None


def _history_rows() -> list[dict[str, Any]]:
    days = [
        ("h1", "S1", date(2022, 3, 1)),
        ("h2", "S1", date(2023, 5, 1)),
        ("h3", "S1", date(2023, 5, 1)),
        ("h4", "S1", date(2023, 6, 1)),
        ("h5", "S2", date(2024, 1, 1)),
        ("h6", "S2", date(2024, 1, 1)),
        ("h7", "S3", date(2023, 1, 10)),
        ("h8", "S3", date(2023, 9, 10)),
        ("h9", _HASHED_ZERO, date(2023, 2, 1)),
        ("h10", _HASHED_ZERO, date(2023, 8, 1)),
        ("h11", None, date(2023, 8, 1)),
        ("h12", "S1", None),
    ]
    return [_row(id=i, supplier_id=s, regime_date=d) for i, s, d in days]


_HISTORY_COLUMNS = (
    "supplier_observed_age_days",
    "supplier_history_support",
    "supplier_left_censored",
    "supplier_no_previous_history",
)


def _domain_history(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    resolver = ThresholdResolver(load_threshold_rows(_EXTERNAL / "thresholds.csv"))
    observations = [
        SupplierObservation(r["id"], r["supplier_id"], r["regime_date"])
        for r in rows
        if r["supplier_id"] and r["supplier_id"] != _HASHED_ZERO and r["regime_date"] is not None
    ]
    result = observed_history(observations, left_censor_window=left_censor_window(resolver))
    return {
        f.tender_id: {
            "supplier_observed_age_days": f.observed_age_days,
            "supplier_history_support": f.support,
            "supplier_left_censored": int(f.left_censored),
            "supplier_no_previous_history": int(f.no_previous_history),
        }
        for f in result
    }


def test_supplier_history_when_compared_to_domain_reference_then_identical(tmp_path: Path) -> None:
    rows = _history_rows()

    _, frame, _ = _build(tmp_path, rows)
    by_id = _by_id(frame)
    expected = _domain_history(rows)

    assert set(expected) == {f"h{i}" for i in (1, 2, 3, 4, 5, 6, 7, 8)}
    for tender_id, values in expected.items():
        for column in _HISTORY_COLUMNS:
            assert by_id[tender_id][column] == values[column], (tender_id, column)
    assert by_id["h2"]["supplier_history_support"] == 1
    assert by_id["h3"]["supplier_history_support"] == 1
    assert by_id["h5"]["supplier_no_previous_history"] == 1
    assert by_id["h5"]["supplier_observed_age_days"] is None
    assert by_id["h4"]["supplier_left_censored"] == 1


def test_supplier_history_when_placeholder_or_missing_then_all_four_null(tmp_path: Path) -> None:
    _, frame, _ = _build(tmp_path, _history_rows())
    by_id = _by_id(frame)

    for tender_id in ("h9", "h10", "h11", "h12"):
        assert all(by_id[tender_id][column] is None for column in _HISTORY_COLUMNS), tender_id


def test_supplier_history_when_future_rows_appended_then_earlier_values_unchanged(tmp_path: Path) -> None:
    rows = _history_rows()
    extra = [
        _row(id="f1", supplier_id="S1", regime_date=date(2024, 6, 1)),
        _row(id="f2", supplier_id="S2", regime_date=date(2025, 1, 5)),
        _row(id="f3", supplier_id="S9", regime_date=date(2025, 2, 5)),
    ]

    _, base_frame, _ = _build(tmp_path / "base", rows)
    _, wide_frame, _ = _build(tmp_path / "wide", [*rows, *extra])
    base, wide = _by_id(base_frame), _by_id(wide_frame)

    for tender_id in base:
        for column in _HISTORY_COLUMNS:
            assert wide[tender_id][column] == base[tender_id][column], (tender_id, column)
    assert wide["f1"]["supplier_history_support"] == 4


def test_v1_build_when_v2_silver_columns_present_then_v1_columns_unchanged(tmp_path: Path) -> None:
    _, frame, _ = _build(tmp_path, [_row(id="a")], version=FeatureSetVersion.V1)

    assert set(frame.columns) == {"tender_id", *_emitted(FeatureSetVersion.V1)}


def test_feature_coverage_when_mixed_rows_then_shares_by_slice(tmp_path: Path) -> None:
    rows = [
        _row(id="a", enriched=True, regime_date=date(2023, 3, 1)),
        _row(id="b", enriched=False, procuring_entity_kind=None, regime_date=date(2023, 4, 1)),
        _row(id="c", enriched=True, procuring_entity_kind=None, regime_date=date(2024, 4, 1), supplier_id="S8"),
        _row(id="d", enriched=True, regime_date=date(2024, 5, 1), supplier_id="S8"),
    ]
    _build(tmp_path, rows)

    coverage = build_feature_coverage(
        tmp_path / "indicators_v2.parquet", tmp_path / "silver.parquet", version=_V2, labeled_ids=["a", "d"]
    )

    assert coverage["feature_set_version"] == "v2"
    assert coverage["overall"]["n_rows"] == 4
    kind = coverage["overall"]["features"]["entity_kind_code"]
    assert kind["not_enriched_share"] == pytest.approx(0.25)
    assert kind["absent_share"] == pytest.approx(0.25)
    assert coverage["by_enrichment"]["not_enriched"]["features"]["entity_kind_code"]["not_enriched_share"] == 1.0
    assert coverage["by_year"]["2024"]["n_rows"] == 2
    assert coverage["by_label"]["labeled"]["n_rows"] == 2
    assert coverage["by_label"]["unlabeled"]["n_rows"] == 2
    history = coverage["overall"]["features"]["supplier_observed_age_days"]
    assert history["no_previous_history_share"] == pytest.approx(0.5)
    assert set(coverage["overall"]["features"]) == {n for n in _emitted(_V2) if FEATURES[n].since is _V2}


def test_feature_coverage_when_labels_not_given_then_label_slice_is_none(tmp_path: Path) -> None:
    _build(tmp_path, [_row(id="a")])

    coverage = build_feature_coverage(tmp_path / "indicators_v2.parquet", tmp_path / "silver.parquet", version=_V2)

    assert coverage["by_label"] is None
