import json
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import SecretStr

from varta.core.exceptions import IngestError, SchemaError
from varta.domain.features import FEATURES, FeatureGroup, FeatureSetVersion
from varta.domain.indicators.pair_history import PairObservation, pair_history
from varta.domain.indicators.supplier_history import left_censor_window
from varta.domain.thresholds import ThresholdResolver
from varta.services.etl.external import load_threshold_rows
from varta.services.etl.indicators import (
    _pair_history_names,
    build_ind_tender,
    build_pair_history,
    validate_pair_history_artifact,
    versioned_artifact_path,
)

_ROOT = Path(__file__).resolve().parents[4]
_EXTERNAL = _ROOT / "data" / "external"
_SQL = _ROOT / "sql" / "pair_history.sql"
_PEPPER = SecretStr("test-pepper")
_WINDOWS = (90, 365)
_PLACEHOLDER = "00000000"

_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.String,
    "buyer_id": pl.String,
    "supplier_id": pl.String,
    "currency": pl.String,
    "regime_date": pl.Date,
    "award_value_kop": pl.Int64,
    "disclosure": pl.String,
    "enriched": pl.Boolean,
}


def _row(row_id: str, buyer: str | None, supplier: str | None, day: date | None, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": row_id,
        "buyer_id": buyer,
        "supplier_id": supplier,
        "currency": "UAH",
        "regime_date": day,
        "award_value_kop": 100_000,
        "disclosure": "mandatory",
        "enriched": False,
    }
    return base | overrides


def _fixture_rows() -> list[dict[str, Any]]:
    return [
        # Пара B1/S1: дублі того самого дня, межі 90 і 365 днів
        _row("p1", "B1", "S1", date(2023, 1, 10), award_value_kop=100_000),
        _row("p2", "B1", "S1", date(2023, 1, 10), award_value_kop=200_000),
        _row("p3", "B1", "S2", date(2023, 2, 1), award_value_kop=300_000),
        _row("p8", "B1", "S1", date(2023, 3, 1), currency="USD", award_value_kop=500_000),
        _row("p9", "B1", "S1", date(2023, 3, 2), award_value_kop=-5),
        _row("p10", "B1", "S1", date(2023, 3, 3), award_value_kop=None),
        _row("v1", "B1", "S1", date(2023, 3, 15), disclosure="voluntary", award_value_kop=400_000),
        _row("x2", "B2", "S1", date(2023, 3, 20), award_value_kop=700_000),
        _row("p4", "B1", "S1", date(2023, 4, 10)),
        _row("p5", "B1", "S1", date(2023, 4, 11)),
        _row("p6", "B1", "S1", date(2024, 1, 10)),
        _row("p7", "B1", "S1", date(2024, 1, 11)),
        # deferred не є подією й не дістає ознак, навіть коли збігається з подіями пари
        _row("d1", "B1", "S3", date(2022, 5, 1), disclosure="deferred", award_value_kop=9_999_999),
        _row("d2", "B1", "S1", date(2023, 1, 10), disclosure="deferred", award_value_kop=9_999_999),
        # цензурування: початок каркаса, смуга deferred, її перетин лише більшим вікном
        _row("e0", "B3", "S5", date(2022, 1, 15)),
        _row("e4", "B3", "S5", date(2022, 3, 1)),
        _row("e1", "B3", "S5", date(2022, 11, 1)),
        _row("e2", "B3", "S5", date(2023, 6, 1)),
        _row("e3", "B3", "S5", date(2023, 12, 1)),
        # непридатні фокуси: заглушка постачальника, відсутні дата, замовник, постачальник
        _row("ph", "B1", _PLACEHOLDER, date(2023, 5, 1)),
        _row("nd", "B1", "S1", None),
        _row("nb", None, "S1", date(2023, 5, 1)),
        _row("ns", "B1", None, date(2023, 5, 1)),
    ]


_INELIGIBLE = {"d1", "d2", "ph", "nd", "nb", "ns"}


def _write_silver(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=_SCHEMA).write_parquet(path)
    return path


def _build(
    tmp_path: Path, rows: list[dict[str, Any]], *, focal_ids: list[str] | None = None
) -> tuple[Any, dict[str, dict[str, Any]]]:
    silver = _write_silver(tmp_path / "silver.parquet", rows)
    focal_path: Path | None = None
    if focal_ids is not None:
        focal_path = tmp_path / "focal.parquet"
        pl.DataFrame({"tender_id": focal_ids}, schema={"tender_id": pl.String}).write_parquet(focal_path)
    report = build_pair_history(
        silver,
        _EXTERNAL,
        _SQL,
        tmp_path / "out" / "pair_history_v3.parquet",
        pii_hash_pepper=_PEPPER,
        focal_ids_path=focal_path,
    )
    frame = pl.read_parquet(tmp_path / "out" / "pair_history_v3.parquet")
    return report, {r["tender_id"]: r for r in frame.iter_rows(named=True)}


def _reference(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    resolver = ThresholdResolver(load_threshold_rows(_EXTERNAL / "thresholds.csv"))
    observations = [
        PairObservation(
            tender_id=r["id"],
            buyer_id=r["buyer_id"],
            supplier_id=r["supplier_id"],
            retrospective_reference_date=r["regime_date"],
            currency=r["currency"],
            award_value_kop=r["award_value_kop"],
            disclosure=r["disclosure"],
        )
        for r in rows
        if r["id"] not in _INELIGIBLE - {"d1", "d2"}
    ]
    result: dict[str, dict[str, Any]] = {}
    for feature in pair_history(observations, windows=_WINDOWS, censor_window=left_censor_window(resolver)):
        if feature.excluded_reason is not None:
            result[feature.tender_id] = {}
            continue
        values: dict[str, Any] = {
            "pair_first_time": int(bool(feature.pair_first_time)),
            "pair_days_since_last": feature.pair_days_since_last,
        }
        for w in feature.windows:
            n = w.window_days
            values |= {
                f"pair_prior_count_{n}d": w.pair_prior_count,
                f"pair_prior_value_kop_{n}d": w.pair_prior_value_kop,
                f"supplier_share_in_buyer_{n}d": w.supplier_share_in_buyer,
                f"buyer_supplier_diversity_{n}d": w.buyer_supplier_diversity,
                f"supplier_buyer_diversity_{n}d": w.supplier_buyer_diversity,
                f"buyer_history_support_{n}d": w.buyer_history_support,
                f"pair_window_censored_{n}d": int(w.censored),
            }
        result[feature.tender_id] = values
    return result


def _same(actual: Any, expected: Any) -> bool:
    if expected is None or actual is None:
        return actual is expected
    if isinstance(expected, float):
        return bool(actual == pytest.approx(expected))
    return bool(actual == expected)


def test_pair_history_names_when_registry_then_fourteen_windowed_plus_two_and_sql_emits_them(tmp_path: Path) -> None:
    names = _pair_history_names()

    _, by_id = _build(tmp_path, _fixture_rows())

    assert len(names) == 16
    assert all(FEATURES[n].group is FeatureGroup.PAIR_HISTORY for n in names)
    assert all(FEATURES[n].since is FeatureSetVersion.V3 for n in names)
    assert set(by_id["p1"]) == {"tender_id", *names}


def test_pair_history_when_compared_to_domain_reference_then_identical_on_all_rows(tmp_path: Path) -> None:
    rows = _fixture_rows()

    _, by_id = _build(tmp_path, rows)
    expected = _reference(rows)

    assert set(by_id) == {r["id"] for r in rows}
    for tender_id, values in expected.items():
        for name in _pair_history_names():
            assert _same(by_id[tender_id][name], values.get(name)), (tender_id, name)


def test_pair_history_when_window_bounds_then_day_90_and_365_inclusive_and_next_day_excluded(tmp_path: Path) -> None:
    _, by_id = _build(tmp_path, _fixture_rows())

    # p4 рівно через 90 днів після 2023-01-10 бачить p1 і p2; p5 через 91 день - уже ні, але бачить p4
    assert by_id["p4"]["pair_prior_count_90d"] == 6
    assert by_id["p5"]["pair_prior_count_90d"] == 5
    # p6 рівно через 365 днів після 2023-01-10 бачить p1 і p2; p7 через 366 - ні, але бачить p6
    assert by_id["p6"]["pair_prior_count_365d"] == 8
    assert by_id["p7"]["pair_prior_count_365d"] == 7


def test_pair_history_when_same_day_duplicates_then_they_do_not_see_each_other(tmp_path: Path) -> None:
    _, by_id = _build(tmp_path, _fixture_rows())

    assert by_id["p1"]["pair_prior_count_365d"] == 0
    assert by_id["p2"]["pair_prior_count_365d"] == 0
    assert by_id["p1"]["pair_first_time"] == 1
    assert by_id["p1"]["pair_days_since_last"] is None
    assert by_id["p1"]["pair_prior_value_kop_365d"] == 0
    assert by_id["p1"]["supplier_share_in_buyer_365d"] is None


def test_pair_history_when_currency_or_amount_invalid_then_counted_but_not_summed(tmp_path: Path) -> None:
    _, by_id = _build(tmp_path, _fixture_rows())

    # до p4: p1+p2 (300000), p8 USD, p9 від'ємна, p10 порожня, v1 voluntary (400000)
    assert by_id["p4"]["pair_prior_count_90d"] == 6
    assert by_id["p4"]["pair_prior_value_kop_90d"] == 100_000 + 200_000 + 400_000


def test_pair_history_when_voluntary_and_mandatory_then_one_shared_history(tmp_path: Path) -> None:
    _, by_id = _build(tmp_path, _fixture_rows())

    # v1 (voluntary) бачить mandatory-події пари, а p4 (mandatory) бачить v1
    assert by_id["v1"]["pair_prior_count_90d"] == 5
    assert by_id["p4"]["pair_prior_value_kop_90d"] == 700_000


def test_pair_history_when_deferred_then_all_null_and_not_an_event(tmp_path: Path) -> None:
    _, by_id = _build(tmp_path, _fixture_rows())

    for tender_id in ("d1", "d2"):
        assert all(by_id[tender_id][name] is None for name in _pair_history_names()), tender_id
    # 9_999_999 з d2 не потрапило в суму пари, а S3 з d1 - у різноманітність замовника
    assert by_id["p4"]["pair_prior_value_kop_365d"] < 9_999_999


def test_pair_history_when_placeholder_or_missing_keys_then_all_null_and_absent_from_history(tmp_path: Path) -> None:
    rows = _fixture_rows()

    _, by_id = _build(tmp_path, rows)
    expected = _reference(rows)

    for tender_id in ("ph", "nd", "nb", "ns"):
        assert all(by_id[tender_id][name] is None for name in _pair_history_names()), tender_id
    # заглушка не збільшує різноманітність замовника: збіг з референсом, який її не бачить
    assert by_id["p7"]["buyer_supplier_diversity_365d"] == expected["p7"]["buyer_supplier_diversity_365d"]


def test_pair_history_when_censor_window_touched_then_flag_set_without_null_values(tmp_path: Path) -> None:
    _, by_id = _build(tmp_path, _fixture_rows())

    assert by_id["e0"]["pair_window_censored_90d"] == 1
    assert by_id["e1"]["pair_window_censored_90d"] == 1
    assert by_id["e1"]["pair_prior_count_90d"] is not None
    assert by_id["e2"]["pair_window_censored_90d"] == 0
    assert by_id["e2"]["pair_window_censored_365d"] == 1
    assert by_id["e3"]["pair_window_censored_365d"] == 0


def test_pair_history_when_future_rows_appended_then_earlier_values_unchanged(tmp_path: Path) -> None:
    rows = _fixture_rows()
    extra = [
        _row("f1", "B1", "S1", date(2025, 5, 1)),
        _row("f2", "B1", "S9", date(2025, 6, 1)),
        _row("f3", "B7", "S1", date(2025, 6, 2)),
    ]

    _, base = _build(tmp_path / "base", rows)
    _, wide = _build(tmp_path / "wide", [*rows, *extra])

    for tender_id, values in base.items():
        assert wide[tender_id] == values, tender_id
    assert wide["f1"]["pair_prior_count_365d"] == 0


def test_pair_history_when_focal_ids_given_then_only_those_rows_with_full_history(tmp_path: Path) -> None:
    rows = _fixture_rows()

    _, full = _build(tmp_path / "full", rows)
    report, pilot = _build(tmp_path / "pilot", rows, focal_ids=["p4", "d2", "e3"])

    assert set(pilot) == {"p4", "d2", "e3"}
    assert all(pilot[i] == full[i] for i in pilot)
    assert report.scope == "pilot"
    assert report.n_rows == 3


def test_pair_history_report_when_multi_supplier_enriched_then_counts_rows_once(tmp_path: Path) -> None:
    rows = [
        _row("m1", "B1", "S1", date(2023, 1, 10), enriched=True),
        _row("m2", "B1", "S1", date(2023, 2, 10), enriched=True, disclosure="deferred"),
        _row("m3", "B1", "S2", date(2023, 3, 10), enriched=False),
    ]
    lists = {"m1": ["S1", "S2"], "m2": ["S1"], "m3": ["S2", "S3"]}
    silver = tmp_path / "silver.parquet"
    frame = pl.DataFrame(rows, schema=_SCHEMA).with_columns(
        pl.Series("supplier_ids", [lists[r["id"]] for r in rows], dtype=pl.List(pl.String))
    )
    frame.write_parquet(silver)

    report = build_pair_history(silver, _EXTERNAL, _SQL, tmp_path / "o.parquet", pii_hash_pepper=_PEPPER)
    metrics = report.as_metrics()

    assert report.enriched_rows == 2
    assert report.enriched_multi_supplier_rows == 1
    assert report.enriched_multi_supplier_share == pytest.approx(0.5)
    assert report.deferred_rows == 1
    assert report.deferred_all_null_share == pytest.approx(1.0)
    assert report.null_share["pair_first_time"] == pytest.approx(1 / 3)
    assert report.invariant_violations
    assert set(report.invariant_violations.values()) == {0}
    assert set(metrics["input_sha256"]) == {"silver", "pair_history_sql", "thresholds", "edrpou_placeholders"}
    assert all(len(v) == 64 for v in metrics["input_sha256"].values())
    assert len(metrics["out_sha256"]) == 64
    assert metrics["peak_memory_bytes"] > 0
    json.dumps(metrics)


def test_pair_history_report_when_supplier_ids_absent_then_multi_supplier_is_none(tmp_path: Path) -> None:
    report, _ = _build(tmp_path, _fixture_rows())

    assert report.enriched_multi_supplier_rows is None
    assert report.enriched_multi_supplier_share is None


def test_pair_history_when_silver_lacks_columns_then_schema_error(tmp_path: Path) -> None:
    silver = tmp_path / "silver.parquet"
    pl.DataFrame({"id": ["a"]}).write_parquet(silver)

    with pytest.raises(SchemaError, match="бракує колонок"):
        build_pair_history(silver, _EXTERNAL, _SQL, tmp_path / "o.parquet", pii_hash_pepper=_PEPPER)


def test_pair_history_when_input_missing_then_ingest_error(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="не знайдено"):
        build_pair_history(tmp_path / "none.parquet", _EXTERNAL, _SQL, tmp_path / "o.parquet", pii_hash_pepper=_PEPPER)


_V3_FULL_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "cpv2": pl.String,
    "cpv4": pl.String,
    "cpv5": pl.String,
    "category": pl.String,
    "procurement_method_type": pl.String,
    "procuring_entity_kind": pl.String,
    "procuring_entity_region": pl.String,
    "tender_value_kop": pl.Int64,
    "value_source": pl.String,
    "n_lots": pl.Int64,
    "contract_date_signed": pl.Date,
    "published_date": pl.Datetime("us", "UTC"),
    "supplier_region": pl.String,
    "segment": pl.String,
    "threshold_ambiguous": pl.Boolean,
    "threshold_applied_kop": pl.Int64,
    "threshold_applicable": pl.Boolean,
}


def test_build_ind_tender_when_v3_then_pair_columns_match_standalone_table_and_v2_unchanged(tmp_path: Path) -> None:
    rows = [
        r | dict.fromkeys(_V3_FULL_SCHEMA) | {"tender_value_kop": 4_000_000, "n_lots": 0, "enriched": True}
        for r in _fixture_rows()
    ]
    silver = tmp_path / "silver.parquet"
    pl.DataFrame(rows, schema=_SCHEMA | _V3_FULL_SCHEMA).write_parquet(silver)
    _, standalone = _build(tmp_path / "alone", rows)

    def build(version: FeatureSetVersion) -> pl.DataFrame:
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
            pii_hash_pepper=_PEPPER,
            feature_set_version=version,
        )
        return pl.read_parquet(out)

    v3, v2 = build(FeatureSetVersion.V3), build(FeatureSetVersion.V2)

    by_id = {r["tender_id"]: r for r in v3.iter_rows(named=True)}
    for tender_id, values in standalone.items():
        for name in _pair_history_names():
            assert _same(by_id[tender_id][name], values[name]), (tender_id, name)
    assert not set(_pair_history_names()) & set(v2.columns)
    assert set(v2.columns) < set(v3.columns)


def test_build_ind_tender_when_v3_and_pair_artifact_given_then_reuses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        r | dict.fromkeys(_V3_FULL_SCHEMA) | {"tender_value_kop": 4_000_000, "n_lots": 0, "enriched": True}
        for r in _fixture_rows()
    ]
    silver = tmp_path / "silver.parquet"
    pl.DataFrame(rows, schema=_SCHEMA | _V3_FULL_SCHEMA).write_parquet(silver)
    pair_path = tmp_path / "pair_history_v3.parquet"
    build_pair_history(silver, _EXTERNAL, _SQL, pair_path, pii_hash_pepper=_PEPPER)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("готову таблицю історії не слід обчислювати вдруге")

    monkeypatch.setattr("varta.services.etl.indicators._write_pair_history", forbidden)
    out = versioned_artifact_path(tmp_path / "gold" / "indicators.parquet", FeatureSetVersion.V3)

    build_ind_tender(
        silver,
        _EXTERNAL,
        _ROOT / "sql" / "indicators_splitting.sql",
        _ROOT / "sql" / "indicators_concentration.sql",
        out,
        versioned_artifact_path(tmp_path / "models" / "scaler_reuse.json", FeatureSetVersion.V3),
        tmp_path / "registry.md",
        train_start=date(2022, 10, 19),
        train_end=date(2024, 12, 31),
        concentration_window_days=365,
        scaler_version="reuse",
        pii_hash_pepper=_PEPPER,
        feature_set_version=FeatureSetVersion.V3,
        pair_history_path=pair_path,
    )

    assert pl.read_parquet(out).height == len(rows)


def test_validate_pair_history_artifact_when_current_then_accepts(tmp_path: Path) -> None:
    silver = _write_silver(tmp_path / "silver.parquet", _fixture_rows())
    pair_path = tmp_path / "pair_history_v3.parquet"
    report = build_pair_history(silver, _EXTERNAL, _SQL, pair_path, pii_hash_pepper=_PEPPER)
    metrics_path = tmp_path / "history_features.json"
    metrics_path.write_text(json.dumps(report.as_metrics()), encoding="utf-8")

    validate_pair_history_artifact(pair_path, metrics_path, silver)


def test_validate_pair_history_artifact_when_silver_changed_then_rejects(tmp_path: Path) -> None:
    silver = _write_silver(tmp_path / "silver.parquet", _fixture_rows())
    pair_path = tmp_path / "pair_history_v3.parquet"
    report = build_pair_history(silver, _EXTERNAL, _SQL, pair_path, pii_hash_pepper=_PEPPER)
    metrics_path = tmp_path / "history_features.json"
    metrics_path.write_text(json.dumps(report.as_metrics()), encoding="utf-8")
    _write_silver(silver, [*_fixture_rows(), _row("new", "B9", "S9", date(2025, 1, 1))])

    with pytest.raises(SchemaError, match="іншого silver"):
        validate_pair_history_artifact(pair_path, metrics_path, silver)
