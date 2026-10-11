import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from tests.watchlist_fixtures import BASE_DATASET_ID, THRESHOLDS_CSV, Series, Tender, tid, write_base
from varta.core.exceptions import SchemaError
from varta.domain.indicators.watchlist import IndicatorLevel, WatchlistRules, queue_sort_key
from varta.services.etl import product_views
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.watchlist import (
    OUTPUT_FILE,
    WatchlistContext,
    WatchlistOptions,
    build_watchlist,
    unobserved_rules,
    verify_watchlist_bundle,
    watchlist_context,
)

_I2 = {"in_salient_band_1pct": 1.0, "series_sum_crosses_threshold": 0.0}
_QUIET = {
    "series_sum_crosses_threshold": 0.0,
    "in_salient_band_1pct": 0.0,
    "buyer_hhi_window": 0.1,
    "buyer_history_support_365d": 10.0,
    "pair_prior_count_365d": 0.0,
}


@pytest.fixture(scope="module")
def context() -> WatchlistContext:
    return watchlist_context(THRESHOLDS_CSV)


def _standard_tenders() -> list[Tender]:
    return [
        Tender(1, buyer="11111111", features={**_QUIET, "in_salient_band_1pct": 1.0}),
        Tender(
            2,
            buyer="22222222",
            day=date(2024, 3, 5),
            value=Decimal("60000.00"),
            features={**_QUIET, "series_sum_crosses_threshold": 1.0, "pair_prior_count_365d": 3.0},
        ),
        Tender(
            3,
            buyer="33333333",
            day=date(2024, 3, 2),
            value=Decimal("70000.00"),
            features={**_QUIET, "buyer_hhi_window": 0.5, "buyer_history_support_365d": 6.0},
        ),
        Tender(4, segment="B", features=_I2),
        Tender(5, disclosure="voluntary", features=_I2),
        Tender(6, currency="USD", features=_I2),
        Tender(7, day=date(2022, 10, 18), features=_I2),
        Tender(8, score=0.7, reason=None, features=_I2),
        Tender(9, reason="insufficient_inputs", features=_I2),
        Tender(
            10,
            buyer="44444444",
            day=date(2023, 10, 18),
            features={**_QUIET, "buyer_hhi_window": 0.9, "buyer_history_support_365d": 20.0},
        ),
        Tender(11, buyer="55555555", day=date(2024, 3, 3), features={**_QUIET, "series_sum_crosses_threshold": 1.0}),
        Tender(12, buyer="66666666", day=date(2024, 3, 4), has_features=False),
    ]


def _buyer_ranking_tenders() -> list[Tender]:
    buyer = "77777777"
    return [
        Tender(31, buyer=buyer, day=date(2024, 3, 10), features={**_QUIET, "in_salient_band_1pct": 1.0}),
        Tender(32, buyer=buyer, day=date(2024, 3, 12), features={**_QUIET, "in_salient_band_1pct": 1.0}),
        Tender(
            33,
            buyer=buyer,
            day=date(2024, 3, 12),
            features={**_QUIET, "in_salient_band_1pct": 1.0, "series_sum_crosses_threshold": 1.0},
        ),
        Tender(34, buyer=buyer, day=date(2024, 3, 8), features={**_QUIET, "in_salient_band_1pct": 1.0}),
        Tender(
            35,
            buyer=buyer,
            day=date(2024, 3, 1),
            features={**_QUIET, "in_salient_band_1pct": 1.0, "pair_prior_count_365d": 3.0},
        ),
    ]


def _standard_series() -> list[Series]:
    return [
        Series("S1", date(2024, 3, 5), [2, 20]),
        Series("S0", date(2024, 3, 20), [2, 21], total=Decimal("999999.00")),
        Series("S2", date(2024, 3, 1), [1, 40]),
        Series("S3", date(2024, 3, 3), [11, 41]),
        Series("S4", date(2024, 3, 12), [33, 42]),
    ]


def _build(tmp_path: Path, context: WatchlistContext, tenders: list[Tender], series: list[Series]) -> Path:
    base = write_base(tmp_path / "base", tenders, series)
    return build_watchlist(base, tmp_path / "out", context, WatchlistOptions(memory_limit_mb=256, batch_rows=3))


def _frame(directory: Path) -> pl.DataFrame:
    return pl.read_parquet(directory / OUTPUT_FILE)


@pytest.fixture
def standard(tmp_path: Path, context: WatchlistContext) -> Path:
    return _build(tmp_path, context, [*_standard_tenders(), *_buyer_ranking_tenders()], _standard_series())


def _row(frame: pl.DataFrame, number: int) -> dict[str, object]:
    rows = frame.filter(pl.col("tender_id") == tid(number)).to_dicts()
    assert len(rows) == 1, f"процедури {number} немає в черзі"
    return rows[0]


def test_build_when_scope_mixed_then_queue_has_only_in_scope_unscored_levelled_rows(standard: Path) -> None:
    # Act
    ids = set(_frame(standard).get_column("tender_id"))

    # Assert
    in_queue = {1, 2, 3, 11, 31, 32, 33, 34, 35}
    assert ids == {tid(n) for n in in_queue}


def test_build_when_outside_scope_then_candidates_count_excludes_them(standard: Path) -> None:
    # Act
    manifest = verify_watchlist_bundle(standard)

    # Assert: воронка послідовно відсікає сегмент, режим розкриття, валюту, дату й наявність бала
    funnel = manifest.coverage["funnel"]
    assert isinstance(funnel, dict)
    assert funnel == {
        "fact_tender": 17,
        "segment_a": 16,
        "mandatory": 15,
        "uah": 14,
        "since_mandatory_start": 13,
        "outside_model_support": 11,
        "scored": 1,
    }
    assert manifest.counters["candidates"] == 11


def test_build_when_i1_and_i4_fired_then_level_one_with_anchored_series_explanation(standard: Path) -> None:
    # Act
    row = _row(_frame(standard), 2)

    # Assert
    assert row["level"] == 1
    assert row["fired_count"] == 2
    assert json.loads(str(row["fired_rules"])) == ["I1", "I4"]
    assert row["series_id"] == "S1"
    assert row["series_n_members"] == 2
    assert row["series_total_kop"] == 12_000_000
    assert json.loads(str(row["series_member_ids"])) == [tid(2), tid(20)]
    assert row["threshold_basis"] == "series"
    assert row["threshold_amount_kop"] == 10_000_000
    assert row["value_to_threshold_ratio"] == pytest.approx(1.2)


def test_build_when_series_anchored_on_other_date_then_it_is_ignored(standard: Path) -> None:
    # Act
    row = _row(_frame(standard), 2)

    # Assert: серія S0 охоплює процедуру, але її якір - інша дата
    assert row["series_id"] != "S0"
    assert row["series_total_kop"] != 99_999_900


def test_build_when_i2_fired_then_threshold_comes_from_salient_ladder(standard: Path) -> None:
    # Act
    row = _row(_frame(standard), 1)

    # Assert
    assert row["level"] == 2
    assert row["i2_state"] == "fired"
    assert row["threshold_basis"] == "band"
    assert row["threshold_amount_kop"] == 10_000_000
    assert row["tender_value_kop"] == 9_950_000
    assert row["value_to_threshold_ratio"] == pytest.approx(0.995)
    assert row["series_id"] is None
    assert row["series_member_ids"] is None


def test_build_when_series_exists_but_i1_not_fired_then_series_fields_stay_empty(standard: Path) -> None:
    # Act
    row = _row(_frame(standard), 1)

    # Assert: серія S2 з якорем на дату процедури є, але пояснює лише спрацьоване I1
    assert row["i1_state"] == "not_fired"
    assert row["series_id"] is None
    assert row["series_total_kop"] is None
    assert row["series_n_members"] is None
    assert row["series_member_ids"] is None


def test_build_when_only_i3_fired_then_level_three_without_buyer_rank(standard: Path) -> None:
    # Act
    row = _row(_frame(standard), 3)

    # Assert
    assert row["level"] == 3
    assert row["i3_state"] == "fired"
    assert row["buyer_rank"] is None
    assert row["threshold_amount_kop"] is None
    assert row["buyer_procedures_365d"] == 6
    assert row["buyer_hhi_window"] == pytest.approx(0.5)


def test_build_when_buyer_has_several_typical_rows_then_rank_follows_queue_order(standard: Path) -> None:
    # Act
    frame = _frame(standard).filter(pl.col("buyer_id") == "77777777").sort("buyer_rank")

    # Assert: рівень I-1, далі I-2 за кількістю правил, датою і tender_id
    assert frame.get_column("tender_id").to_list() == [tid(n) for n in (35, 33, 32, 31, 34)]
    assert frame.get_column("buyer_rank").to_list() == [1, 2, 3, 4, 5]


def test_build_when_queue_exported_then_order_matches_domain_sort_key(standard: Path) -> None:
    # Act
    frame = _frame(standard)
    actual = frame.get_column("tender_id").to_list()
    expected = [
        row["tender_id"]
        for row in sorted(
            frame.to_dicts(),
            key=lambda r: queue_sort_key(
                IndicatorLevel(r["level"]), r["fired_count"], r["regime_date"], r["tender_id"]
            ),
        )
    ]

    # Assert
    assert actual == expected
    assert frame.get_column("queue_position").to_list() == list(range(1, frame.height + 1))


def test_build_when_amounts_written_then_money_is_int64_kopecks_and_floats_are_ratios_only(standard: Path) -> None:
    # Act
    schema = _frame(standard).schema

    # Assert
    for column in ("tender_value_kop", "threshold_amount_kop", "series_total_kop"):
        assert schema[column] == pl.Int64
    floats = {name for name, kind in schema.items() if kind == pl.Float64}
    assert floats == {"value_to_threshold_ratio", "buyer_hhi_window", "top_supplier_share_window"}


def test_build_when_buyer_code_is_short_then_padded_with_zeros(tmp_path: Path, context: WatchlistContext) -> None:
    # Arrange
    tenders = [Tender(1, buyer="1234567", features=_I2), Tender(2, buyer="00012345", features=_I2)]

    # Act
    frame = _frame(_build(tmp_path, context, tenders, []))

    # Assert
    assert sorted(frame.get_column("buyer_id")) == ["00012345", "01234567"]


def test_build_when_features_row_missing_then_states_unknown_and_not_in_queue(
    standard: Path, context: WatchlistContext
) -> None:
    # Act
    manifest = verify_watchlist_bundle(standard)

    # Assert
    candidates = manifest.coverage["candidates"]
    assert isinstance(candidates, dict)
    assert candidates["without_features_row"] == 1
    rules = manifest.coverage["rules"]
    assert isinstance(rules, dict)
    assert rules["I1"]["unknown"] == 1
    assert tid(12) not in set(_frame(standard).get_column("tender_id"))


def test_build_when_regime_date_in_censored_window_then_i3_unknown_not_fired(
    tmp_path: Path, context: WatchlistContext
) -> None:
    # Arrange: HHI високий, підтримка достатня, але вікно торкається межі цензурування
    features = {**_QUIET, "buyer_hhi_window": 0.9, "buyer_history_support_365d": 20.0}
    tenders = [
        Tender(1, day=date(2023, 10, 18), features=features),
        Tender(2, day=date(2023, 10, 19), features=features),
    ]

    # Act
    directory = _build(tmp_path, context, tenders, [])
    manifest = verify_watchlist_bundle(directory)

    # Assert: 18.10.2023 - unknown, 19.10.2023 - перший день повного вікна
    assert _frame(directory).get_column("tender_id").to_list() == [tid(2)]
    rules = manifest.coverage["rules"]
    assert isinstance(rules, dict)
    assert rules["I3"]["unknown"] == 1
    assert rules["I3"]["fired"] == 1
    assert manifest.deferred_censor_end == date(2022, 10, 18)


def test_build_when_i1_has_series_then_complete_explanation_is_counted(standard: Path) -> None:
    # Act
    row = _row(_frame(standard), 11)
    manifest = verify_watchlist_bundle(standard)

    # Assert
    assert row["level"] == 2
    assert row["series_id"] == "S3"
    assert json.loads(str(row["series_member_ids"])) == [tid(11), tid(41)]
    assert row["series_total_kop"] == 12_000_000
    assert row["threshold_amount_kop"] == 10_000_000
    assert row["value_to_threshold_ratio"] == 1.2
    stats = manifest.coverage["i1_series"]
    assert isinstance(stats, dict)
    # Для всіх трьох спрацьованих I1 пояснення має серію з власною датою відліку.
    assert stats["fired"] == 3
    assert stats["without_series"] == 0
    assert stats["without_series_share"] == 0.0
    assert manifest.counters["i1_without_series"] == 0


def test_build_when_candidates_listed_then_coverage_reports_bands_levels_and_focus_band(standard: Path) -> None:
    # Act
    coverage = verify_watchlist_bundle(standard).coverage
    bands = coverage["amount_bands"]
    levels = coverage["levels"]

    # Assert
    assert isinstance(bands, dict) and isinstance(levels, dict)
    assert bands["50k_100k"]["n"] == 11
    assert bands["50k_100k"]["sum_kop"] == 9 * 9_950_000 + 6_000_000 + 7_000_000
    assert bands["50k_100k"]["levels"] == {"I-1": 2, "I-2": 6, "I-3": 1, "none": 2}
    assert bands["lt_50k"]["n"] == 0
    assert levels["I-1"]["n"] == 2
    assert levels["I-2"]["n"] == 6
    assert levels["I-3"]["n"] == 1
    assert levels["none"]["n"] == 2
    assert levels["none"]["share"] == pytest.approx(2 / 11)
    assert coverage["focus_50000_99550_uah"] == {"n": 11, "sum_kop": 102_550_000, "in_queue": 9}


def test_build_when_rebuilt_then_same_directory_and_files_untouched(tmp_path: Path, context: WatchlistContext) -> None:
    # Arrange
    base = write_base(tmp_path / "base", _standard_tenders(), _standard_series())
    options = WatchlistOptions(memory_limit_mb=256)
    first = build_watchlist(base, tmp_path / "out", context, options)
    stamp = (first / OUTPUT_FILE).stat().st_mtime_ns

    # Act
    second = build_watchlist(base, tmp_path / "out", context, options)

    # Assert
    assert second == first
    assert (second / OUTPUT_FILE).stat().st_mtime_ns == stamp
    assert [p.name for p in (tmp_path / "out").iterdir()] == [first.name]


def test_build_when_rules_version_changes_then_watchlist_id_changes(tmp_path: Path, context: WatchlistContext) -> None:
    # Arrange
    base = write_base(tmp_path / "base", _standard_tenders(), _standard_series())
    first = build_watchlist(base, tmp_path / "out", context, WatchlistOptions(memory_limit_mb=256))

    # Act
    second = build_watchlist(
        base, tmp_path / "out", context, WatchlistOptions(memory_limit_mb=256), WatchlistRules(version="rules_v2")
    )

    # Assert
    assert second != first
    assert verify_watchlist_bundle(second).base_dataset_id == BASE_DATASET_ID
    assert verify_watchlist_bundle(second).rules.version == "rules_v2"


def test_build_when_pair_threshold_raised_then_rows_follow_rules_parameter(
    tmp_path: Path, context: WatchlistContext
) -> None:
    # Arrange
    tenders = [Tender(1, features={**_QUIET, "pair_prior_count_365d": 3.0}, buyer="11111111")]

    # Act
    strict = _build_with_rules(tmp_path / "a", context, tenders, WatchlistRules(pair_min=4))
    lax = _build_with_rules(tmp_path / "b", context, tenders, WatchlistRules(pair_min=3))

    # Assert
    assert _frame(strict).height == 0
    assert _frame(lax).height == 1


def _build_with_rules(tmp_path: Path, context: WatchlistContext, tenders: list[Tender], rules: WatchlistRules) -> Path:
    base = write_base(tmp_path / "base", tenders, [])
    return build_watchlist(base, tmp_path / "out", context, WatchlistOptions(memory_limit_mb=256), rules)


def test_build_when_no_candidates_then_empty_queue_is_published(tmp_path: Path, context: WatchlistContext) -> None:
    # Arrange
    tenders = [Tender(1, segment="B", features=_I2)]

    # Act
    directory = _build(tmp_path, context, tenders, [])
    manifest = verify_watchlist_bundle(directory)

    # Assert
    assert _frame(directory).height == 0
    assert manifest.files["indicator_watchlist"].rows == 0
    assert manifest.counters["candidates"] == 0


def test_build_when_base_file_changed_after_manifest_then_schema_error(
    tmp_path: Path, context: WatchlistContext
) -> None:
    # Arrange
    base = write_base(tmp_path / "base", _standard_tenders(), _standard_series())
    with (base / "tender_series.parquet").open("ab") as stream:
        stream.write(b"x")

    # Act / Assert
    with pytest.raises(SchemaError, match="змінився"):
        build_watchlist(base, tmp_path / "out", context)


def test_build_when_base_manifest_missing_then_schema_error(tmp_path: Path, context: WatchlistContext) -> None:
    # Arrange
    base = write_base(tmp_path / "base", _standard_tenders(), _standard_series())
    (base / "manifest.json").unlink()

    # Act / Assert
    with pytest.raises(SchemaError, match="manifest"):
        build_watchlist(base, tmp_path / "out", context)


def test_build_when_flag_is_not_integral_then_schema_error_and_nothing_published(
    tmp_path: Path, context: WatchlistContext
) -> None:
    # Arrange
    tenders = [Tender(1, features={**_QUIET, "series_sum_crosses_threshold": 0.5})]
    base = write_base(tmp_path / "base", tenders, [])

    # Act / Assert
    with pytest.raises(SchemaError, match="цілою"):
        build_watchlist(base, tmp_path / "out", context)
    assert [p for p in (tmp_path / "out").iterdir() if not p.name.startswith(".")] == []


def test_build_when_output_inside_base_then_schema_error(tmp_path: Path, context: WatchlistContext) -> None:
    # Arrange
    base = write_base(tmp_path / "base", _standard_tenders(), _standard_series())

    # Act / Assert
    with pytest.raises(SchemaError, match="окремо"):
        build_watchlist(base, base, context)


def test_verify_when_output_file_tampered_then_schema_error(standard: Path) -> None:
    # Arrange
    with (standard / OUTPUT_FILE).open("ab") as stream:
        stream.write(b"x")

    # Act / Assert
    with pytest.raises(SchemaError):
        verify_watchlist_bundle(standard)


def test_verify_when_manifest_id_forged_then_schema_error(standard: Path) -> None:
    # Arrange
    path = standard / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["watchlist_id"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="Ідентичність"):
        verify_watchlist_bundle(standard)


def test_options_when_invalid_then_schema_error() -> None:
    with pytest.raises(SchemaError):
        WatchlistOptions(batch_rows=0)


def test_product_builder_digest_when_computed_then_watchlist_modules_are_not_hashed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: збирач вітрини не має впливати на ідентичність продуктового набору
    hashed: list[str] = []

    def record(path: Path) -> str:
        hashed.append(path.as_posix())
        return "0" * 64

    monkeypatch.setattr(product_views, "file_sha256", record)

    # Act
    product_views._builder_digest()

    # Assert
    assert hashed
    new_modules = ("services/etl/watchlist.py", "_watchlist_models.py", "db/watchlist_")
    assert not [path for path in hashed if any(name in path for name in new_modules)]
    assert any(path.endswith("domain/indicators/watchlist.py") for path in hashed)


def test_build_when_hhi_exceeds_one_by_rounding_noise_then_treated_as_one(
    tmp_path: Path, context: WatchlistContext
) -> None:
    # Arrange
    features = {**_QUIET, "buyer_hhi_window": 1.0 + 1e-12, "buyer_history_support_365d": 10.0}
    tenders = [Tender(1, features=features)]

    # Act
    frame = _frame(_build(tmp_path, context, tenders, []))

    # Assert
    assert frame.get_column("i3_state").to_list() == ["fired"]


def test_build_when_hhi_clearly_above_one_then_schema_error(tmp_path: Path, context: WatchlistContext) -> None:
    # Arrange
    tenders = [Tender(1, features={**_QUIET, "buyer_hhi_window": 1.5})]
    base = write_base(tmp_path / "base", tenders, [])

    # Act / Assert
    with pytest.raises(SchemaError, match="buyer_hhi_window"):
        build_watchlist(base, tmp_path / "out", context)


def test_build_when_cpv2_has_one_digit_then_padded_to_two(tmp_path: Path, context: WatchlistContext) -> None:
    # Arrange
    base = write_base(tmp_path / "base", [Tender(1, features=_I2)], [])
    frame = pl.read_parquet(base / "fact_tender.parquet").with_columns(pl.lit("9").alias("cpv2"))
    frame.write_parquet(base / "fact_tender.parquet")
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["fact_tender"]["sha256"] = file_sha256(base / "fact_tender.parquet")
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Act
    result = build_watchlist(base, tmp_path / "out", context)

    # Assert
    assert _frame(result).get_column("cpv2").to_list() == ["09"]


def test_unobserved_rules_when_feature_missing_everywhere_then_rule_listed(
    tmp_path: Path, context: WatchlistContext
) -> None:
    # Arrange: жоден кандидат не має значень I1
    tenders = [Tender(1, features={"in_salient_band_1pct": 1.0, "pair_prior_count_365d": 0.0})]

    # Act
    manifest = verify_watchlist_bundle(_build(tmp_path, context, tenders, []))

    # Assert
    assert unobserved_rules(manifest) == ["I1", "I3"]


def test_unobserved_rules_when_no_candidates_then_empty(tmp_path: Path, context: WatchlistContext) -> None:
    # Arrange
    manifest = verify_watchlist_bundle(_build(tmp_path, context, [Tender(1, segment="B")], []))

    # Assert
    assert unobserved_rules(manifest) == []
