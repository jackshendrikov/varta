import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import polars as pl
import pytest
import structlog

from tests.product_fixtures import product_sources, replace_source
from varta.core.exceptions import SchemaError
from varta.domain.indicators.concentration import herfindahl
from varta.services.etl._product_models import ProductOptions
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.indicators._concentration import _concentration_sweep
from varta.services.etl.product_views import (
    _materialize_concentration,
    build_product_views,
    inventory_product_sources,
    verify_product_bundle,
)


def test_concentration_when_multiple_months_then_materializes_each_month_once(tmp_path: Path) -> None:
    sql = Path("sql/product_views.sql").read_text(encoding="utf-8")
    start = sql.index("CREATE MACRO concentration_month(")
    end = sql.index("CREATE TABLE series_windows", start)
    calls: list[tuple[int, ...]] = []

    def portfolio(values: list[int]) -> float | None:
        calls.append(tuple(values))
        return herfindahl(values)

    with duckdb.connect(str(tmp_path / "concentration.duckdb"), config={"memory_limit": "128MB"}) as connection:
        connection.create_function("portfolio_hhi", portfolio, ["BIGINT[]"], "DOUBLE", null_handling="special")
        connection.create_function("deferred_window", lambda _start, _end: False, ["DATE", "DATE"], "BOOLEAN")
        connection.execute(
            "CREATE TABLE concentration_points AS SELECT '11111111' AS buyer_id, as_of::DATE AS as_of, "
            "as_of::DATE - 365 AS window_start FROM generate_series("
            "DATE '2023-12-01', DATE '2024-02-01', INTERVAL 1 MONTH) months(as_of)"
        )
        connection.execute(
            "CREATE TABLE concentration_events (buyer_id VARCHAR, as_of DATE, supplier_id VARCHAR, "
            "award_value_kop BIGINT, contract_date_signed DATE, eligible BOOLEAN)"
        )
        connection.execute(
            "INSERT INTO concentration_events VALUES "
            "('11111111', '2023-12-01', '12345678', 12000, NULL, TRUE), "
            "('11111111', '2023-12-01', '87654321', 8000, '2023-11-01', TRUE), "
            "('11111111', '2024-01-01', '12345678', 5000, NULL, TRUE), "
            "('11111111', '2024-01-01', NULL, NULL, NULL, FALSE)"
        )
        connection.execute(sql[start:end])
        with structlog.testing.capture_logs() as logs:
            _materialize_concentration(connection)
        rows = connection.execute(
            "SELECT as_of, hhi, top_supplier_share, n_candidates, n_observed, coverage, award_value, "
            "award_dates_observed FROM buyer_concentration_monthly ORDER BY as_of"
        ).fetchall()
        calls_after_build = len(calls)
        connection.execute("SELECT * FROM buyer_concentration_monthly").fetchall()

    assert rows == [
        (date(2023, 12, 1), pytest.approx(0.52), pytest.approx(0.6), 2, 2, 1.0, Decimal("200.00"), 1),
        (date(2024, 1, 1), 1.0, 1.0, 2, 1, 0.5, Decimal("50.00"), 0),
        (date(2024, 2, 1), None, None, 0, 0, None, None, 0),
    ]
    assert len(calls) == calls_after_build == 2
    assert [entry["stage"] for entry in logs if entry["event"] == "product_views.stage_finish"] == [
        "concentration:2023-12-01",
        "concentration:2024-01-01",
        "concentration:2024-02-01",
    ]


def test_build_when_sql_fails_then_reports_projection_and_complete_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = product_sources(tmp_path)
    sql = tmp_path / "broken.sql"
    sql.write_text("CREATE TABLE broken AS SELECT missing_column;", encoding="utf-8")
    monkeypatch.setattr("varta.services.etl.product_views._SQL", sql)
    monkeypatch.setattr("varta.services.etl.product_views._builder_digest", lambda: "a" * 64)

    with structlog.testing.capture_logs() as logs, pytest.raises(SchemaError) as caught:
        build_product_views(sources, tmp_path / "products", ProductOptions())

    assert isinstance(caught.value.__cause__, duckdb.BinderException)
    assert "sql:broken" in str(caught.value)
    assert str(caught.value.__cause__) in str(caught.value)
    assert logs[-1]["event"] == "product_views.stage_failed"
    assert logs[-1]["stage"] == "sql:broken"
    assert not list((tmp_path / "products").iterdir())


def test_build_when_export_fails_then_reports_stage_and_preserves_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = product_sources(tmp_path)
    original = OSError("No space left on device\nAdditional filesystem detail")

    def fail_export(_connection: object, _directory: Path) -> None:
        raise original

    monkeypatch.setattr("varta.services.etl.product_views._export", fail_export)

    with pytest.raises(SchemaError) as caught:
        build_product_views(sources, tmp_path / "products", ProductOptions())

    assert caught.value.__cause__ is original
    assert "export" in str(caught.value)
    assert str(original) in str(caught.value)
    assert not list((tmp_path / "products").iterdir())


def test_inventory_when_accepted_input_missing_then_fails_closed(tmp_path: Path) -> None:
    # Arrange
    manifest = tmp_path / "accepted.json"
    manifest.write_text(json.dumps({"data_nodes": {}}), encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="silver_tenders"):
        inventory_product_sources(tmp_path, manifest)


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    return build_product_views(product_sources(tmp_path), tmp_path / "products", ProductOptions(batch_size=2))


def test_product_dictionaries_when_known_and_unknown_regions_then_publish_names_and_explicit_unknown(
    tmp_path: Path,
) -> None:
    sources = product_sources(tmp_path)
    mart = pl.read_parquet(sources.artifacts["mart"].path).with_columns(
        pl.Series("region", ["м. Київ", "Київська область", "0000000", None])
    )
    sources = replace_source(sources, "mart", mart)

    bundle = build_product_views(sources, tmp_path / "products", ProductOptions())

    cpv = pl.read_parquet(bundle / "product_cpv.parquet").row(0, named=True)
    regions = pl.read_parquet(bundle / "product_region.parquet")
    assert cpv == {"cpv5": "09130", "name_uk": "Нафта і дистиляти", "known": True}
    assert regions.filter(pl.col("region") == "м. Київ")["name_uk"][0] == "м. Київ"
    assert regions.filter(pl.col("region") == "0000000")["known"][0] is False
    assert verify_product_bundle(bundle).coverage["unknown_region_names"] == 1


def test_concentration_when_month_boundary_then_excludes_current_day_and_matches_domain(bundle: Path) -> None:
    # Act
    frame = pl.read_parquet(bundle / "buyer_concentration_monthly.parquet")
    point = frame.filter(pl.col("as_of") == date(2023, 12, 1)).row(0, named=True)

    # Assert
    assert point["hhi"] == pytest.approx(herfindahl([12000000, 8000000]))
    assert point["hhi"] == pytest.approx(0.52)
    assert point["n_observed"] == 3
    assert point["award_value"] == Decimal("200000.00")
    assert point["award_dates_observed"] == 0


def test_series_when_same_supplier_then_exact_members_and_threshold(bundle: Path) -> None:
    # Act
    frame = pl.read_parquet(bundle / "tender_series.parquet")
    series = frame.filter(pl.col("as_of") == date(2023, 11, 10)).row(0, named=True)
    members = pl.read_parquet(bundle / "series_members.parquet").filter(pl.col("series_id") == series["series_id"])

    # Assert
    assert members["tender_id"].to_list() == [f"{1:032x}", f"{2:032x}"]
    assert series["total_value"] == Decimal("120000.00")
    assert series["threshold_value"] == Decimal("100000.00")
    assert series["crosses_threshold"] is True


def test_monitorings_when_multiple_conclusions_then_keep_status_and_temporal_availability(bundle: Path) -> None:
    # Act
    frame = pl.read_parquet(bundle / "tender_monitorings.parquet")

    # Assert
    assert frame.height == 2
    assert frame["available_before_tender"].to_list() == [True, False]
    assert frame["api_observed_at"].null_count() == 2


def test_reference_when_tied_scores_then_same_tail_and_no_fake_top_percent(bundle: Path) -> None:
    # Act
    fact = pl.read_parquet(bundle / "fact_tender.parquet")
    buyer = pl.read_parquet(bundle / "buyer_summary.parquet").row(0, named=True)

    # Assert
    assert fact["tail_share"].to_list() == [1.0, 1.0, 1.0, None]
    assert fact["top_1pct"].sum() == 0
    assert buyer["n_scored"] == 3
    assert buyer["top_share"] == 0
    assert fact["score_unavailable_reason"][3] == "insufficient_inputs"
    assert fact["top_1pct"][3] is None


def test_build_when_sources_unchanged_then_idempotent_and_scientific_hashes_preserved(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    options = ProductOptions(batch_size=2)

    # Act
    first = build_product_views(sources, tmp_path / "products", options)
    second = build_product_views(sources, tmp_path / "products", options)

    # Assert
    assert first == second
    assert all(file_sha256(a.path) == a.sha256 for a in sources.artifacts.values())
    manifest = verify_product_bundle(first)
    assert manifest.observed_at is None
    assert manifest.coverage["cpv_uncovered"] == 0
    assert manifest.coverage["unknown_cpv_names"] == 0


def test_build_when_accepted_hash_changed_then_rejects_before_output(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    sources.artifacts["vocabulary"].path.write_text('{"changed":true}')

    # Act / Assert
    with pytest.raises(SchemaError, match="vocabulary"):
        build_product_views(sources, tmp_path / "products", ProductOptions())
    assert not (tmp_path / "products").exists()


def test_suppliers_when_multiple_then_no_duplicated_money(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    frame = pl.read_parquet(sources.artifacts["silver"].path).with_columns(
        pl.when(pl.col("id") == f"{4:032x}")
        .then(pl.lit(["12345678", "87654321"]))
        .otherwise(pl.col("supplier_ids"))
        .alias("supplier_ids")
    )
    sources = replace_source(sources, "silver", frame)

    # Act
    result = build_product_views(sources, tmp_path / "products", ProductOptions())
    suppliers = pl.read_parquet(result / "buyer_supplier_summary.parquet")

    # Assert
    assert suppliers["award_value"].sum() == Decimal("200000.00")
    assert suppliers["n_tenders"].sum() == 5
    assert suppliers["n_attributed"].sum() == 3
    amounts = pl.read_parquet(result / "buyer_supplier_amounts.parquet").row(0, named=True)
    assert amounts["procedure_amount"] == Decimal("1190000.00")
    assert amounts["attributed_amount"] == Decimal("200000.00")
    assert amounts["unattributed_amount"] == Decimal("990000.00")


def test_privacy_when_raw_person_identifier_then_fails_closed(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    frame = pl.read_parquet(sources.artifacts["silver"].path).with_columns(pl.lit("1234567890").alias("supplier_id"))
    mart = pl.read_parquet(sources.artifacts["mart"].path).with_columns(pl.lit("1234567890").alias("supplier_id_hash"))
    sources = replace_source(sources, "mart", mart)
    sources = replace_source(sources, "silver", frame)

    # Act / Assert
    with pytest.raises(SchemaError, match="незнеособлені"):
        build_product_views(sources, tmp_path / "products", ProductOptions())


@pytest.mark.parametrize("unsafe_id", ["1234567890", "unsupported-scheme", "a" * 64])
def test_privacy_when_buyer_identifier_unsupported_then_suppress_identity_and_preserve_procedures(
    tmp_path: Path, unsafe_id: str
) -> None:
    sources = product_sources(tmp_path)
    mart = pl.read_parquet(sources.artifacts["mart"].path).with_columns(
        pl.when(pl.col("tender_id").is_in([f"{1:032x}", f"{2:032x}"]))
        .then(pl.lit(unsafe_id))
        .otherwise(pl.col("buyer_id"))
        .alias("buyer_id"),
        pl.lit(unsafe_id).alias("procuring_entity_id"),
    )
    silver = pl.read_parquet(sources.artifacts["silver"].path).with_columns(
        pl.when(pl.col("id").is_in([f"{1:032x}", f"{2:032x}"]))
        .then(pl.lit(unsafe_id))
        .otherwise(pl.col("buyer_id"))
        .alias("buyer_id")
    )
    sources = replace_source(sources, "mart", mart)
    sources = replace_source(sources, "silver", silver)
    frozen_hashes = {name: file_sha256(item.path) for name, item in sources.artifacts.items()}

    bundle = build_product_views(sources, tmp_path / "products", ProductOptions())

    fact = pl.read_parquet(bundle / "fact_tender.parquet")
    suppressed = fact.filter(pl.col("tender_id").is_in([f"{1:032x}", f"{2:032x}"]))
    assert fact.height == 4
    assert suppressed["buyer_id"].null_count() == 2
    assert suppressed["buyer_name"].null_count() == 2
    assert fact["procuring_entity_id"].null_count() == 4
    assert suppressed["score_final"].to_list() == [Decimal("0.500000000")] * 2
    assert (
        suppressed["indicators"].to_list()
        == mart.filter(pl.col("tender_id").is_in([f"{1:032x}", f"{2:032x}"]))["indicators"].to_list()
    )
    assert pl.read_parquet(bundle / "buyer_summary.parquet")["n_catalog"].to_list() == [2]
    assert unsafe_id not in pl.read_parquet(bundle / "tender_series.parquet")["buyer_id"].to_list()
    manifest = verify_product_bundle(bundle)
    assert manifest.coverage["suppressed_buyer_identifiers"] == 2
    assert manifest.coverage["suppressed_procuring_entity_identifiers"] == 4
    assert frozen_hashes == {name: file_sha256(item.path) for name, item in sources.artifacts.items()}


def test_concentration_when_multiple_suppliers_then_replays_accepted_primary_supplier_policy(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    silver = pl.read_parquet(sources.artifacts["silver"].path).with_columns(
        pl.when(pl.col("id") == f"{1:032x}")
        .then(pl.lit(["12345678", "87654321"]))
        .otherwise(pl.col("supplier_ids"))
        .alias("supplier_ids")
    )
    sources = replace_source(sources, "silver", silver)
    placeholder = {
        "id": "f" * 32,
        "buyer_id": "11111111",
        "cpv5": "09130",
        "regime_date": date(2023, 12, 1),
        "supplier_id": None,
        "currency": "UAH",
        "award_value_kop": None,
    }
    focal = tmp_path / "focal.parquet"
    pl.concat(
        [silver.select(*placeholder), pl.DataFrame([placeholder], schema=silver.select(*placeholder).schema)]
    ).write_parquet(focal)
    expected = _concentration_sweep(focal, 365, frozenset(), ()).filter(pl.col("tender_id") == "f" * 32)

    # Act
    result = build_product_views(sources, tmp_path / "products", ProductOptions())
    point = pl.read_parquet(result / "buyer_concentration_monthly.parquet").filter(pl.col("as_of") == date(2023, 12, 1))

    # Assert
    assert point["hhi"][0] == pytest.approx(expected["buyer_hhi_window"][0])
    assert point["top_supplier_share"][0] == pytest.approx(expected["top_supplier_share_window"][0])
    assert verify_product_bundle(result).concentration_attribution_policy == "primary_supplier_proxy"


def test_monitoring_when_conclusion_date_missing_then_temporal_relation_unknown(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    monitorings = pl.read_parquet(sources.artifacts["monitorings"].path).with_columns(
        pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("conclusion_published_at")
    )
    sources = replace_source(sources, "monitorings", monitorings)

    # Act
    result = build_product_views(sources, tmp_path / "products", ProductOptions())

    # Assert
    assert pl.read_parquet(result / "tender_monitorings.parquet")["available_before_tender"].null_count() == 2


def test_buyers_when_no_scores_then_share_and_max_score_null(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    mart = pl.read_parquet(sources.artifacts["mart"].path).with_columns(
        pl.lit(None, dtype=pl.Float64).alias("score_final"), pl.lit("{}").alias("indicators")
    )
    sources = replace_source(sources, "mart", mart)

    # Act
    result = build_product_views(sources, tmp_path / "products", ProductOptions())
    buyer = pl.read_parquet(result / "buyer_summary.parquet").row(0, named=True)

    # Assert
    assert buyer["n_scored"] == 0
    assert buyer["top_share"] is None
    assert buyer["max_score"] is None


def test_bundle_when_frozen_model_copy_changed_then_rejects(bundle: Path) -> None:
    # Arrange
    (bundle / "model.json").write_text("{}", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="метадані змінилися"):
        verify_product_bundle(bundle)


def test_sources_when_scored_and_silver_money_disagree_then_rejects(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    mart = pl.read_parquet(sources.artifacts["mart"].path).with_columns(pl.lit(Decimal("1.00")).alias("tender_value"))
    sources = replace_source(sources, "mart", mart)

    # Act / Assert
    with pytest.raises(SchemaError, match="Каталог і silver"):
        build_product_views(sources, tmp_path / "products", ProductOptions())


def test_macro_when_multiple_currencies_then_amounts_kept_separate(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    for name, key in (("silver", "id"), ("mart", "tender_id")):
        frame = pl.read_parquet(sources.artifacts[name].path).with_columns(
            pl.when(pl.col(key) == f"{4:032x}").then(pl.lit("EUR")).otherwise(pl.col("currency")).alias("currency")
        )
        sources = replace_source(sources, name, frame)

    # Act
    result = build_product_views(sources, tmp_path / "products", ProductOptions())
    overview = pl.read_parquet(result / "macro_summary.parquet").filter(pl.col("dimension") == "overview")

    # Assert
    assert dict(overview.select("currency", "total_value").iter_rows()) == {
        "UAH": Decimal("200000.00"),
        "EUR": Decimal("990000.00"),
    }


def test_macro_when_currency_missing_then_unknown_amount_not_summed(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    for name in ("silver", "mart"):
        sources = replace_source(
            sources,
            name,
            pl.read_parquet(sources.artifacts[name].path).with_columns(pl.lit(None, dtype=pl.String).alias("currency")),
        )

    # Act
    result = build_product_views(sources, tmp_path / "products", ProductOptions())
    overview = pl.read_parquet(result / "macro_summary.parquet").filter(pl.col("dimension") == "overview")

    # Assert
    assert overview["total_value"][0] is None
    assert overview["n_amount"][0] == 0


def test_monthly_when_disclosure_window_censored_then_no_comparable_hhi(tmp_path: Path) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    for name in ("silver", "mart"):
        frame = pl.read_parquet(sources.artifacts[name].path).with_columns(
            pl.when(pl.col("regime_date") < date(2023, 12, 1))
            .then(pl.col("regime_date").dt.offset_by("-1y"))
            .otherwise(pl.col("regime_date"))
            .alias("regime_date")
        )
        sources = replace_source(sources, name, frame)

    # Act
    result = build_product_views(sources, tmp_path / "products", ProductOptions())
    points = pl.read_parquet(result / "buyer_concentration_monthly.parquet")
    point = points.filter(pl.col("as_of") == date(2023, 10, 1)).row(0, named=True)

    # Assert
    assert point["deferred_censored"] is True
    assert point["n_observed"] == 3
    assert point["hhi"] is None
    assert point["top_supplier_share"] is None
