import json
from datetime import date
from pathlib import Path

import duckdb
import polars as pl
import pytest

from tests.watchlist_fixtures import BASE_DATASET_ID, THRESHOLDS_CSV, Series, Tender, tid, write_base
from varta.core.exceptions import SchemaError
from varta.services.etl._watchlist_sources import WatchlistOverlay, read_overlay, stage_sources, validate_feature_keys
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.watchlist import WatchlistOptions, build_watchlist, verify_watchlist_bundle, watchlist_context


def test_build_when_series_missing_above_limit_then_refuses_publication(tmp_path: Path) -> None:
    base = write_base(tmp_path / "base", [Tender(1, features={"series_sum_crosses_threshold": 1.0})], [])

    with pytest.raises(SchemaError, match="1.*1.*100"):
        build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV))

    assert not list((tmp_path / "out").glob("watchlist_*"))


def test_build_when_feature_key_absent_then_names_key_and_refuses_publication(tmp_path: Path) -> None:
    base = write_base(tmp_path / "base", [Tender(1)], [])
    features = pl.read_parquet(base / "tender_features.parquet")
    payload = json.loads(features["features"][0])
    del payload["indicator_values"]["buyer_history_support_365d"]
    features.with_columns(pl.lit(json.dumps(payload)).alias("features")).write_parquet(base / "tender_features.parquet")
    manifest_path = base / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["tender_features"]["sha256"] = file_sha256(base / "tender_features.parquet")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SchemaError, match="buyer_history_support_365d"):
        build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV))


def test_build_when_scored_series_and_band_then_card_keeps_both_thresholds(tmp_path: Path) -> None:
    base = write_base(
        tmp_path / "base",
        [
            Tender(
                1, score=0.7, reason=None, features={"series_sum_crosses_threshold": 1.0, "in_salient_band_1pct": 1.0}
            )
        ],
        [Series("S1", date(2024, 3, 1), [1, 2])],
    )

    result = build_watchlist(
        base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV), WatchlistOptions(memory_limit_mb=256)
    )
    assert (result / "tender_indicator_context.parquet").exists()
    cards = pl.read_parquet(result / "tender_indicator_context.parquet")

    assert cards["tender_id"].to_list() == [tid(1)]
    assert cards["threshold_amount_kop"].to_list() == [10_000_000]
    assert cards["series_threshold_kop"].to_list() == [10_000_000]
    assert cards["series_value_to_threshold_ratio"].to_list() == [1.2]
    assert pl.read_parquet(result / "indicator_watchlist.parquet").height == 0
    assert cards["legal_value_to_threshold_ratio"].to_list() == [1.99]


def test_build_when_feature_keys_explicitly_null_then_unknown_is_preserved(tmp_path: Path) -> None:
    base = write_base(tmp_path / "base", [Tender(1)], [])

    result = build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV))
    cards = pl.read_parquet(result / "tender_indicator_context.parquet")

    assert cards["i1_state"].to_list() == ["unknown"]
    assert cards["i3_state"].to_list() == ["unknown"]
    assert cards["level"].to_list() == [None]


def test_build_when_buyer_unknown_then_default_coverage_keeps_procedure(tmp_path: Path) -> None:
    base = write_base(tmp_path / "base", [Tender(1, buyer=None, features={"in_salient_band_1pct": 1.0})], [])

    result = build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV))
    coverage = verify_watchlist_bundle(result).coverage

    queue = coverage["queue"]
    assert isinstance(queue, dict)
    assert queue["rows_buyer_rank_le_3"] == 1


def test_build_when_missing_series_is_exactly_one_percent_then_publishes_with_diagnostic(tmp_path: Path) -> None:
    tenders = [Tender(i, features={"series_sum_crosses_threshold": 1.0}) for i in range(1, 101)]
    base = write_base(tmp_path / "base", tenders, [Series("S1", date(2024, 3, 1), list(range(1, 100)))])

    result = build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV))
    manifest = verify_watchlist_bundle(result)

    assert manifest.coverage["i1_series"] == {"fired": 100, "without_series": 1, "without_series_share": 0.01}


def test_build_when_scored_cards_have_series_then_queue_orphans_are_not_diluted(tmp_path: Path) -> None:
    tenders = [Tender(1, features={"series_sum_crosses_threshold": 1.0})] + [
        Tender(i, score=0.7, reason=None, features={"series_sum_crosses_threshold": 1.0}) for i in range(2, 102)
    ]
    base = write_base(tmp_path / "base", tenders, [Series("S1", date(2024, 3, 1), list(range(2, 102)))])

    with pytest.raises(SchemaError, match="1 з 1"):
        build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV))


def _overlay(directory: Path, base: Path) -> Path:
    directory.mkdir()
    pl.DataFrame(
        {"tender_id": [tid(1)], "score_final": [None], "score_unavailable_reason": ["outside_model_support"]},
        schema={"tender_id": pl.String, "score_final": pl.Float64, "score_unavailable_reason": pl.String},
    ).write_parquet(directory / "score_refresh_fact_tender.parquet")
    pl.read_parquet(base / "tender_features.parquet").write_parquet(directory / "score_refresh_tender_features.parquet")
    files = {
        name: {
            "sha256": file_sha256(directory / f"{name}.parquet"),
            "rows": pl.read_parquet(directory / f"{name}.parquet").height,
        }
        for name in ("score_refresh_fact_tender", "score_refresh_tender_features")
    }
    manifest = directory / "score_refresh_manifest.json"
    model = directory / "model.json"
    model.write_text('{"model_id":"synthetic"}', encoding="utf-8")
    model_hash = file_sha256(model)
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "delta_id": "cd" * 32,
                "base_dataset_id": BASE_DATASET_ID,
                "target_dataset_id": "de" * 32,
                "base_model_id": "synthetic_previous",
                "base_model_sha256": "ef" * 32,
                "base_scored": 1,
                "built_at": "2026-10-11T00:00:00Z",
                "model_id": "synthetic",
                "model_sha256": model_hash,
                "source_sha256": {"model": model_hash},
                "builder_sha256": "ed" * 32,
                "files": files,
                "coverage": {"catalog": 2, "scored": 0},
                "assets": {"model.json": model_hash},
                "feature_names": [],
                "training_start": "2022-10-19",
                "training_end": "2024-12-31",
                "stratification": {},
                "per_buyer": 3,
            }
        ),
        encoding="utf-8",
    )
    return manifest


def test_build_when_partial_score_overlay_has_null_then_overrides_score_and_keeps_omitted_rows(tmp_path: Path) -> None:
    features = {"series_sum_crosses_threshold": 0.0, "in_salient_band_1pct": 1.0}
    base = write_base(
        tmp_path / "base", [Tender(1, score=0.7, reason=None, features=features), Tender(2, features=features)], []
    )
    original_hash = file_sha256(base / "fact_tender.parquet")
    context = watchlist_context(THRESHOLDS_CSV)
    overlay = _overlay(tmp_path / "overlay", base)
    plain = build_watchlist(base, tmp_path / "out", context)

    result = build_watchlist(base, tmp_path / "out", context, score_refresh_manifest=overlay)
    manifest = verify_watchlist_bundle(result)

    assert pl.read_parquet(result / "indicator_watchlist.parquet")["tender_id"].to_list() == [tid(1), tid(2)]
    assert pl.read_parquet(plain / "indicator_watchlist.parquet")["tender_id"].to_list() == [tid(2)]
    assert manifest.base_dataset_id == BASE_DATASET_ID
    assert manifest.score_refresh_id == "cd" * 32
    assert set(manifest.score_refresh_files) == {"score_refresh_fact_tender", "score_refresh_tender_features"}
    assert result != plain
    assert file_sha256(base / "fact_tender.parquet") == original_hash


def test_build_when_overlay_names_other_base_then_refuses_read(tmp_path: Path) -> None:
    base = write_base(tmp_path / "base", [Tender(1)], [])
    path = _overlay(tmp_path / "overlay", base)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["base_dataset_id"] = "ef" * 32
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SchemaError, match="іншому"):
        build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV), score_refresh_manifest=path)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_build_when_count_not_finite_then_names_source_column(tmp_path: Path, value: float) -> None:
    base = write_base(tmp_path / "base", [Tender(1, features={"pair_prior_count_365d": value})], [])

    with pytest.raises(SchemaError, match="pair_prior_count_365d"):
        build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV))


def test_build_when_overlay_model_file_changed_then_refuses_read(tmp_path: Path) -> None:
    base = write_base(tmp_path / "base", [Tender(1)], [])
    path = _overlay(tmp_path / "overlay", base)
    (path.parent / "model.json").write_text("{}", encoding="utf-8")

    with pytest.raises(SchemaError, match="Модель"):
        build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV), score_refresh_manifest=path)


def _replace_overlay_features(manifest: Path, features: pl.DataFrame) -> None:
    """Узгоджує синтетичну дельту з її маніфестом для перевірки змісту overlay."""
    path = manifest.parent / "score_refresh_tender_features.parquet"
    features.write_parquet(path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["files"]["score_refresh_tender_features"] = {"sha256": file_sha256(path), "rows": features.height}
    manifest.write_text(json.dumps(payload), encoding="utf-8")


def test_build_when_partial_feature_overlay_then_omitted_base_rule_kept(tmp_path: Path) -> None:
    # Arrange
    features = {"series_sum_crosses_threshold": 0.0, "in_salient_band_1pct": 1.0}
    base = write_base(
        tmp_path / "base", [Tender(1, score=0.7, reason=None, features=features), Tender(2, features=features)], []
    )
    overlay = _overlay(tmp_path / "overlay", base)
    original_hash = file_sha256(base / "tender_features.parquet")
    _replace_overlay_features(
        overlay, pl.read_parquet(base / "tender_features.parquet").filter(pl.col("tender_id") == tid(1))
    )

    # Act
    bundle = build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV), score_refresh_manifest=overlay)

    # Assert
    rows = pl.read_parquet(bundle / "indicator_watchlist.parquet")
    assert rows["tender_id"].to_list() == [tid(1), tid(2)]
    assert rows["i2_state"].to_list() == ["fired", "fired"]
    assert file_sha256(base / "tender_features.parquet") == original_hash


def test_stage_when_feature_overlay_has_null_then_explicit_null_kept(tmp_path: Path) -> None:
    # Arrange
    base = write_base(tmp_path / "base", [Tender(1), Tender(2)], [])
    manifest = _overlay(tmp_path / "overlay", base)
    _replace_overlay_features(
        manifest,
        pl.DataFrame(
            {"tender_id": [tid(1)], "features": [None]}, schema={"tender_id": pl.String, "features": pl.String}
        ),
    )

    # Act
    with duckdb.connect() as connection:
        stage_sources(connection, base, read_overlay(manifest, BASE_DATASET_ID))
        rows = connection.execute("SELECT tender_id, features FROM feature_source ORDER BY tender_id").fetchall()

    # Assert
    assert rows[0] == (tid(1), None)
    assert rows[1][0] == tid(2)
    assert rows[1][1] is not None


def test_stage_when_feature_overlay_has_duplicate_id_then_refuses_source(tmp_path: Path) -> None:
    # Arrange
    base = write_base(tmp_path / "base", [Tender(1)], [])
    manifest = _overlay(tmp_path / "overlay", base)
    features = pl.read_parquet(base / "tender_features.parquet")
    _replace_overlay_features(manifest, pl.concat([features, features]))

    # Act / Assert
    with duckdb.connect() as connection, pytest.raises(SchemaError, match="повторний"):
        stage_sources(connection, base, read_overlay(manifest, BASE_DATASET_ID))


def test_stage_when_large_feature_payload_then_overlay_fits_bounded_spill(tmp_path: Path) -> None:
    # Arrange
    base = tmp_path / "base"
    base.mkdir()
    overlay_dir = tmp_path / "overlay"
    overlay_dir.mkdir()
    spill = tmp_path / "spill"
    spill.mkdir()
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE features AS SELECT lpad(i::VARCHAR, 32, '0') AS tender_id, "
            "repeat('x', 32768) AS features FROM range(12000) t(i)"
        )
        connection.execute(f"COPY features TO '{base / 'tender_features.parquet'}' (FORMAT PARQUET)")
        connection.execute(
            f"COPY features TO '{overlay_dir / 'score_refresh_tender_features.parquet'}' (FORMAT PARQUET)"
        )
        connection.execute(
            "CREATE TABLE fact AS SELECT tender_id, NULL::DOUBLE AS score_final, "
            "NULL::VARCHAR AS score_unavailable_reason FROM features"
        )
        connection.execute(f"COPY fact TO '{base / 'fact_tender.parquet'}' (FORMAT PARQUET)")
        connection.execute(f"COPY fact TO '{overlay_dir / 'score_refresh_fact_tender.parquet'}' (FORMAT PARQUET)")

    # Act
    overlay = WatchlistOverlay(overlay_dir, "cd" * 32, {}, None, None)
    with duckdb.connect(
        config={
            "memory_limit": "128MB",
            "threads": 1,
            "temp_directory": str(spill),
            "max_temp_directory_size": "32MB",
            "preserve_insertion_order": False,
        }
    ) as connection:
        stage_sources(connection, base, overlay)
        result = connection.execute("SELECT count(*), sum(length(features)) FROM feature_source").fetchone()

    # Assert
    assert result == (12000, 12000 * 32768)


@pytest.mark.parametrize("payload", [{}, {"indicator_values": None}, {"indicator_values": []}])
def test_validate_when_indicator_object_missing_then_refuses_source(payload: dict[str, object]) -> None:
    with duckdb.connect() as connection:
        connection.execute("CREATE TABLE candidate_feature_source(tender_id VARCHAR, features VARCHAR)")
        connection.execute("INSERT INTO candidate_feature_source VALUES (?, ?)", ["synthetic", json.dumps(payload)])

        with pytest.raises(SchemaError, match="indicator_values"):
            validate_feature_keys(connection, ("pair_window_censored_365d",))


@pytest.mark.parametrize("value", [None, True, 0, 1.0])
def test_validate_when_last_key_has_valid_null_or_flag_then_accepts_source(value: object) -> None:
    with duckdb.connect() as connection:
        connection.execute("CREATE TABLE candidate_feature_source(tender_id VARCHAR, features VARCHAR)")
        connection.execute(
            "INSERT INTO candidate_feature_source VALUES (?, ?)",
            ["synthetic", json.dumps({"indicator_values": {"pair_window_censored_365d": value}})],
        )

        validate_feature_keys(connection, ("pair_window_censored_365d",))


@pytest.mark.parametrize("values", [{}, {"pair_window_censored_365d": "1"}, {"pair_window_censored_365d": []}])
def test_validate_when_last_key_absent_or_wrong_type_then_names_key(values: dict[str, object]) -> None:
    with duckdb.connect() as connection:
        connection.execute("CREATE TABLE candidate_feature_source(tender_id VARCHAR, features VARCHAR)")
        connection.execute(
            "INSERT INTO candidate_feature_source VALUES (?, ?)",
            ["synthetic", json.dumps({"indicator_values": values})],
        )

        with pytest.raises(SchemaError, match="pair_window_censored_365d"):
            validate_feature_keys(connection, ("pair_window_censored_365d",))
