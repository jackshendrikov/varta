import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from tests.product_fixtures import TenderSpec, population_sources
from varta.core.exceptions import SchemaError
from varta.db import orm_models  # noqa: F401 - реєструє метадані індексів
from varta.db.score_refresh import _fact_indexes
from varta.db.score_refresh_schema import AGGREGATE_TABLES, FACT_REFRESHED, REFRESH_TABLES, ROW_TABLES
from varta.repository.models import DEFAULT_PER_BUYER
from varta.services.etl._product_models import ProductOptions, ProductSources
from varta.services.etl._product_strata import Stratification
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.product_views import _dataset_id, build_product_views
from varta.services.etl.score_refresh import MANIFEST_NAME, build_score_refresh, verify_refresh_bundle

_B, _C = "22222222", "33333333"
_OPTIONS = ProductOptions(
    stratification=Stratification(support_amount_min=Decimal("50000"), support_amount_max=Decimal("1000000"))
)


def _tid(index: int) -> str:
    return f"{index + 1:032x}"


def _specs(scores: list[float | None]) -> list[TenderSpec]:
    """Вісім процедур: 0-5 у страті A:50k_100k, 6 - окрема страта B замовника B, 7 і 8 без бала."""
    specs = [TenderSpec(score=score) for score in scores[:6]]
    specs.append(TenderSpec(score=scores[6], segment="B", value=Decimal("300000.00"), buyer=_B))
    specs.append(TenderSpec(score=None, buyer=_C))
    specs.append(TenderSpec(score=None, buyer=_C, value=Decimal("5000000.00")))
    return specs


_OLD = [0.9, 0.8, 0.7, 0.6, None, None, 0.5]
_NEW = [0.9, None, 0.7, 0.6, 0.65, 0.1, 0.5]


@dataclass(frozen=True, slots=True)
class Scenario:
    previous: Path
    new_full: Path
    delta: Path
    sources: ProductSources


@pytest.fixture(scope="module")
def scenario(tmp_path_factory: pytest.TempPathFactory) -> Scenario:
    old_sources = population_sources(tmp_path_factory.mktemp("old"), _specs(_OLD))
    previous = build_product_views(old_sources, tmp_path_factory.mktemp("old_products"), ProductOptions())
    new_sources = population_sources(tmp_path_factory.mktemp("new"), _specs(_NEW))
    new_full = build_product_views(new_sources, tmp_path_factory.mktemp("new_products"), _OPTIONS)
    delta = build_score_refresh(new_full, previous, tmp_path_factory.mktemp("delta"), ProductOptions())
    return Scenario(previous, new_full, delta, new_sources)


def _frame(directory: Path, name: str) -> pl.DataFrame:
    return pl.read_parquet(directory / f"{name}.parquet")


def _ids(frame: pl.DataFrame) -> set[str]:
    return set(frame["tender_id"].to_list())


def _copy_bundle(source: Path, destination: Path) -> Path:
    shutil.copytree(source, destination)
    return destination


def _rewrite(bundle: Path, name: str, change: Callable[[pl.DataFrame], pl.DataFrame]) -> None:
    """Змінює файл публікації та узгоджує його хеш у manifest, щоб публікація лишилась валідною."""
    path = bundle / f"{name}.parquet"
    change(pl.read_parquet(path)).write_parquet(path)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"][name]["sha256"] = file_sha256(path)
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _set_first(column: str, value: str) -> Callable[[pl.DataFrame], pl.DataFrame]:
    return lambda frame: frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(pl.lit(value)).otherwise(pl.col(column)).alias(column)
    )


def test_fact_delta_when_scores_change_then_only_affected_rows_are_included(scenario: Scenario) -> None:
    delta = _frame(scenario.delta, "score_refresh_fact_tender")

    # 0-3: змінилася страта (n 4 -> 5), 1: втратила бал, 4-5: скоровані вперше, 8: лише причина відсутності бала
    assert _ids(delta) == {_tid(i) for i in (0, 1, 2, 3, 4, 5, 8)}
    assert delta.columns == ["tender_id", *FACT_REFRESHED]


def test_fact_delta_when_row_lost_score_then_all_score_columns_are_null(scenario: Scenario) -> None:
    row = _frame(scenario.delta, "score_refresh_fact_tender").filter(pl.col("tender_id") == _tid(1)).row(0, named=True)

    assert row["score_final"] is None and row["stratum"] is None and row["priority_band"] is None
    assert row["top_1pct"] is None and row["tail_count"] is None and row["buyer_rank"] is None
    assert row["indicators"] == "{}"


def test_fact_delta_when_row_scored_first_time_then_stratum_and_rank_are_filled(scenario: Scenario) -> None:
    delta = _frame(scenario.delta, "score_refresh_fact_tender")
    first = delta.filter(pl.col("tender_id") == _tid(4)).row(0, named=True)
    lowest = delta.filter(pl.col("tender_id") == _tid(5)).row(0, named=True)

    assert first["stratum"] == "A:50k_100k" and first["stratum_n"] == 5 and first["tail_count"] == 3
    assert first["score_final"] == Decimal("0.650000000") and first["score_unavailable_reason"] is None
    assert lowest["stratum_percentile"] == 0.0 and lowest["tail_count"] == 5 and lowest["priority_band"] == "C"


def test_fact_delta_when_never_scored_row_leaves_support_then_only_reason_changes(scenario: Scenario) -> None:
    row = _frame(scenario.delta, "score_refresh_fact_tender").filter(pl.col("tender_id") == _tid(8)).row(0, named=True)

    assert row["score_unavailable_reason"] == "outside_model_support" and row["score_final"] is None


def test_fact_delta_when_applied_over_previous_then_equals_full_build(scenario: Scenario) -> None:
    columns = ["tender_id", *FACT_REFRESHED]
    previous = _frame(scenario.previous, "fact_tender").select(columns)
    expected = _frame(scenario.new_full, "fact_tender").select(columns).sort("tender_id")
    delta = _frame(scenario.delta, "score_refresh_fact_tender")

    overlay = pl.concat([previous.filter(~pl.col("tender_id").is_in(delta["tender_id"])), delta]).sort("tender_id")

    assert_frame_equal(overlay, expected)


def test_features_delta_when_only_model_values_change_then_only_those_rows_are_included(scenario: Scenario) -> None:
    delta = _frame(scenario.delta, "score_refresh_tender_features")
    previous = _frame(scenario.previous, "tender_features")
    expected = _frame(scenario.new_full, "tender_features").sort("tender_id")

    assert _ids(delta) == {_tid(1), _tid(4), _tid(5)}
    overlay = pl.concat([previous.filter(~pl.col("tender_id").is_in(delta["tender_id"])), delta]).sort("tender_id")
    assert_frame_equal(overlay, expected)
    assert json.loads(delta.filter(pl.col("tender_id") == _tid(1))["features"][0])["model_values"] is None


@pytest.mark.parametrize("table", [t.target for t in AGGREGATE_TABLES])
def test_aggregate_when_rebuilt_then_matches_full_build_exactly(scenario: Scenario, table: str) -> None:
    delta = _frame(scenario.delta, f"score_refresh_{table}")
    expected = _frame(scenario.new_full, table)

    assert_frame_equal(delta, expected)


def test_buyer_summary_when_scores_change_then_counts_follow_new_scores(scenario: Scenario) -> None:
    summary = _frame(scenario.delta, "score_refresh_buyer_summary")
    first = summary.filter(pl.col("buyer_id") == "11111111").row(0, named=True)

    assert first["n_scored"] == 5 and first["n_catalog"] == 6 and first["max_score"] == Decimal("0.900000000")


def test_manifest_when_built_then_records_base_model_and_counts(scenario: Scenario) -> None:
    manifest = verify_refresh_bundle(scenario.delta)

    assert manifest.coverage == {"catalog": 9, "scored": 6}
    assert manifest.base_scored == 5
    assert manifest.files["score_refresh_fact_tender"].rows == 7
    assert manifest.stratification.support_amount_max == Decimal("1000000")
    assert set(manifest.files) == {t.copy.name for t in REFRESH_TABLES}


def test_build_when_repeated_then_returns_same_directory_without_rebuild(scenario: Scenario) -> None:
    before = (scenario.delta / MANIFEST_NAME).read_bytes()

    again = build_score_refresh(scenario.new_full, scenario.previous, scenario.delta.parent, ProductOptions())

    assert again == scenario.delta and (again / MANIFEST_NAME).read_bytes() == before


def test_build_when_target_equals_previous_then_row_deltas_are_empty(scenario: Scenario, tmp_path: Path) -> None:
    delta = build_score_refresh(scenario.previous, scenario.previous, tmp_path / "delta", ProductOptions())

    manifest = verify_refresh_bundle(delta)
    assert manifest.files["score_refresh_fact_tender"].rows == 0
    assert manifest.files["score_refresh_tender_features"].rows == 0
    assert manifest.files["score_refresh_buyer_summary"].rows == 3


def test_build_when_catalog_count_differs_then_schema_error(scenario: Scenario, tmp_path: Path) -> None:
    bigger = build_product_views(
        population_sources(tmp_path / "b", [*_specs(_NEW), TenderSpec(score=0.3)]), tmp_path / "pb", ProductOptions()
    )

    with pytest.raises(SchemaError, match="Кількість"):
        build_score_refresh(bigger, scenario.previous, tmp_path / "delta", ProductOptions())


def test_build_when_target_ids_differ_at_same_count_then_population_error(scenario: Scenario, tmp_path: Path) -> None:
    target = _copy_bundle(scenario.new_full, tmp_path / "target")
    _rewrite(target, "fact_tender", _set_first("tender_id", "f" * 32))

    with pytest.raises(SchemaError, match="Сукупність"):
        build_score_refresh(target, scenario.previous, tmp_path / "delta", ProductOptions())


def test_build_when_feature_ids_differ_then_schema_error(scenario: Scenario, tmp_path: Path) -> None:
    target = _copy_bundle(scenario.new_full, tmp_path / "target")
    _rewrite(target, "tender_features", _set_first("tender_id", "f" * 32))

    with pytest.raises(SchemaError, match="Склад ознак"):
        build_score_refresh(target, scenario.previous, tmp_path / "delta", ProductOptions())


def test_build_when_static_aggregate_column_differs_then_drift_is_rejected(scenario: Scenario, tmp_path: Path) -> None:
    target = _copy_bundle(scenario.new_full, tmp_path / "target")
    _rewrite(target, "buyer_summary", lambda frame: frame.with_columns(pl.col("n_catalog") + 1))

    with pytest.raises(SchemaError, match="Агрегат buyer_summary"):
        build_score_refresh(target, scenario.previous, tmp_path / "delta", ProductOptions())


def test_build_when_only_features_json_changed_then_only_features_delta_has_the_row(
    scenario: Scenario, tmp_path: Path
) -> None:
    # Рядок 7 не змінює ні бала, ні страти: різниця лише в JSON ознак
    target = _copy_bundle(scenario.new_full, tmp_path / "target")
    changed = pl.col("tender_id") == _tid(7)
    _rewrite(
        target,
        "tender_features",
        lambda frame: frame.with_columns(
            pl.when(changed).then(pl.lit('{"changed": 1}')).otherwise(pl.col("features")).alias("features")
        ),
    )

    delta = build_score_refresh(target, scenario.previous, tmp_path / "delta", ProductOptions())

    assert _ids(_frame(delta, "score_refresh_tender_features")) == {_tid(i) for i in (1, 4, 5, 7)}
    assert _tid(7) not in _ids(_frame(delta, "score_refresh_fact_tender"))


def _set_source_hash(bundle: Path, name: str, value: str) -> None:
    """Підміняє хеш входу в manifest і узгоджує dataset_id, щоб публікація лишилась валідною."""
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["source_sha256"][name] = value
    manifest["dataset_id"] = _dataset_id(manifest["source_sha256"], manifest["builder_sha256"])
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_build_when_static_fact_column_differs_then_schema_error(scenario: Scenario, tmp_path: Path) -> None:
    target = _copy_bundle(scenario.new_full, tmp_path / "target")
    _rewrite(target, "fact_tender", lambda frame: frame.with_columns(pl.col("award_value") + Decimal("1.00")))

    with pytest.raises(SchemaError, match="Статичні колонки fact_tender"):
        build_score_refresh(target, scenario.previous, tmp_path / "delta", ProductOptions())


def test_build_when_static_fact_column_missing_in_target_then_schema_error(scenario: Scenario, tmp_path: Path) -> None:
    target = _copy_bundle(scenario.new_full, tmp_path / "target")
    _rewrite(target, "fact_tender", lambda frame: frame.drop("award_value"))

    with pytest.raises(SchemaError, match="Статичні колонки fact_tender"):
        build_score_refresh(target, scenario.previous, tmp_path / "delta", ProductOptions())


@pytest.mark.parametrize("name", ["silver", "monitorings", "thresholds", "snapshot_manifest"])
def test_build_when_score_independent_input_differs_then_schema_error(
    scenario: Scenario, tmp_path: Path, name: str
) -> None:
    target = _copy_bundle(scenario.new_full, tmp_path / "target")
    _set_source_hash(target, name, "0" * 64)

    with pytest.raises(SchemaError, match=rf"Входи, незалежні від бала.*{name}"):
        build_score_refresh(target, scenario.previous, tmp_path / "delta", ProductOptions())


def test_build_when_only_score_dependent_inputs_differ_then_delta_is_built(scenario: Scenario) -> None:
    full = json.loads((scenario.new_full / "manifest.json").read_text(encoding="utf-8"))["source_sha256"]
    old = json.loads((scenario.previous / "manifest.json").read_text(encoding="utf-8"))["source_sha256"]

    differing = {name for name in full if full[name] != old[name]}

    assert differing <= {"accepted_manifest", "features", "mart", "model"} and differing
    assert verify_refresh_bundle(scenario.delta).source_sha256 == full


def test_build_when_target_has_no_stratification_then_schema_error(scenario: Scenario, tmp_path: Path) -> None:
    target = _copy_bundle(scenario.new_full, tmp_path / "target")
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    manifest["stratification"] = None
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SchemaError, match="страт"):
        build_score_refresh(target, scenario.previous, tmp_path / "delta", ProductOptions())


def test_build_when_previous_file_tampered_then_schema_error(scenario: Scenario, tmp_path: Path) -> None:
    previous = _copy_bundle(scenario.previous, tmp_path / "previous")
    (previous / "fact_tender.parquet").write_bytes(b"tampered")

    with pytest.raises(SchemaError):
        build_score_refresh(scenario.new_full, previous, tmp_path / "delta", ProductOptions())


def test_build_when_target_file_tampered_then_schema_error(scenario: Scenario, tmp_path: Path) -> None:
    target = _copy_bundle(scenario.new_full, tmp_path / "target")
    (target / "tender_features.parquet").write_bytes(b"tampered")

    with pytest.raises(SchemaError):
        build_score_refresh(target, scenario.previous, tmp_path / "delta", ProductOptions())


def test_verify_when_delta_file_tampered_then_schema_error(scenario: Scenario, tmp_path: Path) -> None:
    copy = tmp_path / "copy"
    copy.mkdir()
    for path in scenario.delta.iterdir():
        (copy / path.name).write_bytes(path.read_bytes())
    (copy / "score_refresh_fact_tender.parquet").write_bytes(b"tampered")

    with pytest.raises(SchemaError, match="змінився"):
        verify_refresh_bundle(copy)


def test_fact_indexes_when_listed_then_every_secondary_index_and_no_primary_key() -> None:
    names = [index.name for index in _fact_indexes()]

    assert names == [
        "ix_fact_tender_band_keyset",
        "ix_fact_tender_buyer_date",
        "ix_fact_tender_buyer_score",
        "ix_fact_tender_catalog_keyset",
        "ix_fact_tender_catalog_selection",
        "ix_fact_tender_code",
        "ix_fact_tender_cpv5",
        "ix_fact_tender_percentile_keyset",
        "ix_fact_tender_percentile_selection",
        "ix_fact_tender_regime_date",
        "ix_fact_tender_region",
        "ix_fact_tender_score_keyset",
        "ix_fact_tender_score_selection",
        "ix_fact_tender_search",
        "ix_fact_tender_segment",
    ]


def test_row_tables_when_listed_then_batched_by_tender_id() -> None:
    assert [t.target for t in ROW_TABLES] == ["fact_tender", "tender_features"]
    assert all(t.key == ("tender_id",) for t in ROW_TABLES)


def test_build_when_previous_bundle_has_no_strata_columns_then_every_scored_row_is_in_delta(
    scenario: Scenario, tmp_path: Path
) -> None:
    # Arrange: публікація до появи страт не має п'яти колонок; їх відсутність дорівнює NULL
    previous = _copy_bundle(scenario.previous, tmp_path / "previous")
    _rewrite(
        previous,
        "fact_tender",
        lambda frame: frame.drop("stratum", "stratum_n", "stratum_percentile", "priority_band", "buyer_rank"),
    )

    # Act
    delta = build_score_refresh(scenario.new_full, previous, tmp_path / "delta", ProductOptions())

    # Assert: нові скоровані (0, 2-6), що втратила бал (1) і зміна причини (8); 7 лишилась незмінною
    assert _ids(_frame(delta, "score_refresh_fact_tender")) == {_tid(i) for i in (0, 1, 2, 3, 4, 5, 6, 8)}


def test_manifest_when_built_then_target_dataset_id_equals_target_bundle_dataset_id(scenario: Scenario) -> None:
    manifest = verify_refresh_bundle(scenario.delta)
    full = json.loads((scenario.new_full / "manifest.json").read_text(encoding="utf-8"))

    assert manifest.target_dataset_id == full["dataset_id"]
    assert manifest.target_dataset_id != manifest.base_dataset_id
    assert manifest.source_sha256 == full["source_sha256"] and manifest.model_sha256 == full["model_sha256"]
    assert manifest.feature_names == full["feature_names"] and manifest.assets == full["assets"]
    assert manifest.per_buyer == DEFAULT_PER_BUYER
    assert manifest.stratification == Stratification.model_validate(full["stratification"])


def test_manifest_when_target_stratification_differs_then_target_dataset_id_follows_it(
    scenario: Scenario, tmp_path: Path
) -> None:
    other = ProductOptions(
        stratification=Stratification(support_amount_min=Decimal("60000"), support_amount_max=Decimal("1000000"))
    )
    full = build_product_views(scenario.sources, tmp_path / "full", other)

    delta = build_score_refresh(full, scenario.previous, tmp_path / "delta", ProductOptions())

    assert (
        verify_refresh_bundle(delta).target_dataset_id
        == json.loads((full / "manifest.json").read_text(encoding="utf-8"))["dataset_id"]
    )
    assert verify_refresh_bundle(delta).target_dataset_id != verify_refresh_bundle(scenario.delta).target_dataset_id
