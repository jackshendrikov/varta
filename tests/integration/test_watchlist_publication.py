import json
from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from psycopg import sql
from sqlalchemy import create_engine

from tests.watchlist_fixtures import BASE_DATASET_ID, THRESHOLDS_CSV, Series, Tender, tid, write_base
from varta.core.config import get_settings
from varta.core.exceptions import PipelineError, SchemaError
from varta.db import orm_models, watchlist_load  # noqa: F401
from varta.db.base import Base
from varta.db.bulk_copy import build_conninfo
from varta.db.watchlist_load import publish_watchlist
from varta.domain.indicators.watchlist import WatchlistRules
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.external import load_threshold_rows
from varta.services.etl.watchlist import WatchlistOptions, build_watchlist, watchlist_context

pytestmark = pytest.mark.integration
_ROOT = Path(__file__).resolve().parents[2]
_OTHER_DATASET_ID = "cd" * 32
_QUIET = {
    "series_sum_crosses_threshold": 0.0,
    "in_salient_band_1pct": 0.0,
    "buyer_hhi_window": 0.1,
    "buyer_history_support_365d": 10.0,
    "pair_prior_count_365d": 0.0,
}


def _alembic(schema: str, monkeypatch: pytest.MonkeyPatch) -> Config:
    monkeypatch.setenv("PGOPTIONS", f"-c search_path={schema}")
    monkeypatch.setenv("ALEMBIC_VERSION_TABLE_SCHEMA", schema)
    cfg = Config(str(_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT / "alembic"))
    return cfg


@pytest.fixture
def migrated(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Config]]:
    schema = f"test_watchlist_{uuid4().hex}"
    conninfo = build_conninfo(get_settings().db)
    with psycopg.connect(conninfo, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    cfg = _alembic(schema, monkeypatch)
    try:
        command.upgrade(cfg, "head")
        yield conninfo, cfg
    finally:
        with psycopg.connect(conninfo, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def _publish_base(conninfo: str, dataset_id: str) -> None:
    with psycopg.connect(conninfo) as connection:
        connection.execute(
            "INSERT INTO dataset_publication (dataset_id, manifest, model_artifact, category_vocabulary) "
            "VALUES (%s, '{}', '{}', '{}') ON CONFLICT DO NOTHING",
            (dataset_id,),
        )


def _tenders() -> list[Tender]:
    return [
        Tender(1, buyer="11111111", features={**_QUIET, "in_salient_band_1pct": 1.0}),
        Tender(
            2,
            buyer="22222222",
            day=date(2024, 3, 5),
            value=Decimal("60000.50"),
            features={**_QUIET, "series_sum_crosses_threshold": 1.0, "pair_prior_count_365d": 3.0},
        ),
        Tender(3, buyer="1234567", day=date(2024, 3, 2), features={**_QUIET, "pair_prior_count_365d": 4.0}),
    ]


def _bundle(tmp_path: Path, name: str, rules: WatchlistRules | None = None, base_name: str = "base") -> Path:
    base = write_base(tmp_path / base_name, _tenders(), [Series("S1", date(2024, 3, 5), [2, 20])])
    if base_name != "base":
        manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        manifest["dataset_id"] = _OTHER_DATASET_ID
        (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    context = watchlist_context(THRESHOLDS_CSV)
    return build_watchlist(
        base, tmp_path / name, context, WatchlistOptions(memory_limit_mb=256), rules or WatchlistRules()
    )


def _count(conninfo: str, table: str, dataset_id: str | None = None) -> int:
    with psycopg.connect(conninfo) as connection:
        if dataset_id is None:
            row = connection.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))).fetchone()
        else:
            row = connection.execute(
                sql.SQL("SELECT count(*) FROM {} WHERE dataset_id = %s").format(sql.Identifier(table)), (dataset_id,)
            ).fetchone()
    assert row is not None
    return int(row[0])


def test_upgrade_head_when_applied_then_watchlist_tables_have_only_primary_keys(migrated: tuple[str, Config]) -> None:
    # Arrange
    conninfo, _ = migrated

    # Act
    with psycopg.connect(conninfo) as connection:
        indexes = connection.execute(
            "SELECT tablename, indexname FROM pg_indexes WHERE schemaname = current_schema() "
            "AND tablename IN ('indicator_watchlist', 'indicator_watchlist_publication', 'legal_rule')"
        ).fetchall()

    # Assert
    assert sorted(indexes) == [
        ("indicator_watchlist", "pk_indicator_watchlist"),
        ("indicator_watchlist_publication", "indicator_watchlist_publication_pkey"),
        ("legal_rule", "pk_legal_rule"),
    ]


def test_orm_metadata_when_migrated_then_matches_database_without_loader_indexes(migrated: tuple[str, Config]) -> None:
    # Arrange
    engine = create_engine(get_settings().db.dsn)

    # Act
    try:
        with engine.connect() as connection:
            context = MigrationContext.configure(connection, opts={"compare_type": True})
            diff = compare_metadata(context, Base.metadata)
    finally:
        engine.dispose()

    # Assert
    assert diff == []


def test_downgrade_0012_when_applied_then_watchlist_tables_removed_and_catalog_kept(
    migrated: tuple[str, Config],
) -> None:
    # Arrange
    conninfo, cfg = migrated

    # Act
    command.downgrade(cfg, "0012")

    # Assert
    with psycopg.connect(conninfo) as connection:
        names = {
            row[0]
            for row in connection.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
            ).fetchall()
        }
    assert not {"indicator_watchlist", "indicator_watchlist_publication", "legal_rule"} & names
    assert {"fact_tender", "dataset_publication"} <= names


def test_publish_when_valid_then_rows_money_publication_and_rules_are_stored(
    migrated: tuple[str, Config], tmp_path: Path
) -> None:
    # Arrange
    conninfo, _ = migrated
    _publish_base(conninfo, BASE_DATASET_ID)
    directory = _bundle(tmp_path, "out")

    # Act
    manifest = publish_watchlist(conninfo, directory, THRESHOLDS_CSV, batch_size=2)

    # Assert
    with psycopg.connect(conninfo) as connection:
        rows = connection.execute(
            "SELECT tender_id, buyer_id, level, tender_value, threshold_amount, threshold_basis, series_id, "
            "series_total, fired_rules, buyer_rank, queue_position FROM indicator_watchlist ORDER BY queue_position"
        ).fetchall()
        publication = connection.execute(
            "SELECT watchlist_id, rules_version, manifest ->> 'base_dataset_id' FROM indicator_watchlist_publication"
        ).fetchall()
        rule = connection.execute(
            "SELECT valid_from, valid_to, category, threshold, obligation, disclosure, legal_article, rule_version "
            "FROM legal_rule ORDER BY row_no LIMIT 1"
        ).fetchone()
        rule_count = connection.execute("SELECT count(*) FROM legal_rule").fetchone()
        index = connection.execute(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() "
            "AND indexname = 'ix_indicator_watchlist_queue'"
        ).fetchone()
    assert [row[0] for row in rows] == [tid(2), tid(1), tid(3)]
    first = rows[0]
    assert first[1:] == (
        "22222222",
        1,
        Decimal("60000.50"),
        Decimal("100000.00"),
        "series",
        "S1",
        Decimal("120000.00"),
        ["I1", "I4"],
        1,
        1,
    )
    assert rows[2][1] == "01234567"
    assert rows[2][5] is None
    assert publication == [(manifest.watchlist_id, "rules_v1", BASE_DATASET_ID)]
    expected_rules = load_threshold_rows(THRESHOLDS_CSV)
    assert rule_count == (len(expected_rules),)
    assert rule == (
        date(2022, 1, 1),
        date(2022, 2, 27),
        "all",
        Decimal("0.00"),
        "report",
        "mandatory",
        "ст. 3 ч. 3",
        file_sha256(THRESHOLDS_CSV),
    )
    assert index is not None and "fired_count DESC" in index[0] and "regime_date DESC" in index[0]


def test_publish_when_cards_prepared_then_context_is_stored_and_lookup_uses_primary_key(
    migrated: tuple[str, Config], tmp_path: Path
) -> None:
    conninfo, _ = migrated
    _publish_base(conninfo, BASE_DATASET_ID)
    tenders = [Tender(1, score=0.7, reason=None, features={**_QUIET, "in_salient_band_1pct": 1.0})]
    base = write_base(tmp_path / "base", tenders, [])
    bundle = build_watchlist(base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV))

    publish_watchlist(conninfo, bundle, THRESHOLDS_CSV)
    with psycopg.connect(conninfo) as connection:
        row = connection.execute(
            "SELECT level, threshold_amount, legal_threshold, legal_value_to_threshold_ratio "
            "FROM tender_indicator_context WHERE dataset_id = %s AND tender_id = %s",
            (BASE_DATASET_ID, tid(1)),
        ).fetchone()
        connection.execute("SET LOCAL enable_seqscan = off")
        plan = connection.execute(
            "EXPLAIN (ANALYZE, FORMAT JSON) SELECT * FROM tender_indicator_context "
            "WHERE dataset_id = %s AND tender_id = %s",
            (BASE_DATASET_ID, tid(1)),
        ).fetchone()

    assert row == (2, Decimal("100000.00"), Decimal("50000.00"), 1.99)
    assert _count(conninfo, "indicator_watchlist") == 0
    assert _count(conninfo, "fact_tender") == 0
    assert plan is not None and "pk_tender_indicator_context" in json.dumps(plan[0])


def test_publish_when_repeated_then_nothing_changes(migrated: tuple[str, Config], tmp_path: Path) -> None:
    # Arrange
    conninfo, _ = migrated
    _publish_base(conninfo, BASE_DATASET_ID)
    directory = _bundle(tmp_path, "out")
    publish_watchlist(conninfo, directory, THRESHOLDS_CSV)
    with psycopg.connect(conninfo) as connection:
        before = connection.execute(
            "SELECT p.published_at, (SELECT array_agg(xmin::text ORDER BY tender_id) FROM indicator_watchlist), "
            "(SELECT array_agg(xmin::text ORDER BY row_no) FROM legal_rule) FROM indicator_watchlist_publication p"
        ).fetchone()

    # Act
    publish_watchlist(conninfo, directory, THRESHOLDS_CSV)

    # Assert
    with psycopg.connect(conninfo) as connection:
        after = connection.execute(
            "SELECT p.published_at, (SELECT array_agg(xmin::text ORDER BY tender_id) FROM indicator_watchlist), "
            "(SELECT array_agg(xmin::text ORDER BY row_no) FROM legal_rule) FROM indicator_watchlist_publication p"
        ).fetchone()
    assert after == before


def test_publish_when_new_watchlist_id_then_rows_of_dataset_replaced_and_others_kept(
    migrated: tuple[str, Config], tmp_path: Path
) -> None:
    # Arrange
    conninfo, _ = migrated
    _publish_base(conninfo, BASE_DATASET_ID)
    _publish_base(conninfo, _OTHER_DATASET_ID)
    first = _bundle(tmp_path, "first")
    other = _bundle(tmp_path, "other", base_name="other_base")
    publish_watchlist(conninfo, first, THRESHOLDS_CSV)
    publish_watchlist(conninfo, other, THRESHOLDS_CSV)
    strict = _bundle(tmp_path, "strict", WatchlistRules(pair_min=5, version="rules_v2"))

    # Act
    manifest = publish_watchlist(conninfo, strict, THRESHOLDS_CSV)

    # Assert: суворіші правила залишають лише рядки зі спрацьованим I1/I2
    assert _count(conninfo, "indicator_watchlist", BASE_DATASET_ID) == 2
    assert _count(conninfo, "indicator_watchlist", _OTHER_DATASET_ID) == 3
    with psycopg.connect(conninfo) as connection:
        stored = connection.execute(
            "SELECT watchlist_id, rules_version FROM indicator_watchlist_publication WHERE dataset_id = %s",
            (BASE_DATASET_ID,),
        ).fetchone()
        index_count = connection.execute(
            "SELECT count(*) FROM pg_indexes WHERE schemaname = current_schema() "
            "AND indexname = 'ix_indicator_watchlist_queue'"
        ).fetchone()
    assert stored == (manifest.watchlist_id, "rules_v2")
    assert index_count == (1,)


def test_publish_when_base_dataset_missing_then_schema_error_and_nothing_written(
    migrated: tuple[str, Config], tmp_path: Path
) -> None:
    # Arrange
    conninfo, _ = migrated
    directory = _bundle(tmp_path, "out")

    # Act / Assert
    with pytest.raises(SchemaError, match="не опубліковано"):
        publish_watchlist(conninfo, directory, THRESHOLDS_CSV)
    assert _count(conninfo, "indicator_watchlist") == 0
    assert _count(conninfo, "legal_rule") == 0


def test_publish_when_copy_fails_then_previous_rows_and_rules_survive(
    migrated: tuple[str, Config], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    conninfo, _ = migrated
    _publish_base(conninfo, BASE_DATASET_ID)
    publish_watchlist(conninfo, _bundle(tmp_path, "first"), THRESHOLDS_CSV)
    replacement = _bundle(tmp_path, "second", WatchlistRules(pair_min=5, version="rules_v2"))

    def broken(*_: object, **__: object) -> int:
        raise psycopg.OperationalError("synthetic interruption")

    monkeypatch.setattr(watchlist_load, "copy_parquet_rows", broken)

    # Act / Assert
    with pytest.raises(PipelineError):
        publish_watchlist(conninfo, replacement, THRESHOLDS_CSV)
    assert _count(conninfo, "indicator_watchlist", BASE_DATASET_ID) == 3
    with psycopg.connect(conninfo) as connection:
        assert connection.execute("SELECT rules_version FROM indicator_watchlist_publication").fetchall() == [
            ("rules_v1",)
        ]


def test_publish_when_thresholds_differ_from_build_then_schema_error(
    migrated: tuple[str, Config], tmp_path: Path
) -> None:
    # Arrange
    conninfo, _ = migrated
    _publish_base(conninfo, BASE_DATASET_ID)
    directory = _bundle(tmp_path, "out")
    changed = tmp_path / "thresholds.csv"
    changed.write_text(THRESHOLDS_CSV.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError, match="Довідник порогів"):
        publish_watchlist(conninfo, directory, changed)


def test_publish_when_batch_size_invalid_then_schema_error(migrated: tuple[str, Config], tmp_path: Path) -> None:
    # Arrange
    conninfo, _ = migrated
    directory = _bundle(tmp_path, "out")

    # Act / Assert
    with pytest.raises(SchemaError):
        publish_watchlist(conninfo, directory, THRESHOLDS_CSV, batch_size=0)


def test_publish_when_rules_replaced_then_legal_rule_keeps_single_version(
    migrated: tuple[str, Config], tmp_path: Path
) -> None:
    # Arrange
    conninfo, _ = migrated
    _publish_base(conninfo, BASE_DATASET_ID)
    directory = _bundle(tmp_path, "out")
    publish_watchlist(conninfo, directory, THRESHOLDS_CSV)
    with psycopg.connect(conninfo) as connection:
        connection.execute("UPDATE legal_rule SET rule_version = 'stale'")

    # Act
    publish_watchlist(conninfo, directory, THRESHOLDS_CSV)

    # Assert
    with psycopg.connect(conninfo) as connection:
        versions = connection.execute("SELECT DISTINCT rule_version FROM legal_rule").fetchall()
    assert versions == [(file_sha256(THRESHOLDS_CSV),)]
