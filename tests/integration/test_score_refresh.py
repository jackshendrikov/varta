import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import polars as pl
import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import sql
from psycopg.types.json import Jsonb

from tests.product_fixtures import TenderSpec, population_sources
from varta.core.config import get_settings
from varta.core.exceptions import PipelineError, SchemaError
from varta.db import score_refresh as loader
from varta.db.base import Base
from varta.db.bulk_copy import build_conninfo
from varta.db.product_load import publish_product_views
from varta.db.score_refresh import RefreshOptions, refresh_scores
from varta.db.score_refresh_schema import AGGREGATE_REFRESHED, FACT_REFRESHED, REFRESH_TABLES
from varta.services.etl._product_models import ProductOptions
from varta.services.etl.product_views import build_product_views
from varta.services.etl.score_refresh import build_score_refresh

pytestmark = pytest.mark.integration
_ROOT = Path(__file__).resolve().parents[2]
_WORKING_DATASET_PREFIX = "47fa575f"
_SCORE_INDEXES = tuple(sorted(index.name or "" for index in Base.metadata.tables["fact_tender"].indexes))
_ROWS = 3000


def _population(*, new: bool) -> list[TenderSpec]:
    """Три тисячі процедур у двох сегментах і трьох смугах сум; у новій версії бали змінено кожній третій."""
    values = (Decimal("60000.00"), Decimal("150000.00"), Decimal("300000.00"))
    specs = []
    for i in range(_ROWS):
        score = None if i % 5 == 0 else 0.05 + ((i * 7919) % 9000) / 10000
        if new and i % 3 == 0:
            score = None if score is not None and i % 2 == 0 else 0.33 + (i % 50) / 100
        specs.append(
            TenderSpec(
                score=score, segment="A" if i % 4 else "B", value=values[i % 3], buyer=f"{30_000_000 + i % 30:08d}"
            )
        )
    return specs


@dataclass(frozen=True, slots=True)
class Bundles:
    old: Path
    new_full: Path
    delta: Path


@pytest.fixture(scope="module")
def bundles(tmp_path_factory: pytest.TempPathFactory) -> Bundles:
    old = build_product_views(
        population_sources(tmp_path_factory.mktemp("old"), _population(new=False)),
        tmp_path_factory.mktemp("old_products"),
        ProductOptions(),
    )
    new_sources = population_sources(tmp_path_factory.mktemp("new"), _population(new=True))
    new_full = build_product_views(new_sources, tmp_path_factory.mktemp("new_products"), ProductOptions())
    delta = build_score_refresh(new_full, old, tmp_path_factory.mktemp("delta"), ProductOptions())
    return Bundles(old, new_full, delta)


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch, bundles: Bundles) -> Iterator[str]:
    """Окрема схема з міграціями; перевіряє, що пошуковий шлях не веде до робочих таблиць."""
    schema = f"test_refresh_{uuid4().hex}"
    conninfo = build_conninfo(get_settings().db)
    with psycopg.connect(conninfo, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    monkeypatch.setenv("PGOPTIONS", f"-c search_path={schema}")
    monkeypatch.setenv("ALEMBIC_VERSION_TABLE_SCHEMA", schema)
    cfg = Config(str(_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT / "alembic"))
    try:
        command.upgrade(cfg, "head")
        with psycopg.connect(conninfo) as connection:
            assert connection.execute("SELECT current_schema()").fetchone() == (schema,)
            assert connection.execute("SELECT count(*) FROM dataset_publication").fetchone() == (0,)
            assert connection.execute("SELECT count(*) FROM fact_tender").fetchone() == (0,)
        publish_product_views(conninfo, bundles.old, batch_size=1000)
        with psycopg.connect(conninfo) as connection:
            assert connection.execute("SELECT count(*) FROM fact_tender").fetchone() == (_ROWS,)
            published = connection.execute("SELECT dataset_id FROM dataset_publication").fetchall()
            assert not any(str(row[0]).startswith(_WORKING_DATASET_PREFIX) for row in published)
        yield conninfo
    finally:
        with psycopg.connect(conninfo, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def _options(**changes: Any) -> RefreshOptions:
    values: dict[str, Any] = {
        "api_stopped": True,
        "min_free_gb": 0.0,
        "batch_size": 400,
        "copy_batch_size": 500,
        "vacuum_every": 2,
    } | changes
    return RefreshOptions(**values)


def _normalized(value: object) -> object:
    return json.loads(value) if isinstance(value, str) and value[:1] in "{[" else value


def _db_rows(
    conninfo: str, table: str, columns: tuple[str, ...], key: int = 1
) -> dict[tuple[object, ...], tuple[object, ...]]:
    with psycopg.connect(conninfo) as connection:
        rows = connection.execute(
            sql.SQL("SELECT {} FROM {}").format(sql.SQL(", ").join(map(sql.Identifier, columns)), sql.Identifier(table))
        ).fetchall()
    return {tuple(row[:key]): tuple(row) for row in rows}


def _parquet_rows(
    directory: Path, name: str, columns: tuple[str, ...], key: int = 1
) -> dict[tuple[object, ...], tuple[object, ...]]:
    frame = pl.read_parquet(directory / f"{name}.parquet").select(columns)
    rows = [tuple(_normalized(value) for value in row) for row in frame.iter_rows()]
    return {tuple(row[:key]): row for row in rows}


def _assert_matches_full_build(conninfo: str, full: Path) -> None:
    """Таблиці після оновлення збігаються з повною публікацією нової версії за колонками, залежними від бала."""
    fact = ("tender_id", *FACT_REFRESHED)
    assert _db_rows(conninfo, "fact_tender", fact) == _parquet_rows(full, "fact_tender", fact)
    features = ("tender_id", "features")
    assert _db_rows(conninfo, "tender_features", features) == _parquet_rows(full, "tender_features", features)
    for table, refreshed in AGGREGATE_REFRESHED.items():
        product = next(t for t in REFRESH_TABLES if t.target == table)
        columns = (*product.key, *refreshed)
        assert _db_rows(conninfo, table, columns, len(product.key)) == _parquet_rows(
            full, table, columns, len(product.key)
        )


def _xmins(conninfo: str, table: str) -> dict[str, str]:
    with psycopg.connect(conninfo) as connection:
        rows = connection.execute(
            sql.SQL("SELECT tender_id, xmin::text FROM {}").format(sql.Identifier(table))
        ).fetchall()
    return {str(row[0]): str(row[1]) for row in rows}


def _index_definitions(conninfo: str) -> dict[str, str]:
    with psycopg.connect(conninfo) as connection:
        rows = connection.execute(
            "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = current_schema() "
            "AND tablename IN ('fact_tender', 'tender_features', 'buyer_summary')"
        ).fetchall()
    return {str(name): str(definition) for name, definition in rows}


def _publication(conninfo: str) -> dict[str, Any]:
    with psycopg.connect(conninfo) as connection:
        row = connection.execute("SELECT manifest FROM dataset_publication").fetchone()
    assert row is not None and isinstance(row[0], dict)
    return row[0]


def _delta_ids(bundles: Bundles) -> set[str]:
    return set(pl.read_parquet(bundles.delta / "score_refresh_fact_tender.parquet")["tender_id"].to_list())


def test_refresh_when_applied_then_tables_equal_full_publication_of_new_scores(database: str, bundles: Bundles) -> None:
    # Arrange
    before = _index_definitions(database)

    # Act
    report = refresh_scores(database, bundles.delta, _options())

    # Assert
    assert report.status == "applied" and report.batches > 1 and report.vacuums >= 2
    _assert_matches_full_build(database, bundles.new_full)
    assert _index_definitions(database) == before
    assert set(report.indexes_dropped) == set(_SCORE_INDEXES) == set(report.indexes_restored)


def test_refresh_when_applied_then_untouched_rows_keep_xmin_and_changed_rows_do_not(
    database: str, bundles: Bundles
) -> None:
    # Arrange
    before = _xmins(database, "fact_tender")
    changed = _delta_ids(bundles)

    # Act
    refresh_scores(database, bundles.delta, _options())

    # Assert
    after = _xmins(database, "fact_tender")
    assert 0 < len(changed) < _ROWS
    assert all(after[tid] == before[tid] for tid in before if tid not in changed)
    assert all(after[tid] != before[tid] for tid in changed)


def test_refresh_when_applied_then_dataset_active_and_private_records_are_unchanged(
    database: str, bundles: Bundles
) -> None:
    # Arrange
    dataset_id = str(_publication(database)["dataset_id"])
    owner, case = uuid4(), uuid4()
    with psycopg.connect(database) as connection:
        connection.execute("INSERT INTO app_user (id,email) VALUES (%s,'synthetic@example.test')", (owner,))
        connection.execute(
            "INSERT INTO review_case (id,owner_id,tender_id,dataset_id,evidence_snapshot) "
            "VALUES (%s,%s,'synthetic-tender',%s,'{\"kept\":true}')",
            (case, owner, dataset_id),
        )

    # Act
    refresh_scores(database, bundles.delta, _options())

    # Assert
    with psycopg.connect(database) as connection:
        assert connection.execute("SELECT dataset_id FROM api_active_dataset").fetchall() == [(dataset_id,)]
        assert connection.execute("SELECT count(*) FROM dataset_publication").fetchone() == (1,)
        assert connection.execute("SELECT evidence_snapshot FROM review_case").fetchone() == ({"kept": True},)
        assert connection.execute("SELECT count(*) FROM app_user").fetchone() == (1,)
    manifest = _publication(database)
    assert manifest["dataset_id"] == dataset_id
    assert manifest["score_refresh"]["state"] == "applied"
    assert (
        manifest["score_refresh"]["delta_id"]
        == json.loads((bundles.delta / "score_refresh_manifest.json").read_text())["delta_id"]
    )
    assert (
        manifest["coverage"]["scored"]
        == pl.read_parquet(bundles.new_full / "fact_tender.parquet")["score_final"].count()
    )


def test_refresh_when_repeated_then_second_run_is_noop(database: str, bundles: Bundles) -> None:
    # Arrange
    refresh_scores(database, bundles.delta, _options())
    snapshot = _xmins(database, "fact_tender")

    # Act
    again = refresh_scores(database, bundles.delta, _options())

    # Assert
    assert again.status == "already_applied" and again.batches == 0
    assert _xmins(database, "fact_tender") == snapshot


def test_refresh_when_every_phase_replayed_over_applied_data_then_result_is_identical(
    database: str, bundles: Bundles
) -> None:
    # Arrange: журнал повернуто на початок, хоча дані вже оновлено (обрив після останнього пакета, до фіналізації)
    refresh_scores(database, bundles.delta, _options())
    state = _publication(database)["score_refresh"]
    replay = {**state, "state": "refreshing", "done": [], "after": {}, "indexes_dropped": []}
    with psycopg.connect(database) as connection:
        connection.execute(
            "UPDATE dataset_publication SET manifest = jsonb_set(manifest, '{score_refresh}', %s)", (Jsonb(replay),)
        )

    # Act
    report = refresh_scores(database, bundles.delta, _options(resume=True))

    # Assert
    assert report.status == "applied" and report.batches > 1
    _assert_matches_full_build(database, bundles.new_full)


def test_refresh_when_interrupted_midway_then_resume_completes_without_loss(
    database: str, bundles: Bundles, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    original = loader._update_rows_batch
    calls = {"n": 0}

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 3:
            raise psycopg.OperationalError("synthetic interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(loader, "_update_rows_batch", flaky)

    # Act / Assert: обрив лишає журнал, видалені індекси та частково оновлені рядки
    with pytest.raises(PipelineError, match="--resume"):
        refresh_scores(database, bundles.delta, _options())
    state = _publication(database)["score_refresh"]
    assert state["state"] == "refreshing" and state["after"]["fact_tender"]
    assert not set(_SCORE_INDEXES) & set(_index_definitions(database))
    with pytest.raises(SchemaError, match="--resume"):
        refresh_scores(database, bundles.delta, _options())

    monkeypatch.setattr(loader, "_update_rows_batch", original)
    report = refresh_scores(database, bundles.delta, _options(resume=True))

    assert report.status == "applied" and report.resumed
    _assert_matches_full_build(database, bundles.new_full)
    assert set(_SCORE_INDEXES) <= set(_index_definitions(database))
    with psycopg.connect(database) as connection:
        leftovers = connection.execute(
            "SELECT count(*) FROM pg_tables WHERE schemaname = current_schema() "
            "AND tablename LIKE 'score_refresh_stage_%'"
        ).fetchone()
    assert leftovers == (0,)


def test_refresh_when_done_then_indexes_exist_and_tables_are_analyzed(database: str, bundles: Bundles) -> None:
    # Act
    report = refresh_scores(database, bundles.delta, _options())

    # Assert
    assert set(report.analyzed) == {t.target for t in REFRESH_TABLES}
    deadline = time.monotonic() + 5
    while True:
        with psycopg.connect(database) as connection:
            analyzed = connection.execute(
                "SELECT last_analyze IS NOT NULL FROM pg_stat_user_tables "
                "WHERE schemaname = current_schema() AND relname = 'fact_tender'"
            ).fetchone()
            tuples = connection.execute(
                "SELECT reltuples::bigint FROM pg_class WHERE oid = to_regclass('fact_tender')"
            ).fetchone()
        if analyzed == (True,) or time.monotonic() > deadline:
            break
        time.sleep(0.2)
    assert analyzed == (True,) and tuples == (_ROWS,)


def test_refresh_when_dry_run_then_reports_plan_and_changes_nothing(database: str, bundles: Bundles) -> None:
    # Arrange
    xmins = _xmins(database, "fact_tender")
    manifest = _publication(database)

    # Act
    report = refresh_scores(database, bundles.delta, _options(dry_run=True, api_stopped=False))

    # Assert
    assert report.status == "dry_run" and report.rows["fact_tender"] == len(_delta_ids(bundles))
    assert any("DROP INDEX" in line for line in report.lines) and report.estimated_peak_bytes > 0
    assert _xmins(database, "fact_tender") == xmins and _publication(database) == manifest
    with psycopg.connect(database) as connection:
        assert connection.execute(
            "SELECT count(*) FROM pg_tables WHERE tablename LIKE 'score_refresh_stage_%' "
            "AND schemaname = current_schema()"
        ).fetchone() == (0,)


def test_refresh_when_api_not_confirmed_then_rejected_before_any_change(database: str, bundles: Bundles) -> None:
    with pytest.raises(SchemaError, match="--api-stopped"):
        refresh_scores(database, bundles.delta, _options(api_stopped=False))

    assert "score_refresh" not in _publication(database)


def test_refresh_when_free_space_below_minimum_then_rejected_before_any_change(database: str, bundles: Bundles) -> None:
    xmins = _xmins(database, "fact_tender")

    with pytest.raises(PipelineError, match="місц"):
        refresh_scores(database, bundles.delta, _options(min_free_gb=10_000_000.0))

    assert "score_refresh" not in _publication(database) and _xmins(database, "fact_tender") == xmins


def test_refresh_when_growth_limit_exceeded_then_stops_and_resume_finishes(
    database: str, bundles: Bundles, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: перший замір - базовий, усі наступні показують зростання на 50 ГБ
    original = loader._database_size
    sizes = iter([10**9])
    monkeypatch.setattr(loader, "_database_size", lambda connection: next(sizes, 10**9 + 50 * 1024**3))

    # Act / Assert
    with pytest.raises(PipelineError, match="--resume"):
        refresh_scores(database, bundles.delta, _options())
    assert _publication(database)["score_refresh"]["state"] == "refreshing"

    monkeypatch.setattr(loader, "_database_size", original)
    report = refresh_scores(database, bundles.delta, _options(resume=True))

    assert report.status == "applied"
    _assert_matches_full_build(database, bundles.new_full)


def test_refresh_when_dataset_not_published_then_schema_error(database: str, bundles: Bundles) -> None:
    with psycopg.connect(database) as connection:
        connection.execute("TRUNCATE dataset_publication CASCADE")

    with pytest.raises(SchemaError, match="не опубліковано"):
        refresh_scores(database, bundles.delta, _options())


def test_refresh_when_acceptance_given_then_journal_keeps_bypass_fact_and_revision_is_delta(
    database: str, bundles: Bundles
) -> None:
    # Arrange
    acceptance = {"report_path": "synthetic.json", "report_status": None, "bypassed": True, "reason": "відсутній"}

    # Act
    report = refresh_scores(database, bundles.delta, _options(acceptance=acceptance))

    # Assert
    summary = _publication(database)["score_refresh"]
    assert summary["acceptance"] == acceptance == report.acceptance
    assert summary["revision"] == summary["delta_id"]
