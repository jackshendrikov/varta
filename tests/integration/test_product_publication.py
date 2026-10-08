import json
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import polars as pl
import psycopg
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from psycopg import sql
from sqlalchemy import CheckConstraint, create_engine, inspect

from tests.product_fixtures import product_sources, refresh_sources, replace_source
from varta.core.config import get_settings
from varta.core.exceptions import PipelineError, SchemaError
from varta.db import product_load
from varta.db.base import Base
from varta.db.bulk_copy import build_conninfo
from varta.db.product_load import publish_product_views
from varta.db.product_schema import ProductTable
from varta.services.etl._product_models import ProductOptions
from varta.services.etl.product_views import build_product_views

pytestmark = pytest.mark.integration
_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def publication_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    schema = f"test_product_{uuid4().hex}"
    conninfo = build_conninfo(get_settings().db)
    with psycopg.connect(conninfo, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    monkeypatch.setenv("PGOPTIONS", f"-c search_path={schema}")
    monkeypatch.setenv("ALEMBIC_VERSION_TABLE_SCHEMA", schema)
    cfg = Config(str(_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT / "alembic"))
    try:
        command.upgrade(cfg, "head")
        yield conninfo
    finally:
        with psycopg.connect(conninfo, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture
def product_bundle(tmp_path: Path) -> Path:
    return build_product_views(product_sources(tmp_path), tmp_path / "products", ProductOptions(batch_size=2))


def test_publish_when_valid_then_ready_and_idempotent(publication_database: str, product_bundle: Path) -> None:
    # Act
    manifest = publish_product_views(publication_database, product_bundle, batch_size=2)
    path = product_bundle / "manifest.json"
    rebuilt = json.loads(path.read_text(encoding="utf-8"))
    rebuilt["built_at"] = "2026-10-04T12:00:00Z"
    path.write_text(json.dumps(rebuilt), encoding="utf-8")
    assert publish_product_views(publication_database, product_bundle, batch_size=2) == manifest

    # Assert
    with psycopg.connect(publication_database) as connection:
        assert connection.execute("SELECT dataset_id FROM api_active_dataset").fetchall() == [(manifest.dataset_id,)]
        assert connection.execute("SELECT count(*) FROM fact_tender").fetchone() == (4,)
        assert connection.execute("SELECT count(*) FROM dataset_publication").fetchone() == (1,)
        assert connection.execute("SELECT count(*) FROM tender_features").fetchone() == (4,)
        assert connection.execute("SELECT count(*) FROM tender_monitorings").fetchone() == (2,)
        assert connection.execute("SELECT cpv5, name_uk, known FROM product_cpv").fetchone() == (
            "09130",
            "Нафта і дистиляти",
            True,
        )
        definition = connection.execute(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() AND indexname = %s",
            ("ix_fact_tender_catalog_keyset",),
        ).fetchone()
        assert definition is not None and "dataset_id, regime_date DESC, tender_id DESC" in definition[0]


def test_publish_when_late_copy_fails_then_old_dataset_and_private_rows_survive(
    publication_database: str, product_bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    old = publish_product_views(publication_database, product_bundle, batch_size=2)
    owner, case, review = uuid4(), uuid4(), uuid4()
    with psycopg.connect(publication_database) as connection:
        connection.execute("INSERT INTO app_user (id,email) VALUES (%s,'synthetic@example.test')", (owner,))
        connection.execute(
            "INSERT INTO review_case (id,owner_id,tender_id,dataset_id,evidence_snapshot) "
            "VALUES (%s,%s,'synthetic-tender',%s,'{\"kept\":true}')",
            (case, owner, old.dataset_id),
        )
        connection.execute(
            "INSERT INTO review_revision (id,case_id,author_id,content) "
            'VALUES (%s,%s,%s,\'{"reason":"synthetic reason"}\')',
            (review, case, owner),
        )
    sources = product_sources(tmp_path / "next")
    vocabulary = sources.artifacts["vocabulary"].path
    vocabulary.write_text('{"new":true}')
    sources = refresh_sources(sources)
    next_bundle = build_product_views(sources, tmp_path / "products", ProductOptions())
    original = product_load._copy_stage

    def fail_final_copy(connection, reader, table: ProductTable, directory: Path, batch_size: int) -> int:
        if table.copy.name == "macro_summary":
            raise psycopg.OperationalError("synthetic interruption")
        return original(connection, reader, table, directory, batch_size)

    monkeypatch.setattr(product_load, "_copy_stage", fail_final_copy)

    # Act / Assert
    with pytest.raises(PipelineError):
        publish_product_views(publication_database, next_bundle)
    with psycopg.connect(publication_database) as connection:
        assert connection.execute("SELECT dataset_id FROM api_active_dataset").fetchone() == (old.dataset_id,)
        assert connection.execute("SELECT count(*) FROM dataset_publication").fetchone() == (1,)
        assert connection.execute("SELECT evidence_snapshot FROM review_case").fetchone() == ({"kept": True},)
        assert connection.execute("SELECT content FROM review_revision").fetchone() == ({"reason": "synthetic reason"},)

    monkeypatch.setattr(product_load, "_copy_stage", original)
    new = publish_product_views(publication_database, next_bundle)
    with psycopg.connect(publication_database) as connection:
        assert connection.execute("SELECT dataset_id FROM api_active_dataset").fetchone() == (new.dataset_id,)
        assert connection.execute("SELECT count(*) FROM fact_tender").fetchone() == (8,)
        assert connection.execute("SELECT evidence_snapshot FROM review_case").fetchone() == ({"kept": True},)
        assert connection.execute("SELECT content FROM review_revision").fetchone() == ({"reason": "synthetic reason"},)


def test_publish_when_manifest_count_wrong_then_no_dataset_visible(
    publication_database: str, product_bundle: Path
) -> None:
    # Arrange
    path = product_bundle / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["files"]["fact_tender"]["rows"] += 1
    path.write_text(json.dumps(payload), encoding="utf-8")

    # Act / Assert
    with pytest.raises(SchemaError):
        publish_product_views(publication_database, product_bundle)
    with psycopg.connect(publication_database) as connection:
        assert connection.execute("SELECT count(*) FROM api_active_dataset").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM fact_tender").fetchone() == (0,)


def test_projection_metadata_when_migrated_then_matches_columns_constraints_and_indexes(
    publication_database: str,
) -> None:
    # Arrange
    engine = create_engine(get_settings().db.dsn)

    # Act / Assert
    try:
        with engine.connect() as connection:
            context = MigrationContext.configure(connection, opts={"compare_type": True})
            assert compare_metadata(context, Base.metadata) == []
            inspector = inspect(connection)
            for name, table in Base.metadata.tables.items():
                expected = {c.name for c in table.constraints if isinstance(c, CheckConstraint)}
                actual = {c["name"] for c in inspector.get_check_constraints(name)}
                assert actual == expected
    finally:
        engine.dispose()


def test_supplier_evidence_when_period_and_cpv_filtered_then_multi_supplier_money_not_duplicated(
    publication_database: str, tmp_path: Path
) -> None:
    # Arrange
    sources = product_sources(tmp_path)
    silver = pl.read_parquet(sources.artifacts["silver"].path).with_columns(
        pl.when(pl.col("id") == f"{4:032x}")
        .then(pl.lit(["12345678", "87654321"]))
        .otherwise(pl.col("supplier_ids"))
        .alias("supplier_ids")
    )
    sources = replace_source(sources, "silver", silver)
    bundle = build_product_views(sources, tmp_path / "products", ProductOptions())
    manifest = publish_product_views(publication_database, bundle, batch_size=2)

    # Act
    with psycopg.connect(publication_database) as connection:
        items = connection.execute(
            """
            SELECT s.supplier_id, COUNT(*), SUM(s.award_value)
            FROM tender_suppliers s JOIN fact_tender t USING (dataset_id, tender_id)
            WHERE t.dataset_id = %s AND t.regime_date BETWEEN DATE '2023-12-01' AND DATE '2023-12-31'
              AND t.cpv5 = '09130' AND t.currency = 'UAH'
            GROUP BY s.supplier_id ORDER BY s.supplier_id
        """,
            (manifest.dataset_id,),
        ).fetchall()
        summary = connection.execute(
            """
            SELECT COUNT(*), SUM(award_value), SUM(award_value) FILTER (WHERE NOT supplier_attribution_known)
            FROM fact_tender
            WHERE dataset_id = %s AND regime_date BETWEEN DATE '2023-12-01' AND DATE '2023-12-31'
              AND cpv5 = '09130' AND currency = 'UAH'
        """,
            (manifest.dataset_id,),
        ).fetchone()

    # Assert
    assert items == [("12345678", 1, None), ("87654321", 1, None)]
    assert summary == (1, Decimal("990000.00"), Decimal("990000.00"))


def test_publish_when_stratified_then_strata_rank_and_unscored_nulls_loaded(
    publication_database: str, product_bundle: Path
) -> None:
    # Act
    publish_product_views(publication_database, product_bundle, batch_size=2)

    # Assert
    with psycopg.connect(publication_database) as connection:
        rows = connection.execute(
            "SELECT stratum, stratum_n, tail_count, priority_band, buyer_rank, top_1pct, stratum_percentile "
            "FROM fact_tender ORDER BY tender_id"
        ).fetchall()
        rate = connection.execute("SELECT priority_rate FROM buyer_summary").fetchone()
        stored = connection.execute("SELECT manifest->'stratification'->>'buyer_min_scored' FROM dataset_publication")
        minimum = stored.fetchone()
    assert rows[:3] == [
        ("A:50k_100k", 3, 3, "C", 3, False, 0.0),
        ("A:50k_100k", 3, 3, "C", 2, False, 0.0),
        ("A:50k_100k", 3, 3, "C", 1, False, 0.0),
    ]
    assert rows[3] == (None,) * 7
    assert rate == (None,)
    assert minimum == ("20",)
