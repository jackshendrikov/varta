from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Self

import psycopg
import pytest
from psycopg import sql

from tests.watchlist_fixtures import THRESHOLDS_CSV, Series, Tender, write_base
from varta.core.exceptions import PipelineError, SchemaError
from varta.db import watchlist_load
from varta.db.watchlist_load import publish_watchlist
from varta.services.etl._watchlist_models import WatchlistManifest
from varta.services.etl.accepted_snapshot import file_sha256
from varta.services.etl.external import load_threshold_rows
from varta.services.etl.watchlist import WatchlistOptions, build_watchlist, watchlist_context

_QUIET = {
    "series_sum_crosses_threshold": 0.0,
    "in_salient_band_1pct": 1.0,
    "buyer_hhi_window": 0.1,
    "buyer_history_support_365d": 10.0,
    "pair_prior_count_365d": 0.0,
}


class _Result:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self._rows = rows

    def fetchone(self) -> tuple[object, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[object, ...]]:
        return self._rows


class _Copy:
    def __init__(self, sink: list[tuple[object, ...]]) -> None:
        self.types: tuple[str, ...] = ()
        self._sink = sink

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def set_types(self, types: tuple[str, ...]) -> None:
        self.types = types

    def write_row(self, row: tuple[object, ...]) -> None:
        self._sink.append(row)


class _Cursor:
    def __init__(self, connection: "_Connection") -> None:
        self._connection = connection

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def copy(self, query: sql.Composable) -> _Copy:
        self._connection.statements.append(query.as_string().replace('"', ""))
        return _Copy(self._connection.copied)


class _Connection:
    """Фіксує порядок SQL-операцій завантажувача без реального PostgreSQL."""

    def __init__(self, *, base: bool = True, rule_versions: list[str] | None = None, watchlist: str | None = None):
        self.statements: list[str] = []
        self.copied: list[tuple[object, ...]] = []
        self._base = base
        self._rule_versions = rule_versions or []
        self._watchlist = watchlist

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def execute(self, query: object, params: object = None) -> _Result:
        text = query.as_string().replace('"', "") if isinstance(query, sql.Composable) else str(query)
        self.statements.append(" ".join(text.split()))
        if "FROM dataset_publication" in text:
            return _Result([({},)] if self._base else [])
        if "SELECT DISTINCT rule_version" in text:
            return _Result([(version,) for version in self._rule_versions])
        if "SELECT watchlist_id FROM" in text:
            return _Result([(self._watchlist,)] if self._watchlist else [])
        return _Result([])


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    tenders = [Tender(1, features=_QUIET), Tender(2, buyer="22222222", day=date(2024, 3, 5), features=_QUIET)]
    base = write_base(tmp_path / "base", tenders, [Series("S1", date(2024, 3, 5), [2, 20])])
    return build_watchlist(
        base, tmp_path / "out", watchlist_context(THRESHOLDS_CSV), WatchlistOptions(memory_limit_mb=256)
    )


@contextmanager
def _patched(monkeypatch: pytest.MonkeyPatch, connection: _Connection, rows: int = 2) -> Iterator[None]:
    monkeypatch.setattr(psycopg, "connect", lambda *_args, **_kwargs: connection)
    monkeypatch.setattr(watchlist_load, "copy_parquet_rows", lambda *_args, **_kwargs: rows)
    yield


def _index(statements: list[str], needle: str) -> int:
    return next(i for i, text in enumerate(statements) if needle in text)


@pytest.mark.parametrize(
    "model_id,model_hash,revision,state",
    [
        ("other", "ab" * 32, "cd" * 32, "applied"),
        ("synthetic", "ef" * 32, "cd" * 32, "applied"),
        ("synthetic", "ab" * 32, "de" * 32, "applied"),
        ("synthetic", "ab" * 32, "cd" * 32, "updating"),
    ],
)
def test_publication_revision_when_model_or_refresh_differs_then_refuses(
    model_id: str, model_hash: str, revision: str, state: str
) -> None:
    manifest = WatchlistManifest.model_construct(
        source_model_id="synthetic", source_model_sha256="ab" * 32, score_refresh_id="cd" * 32
    )
    stored = {"model_id": model_id, "model_sha256": model_hash, "score_refresh": {"revision": revision, "state": state}}

    with pytest.raises(SchemaError):
        watchlist_load._check_source_revision(stored, manifest)


def test_publish_when_new_watchlist_then_statements_follow_truncate_copy_index_analyze_order(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    connection = _Connection()

    # Act
    with _patched(monkeypatch, connection):
        manifest = publish_watchlist("synthetic", bundle, THRESHOLDS_CSV)

    # Assert
    statements = connection.statements
    order = [
        _index(statements, "CREATE TEMP TABLE stage_indicator_watchlist"),
        _index(statements, "DROP INDEX IF EXISTS"),
        _index(statements, "DELETE FROM indicator_watchlist WHERE dataset_id"),
        _index(statements, "INSERT INTO indicator_watchlist_publication"),
        _index(statements, "INSERT INTO indicator_watchlist (dataset_id"),
        _index(statements, "CREATE INDEX ix_indicator_watchlist_queue"),
        _index(statements, "ANALYZE indicator_watchlist"),
    ]
    assert order == sorted(order)
    insert = statements[order[4]]
    assert "tender_value_kop::numeric / 100" in insert
    assert "float" not in insert.lower()
    assert manifest.watchlist_id in bundle.name


def test_publish_when_same_watchlist_already_stored_then_rows_are_not_touched(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    watchlist_id = bundle.name.removeprefix("watchlist_")
    connection = _Connection(watchlist=watchlist_id, rule_versions=[file_sha256(THRESHOLDS_CSV)])

    # Act
    with _patched(monkeypatch, connection):
        publish_watchlist("synthetic", bundle, THRESHOLDS_CSV)

    # Assert
    joined = "\n".join(connection.statements)
    assert "DELETE" not in joined
    assert "CREATE TEMP TABLE" not in joined
    assert connection.copied == []


def test_publish_when_legal_rules_stale_then_replaced_with_articles_and_exact_money(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    connection = _Connection(rule_versions=["stale"])

    # Act
    with _patched(monkeypatch, connection):
        publish_watchlist("synthetic", bundle, THRESHOLDS_CSV)

    # Assert
    expected = load_threshold_rows(THRESHOLDS_CSV)
    assert any(text.startswith("DELETE FROM legal_rule") for text in connection.statements)
    assert len(connection.copied) == len(expected)
    first = connection.copied[0]
    assert first[0] == file_sha256(THRESHOLDS_CSV)
    assert first[1] == 1
    assert first[6] == Decimal(0)
    assert first[10] == "ст. 3 ч. 3"
    assert all(isinstance(row[6], Decimal) for row in connection.copied)


def test_publish_when_legal_rules_current_then_not_replaced(bundle: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    connection = _Connection(rule_versions=[file_sha256(THRESHOLDS_CSV)])

    # Act
    with _patched(monkeypatch, connection):
        publish_watchlist("synthetic", bundle, THRESHOLDS_CSV)

    # Assert
    assert not any("legal_rule" in text and text.startswith("DELETE") for text in connection.statements)
    assert connection.copied == []


def test_publish_when_base_dataset_not_published_then_schema_error_before_any_write(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    connection = _Connection(base=False)

    # Act / Assert
    with _patched(monkeypatch, connection), pytest.raises(SchemaError, match="не опубліковано"):
        publish_watchlist("synthetic", bundle, THRESHOLDS_CSV)
    assert not any(text.startswith(("DELETE", "INSERT", "CREATE")) for text in connection.statements)


def test_publish_when_row_count_differs_from_manifest_then_schema_error(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    connection = _Connection()

    # Act / Assert
    with _patched(monkeypatch, connection, rows=99), pytest.raises(SchemaError, match="рядків вітрини"):
        publish_watchlist("synthetic", bundle, THRESHOLDS_CSV)
    assert not any(text.startswith("DELETE FROM indicator_watchlist ") for text in connection.statements)


def test_publish_when_database_error_then_pipeline_error(bundle: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    def broken(*_args: Any, **_kwargs: Any) -> _Connection:
        raise psycopg.OperationalError("synthetic")

    monkeypatch.setattr(psycopg, "connect", broken)

    # Act / Assert
    with pytest.raises(PipelineError):
        publish_watchlist("synthetic", bundle, THRESHOLDS_CSV)


def test_publish_when_thresholds_changed_then_schema_error_before_connecting(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    changed = tmp_path / "thresholds.csv"
    changed.write_text(THRESHOLDS_CSV.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    monkeypatch.setattr(psycopg, "connect", lambda *_a, **_k: pytest.fail("підключення не очікується"))

    # Act / Assert
    with pytest.raises(SchemaError, match="Довідник порогів"):
        publish_watchlist("synthetic", bundle, changed)


def test_publish_when_batch_size_not_positive_then_schema_error(bundle: Path) -> None:
    with pytest.raises(SchemaError):
        publish_watchlist("synthetic", bundle, THRESHOLDS_CSV, batch_size=0)


def test_publish_when_bundle_tampered_then_schema_error_before_connecting(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    with (bundle / "indicator_watchlist.parquet").open("ab") as stream:
        stream.write(b"x")
    monkeypatch.setattr(psycopg, "connect", lambda *_a, **_k: pytest.fail("підключення не очікується"))

    # Act / Assert
    with pytest.raises(SchemaError):
        publish_watchlist("synthetic", bundle, THRESHOLDS_CSV)


@pytest.mark.parametrize("current", [False, True])
def test_publish_when_legal_rules_loaded_or_current_then_lookup_index_ensured_after_copy(
    bundle: Path, monkeypatch: pytest.MonkeyPatch, current: bool
) -> None:
    # Arrange
    versions = [file_sha256(THRESHOLDS_CSV)] if current else ["stale"]
    connection = _Connection(rule_versions=versions)

    # Act
    with _patched(monkeypatch, connection):
        publish_watchlist("synthetic", bundle, THRESHOLDS_CSV)

    # Assert
    statements = connection.statements
    created = _index(statements, "CREATE INDEX IF NOT EXISTS ix_legal_rule_lookup")
    assert "ON legal_rule (rule_version, buyer_kind, threshold, valid_from)" in statements[created]
    if not current:
        assert _index(statements, "DELETE FROM legal_rule") < created
