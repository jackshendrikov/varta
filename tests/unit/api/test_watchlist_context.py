from decimal import Decimal

from tests.watchlist_api_fixtures import entry, legal_rule, publication, series_entry

from varta.api.pagination import HmacCursorCodec
from varta.api.watchlist_presenters import card_indicators, legal_context, watchlist_rules
from varta.repository import watchlist_repo
from varta.repository.models import DatasetSnapshot, WatchlistQuery


def test_legal_context_when_prepared_card_exists_then_procedure_ratio_uses_legal_threshold() -> None:
    row = entry(legal_threshold="50000.00", legal_value_to_threshold_ratio=1.99)

    context = legal_context(legal_rule(), row)

    assert context.value_to_threshold_ratio == 1.99
    assert context.ratio_threshold is not None and context.ratio_threshold.amount == Decimal("50000.00")


def test_rules_when_series_and_band_fire_then_both_thresholds_are_kept() -> None:
    row = series_entry(
        i2_state="fired",
        threshold_basis="band",
        value_to_threshold_ratio=0.995,
        series_threshold="100000.00",
        series_value_to_threshold_ratio=1.2,
    )

    rules = {rule.code: rule for rule in watchlist_rules(row)}

    assert rules["I1"].threshold is not None and rules["I1"].threshold.value_to_threshold_ratio == 1.2
    assert rules["I2"].threshold is not None and rules["I2"].threshold.value_to_threshold_ratio == 0.995


def test_rules_when_allowed_series_orphan_then_rule_kept_with_missing_evidence() -> None:
    row = series_entry(series_id=None, series_total=None, series_member_ids=None)

    rules = watchlist_rules(row)

    assert rules[0].code == "I1" and rules[0].series is None
    assert rules[0].summary.endswith("не визначено")


def test_card_when_no_rule_fires_then_level_remains_null() -> None:
    row = entry(level=None, i2_state="not_fired", fired_count=0)

    card = card_indicators(row, legal_rule(), None)

    assert card.indicator_level is None and card.watchlist_rules == []


async def test_repository_get_when_scored_card_requested_then_reads_prepared_context(monkeypatch) -> None:
    captured = []

    async def fetch(connection, statement, params):
        captured.append(statement.as_string())
        return [entry()]

    monkeypatch.setattr(watchlist_repo, "fetch_records", fetch)
    repository = watchlist_repo.PostgresWatchlistRepository(
        None, DatasetSnapshot("synthetic", {}, {}, {}), HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")
    )

    result = await repository.get("synthetic")

    assert result is not None
    assert "tender_indicator_context" in captured[0]


async def test_publication_when_score_revision_changes_then_stale_watchlist_unavailable(monkeypatch) -> None:
    row = publication(manifest={"score_refresh_id": "old"})

    async def fetch(connection, statement, params):
        return [row]

    monkeypatch.setattr(watchlist_repo, "fetch_records", fetch)
    snapshot = DatasetSnapshot("synthetic", {"score_refresh": {"revision": "new"}}, {}, {})
    repository = watchlist_repo.PostgresWatchlistRepository(
        None, snapshot, HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes")
    )

    result = await repository.publication()

    assert result is None


def test_list_when_buyer_unknown_then_filter_keeps_procedure() -> None:
    statement, _ = watchlist_repo.watchlist_statement(
        WatchlistQuery(),
        DatasetSnapshot("synthetic", {}, {}, {}),
        "revision",
        HmacCursorCodec(b"synthetic-secret-for-cursors-32-bytes"),
    )

    assert "buyer_id IS NULL" in statement.as_string()
