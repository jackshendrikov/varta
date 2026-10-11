from datetime import date
from decimal import Decimal
from typing import Final

from psycopg import sql

from varta.core.exceptions import ApiError
from varta.core.read_contract import IDENTIFIER_MAX_LENGTH
from varta.db.watchlist_schema import CONTEXT_TARGET_COLUMNS
from varta.repository._read import ReadConnection, cursor_error, fetch_records
from varta.repository.models import (
    WATCHLIST_PER_BUYER,
    WATCHLIST_TYPICAL_MAX_LEVEL,
    CursorKey,
    DatasetSnapshot,
    ReadPage,
    Record,
    WatchlistQuery,
)
from varta.repository.protocols import CursorCodec

SORT: Final = "watchlist:queue"
_ITEM_COLUMNS: Final = (
    "tender_id",
    "buyer_id",
    "regime_date",
    "region",
    "cpv2",
    "amount_band",
    "tender_value",
    "level",
    "fired_count",
    "i1_state",
    "i2_state",
    "i3_state",
    "i4_state",
    "threshold_amount",
    "threshold_basis",
    "value_to_threshold_ratio",
    "series_id",
    "series_total",
    "series_n_members",
    "series_member_ids",
    "buyer_hhi_window",
    "top_supplier_share_window",
    "buyer_procedures_365d",
    "pair_prior_count_365d",
    "pair_censored_365d",
    "buyer_rank",
    "queue_position",
)
_RULE_COLUMNS: Final = {"i1": "i1_state", "i2": "i2_state", "i3": "i3_state", "i4": "i4_state"}
_ORDER: Final = sql.SQL("{level}, {fired} DESC, {day} DESC, {tender}")
_FALLBACK_CATEGORY: Final = "all"
_GENERAL_BUYER: Final = "general"


def _order(alias: str) -> sql.Composed:
    """Фіксований порядок черги: рівень, кількість правил, дата, ідентифікатор."""
    return _ORDER.format(
        level=sql.Identifier(alias, "level"),
        fired=sql.Identifier(alias, "fired_count"),
        day=sql.Identifier(alias, "regime_date"),
        tender=sql.Identifier(alias, "tender_id"),
    )


def unavailable() -> ApiError:
    """Вітрина для активного набору не опублікована."""
    return ApiError(503, "watchlist_unavailable", "Вітрину предметних індикаторів для цього набору не опубліковано")


def _position(key: CursorKey) -> tuple[int, int, date, str]:
    """Розбирає підписану позицію курсора у типізований ключ порядку черги."""
    try:
        level, fired, day, tender_id = key
        if day is None or tender_id is None or not tender_id or len(tender_id) > IDENTIFIER_MAX_LENGTH:
            raise ValueError("Неповний ключ")
        position = (int(level or ""), int(fired or ""), date.fromisoformat(day), tender_id)
        if not 1 <= position[0] <= 3 or not 0 <= position[1] <= 4:
            raise ValueError("Ключ поза межами черги")
    except ValueError:
        raise cursor_error() from None
    return position


def _decode(
    query: WatchlistQuery, snapshot: DatasetSnapshot, watchlist_id: str, codec: CursorCodec
) -> CursorKey | None:
    """Звіряє курсор із набором, збіркою вітрини, фільтрами й порядком; збірка вітрини передається в слоті ревізії."""
    if query.cursor is None:
        return None
    key = codec.decode(query.cursor, snapshot.dataset_id, SORT, query.filters(), score_revision=watchlist_id)
    if len(key) != 4:
        raise cursor_error()
    return key


def watchlist_statement(
    query: WatchlistQuery, snapshot: DatasetSnapshot, watchlist_id: str, codec: CursorCodec
) -> tuple[sql.Composed, list[object]]:
    """Будує параметризований запит черги з keyset-позицією; типовий перелік обмежує процедури замовника."""
    key = _decode(query, snapshot, watchlist_id, codec)
    clauses: list[sql.Composable] = [sql.SQL("w.dataset_id = %s")]
    params: list[object] = [snapshot.dataset_id]
    if query.level is None:
        clauses.append(sql.SQL("w.level <= %s"))
        params.append(WATCHLIST_TYPICAL_MAX_LEVEL)
    else:
        clauses.append(sql.SQL("w.level = %s"))
        params.append(query.level)
    # Ранг замовника порахований збирачем лише для I-1 та I-2; для I-3 він NULL, тож обмеження його не стосується
    if query.level != 3:
        clauses.append(sql.SQL("(w.buyer_rank <= %s OR w.buyer_id IS NULL)"))
        params.append(WATCHLIST_PER_BUYER)
    if query.rule is not None:
        clauses.append(sql.SQL("{} = 'fired'").format(sql.Identifier("w", _RULE_COLUMNS[query.rule])))
    for name in ("amount_band", "region", "cpv2"):
        value = getattr(query, name)
        if value is not None:
            clauses.append(sql.SQL("{} = %s").format(sql.Identifier("w", name)))
            params.append(value)
    if key is not None:
        level, fired, day, tender_id = _position(key)
        # Змішані напрями сортування не вкладаються в порівняння рядків, тож позиція розгорнута вручну
        clauses.append(
            sql.SQL(
                "(w.level > %s OR (w.level = %s AND (w.fired_count < %s OR (w.fired_count = %s AND "
                "(w.regime_date < %s OR (w.regime_date = %s AND w.tender_id > %s))))))"
            )
        )
        params.extend([level, level, fired, fired, day, day, tender_id])
    params.extend([query.limit + 1, snapshot.dataset_id])
    columns = sql.SQL(", ").join(sql.Identifier("w", name) for name in _ITEM_COLUMNS)
    statement = sql.SQL(
        "SELECT p.*, t.tender_code, t.buyer_name, c.series_threshold, c.series_value_to_threshold_ratio FROM "
        "(SELECT w.dataset_id, {columns} FROM indicator_watchlist w WHERE {where} ORDER BY {inner} LIMIT %s) p "
        "LEFT JOIN fact_tender t ON t.dataset_id = %s AND t.tender_id = p.tender_id "
        "LEFT JOIN tender_indicator_context c ON c.dataset_id = p.dataset_id AND c.tender_id = p.tender_id "
        "ORDER BY {outer}"
    ).format(columns=columns, where=sql.SQL(" AND ").join(clauses), inner=_order("w"), outer=_order("p"))
    return statement, params


_LEGAL_RULE: Final = sql.SQL(
    "SELECT r.threshold, r.category, r.obligation, r.disclosure, r.valid_from, r.valid_to, r.legal_source, "
    "r.legal_article, r.rule_version, "
    "(SELECT min(n.threshold) FROM legal_rule n WHERE n.rule_version = r.rule_version AND n.buyer_kind = r.buyer_kind "
    "AND n.category = ANY(%s) AND n.threshold > r.threshold AND n.valid_from <= %s "
    "AND (n.valid_to IS NULL OR n.valid_to >= %s)) AS upper_threshold "
    "FROM indicator_watchlist_publication p JOIN legal_rule r ON r.rule_version = p.manifest ->> 'thresholds_sha256' "
    "WHERE p.dataset_id = %s AND r.buyer_kind = %s AND r.category = ANY(%s) AND r.threshold = %s "
    "AND r.valid_from <= %s AND (r.valid_to IS NULL OR r.valid_to >= %s) "
    "ORDER BY (r.category = 'all') LIMIT 1"
)


def legal_rule_statement(
    snapshot: DatasetSnapshot, regime_date: date, category: str, threshold: Decimal
) -> tuple[sql.SQL, list[object]]:
    """Індексований пошук норми за версією довідника вітрини, датою, категорією й застосованим порогом."""
    categories = [category, _FALLBACK_CATEGORY]
    return _LEGAL_RULE, [
        categories,
        regime_date,
        regime_date,
        snapshot.dataset_id,
        _GENERAL_BUYER,
        categories,
        threshold,
        regime_date,
        regime_date,
    ]


class PostgresWatchlistRepository:
    """Читає вітрину предметних індикаторів і довідник норм у межах закріпленої публікації."""

    def __init__(self, connection: ReadConnection, snapshot: DatasetSnapshot, codec: CursorCodec) -> None:
        self._connection, self._snapshot, self._codec = connection, snapshot, codec
        self._publication: Record | None = None
        self._loaded = False

    async def publication(self) -> Record | None:
        """Повертає опублікований запис вітрини набору; результат кешується на час запиту."""
        if not self._loaded:
            rows = await fetch_records(
                self._connection,
                sql.SQL(
                    "SELECT dataset_id, watchlist_id, rules_version, manifest FROM indicator_watchlist_publication "
                    "WHERE dataset_id = %s"
                ),
                [self._snapshot.dataset_id],
            )
            self._publication, self._loaded = (rows[0] if rows else None), True
            if self._publication is not None:
                manifest = self._publication.get("manifest")
                if not isinstance(manifest, dict) or manifest.get("score_refresh_id") != self._snapshot.score_revision:
                    self._publication = None
        return self._publication

    async def list(self, query: WatchlistQuery) -> ReadPage:
        publication = await self.publication()
        if publication is None:
            raise unavailable()
        watchlist_id = str(publication["watchlist_id"])
        statement, params = watchlist_statement(query, self._snapshot, watchlist_id, self._codec)
        rows = await fetch_records(self._connection, statement, params)
        items = rows[: query.limit]
        token = None
        if len(rows) > query.limit:
            last = items[-1]
            key = (str(last["level"]), str(last["fired_count"]), str(last["regime_date"]), str(last["tender_id"]))
            token = self._codec.encode(
                self._snapshot.dataset_id, SORT, query.filters(), key, score_revision=watchlist_id
            )
        return ReadPage(items, token, self._snapshot.dataset_id)

    async def get(self, tender_id: str) -> Record | None:
        """Читає підготовлені стани й докази картки незалежно від її входження до черги."""
        columns = sql.SQL(", ").join(sql.Identifier(name) for name in CONTEXT_TARGET_COLUMNS)
        rows = await fetch_records(
            self._connection,
            sql.SQL("SELECT {columns} FROM tender_indicator_context WHERE dataset_id = %s AND tender_id = %s").format(
                columns=columns
            ),
            [self._snapshot.dataset_id, tender_id],
        )
        return rows[0] if rows else None

    async def legal_rule(self, regime_date: date, category: str, threshold: Decimal) -> Record | None:
        statement, params = legal_rule_statement(self._snapshot, regime_date, category, threshold)
        rows = await fetch_records(self._connection, statement, params)
        return rows[0] if rows else None
