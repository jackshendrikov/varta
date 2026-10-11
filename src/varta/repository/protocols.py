from builtins import list as list_type
from datetime import date
from decimal import Decimal
from typing import Protocol

from varta.repository.models import (
    BuyerQuery,
    BuyerTabQuery,
    CursorKey,
    NestedQuery,
    ReadPage,
    Record,
    SeriesMemberQuery,
    StatsQuery,
    TenderQuery,
    WatchlistQuery,
)


class CursorCodec(Protocol):
    """Підписує позицію та перевіряє незмінність контексту вибірки."""

    def encode(
        self, dataset_id: str, sort: str, filters: Record, key: CursorKey, *, score_revision: str | None = None
    ) -> str: ...

    def decode(
        self, token: str, dataset_id: str, sort: str, filters: Record, *, score_revision: str | None = None
    ) -> CursorKey: ...


class TenderRepository(Protocol):
    """Надає процедури з однієї опублікованої версії даних."""

    async def list(self, query: TenderQuery, *, signals: bool = True) -> ReadPage: ...

    async def get(self, tender_id: str) -> Record | None: ...


class BuyerRepository(Protocol):
    """Надає агрегати замовників без обчислення нового рейтингу ризику."""

    async def list(self, query: BuyerQuery) -> ReadPage: ...

    async def get(self, buyer_id: str) -> Record | None: ...

    async def profile(self, query: BuyerTabQuery) -> tuple[Record, list_type[Record]]: ...

    async def amounts(self, buyer_ids: list_type[str]) -> list_type[Record]: ...

    async def timeline(self, query: BuyerTabQuery, *, concentration: bool = False) -> list_type[Record]: ...

    async def supplier_amounts(self, query: BuyerTabQuery) -> Record | None: ...

    async def suppliers(self, query: BuyerTabQuery) -> ReadPage: ...

    async def series(self, query: BuyerTabQuery) -> ReadPage: ...

    async def get_series(self, series_id: str) -> Record | None: ...

    async def members(self, query: SeriesMemberQuery) -> ReadPage: ...


class StatsRepository(Protocol):
    """Читає попередньо підготовлені чисельники й знаменники статистики."""

    async def list(self, query: StatsQuery) -> ReadPage: ...

    async def regions(self, query: StatsQuery) -> list_type[Record]: ...


class DetailRepository(Protocol):
    """Надає підготовлені вкладені дані та компактні довідники публікації."""

    async def features(self, tender_id: str) -> Record: ...

    async def monitorings(self, query: NestedQuery, buyer_id: object) -> ReadPage: ...

    async def related(self, query: NestedQuery, focal: Record) -> ReadPage: ...

    async def search(self, text: str) -> tuple[list[Record], list[Record]]: ...

    async def dimensions(self) -> dict[str, list[Record]]: ...

    async def stats_totals(self, query: StatsQuery) -> list[Record]: ...


class WatchlistRepository(Protocol):
    """Надає чергу предметних індикаторів і норми довідника з опублікованої вітрини набору."""

    async def publication(self) -> Record | None: ...

    async def list(self, query: WatchlistQuery) -> ReadPage: ...

    async def get(self, tender_id: str) -> Record | None: ...

    async def legal_rule(self, regime_date: date, category: str, threshold: Decimal) -> Record | None: ...
