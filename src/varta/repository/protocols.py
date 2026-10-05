from typing import Protocol

from varta.repository.models import BuyerQuery, CursorKey, ReadPage, Record, StatsQuery, TenderQuery


class CursorCodec(Protocol):
    """Підписує позицію та перевіряє незмінність контексту вибірки."""

    def encode(self, dataset_id: str, sort: str, filters: Record, key: CursorKey) -> str: ...

    def decode(self, token: str, dataset_id: str, sort: str, filters: Record) -> CursorKey: ...


class TenderRepository(Protocol):
    """Надає процедури з однієї опублікованої версії даних."""

    async def list(self, query: TenderQuery) -> ReadPage: ...

    async def get(self, tender_id: str) -> Record | None: ...


class BuyerRepository(Protocol):
    """Надає агрегати замовників без обчислення нового рейтингу ризику."""

    async def list(self, query: BuyerQuery) -> ReadPage: ...

    async def get(self, buyer_id: str) -> Record | None: ...


class StatsRepository(Protocol):
    """Читає попередньо підготовлені чисельники й знаменники статистики."""

    async def list(self, query: StatsQuery) -> ReadPage: ...
