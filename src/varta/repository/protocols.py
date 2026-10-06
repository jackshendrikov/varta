from typing import Protocol

from varta.repository.models import BuyerQuery, CursorKey, NestedQuery, ReadPage, Record, StatsQuery, TenderQuery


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


class DetailRepository(Protocol):
    """Надає підготовлені вкладені дані та компактні довідники публікації."""

    async def features(self, tender_id: str) -> Record: ...

    async def monitorings(self, query: NestedQuery, buyer_id: object) -> ReadPage: ...

    async def related(self, query: NestedQuery, focal: Record) -> ReadPage: ...

    async def search(self, text: str) -> tuple[list[Record], list[Record]]: ...

    async def dimensions(self) -> dict[str, list[Record]]: ...

    async def stats_totals(self, query: StatsQuery) -> list[Record]: ...
