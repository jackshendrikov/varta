import asyncio
import csv
import io
import math
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from time import monotonic
from typing import Final, Literal
from zoneinfo import ZoneInfo

import structlog
from fastapi import HTTPException

from varta.api.presenters import metadata, tender_summary
from varta.core.exceptions import ApiError, ExportInterruptedError
from varta.core.read_contract import MAX_PAGE_SIZE
from varta.models.api.common import Meta
from varta.models.api.data import TenderSummary
from varta.repository.models import DatasetSnapshot, ReadPage, TenderQuery
from varta.repository.protocols import TenderRepository
from varta.repository.tender_repo import uses_window

type ExportSessions = Callable[[], AbstractAsyncContextManager[tuple[TenderRepository, DatasetSnapshot]]]
type QueryFactory = Callable[[Meta], TenderQuery]

_log = structlog.get_logger(__name__)
_KYIV: Final = ZoneInfo("Europe/Kyiv")
# Початок останнього рядка-примітки; за ним інтерфейс розпізнає неповний файл
TRUNCATED_NOTE: Final = "Експорт усічено"
INCOMPLETE_NOTE: Final = "Експорт неповний"
_BOM: Final = "﻿"
# Крапка з комою є роздільником списків в українській локалі Excel, де кома - десятковий розділювач
_DELIMITER: Final = ";"
_FORMULA_PREFIXES: Final = ("=", "+", "-", "@", "\t", "\r")

# Підписи узгоджені з довідниками інтерфейсу, щоб файл читався так само, як стрічка
_CATEGORIES: Final = {"goods": "Товари", "services": "Послуги", "works": "Роботи"}
_DISCLOSURE: Final = {
    "mandatory": "Розкриття обов’язкове",
    "voluntary": "Розкриття добровільне",
    "deferred": "Відкладено законом",
    "unknown": "Режим розкриття невідомий",
}
_UNAVAILABLE: Final = {
    "outside_published_cohort": "Поза опублікованим набором оцінок",
    "outside_model_support": (
        "Модель оцінює лише процедури з обов’язковим розкриттям у гривні із сумою приблизно від 99,5 тис. "
        "до 105 млн грн; ця процедура під ці умови не підпадає"
    ),
    "insufficient_inputs": "Недостатньо вхідних даних для оцінки",
    "not_in_snapshot": "Немає в поточних даних",
    "unknown": "Причина відсутності оцінки невідома",
}

EXPORT_HEADERS: Final = (
    "Код процедури",
    "Дата процедури",
    "Замовник",
    "Код замовника",
    "Регіон",
    "CPV",
    "Категорія",
    "Спосіб закупівлі (код джерела)",
    "Очікувана вартість",
    "Валюта",
    "Режим розкриття",
    "Бал моделі",
    "Група пріоритету",
    "Процентиль у групі схожих закупівель, 0–100",
    "Верхній 1 % у групі",
    "Причина відсутності оцінки",
)


def export_filename(moment: datetime) -> str:
    """Назва файлу за київською датою, бо календарний день для користувача локальний."""
    return f"varta-procedures-{moment.astimezone(_KYIV).date().isoformat()}.csv"


def csv_safe(value: str) -> str:
    """Запобігає виконанню комірки як формули в електронній таблиці."""
    return f"'{value}" if value.startswith(_FORMULA_PREFIXES) else value


def _flag(value: bool | None) -> str:
    return "" if value is None else ("Так" if value else "Ні")


def _percentile_rank(value: float | None) -> str:
    """Ціле місце 0-100 вниз, як в інтерфейсі, з допуском проти похибки float."""
    return "" if value is None else str(min(100, max(0, math.floor(value * 100 + 1e-9))))


def export_row(tender: TenderSummary) -> list[str]:
    """Перетворює опубліковану картку процедури на рядок файлу лише з полів, які вже віддає API."""
    money = tender.tender_value
    cells = [
        tender.code,
        tender.regime_date.isoformat(),
        tender.buyer.name or "" if tender.buyer else "",
        tender.buyer.id if tender.buyer else "",
        tender.region or "",
        tender.cpv or "",
        _CATEGORIES.get(tender.category, "Інша") if tender.category else "",
        tender.procurement_method_type,
        money.amount if money else "",
        money.currency if money else "",
        _DISCLOSURE[tender.disclosure],
        tender.score or "",
        tender.priority_band or "",
        _percentile_rank(tender.stratum_percentile),
        _flag(tender.top_1pct),
        _UNAVAILABLE[tender.score_unavailable_reason or "unknown"] if tender.score is None else "",
    ]
    return [csv_safe(str(cell)) for cell in cells]


def _lines(rows: Sequence[Sequence[str]]) -> str:
    buffer = io.StringIO()
    csv.writer(buffer, delimiter=_DELIMITER, lineterminator="\r\n").writerows(rows)
    return buffer.getvalue()


class ExportSlot:
    """Один зайнятий дозвіл на вивантаження; повторне звільнення не збільшує ліміт."""

    def __init__(self, semaphore: asyncio.Semaphore) -> None:
        self._semaphore, self._released = semaphore, False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._semaphore.release()


class ExportLimits:
    """Межі вивантаження на процес: паралелізм, кількість рядків і загальний час."""

    def __init__(self, *, slots: int, max_rows: int, deadline_s: float, retry_after_s: int) -> None:
        self._semaphore = asyncio.Semaphore(slots)
        self.max_rows, self.deadline_s, self.retry_after_s = max_rows, deadline_s, retry_after_s

    async def acquire(self) -> ExportSlot | None:
        """Займає слот без очікування: перевищення ліміту відхиляється одразу."""
        if self._semaphore.locked():
            return None
        await self._semaphore.acquire()
        return ExportSlot(self._semaphore)


class TenderExport:
    """Читає відбір сторінками за курсором і віддає CSV потоком, не тримаючи з'єднання між сторінками."""

    def __init__(
        self,
        pages: ExportSessions,
        prepare: QueryFactory,
        limits: ExportLimits,
        *,
        requested_dataset: str | None = None,
    ) -> None:
        self._pages, self._prepare, self.limits = pages, prepare, limits
        self._requested = requested_dataset
        self._slot: ExportSlot | None = None
        self._first: ReadPage | None = None
        self._meta: Meta | None = None
        self._query: TenderQuery | None = None
        self._dataset_id = ""
        self.per_buyer_dropped = False

    async def open(self) -> None:
        """Займає слот і читає першу сторінку, щоб помилки відбору повернулись до початку потоку."""
        slot = await self.limits.acquire()
        if slot is None:
            raise HTTPException(429, headers={"Retry-After": str(self.limits.retry_after_s)})
        self._slot = slot
        try:
            async with self._pages() as (repository, snapshot):
                if self._requested is not None and self._requested != snapshot.dataset_id:
                    raise ApiError(409, "dataset_changed", "Набір даних оновлено; почніть вибірку заново")
                meta = metadata(snapshot)
                query = self._prepare(meta)
                # Ранг замовника з віконною функцією за кожну сторінку перераховує префікс видачі й дорожчає з глибиною
                if query.diversify == "buyer" and uses_window(query):
                    query = query.model_copy(update={"diversify": "none"})
                    self.per_buyer_dropped = True
                query = query.model_copy(update={"limit": MAX_PAGE_SIZE})
                self._first = await repository.list(query, signals=False)
            self._meta, self._query, self._dataset_id = meta, query, snapshot.dataset_id
        except BaseException:
            self.release()
            raise

    def release(self) -> None:
        if self._slot is not None:
            self._slot.release()

    async def _next(self, cursor: str | None) -> ReadPage:
        """Читає наступну сторінку в новій короткій транзакції за тим самим набором даних."""
        assert self._query is not None
        async with self._pages() as (repository, snapshot):
            if snapshot.dataset_id != self._dataset_id:
                raise ApiError(409, "dataset_changed", "Набір даних оновлено під час вивантаження")
            return await repository.list(self._query.model_copy(update={"cursor": cursor}), signals=False)

    def _notes(self, reason: Literal["rows", "time"] | None, sent: int) -> str:
        notes: list[list[str]] = []
        if reason == "rows":
            notes.append(
                [
                    f"{TRUNCATED_NOTE}: показано перші {self.limits.max_rows} процедур, інші відкинуто. "
                    "Звузьте фільтри, щоб отримати їх."
                ]
            )
        elif reason == "time":
            notes.append(
                [
                    f"{INCOMPLETE_NOTE}: за ліміт часу {self.limits.deadline_s:g} с вивантажено {sent} процедур. "
                    "Звузьте фільтри, щоб отримати всі."
                ]
            )
        if self.per_buyer_dropped:
            notes.append(["Обмеження кількості процедур від одного замовника у файлі не застосовано."])
        return _lines(notes)

    async def chunks(self) -> AsyncIterator[bytes]:
        """Віддає заголовок і рядки по сторінках; перерване вивантаження закінчується обірваним з'єднанням."""
        assert self._first is not None and self._meta is not None
        started, sent, read = monotonic(), 0, 1
        page = self._first
        reason: Literal["rows", "time"] | None = None
        try:
            yield (_BOM + _lines([EXPORT_HEADERS])).encode()
            while True:
                batch = page.items[: self.limits.max_rows - sent]
                yield _lines([export_row(tender_summary(row, self._meta)) for row in batch]).encode()
                sent += len(batch)
                if sent >= self.limits.max_rows or not page.has_more:
                    reason = "rows" if page.has_more or len(page.items) > len(batch) else None
                    break
                # Частину рядків уже віддано, тож замість обриву файл чесно закінчується приміткою про неповноту
                if monotonic() - started >= self.limits.deadline_s:
                    reason = "time"
                    break
                page = await self._next(page.next_cursor)
                read += 1
            if notes := self._notes(reason, sent):
                yield notes.encode()
            _log.info(
                "export_completed",
                rows=sent,
                pages=read,
                truncated=reason,
                per_buyer_dropped=self.per_buyer_dropped,
                duration_ms=round((monotonic() - started) * 1000),
            )
        except ApiError as exc:
            _log.warning("export_aborted", code=exc.code, rows=sent, pages=read)
            raise ExportInterruptedError(exc.code) from None
        finally:
            self.release()
