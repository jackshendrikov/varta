import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self

_DDL = """
CREATE TABLE IF NOT EXISTS progress (
    tender_id TEXT PRIMARY KEY,
    status_code INTEGER,
    fetched_at TEXT NOT NULL,
    attempts INTEGER NOT NULL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(slots=True, frozen=True)
class ProgressCounts:
    """Зберігає агреговану кількість процедур за категоріями статусів обробки."""

    total: int
    fetched: int
    not_found: int
    failed: int


def _now_iso() -> str:
    """Повертає поточну часову мітку UTC у форматі ISO 8601."""
    return datetime.now(UTC).isoformat()


class ProgressStore:
    """Забезпечує персистентне збереження прогресу завантаження процедур у SQLite."""

    _conn: sqlite3.Connection

    def __init__(self, path: Path) -> None:
        self._path = path

    def __enter__(self) -> Self:
        """Ініціалізує з'єднання з базою даних, налаштовує WAL-режим та створює схему таблиць."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_DDL)
        self._conn.commit()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Закриває активне з'єднання із базою даних SQLite."""
        self._conn.close()

    def settled_ids(self) -> set[str]:
        """Повертає множину ідентифікаторів процедур, завершених без помилок."""
        rows = self._conn.execute("SELECT tender_id FROM progress WHERE error IS NULL").fetchall()
        return {str(row[0]) for row in rows}

    def plan_fingerprint(self) -> str | None:
        """Повертає збережений контрольний відбиток плану або `None`."""
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", ("plan_sha256",)).fetchone()
        return str(row[0]) if row is not None else None

    def set_plan_fingerprint(self, value: str) -> None:
        """Зберігає хеш-відбиток плану у метаданих сховища."""
        self._set_meta("plan_sha256", value)
        self._conn.commit()

    def record(self, tender_id: str, *, status_code: int | None, attempts: int, error: str | None) -> None:
        """Оновлює або вставляє запис про стан завантаження процедури з інкрементом спроб."""
        self._conn.execute(
            """
            INSERT INTO progress (tender_id, status_code, fetched_at, attempts, error)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(tender_id) DO UPDATE SET
                status_code = excluded.status_code,
                fetched_at = excluded.fetched_at,
                attempts = progress.attempts + excluded.attempts,
                error = excluded.error
            """,
            (tender_id, status_code, _now_iso(), attempts, error),
        )
        self._conn.commit()

    def counts(self) -> ProgressCounts:
        """Обчислює агреговані лічильники статусів обробки одним SQL-запитом."""
        row = self._conn.execute(
            """
            SELECT
                COUNT(*),
                COALESCE(SUM(CASE WHEN error IS NULL AND status_code = 200 THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN error IS NULL AND status_code = 404 THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END), 0)
            FROM progress
            """
        ).fetchone()
        return ProgressCounts(total=int(row[0]), fetched=int(row[1]), not_found=int(row[2]), failed=int(row[3]))

    @property
    def active_seconds(self) -> float:
        """Повертає сумарну тривалість активних сесій завантаження у секундах."""
        return float(self._meta("active_seconds", "0"))

    @property
    def requests(self) -> int:
        """Повертає загальну кількість виконаних HTTP-запитів за всі сесії."""
        return int(self._meta("requests", "0"))

    def add_session(self, seconds: float, requests: int) -> None:
        """Додає тривалість та кількість запитів завершеної сесії до загальної статистики."""
        self._set_meta("active_seconds", repr(self.active_seconds + seconds))
        self._set_meta("requests", str(self.requests + requests))
        self._conn.commit()

    def _meta(self, key: str, default: str) -> str:
        """Отримує значення ключа таблиці `meta` або повертає значення за замовчуванням."""
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row is not None else default

    def _set_meta(self, key: str, value: str) -> None:
        """Зберігає або перезаписує пару ключ-значення у таблиці `meta`."""
        self._conn.execute(
            """
            INSERT INTO meta (key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
