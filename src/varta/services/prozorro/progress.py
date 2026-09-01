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
    """Підсумок станів завантаження з таблиці `progress`."""

    total: int
    fetched: int
    not_found: int
    failed: int


def _now_iso() -> str:
    """Повертає поточний час у форматі ISO 8601 UTC."""
    return datetime.now(UTC).isoformat()


class ProgressStore:
    """Зберігає стан завантаження процедур у SQLite."""

    _conn: sqlite3.Connection

    def __init__(self, path: Path) -> None:
        self._path = path

    def __enter__(self) -> Self:
        """Відкриває базу, створює схему та вмикає WAL."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_DDL)
        self._conn.commit()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Закриває з'єднання з базою."""
        self._conn.close()

    def settled_ids(self) -> set[str]:
        """Повертає ідентифікатори успішно оброблених процедур і відповідей 404."""
        rows = self._conn.execute("SELECT tender_id FROM progress WHERE error IS NULL").fetchall()
        return {str(row[0]) for row in rows}

    def plan_fingerprint(self) -> str | None:
        """Повертає SHA-256 плану або `None`, якщо відбиток ще не збережено."""
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", ("plan_sha256",)).fetchone()
        return str(row[0]) if row is not None else None

    def set_plan_fingerprint(self, value: str) -> None:
        """Зберігає відбиток плану для наступних перевірок."""
        self._set_meta("plan_sha256", value)
        self._conn.commit()

    def record(self, tender_id: str, *, status_code: int | None, attempts: int, error: str | None) -> None:
        """Записує результат процедури та накопичує кількість спроб."""
        self._conn.execute(
            "INSERT INTO progress (tender_id, status_code, fetched_at, attempts, error) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(tender_id) DO UPDATE SET "
            "status_code = excluded.status_code, "
            "fetched_at = excluded.fetched_at, "
            "attempts = progress.attempts + excluded.attempts, "
            "error = excluded.error",
            (tender_id, status_code, _now_iso(), attempts, error),
        )
        self._conn.commit()

    def counts(self) -> ProgressCounts:
        """Агрегує кількість процедур за станом одним SQL-запитом."""
        row = self._conn.execute(
            "SELECT COUNT(*), "
            "COALESCE(SUM(CASE WHEN error IS NULL AND status_code = 200 THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(CASE WHEN error IS NULL AND status_code = 404 THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END), 0) "
            "FROM progress"
        ).fetchone()
        return ProgressCounts(total=int(row[0]), fetched=int(row[1]), not_found=int(row[2]), failed=int(row[3]))

    @property
    def active_seconds(self) -> float:
        """Повертає накопичений активний час усіх сесій збору."""
        return float(self._meta("active_seconds", "0"))

    @property
    def requests(self) -> int:
        """Повертає загальну кількість запитів у всіх сесіях."""
        return int(self._meta("requests", "0"))

    def add_session(self, seconds: float, requests: int) -> None:
        """Додає до статистики тривалість і кількість запитів поточної сесії."""
        self._set_meta("active_seconds", repr(self.active_seconds + seconds))
        self._set_meta("requests", str(self.requests + requests))
        self._conn.commit()

    def _meta(self, key: str, default: str) -> str:
        """Повертає значення ключа з `meta` або типове значення."""
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row is not None else default

    def _set_meta(self, key: str, value: str) -> None:
        """Створює або оновлює значення ключа в `meta`."""
        self._conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
