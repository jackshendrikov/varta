from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis.bunching import compute_bunching
from varta.services.analysis.injection._constants import _CARRIER_COLUMNS, _DEFERRED, _GROUP_KEY, _SILVER_SOURCE
from varta.services.analysis.scope import _scan
from varta.services.analysis.splitting import compute_splitting
from varta.services.etl.external import PlaceholderRule


@dataclass(slots=True, frozen=True)
class _Stratum:
    """Зберігає синтетичні випадки для порога драбини."""

    threshold_kop: int
    n_cases: int
    frame: pl.DataFrame


class _Carrier:
    """Зберігає копію silver та базові значення індикаторів."""

    def __init__(
        self,
        frame: pl.DataFrame,
        work_dir: Path,
        resolver: ThresholdResolver,
        sql_path: Path,
        placeholders: Sequence[PlaceholderRule],
    ) -> None:
        self._frame = frame.select(_CARRIER_COLUMNS)
        self._dir = work_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._resolver = resolver
        self._sql_path = sql_path
        self._placeholders = tuple(placeholders)
        self._keys = frozenset(self._frame.select(_GROUP_KEY).iter_rows())
        self._window = _injection_window(resolver, *_date_span(self._frame))

        base_path = self._materialise(self._frame, "carrier.parquet")
        self._base_groups = compute_splitting(
            base_path, resolver, sql_path, self._placeholders
        ).report.groups_crossing_threshold
        self._base_in_band = compute_bunching(base_path, resolver).report.in_band_1pct_rows

    @property
    def rows(self) -> int:
        """Повертає кількість рядків носія."""
        return self._frame.height

    @property
    def window(self) -> tuple[date, date]:
        """Повертає часові межі однорідного режиму порогів для генерації синтетичних випадків."""
        return self._window

    def splitting_detected(self, injected: pl.DataFrame) -> int:
        """Обчислює кількість ін'єктованих серій, виявлених індикатором дроблення."""
        path = self._merge(injected, "splitting.parquet")
        report = compute_splitting(path, self._resolver, self._sql_path, self._placeholders).report
        return report.groups_crossing_threshold - self._base_groups

    def shift_detected(self, injected: pl.DataFrame) -> int:
        """Обчислює кількість ін'єктованих сум у діапазоні 1 % під порогом."""
        path = self._merge(injected, "shift.parquet")
        return compute_bunching(path, self._resolver).report.in_band_1pct_rows - self._base_in_band

    def _merge(self, injected: pl.DataFrame, name: str) -> Path:
        """Об'єднує носій з ін'єкцією у Parquet-файл за умови відсутності перетинів ключів."""
        rows = injected.select(_CARRIER_COLUMNS)
        collisions = self._keys & set(rows.select(_GROUP_KEY).iter_rows())
        # Дельта агрегату валідна лише за диз'юнктності груп
        if collisions:
            raise SchemaError(f"injection: ключ синтетичної групи збігся з носієм - {min(collisions)}")
        return self._materialise(pl.concat([self._frame, rows]), name)

    def _materialise(self, frame: pl.DataFrame, name: str) -> Path:
        """Зберігає кадр у Parquet-файл робочої директорії."""
        path = self._dir / name
        frame.write_parquet(path)
        return path


def _carrier_rows(silver_path: Path, rows: int, columns: Sequence[str] = _CARRIER_COLUMNS) -> pl.DataFrame:
    """Формує детерміновану рівномірну вибірку фіксованого обсягу з parquet-джерела."""
    if rows <= 0:
        raise SchemaError(f"injection: обсяг носія має бути додатним, отримано {rows}")
    scan = _scan(silver_path, columns, _SILVER_SOURCE)
    total = int(scan.select(pl.len()).collect().item())
    return scan.gather_every(max(1, total // rows)).head(rows).collect()


def _date_span(frame: pl.DataFrame) -> tuple[date, date]:
    """Визначає мінімальну та максимальну дату режиму серед непорожніх значень кадру."""
    column = frame.get_column("regime_date").drop_nulls()
    if column.is_empty():
        raise SchemaError(f"{_SILVER_SOURCE}: у носії немає жодної визначеної regime_date")
    first, last = column.min(), column.max()
    if not isinstance(first, date) or not isinstance(last, date):
        raise SchemaError(f"{_SILVER_SOURCE}: regime_date носія не є датою")
    return first, last


def _injection_window(resolver: ThresholdResolver, first: date, last: date) -> tuple[date, date]:
    """Обчислює допустимі межі дати для синтетичних випадків у межах активного регуляторного режиму."""
    boundaries = resolver.regime_boundaries()
    start = max((day for day in boundaries if day <= last), default=first)
    start = max(start, first)

    day_before = timedelta(days=1)
    end = min((day - day_before for day in boundaries if day > last), default=last)
    end = min(end, last)

    if start > end:
        raise SchemaError(f"injection: однорідне вікно режиму порожнє ({start} > {end})")
    if resolver.floor_disclosure(start) == _DEFERRED:
        raise SchemaError(f"injection: режим з {start} має disclosure = deferred, порогів у ньому немає за законом")
    return start, end
