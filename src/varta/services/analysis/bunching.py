from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.domain.indicators.bunching import BunchingReport, TenderRecord, is_ambiguous_window, summarise
from varta.domain.thresholds import ThresholdResolver
from varta.services.analysis._schema import scan_parquet_with_columns

_SILVER_SOURCE: Final[str] = "silver/tenders.parquet"
_SILVER_COLUMNS: Final[tuple[str, ...]] = (
    "regime_date",
    "tender_value_kop",
    "currency",
    "cpv2",
    "category",
    "year",
    "value_source",
    "n_lots",
    "value_vat_included",
    "threshold_ambiguous",
)

_AGREEMENT_NOTE: Final[str] = (
    "Вікно невизначеності порога й рік режиму індикатор рахує власним предикатом від regime_date, "
    "а не бере з колонок threshold_ambiguous і year шару silver; розбіжність показує, наскільки "
    "готові колонки шару збігаються з незалежним обчисленням."
)


@dataclass(slots=True, frozen=True)
class _Regime:
    """Зберігає параметри драбини порогів та режим розкриття для конкретної дати."""

    ladder: tuple[int, ...]
    floor_disclosure: str | None
    category_ladders: dict[str, tuple[int, ...]]


@dataclass(slots=True)
class _Agreement:
    """Акумулює лічильники розбіжностей предикатів індикатора з матеріалізованими колонками шару."""

    ambiguous_mismatch: int = 0
    year_mismatch: int = 0


@dataclass(slots=True, frozen=True)
class BunchingArtifact:
    """Містить агрегований звіт скупчення біля порогів та метрики узгодженості даних."""

    report: BunchingReport
    regime_days: int
    ambiguous_mismatch_rows: int
    year_mismatch_rows: int

    def as_metrics(self) -> dict[str, Any]:
        """Повертає словник метрик етапу без службових атрибутів."""
        return self.report.as_metrics() | {
            "silver_agreement": {
                "regime_days": self.regime_days,
                "ambiguous_mismatch_rows": self.ambiguous_mismatch_rows,
                "year_mismatch_rows": self.year_mismatch_rows,
                "note": _AGREEMENT_NOTE,
            }
        }


def _scan(path: Path) -> pl.LazyFrame:
    """Відкриває silver-шар у режимі LazyFrame із валідацією наявності необхідних атрибутів."""
    return scan_parquet_with_columns(path, _SILVER_COLUMNS, _SILVER_SOURCE)


def _category_ladder(
    resolver: ThresholdResolver, day: date, category: str, salient: tuple[int, ...]
) -> tuple[int, ...]:
    """Визначає впорядкований кортеж досяжних ненульових порогів для комбінації дати та категорії."""
    reachable = {
        band.amount_kop
        for amount in (0, *salient)
        if (band := resolver.resolve(day, category, amount)) is not None and band.amount_kop > 0
    }
    return tuple(sorted(reachable))


def _regimes(resolver: ThresholdResolver, days: Sequence[date], categories: Sequence[str]) -> dict[date, _Regime]:
    """Генерує кешовані конфігурації порогів та режимів розкриття для унікальних дат і категорій."""
    regimes: dict[date, _Regime] = {}
    for day in days:
        salient = resolver.salient_thresholds(day)
        category_ladders = {name: _category_ladder(resolver, day, name, salient) for name in categories}
        regimes[day] = _Regime(
            ladder=salient, floor_disclosure=resolver.floor_disclosure(day), category_ladders=category_ladders
        )
    return regimes


def _records(frame: pl.DataFrame, regimes: dict[date, _Regime], agreement: _Agreement) -> Iterator[TenderRecord]:
    """Генерує доменні записи процедур, паралельно фіксуючи відхилення розрахункових предикатів."""
    empty = _Regime(ladder=(), floor_disclosure=None, category_ladders={})
    for row in frame.iter_rows(named=True):
        day: date | None = row["regime_date"]
        category: str | None = row["category"]
        regime = empty if day is None else regimes[day]

        if day is not None:
            agreement.ambiguous_mismatch += int(bool(row["threshold_ambiguous"]) != is_ambiguous_window(day))
            agreement.year_mismatch += int(row["year"] != day.year)

        yield TenderRecord(
            regime_date=day,
            value_kop=row["tender_value_kop"],
            currency=row["currency"],
            ladder=regime.ladder,
            category_ladder=() if category is None else regime.category_ladders.get(category, ()),
            floor_disclosure=regime.floor_disclosure,
            category=category,
            cpv2=row["cpv2"],
            vat_included=row["value_vat_included"],
            value_source=row["value_source"],
            n_lots=row["n_lots"],
        )


def compute_bunching(silver_path: Path, resolver: ThresholdResolver) -> BunchingArtifact:
    """Обчислює показники скупчення закупівель біля законодавчих порогів для вибірки silver."""
    frame = _scan(silver_path).collect()
    days = [day for day in frame.get_column("regime_date").unique().to_list() if day is not None]
    categories = [name for name in frame.get_column("category").unique().to_list() if name is not None]
    regimes = _regimes(resolver, days, categories)

    agreement = _Agreement()
    report = summarise(_records(frame, regimes, agreement))

    return BunchingArtifact(
        report=report,
        regime_days=len(regimes),
        ambiguous_mismatch_rows=agreement.ambiguous_mismatch,
        year_mismatch_rows=agreement.year_mismatch,
    )
