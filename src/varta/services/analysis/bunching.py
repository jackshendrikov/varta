from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.indicators.bunching import BunchingReport, TenderRecord, is_ambiguous_window, summarise
from varta.domain.thresholds import ThresholdResolver

_SILVER_SOURCE: Final = "silver/tenders.parquet"
_SILVER_COLUMNS: Final = (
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

_AGREEMENT_NOTE: Final = (
    "Вікно невизначеності порога й рік режиму індикатор рахує власним предикатом від regime_date, "
    "а не бере з колонок threshold_ambiguous і year шару silver; розбіжність показує, наскільки "
    "готові колонки шару збігаються з незалежним обчисленням."
)


@dataclass(slots=True, frozen=True)
class _Regime:
    """Драбини порогів і режим розкриття смуги-підлоги на одну дату."""

    ladder: tuple[int, ...]
    floor_disclosure: str | None
    category_ladders: dict[str, tuple[int, ...]]


@dataclass(slots=True)
class _Agreement:
    """Лічильники розбіжностей між предикатами індикатора й готовими колонками silver."""

    ambiguous_mismatch: int = 0
    year_mismatch: int = 0


@dataclass(slots=True, frozen=True)
class BunchingArtifact:
    """Звіт індикатора разом зі звіркою власних предикатів із колонками шару."""

    report: BunchingReport
    regime_days: int
    ambiguous_mismatch_rows: int
    year_mismatch_rows: int

    def as_metrics(self) -> dict[str, Any]:
        """Метрики кроку без службових полів: їх дописує CLI."""
        return self.report.as_metrics() | {
            "silver_agreement": {
                "regime_days": self.regime_days,
                "ambiguous_mismatch_rows": self.ambiguous_mismatch_rows,
                "year_mismatch_rows": self.year_mismatch_rows,
                "note": _AGREEMENT_NOTE,
            }
        }


def compute_bunching(silver_path: Path, resolver: ThresholdResolver) -> BunchingArtifact:
    """Скупчення біля порогів на шарі silver: драбини на дату, доменна агрегація, звірка з колонками шару."""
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


def _scan(path: Path) -> pl.LazyFrame:
    """Відкриває silver з перевіркою наявності потрібних колонок."""
    if not path.exists():
        raise SchemaError(f"{_SILVER_SOURCE}: файл не знайдено - {path}")
    try:
        scan = pl.scan_parquet(path)
        present = set(scan.collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc
    missing = [name for name in _SILVER_COLUMNS if name not in present]
    if missing:
        raise SchemaError(f"{_SILVER_SOURCE}: бракує колонок {', '.join(missing)}")
    return scan.select(_SILVER_COLUMNS)


def _regimes(resolver: ThresholdResolver, days: Sequence[date], categories: Sequence[str]) -> dict[date, _Regime]:
    """Драбини порогів на кожну наявну дату: беззастережна з salient_thresholds і по одній на категорію."""
    regimes: dict[date, _Regime] = {}
    for day in days:
        salient = resolver.salient_thresholds(day)
        regimes[day] = _Regime(
            ladder=salient,
            floor_disclosure=resolver.floor_disclosure(day),
            category_ladders={name: _category_ladder(resolver, day, name, salient) for name in categories},
        )
    return regimes


def _category_ladder(
    resolver: ThresholdResolver, day: date, category: str, salient: tuple[int, ...]
) -> tuple[int, ...]:
    """Досяжні на дату пороги категорії; нульова смуга-підлога порогом не є, тому в драбину не входить."""
    reachable = {
        band.amount_kop
        for amount in (0, *salient)
        if (band := resolver.resolve(day, category, amount)) is not None and band.amount_kop > 0
    }
    return tuple(sorted(reachable))


def _records(frame: pl.DataFrame, regimes: dict[date, _Regime], agreement: _Agreement) -> Iterator[TenderRecord]:
    """Перетворює рядки silver на доменні записи й дорогою звіряє власні предикати з колонками шару."""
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
