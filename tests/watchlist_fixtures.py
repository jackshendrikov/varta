import json
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path

import polars as pl

from varta.services.etl.accepted_snapshot import file_sha256

_ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS_CSV = _ROOT / "data" / "external" / "thresholds.csv"
BASE_DATASET_ID = "ab" * 32
FEATURE_KEYS = (
    "series_sum_crosses_threshold",
    "in_salient_band_1pct",
    "buyer_hhi_window",
    "top_supplier_share_window",
    "buyer_history_support_365d",
    "pair_prior_count_365d",
    "pair_window_censored_365d",
)


def tid(number: int) -> str:
    """Повертає 32-символьний ідентифікатор синтетичної процедури."""
    return f"{number:032x}"


@dataclass(slots=True)
class Tender:
    """Описує один синтетичний рядок fact_tender разом зі значеннями ознак."""

    number: int
    day: date = date(2024, 3, 1)
    buyer: str | None = "11111111"
    value: Decimal | None = Decimal("99500.00")
    segment: str = "A"
    disclosure: str = "mandatory"
    currency: str = "UAH"
    category: str | None = "goods"
    threshold: Decimal | None = Decimal("50000.00")
    score: float | None = None
    reason: str | None = "outside_model_support"
    has_features: bool = True
    features: dict[str, float | None] = field(default_factory=dict)


@dataclass(slots=True)
class Series:
    """Описує серію з якорем на дату та її складом."""

    series_id: str
    as_of: date
    members: list[int]
    total: Decimal = Decimal("120000.00")
    threshold: Decimal | None = Decimal("100000.00")


def write_base(directory: Path, tenders: list[Tender], series: list[Series]) -> Path:
    """Записує мінімальний базовий набір із чотирма файлами та manifest у форматі продуктового набору."""
    directory.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "tender_id": [tid(t.number) for t in tenders],
            "buyer_id": [t.buyer for t in tenders],
            "regime_date": [t.day for t in tenders],
            "region": ["Київ"] * len(tenders),
            "cpv2": ["09"] * len(tenders),
            "segment": [t.segment for t in tenders],
            "disclosure": [t.disclosure for t in tenders],
            "currency": [t.currency for t in tenders],
            "category": [t.category for t in tenders],
            "threshold_applied": [t.threshold for t in tenders],
            "tender_value": [t.value for t in tenders],
            "score_final": [t.score for t in tenders],
            "score_unavailable_reason": [t.reason for t in tenders],
        },
        schema={
            "tender_id": pl.String,
            "buyer_id": pl.String,
            "regime_date": pl.Date,
            "region": pl.String,
            "cpv2": pl.String,
            "segment": pl.String,
            "disclosure": pl.String,
            "currency": pl.String,
            "category": pl.String,
            "threshold_applied": pl.Decimal(18, 2),
            "tender_value": pl.Decimal(18, 2),
            "score_final": pl.Float64,
            "score_unavailable_reason": pl.String,
        },
    ).write_parquet(directory / "fact_tender.parquet")
    holders = [t for t in tenders if t.has_features]
    pl.DataFrame(
        {
            "tender_id": [tid(t.number) for t in holders],
            "features": [
                json.dumps({"indicator_values": {key: t.features.get(key) for key in FEATURE_KEYS}}) for t in holders
            ],
        },
        schema={"tender_id": pl.String, "features": pl.String},
    ).write_parquet(directory / "tender_features.parquet")
    pl.DataFrame(
        {
            "series_id": [s.series_id for s in series],
            "as_of": [s.as_of for s in series],
            "n_members": [len(s.members) for s in series],
            "total_value": [s.total for s in series],
            "threshold_value": [s.threshold for s in series],
        },
        schema={
            "series_id": pl.String,
            "as_of": pl.Date,
            "n_members": pl.Int64,
            "total_value": pl.Decimal(18, 2),
            "threshold_value": pl.Decimal(18, 2),
        },
    ).write_parquet(directory / "tender_series.parquet")
    pl.DataFrame(
        {
            "series_id": [s.series_id for s in series for _ in s.members],
            "tender_id": [tid(n) for s in series for n in s.members],
        },
        schema={"series_id": pl.String, "tender_id": pl.String},
    ).write_parquet(directory / "series_members.parquet")
    names = ("fact_tender", "tender_features", "tender_series", "series_members")
    files = {
        name: {
            "sha256": file_sha256(directory / f"{name}.parquet"),
            "rows": pl.scan_parquet(directory / f"{name}.parquet").select(pl.len()).collect().item(),
        }
        for name in names
    }
    (directory / "manifest.json").write_text(
        json.dumps({"dataset_id": BASE_DATASET_ID, "files": files}), encoding="utf-8"
    )
    return directory
