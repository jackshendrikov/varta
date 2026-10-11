import hashlib
from dataclasses import dataclass
from typing import Any, Final

import polars as pl

from varta.core.exceptions import ManualReviewError
from varta.services.analysis.indicator_watchlist_validation import proportion

# Контекст, без якого рецензент не може оцінити процедуру; повнота перевіряється до відбору обох груп.
_REQUIRED_CONTEXT: Final = (
    "tender_code",
    "published_date",
    "procurement_method_type",
    "category",
    "cpv5",
    "region",
    "tender_value",
    "award_value",
    "currency",
    "disclosure",
)
_BLIND_COLUMNS: Final = (
    "review_id",
    "tender_id",
    "tender_code",
    "source_url",
    "published_date",
    "regime_date",
    "procurement_method_type",
    "category",
    "cpv2",
    "cpv5",
    "region",
    "tender_value",
    "award_value",
    "currency",
    "disclosure",
    "cause_title",
)
_SELECTION_COLUMNS: Final = ("tender_id", "buyer_id", "regime_date", "cpv2", "cause_title", "level", "fired_count")
_REVIEW_INPUT: Final = ("verdict", "reviewer", "reviewed_at", "note")
_VERDICTS: Final = frozenset(("risk_confirmed", "risk_not_confirmed", "insufficient_info"))
_INSUFFICIENT_SHARE_LIMIT: Final = 0.30
_GROUPS: Final = ("I-1", "control")
_SOURCE_URL: Final = "https://prozorro.gov.ua/uk/tender/"


@dataclass(slots=True, frozen=True)
class WatchlistReviewExport:
    """Містить сліпий набір перевірки, окремий ключ і розмір пулів, не додаючи відсутніх процедур."""

    blind_frame: pl.DataFrame
    key_frame: pl.DataFrame
    requested_per_group: int
    complete: bool
    pool_rows: int
    i1_rows: int
    i1_eligible_rows: int


def _stable_draw(seed: int, salt: str) -> pl.Expr:
    """Дає порядок, що не залежить від версії бібліотеки: лише від seed і tender_id."""
    return pl.col("tender_id").map_elements(
        lambda value: hashlib.sha256(f"{seed}:{salt}:{value}".encode()).hexdigest(), return_dtype=pl.String
    )


def _complete_context() -> pl.Expr:
    """Вимагає всі обов'язкові поля контексту непорожніми."""
    return pl.all_horizontal(
        *(
            pl.col(name).is_not_null() & (pl.col(name).cast(pl.String).str.strip_chars() != "")
            for name in _REQUIRED_CONTEXT
        )
    )


def export_watchlist_review(
    candidates: pl.LazyFrame, *, seed: int, per_buyer: int, per_group: int = 30
) -> WatchlistReviewExport:
    """Відбирає верх рівня I-1 у типовому порядку черги та випадковий контроль з одного інформативного пулу."""
    if per_group < 1 or per_buyer < 1:
        raise ManualReviewError("watchlist review: обсяг групи й ліміт замовника мають бути додатними")
    missing = sorted({*_REQUIRED_CONTEXT, *_SELECTION_COLUMNS} - set(candidates.collect_schema().names()))
    if missing:
        raise ManualReviewError(f"watchlist review: бракує колонок контексту {', '.join(missing)}")
    frame = candidates.select(*dict.fromkeys((*_SELECTION_COLUMNS, *_REQUIRED_CONTEXT)))
    # Порядок і ліміт замовника ті самі, що в типовому списку черги, тож перевіряється саме видимий верх.
    ordered = (
        frame.filter(pl.col("level") == 1)
        .sort(["fired_count", "regime_date", "tender_id"], descending=[True, True, False])
        .with_columns(
            pl.when(pl.col("buyer_id").is_not_null())
            .then(pl.int_range(1, pl.len() + 1).over("buyer_id"))
            .alias("_buyer_rank")
        )
        .filter(pl.col("_buyer_rank").is_null() | (pl.col("_buyer_rank") <= per_buyer))
        .drop("_buyer_rank")
        .collect(engine="streaming")
    )
    eligible = ordered.filter(_complete_context())
    top = eligible.head(per_group)
    pool = frame.filter(_complete_context())
    controls = (
        pool.filter(~pl.col("tender_id").is_in(top["tender_id"].to_list()))
        .with_columns(_stable_draw(seed, "control").alias("_draw"))
        .sort(["_draw", "tender_id"])
        .head(per_group)
        .drop("_draw")
        .collect(engine="streaming")
    )
    combined = (
        pl.concat(
            [
                top.with_columns(pl.lit("I-1").alias("group"), pl.int_range(1, top.height + 1).alias("rank")),
                controls.with_columns(pl.lit("control").alias("group"), pl.lit(None, dtype=pl.Int64).alias("rank")),
            ],
            how="vertical",
        )
        .with_columns(_stable_draw(seed, "shuffle").alias("_shuffle"))
        .sort(["_shuffle", "tender_id"])
        .with_columns(
            pl.int_range(1, pl.len() + 1).alias("review_id"),
            (pl.lit(_SOURCE_URL) + pl.col("tender_code")).alias("source_url"),
        )
    )
    blind = combined.select(_BLIND_COLUMNS).with_columns(
        *(pl.lit(None, dtype=pl.String).alias(name) for name in _REVIEW_INPUT)
    )
    key = combined.select("review_id", "tender_id", "group", "rank", "buyer_id")
    counts = candidates.select(
        _complete_context().sum().alias("pool"), (pl.col("level") == 1).sum().alias("i1")
    ).collect(engine="streaming")
    return WatchlistReviewExport(
        blind_frame=blind,
        key_frame=key,
        requested_per_group=per_group,
        complete=top.height == per_group and controls.height == per_group,
        pool_rows=int(counts["pool"].item()),
        i1_rows=int(counts["i1"].item()),
        i1_eligible_rows=eligible.height,
    )


def review_key_hash(key: pl.DataFrame) -> str:
    """Хешує повне зіставлення груп та процедур, щоб зміна ключа не змінила результати непомітно."""
    canonical = key.sort("review_id").write_csv()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def review_metrics(review: pl.DataFrame, key: pl.DataFrame) -> dict[str, Any]:
    """Рахує сценарні межі підтвердженого ризику лише після повної розмітки, не прирівнюючи брак даних до відмови."""
    if not {"review_id", "tender_id", "verdict"} <= set(review.columns):
        raise ManualReviewError("watchlist review: бракує review_id, tender_id або verdict")
    if review["review_id"].null_count() or review["review_id"].n_unique() != review.height:
        raise ManualReviewError("watchlist review: дубльовані або порожні review_id")
    if key["review_id"].n_unique() != key.height or key["tender_id"].n_unique() != key.height:
        raise ManualReviewError("watchlist review: ключ містить дублікати")
    joined = key.join(
        review.select("review_id", pl.col("tender_id").cast(pl.String).alias("_reviewed_tender"), "verdict"),
        on="review_id",
        how="full",
        coalesce=True,
    )
    if joined["group"].null_count() or joined["_reviewed_tender"].null_count():
        raise ManualReviewError("watchlist review: набори review_id у розмітці й ключі не збігаються")
    if joined.filter(pl.col("_reviewed_tender") != pl.col("tender_id").cast(pl.String)).height:
        raise ManualReviewError("watchlist review: tender_id у розмітці не відповідає ключу")
    verdict = pl.col("verdict").cast(pl.String).str.strip_chars()
    joined = joined.with_columns(pl.when(verdict != "").then(verdict).alias("verdict"))
    reviewed = joined["verdict"].drop_nulls().len()
    # Групи відкриваються лише після повної розмітки, інакше часткові частки розкривають ключ.
    if reviewed != key.height:
        raise ManualReviewError(f"watchlist review: розмічено {reviewed} з {key.height}; ключ відкривається після всіх")
    if joined.filter(~pl.col("verdict").is_in(_VERDICTS)).height:
        raise ManualReviewError("watchlist review: невідомий вердикт")
    result: dict[str, Any] = {
        "key_sha256": review_key_hash(key),
        "status": "reviewed",
        "bounds": "сценарні межі: нижня - insufficient_info як відмова, верхня - як підтвердження",
        "insufficient_share_limit": _INSUFFICIENT_SHARE_LIMIT,
    }
    for group in _GROUPS:
        rows = joined.filter(pl.col("group") == group)
        confirmed = rows.filter(pl.col("verdict") == "risk_confirmed").height
        insufficient = rows.filter(pl.col("verdict") == "insufficient_info").height
        result[group] = {
            "reviewed": rows.height,
            "risk_lower": proportion(confirmed, rows.height),
            "risk_upper": proportion(confirmed + insufficient, rows.height),
            "insufficient": proportion(insufficient, rows.height),
            "reliable": rows.height > 0 and insufficient / rows.height <= _INSUFFICIENT_SHARE_LIMIT,
        }
    top, control = (result[group] for group in _GROUPS)
    # Межі ліфта навхрест: мінімальний чисельник над максимальним знаменником і навпаки.
    result["lift_lower"] = _ratio(top["risk_lower"]["point"], control["risk_upper"]["point"])
    result["lift_upper"] = _ratio(top["risk_upper"]["point"], control["risk_lower"]["point"])
    result["reliable"] = bool(top["reliable"] and control["reliable"])
    return result


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    """Ділить сценарні межі; нульовий або невідомий знаменник лишає ліфт невизначеним."""
    if numerator is None or not denominator:
        return None
    return numerator / denominator
