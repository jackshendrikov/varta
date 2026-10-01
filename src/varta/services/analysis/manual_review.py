import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import ManualReviewError, SchemaError

_MART_SOURCE: Final[str] = "gold/mart_tender.parquet"
_MART_COLUMNS: Final[tuple[str, ...]] = (
    "tender_id",
    "tender_code",
    "published_date",
    "procurement_method_type",
    "category",
    "cpv5",
    "region",
    "buyer_id",
    "buyer_name",
    "supplier_name",
    "supplier_name_masked",
    "tender_value",
    "award_value",
    "currency",
    "cause_title",
    "disclosure",
    "score_final",
    "indicators",
)
_BLIND_COLUMNS: Final[tuple[str, ...]] = (
    "review_id",
    "tender_id",
    "tender_code",
    "published_date",
    "procurement_method_type",
    "category",
    "cpv5",
    "region",
    "buyer_name",
    "supplier_name",
    "supplier_name_masked",
    "tender_value",
    "award_value",
    "currency",
    "cause_title",
    "disclosure",
)
_REVIEW_INPUT_COLUMNS: Final[tuple[str, ...]] = ("verdict", "reviewer", "reviewed_at", "note")
_KEY_COLUMNS: Final[tuple[str, ...]] = (
    "review_id",
    "tender_id",
    "group",
    "rank",
    "score_final",
    "buyer_id",
    "cpv5",
    "top_contributors",
)
_TOP_CONTRIBUTORS_N: Final[int] = 3

_CONTRIBUTIONS_KEY: Final[str] = "contributions"
_CONTRIBUTION_KEY: Final[str] = "contribution"
_GROUP_TOP: Final[str] = "top"
_GROUP_CONTROL: Final[str] = "control"

_COMPLETE_STRING_COLUMNS: Final[tuple[str, ...]] = (
    "tender_code",
    "procurement_method_type",
    "category",
    "cpv5",
    "region",
    "buyer_name",
    "supplier_name",
    "currency",
    "disclosure",
)
_COMPLETE_VALUE_COLUMNS: Final[tuple[str, ...]] = ("published_date", "tender_value", "award_value")

_REVIEW_SOURCE: Final[str] = "data/external/manual_review.csv"
_KEY_SOURCE: Final[str] = "reports/tables/manual_review_key.csv"
_REQUIRED_REVIEW_COLUMNS: Final[frozenset[str]] = frozenset({"review_id", "verdict"})
_REQUIRED_KEY_COLUMNS: Final[frozenset[str]] = frozenset(
    {"review_id", "tender_id", "group", "rank", "score_final", "buyer_id", "cpv5"}
)
_VERDICT_INSUFFICIENT: Final[str] = "insufficient_info"
_ALLOWED_VERDICTS: Final[frozenset[str]] = frozenset({"risk_confirmed", "risk_not_confirmed", _VERDICT_INSUFFICIENT})
_CONTEXT_COLUMNS: Final[tuple[str, ...]] = (
    "published_date",
    "procurement_method_type",
    "category",
    "cpv5",
    "region",
    "buyer_name",
    "supplier_name",
    "supplier_name_masked",
    "tender_value",
    "award_value",
    "currency",
    "cause_title",
    "disclosure",
)
_REENRICHMENT_COLUMNS: Final[tuple[str, ...]] = ("review_id", "tender_id", "field", "review_value", "mart_value")
_INSUFFICIENT_SHARE_LIMIT: Final[float] = 0.30
PRECISION_KS: Final[tuple[int, ...]] = (10, 25, 50)


@dataclass(slots=True, frozen=True)
class ManualReviewExport:
    """Зберігає сліпий датасет та ключ зіставлення для експертної верифікації."""

    blind_frame: pl.DataFrame
    key_frame: pl.DataFrame
    total_scored_rows: int
    eligible_rows: int


@dataclass(slots=True, frozen=True)
class ManualReviewReport:
    """Зберігає показники точності та метрики надійності результатів ручного рецензування."""

    key_hash: str
    n_top_total: int
    n_top_reviewed: int
    n_control_total: int
    n_control_reviewed: int
    precision_lower: float
    precision_upper: float
    top_insufficient_share: float
    base_rate_lower: float
    base_rate_upper: float
    control_insufficient_share: float
    lift_lower: float | None
    lift_upper: float | None
    reliable: bool
    control_reliable: bool
    insufficient_share_limit: float
    precision_at_k: dict[str, dict[str, float | int]]
    n_unique_score_final: int
    n_unique_buyer_id: int
    largest_buyer_share: float
    n_unique_series_proxy: int
    n_dedup_reviewed: int
    dedup_precision_lower: float
    dedup_precision_upper: float

    def as_metrics(self) -> dict[str, Any]:
        """Конвертує метрики рецензування у словниковий вигляд для серіалізації."""
        return {
            "key_hash": self.key_hash,
            "n_top_total": self.n_top_total,
            "n_top_reviewed": self.n_top_reviewed,
            "n_control_total": self.n_control_total,
            "n_control_reviewed": self.n_control_reviewed,
            "precision_lower": self.precision_lower,
            "precision_upper": self.precision_upper,
            "top_insufficient_share": self.top_insufficient_share,
            "base_rate_lower": self.base_rate_lower,
            "base_rate_upper": self.base_rate_upper,
            "control_insufficient_share": self.control_insufficient_share,
            "lift_lower": self.lift_lower,
            "lift_upper": self.lift_upper,
            "reliable": self.reliable,
            "control_reliable": self.control_reliable,
            "insufficient_share_limit": self.insufficient_share_limit,
            "precision_at_k": self.precision_at_k,
            "n_unique_score_final": self.n_unique_score_final,
            "n_unique_buyer_id": self.n_unique_buyer_id,
            "largest_buyer_share": self.largest_buyer_share,
            "n_unique_series_proxy": self.n_unique_series_proxy,
            "n_dedup_reviewed": self.n_dedup_reviewed,
            "dedup_precision_lower": self.dedup_precision_lower,
            "dedup_precision_upper": self.dedup_precision_upper,
        }


@dataclass(slots=True, frozen=True)
class ContextReenrichment:
    """Зберігає результати відновлення пропущених контекстних полів для неоднозначних вердиктів."""

    frame: pl.DataFrame
    n_insufficient: int
    n_rows_recovered: int


def _check_mart_schema(path: Path, columns: Sequence[str]) -> None:
    """Перевіряє наявність необхідних колонок у parquet-файлі вітрини закупівель."""
    if not path.exists():
        raise SchemaError(f"{_MART_SOURCE}: файл не знайдено - {path}")
    try:
        present = set(pl.scan_parquet(path).collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc

    missing = set(columns) - present
    if missing:
        raise SchemaError(f"{_MART_SOURCE}: бракує колонок {', '.join(sorted(missing))}")


def _explanation_contributions(indicators_json: str) -> dict[str, float]:
    """Витягує числові коефіцієнти внесків окремих ознак із JSON-рядка розкладки моделі."""
    try:
        parsed: object = json.loads(indicators_json)
    except json.JSONDecodeError as exc:
        raise ManualReviewError(f"{_MART_SOURCE}: колонка indicators не є JSON ({exc.msg})") from exc

    contributions = parsed.get(_CONTRIBUTIONS_KEY) if isinstance(parsed, dict) else None
    if not isinstance(contributions, dict):
        raise ManualReviewError(
            f"{_MART_SOURCE}: у розкладці indicators немає словника '{_CONTRIBUTIONS_KEY}' - "
            "вітрину побудовано іншим контрактом скорингу"
        )

    values: dict[str, float] = {}
    for name, item in contributions.items():
        value = item.get(_CONTRIBUTION_KEY) if isinstance(item, dict) else None
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise ManualReviewError(
                f"{_MART_SOURCE}: внесок ознаки '{name}' у розкладці indicators не є числом ({value!r})"
            )
        values[str(name)] = float(value)
    return values


def _top_contributors(indicators_json: str) -> str:
    """Формує форматований рядок із трьох найбільш значущих за модулем факторів ризику."""
    ranked = sorted(_explanation_contributions(indicators_json).items(), key=lambda item: abs(item[1]), reverse=True)
    return "; ".join(f"{name}={value:+.3f}" for name, value in ranked[:_TOP_CONTRIBUTORS_N])


def _extract_eligible_pool(mart_path: Path) -> tuple[pl.LazyFrame, int, int]:
    """Фільтрує процедури вітрини з повним набором контекстних атрибутів для формування вибірок."""
    _check_mart_schema(mart_path, _MART_COLUMNS)
    scored = pl.scan_parquet(mart_path).select(_MART_COLUMNS).filter(pl.col("score_final").is_not_null())
    total_scored_rows = int(scored.select(pl.len()).collect(engine="streaming").item())

    complete_strings = [
        pl.col(name).is_not_null() & (pl.col(name).cast(pl.String).str.strip_chars() != "")
        for name in _COMPLETE_STRING_COLUMNS
    ]
    eligible = scored.filter(
        *complete_strings,
        *(pl.col(name).is_not_null() for name in _COMPLETE_VALUE_COLUMNS),
        ~pl.col("supplier_name_masked").fill_null(True),
    )
    eligible_rows = int(eligible.select(pl.len()).collect(engine="streaming").item())
    return eligible, total_scored_rows, eligible_rows


def export_blind_review(mart_path: Path, top_n: int, control_n: int, seed: int) -> ManualReviewExport:
    """Генерує рандомізований сліпий датасет і захищений ключ для експертної верифікації моделі."""
    eligible, total_scored_rows, eligible_rows = _extract_eligible_pool(mart_path)
    if eligible_rows < top_n + control_n:
        raise ManualReviewError(
            f"{_MART_SOURCE}: в information-complete пулі лише {eligible_rows} рядків, "
            f"потрібно щонайменше {top_n + control_n}"
        )

    # Єдиний tie-break протоколу: score_final спадає, за рівності tender_id зростає.
    top = eligible.sort(["score_final", "tender_id"], descending=[True, False]).head(top_n).collect(engine="streaming")
    top = top.with_columns(pl.int_range(1, top.height + 1).alias("rank"), pl.lit(_GROUP_TOP).alias("group"))

    top_ids = frozenset(top.get_column("tender_id").to_list())
    control = (
        eligible.filter(~pl.col("tender_id").is_in(top_ids))
        .with_columns(pl.col("tender_id").hash(seed=seed).alias("_sample_order"))
        .sort(["_sample_order", "tender_id"])
        .head(control_n)
        .drop("_sample_order")
        .collect(engine="streaming")
    )
    control = control.with_columns(pl.lit(None, dtype=pl.Int64).alias("rank"), pl.lit(_GROUP_CONTROL).alias("group"))

    combined = pl.concat([top, control], how="vertical").sample(fraction=1.0, shuffle=True, seed=seed)
    contributors = [_top_contributors(val) for val in combined.get_column("indicators")]
    combined = combined.with_columns(
        pl.int_range(1, combined.height + 1).alias("review_id"),
        pl.Series("top_contributors", contributors, dtype=pl.String),
    )

    blind_frame = combined.select(_BLIND_COLUMNS).with_columns(
        *(pl.lit(None, dtype=pl.String).alias(name) for name in _REVIEW_INPUT_COLUMNS)
    )
    key_frame = combined.select(_KEY_COLUMNS)

    return ManualReviewExport(
        blind_frame=blind_frame, key_frame=key_frame, total_scored_rows=total_scored_rows, eligible_rows=eligible_rows
    )


def _read_review(path: Path) -> pl.DataFrame:
    """Зчитує заповнений рецензентами CSV-файл із перевіркою обов'язкових колонок."""
    if not path.exists():
        raise SchemaError(f"{_REVIEW_SOURCE}: файл не знайдено - {path}")
    try:
        frame = pl.read_csv(path, schema_overrides={"review_id": pl.Int64, "verdict": pl.String}, null_values=[""])
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc

    missing = _REQUIRED_REVIEW_COLUMNS - set(frame.columns)
    if missing:
        raise SchemaError(f"{_REVIEW_SOURCE}: бракує колонок {', '.join(sorted(missing))}")
    return frame.select("review_id", "verdict")


def _read_key(path: Path) -> pl.DataFrame:
    """Зчитує ключ зіставлення ідентифікаторів рецензування з цільовими атрибутами процедур."""
    if not path.exists():
        raise SchemaError(f"{_KEY_SOURCE}: файл не знайдено - спершу `varta analysis manual-review-export` - {path}")
    try:
        frame = pl.read_csv(
            path,
            schema_overrides={
                "review_id": pl.Int64,
                "tender_id": pl.String,
                "rank": pl.Int64,
                "score_final": pl.Float64,
                "buyer_id": pl.String,
                "cpv5": pl.String,
            },
        )
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc

    missing = _REQUIRED_KEY_COLUMNS - set(frame.columns)
    if missing:
        raise SchemaError(f"{_KEY_SOURCE}: бракує колонок {', '.join(sorted(missing))}")
    return frame


def _bounds(verdicts: Sequence[str]) -> tuple[float, float, float]:
    """Обчислює песимістичну та оптимістичну оцінки частки підтвердженого ризику і відсоток браку даних."""
    n = len(verdicts)
    if n == 0:
        return 0.0, 0.0, 0.0
    confirmed = sum(1 for v in verdicts if v == "risk_confirmed")
    insufficient = sum(1 for v in verdicts if v == _VERDICT_INSUFFICIENT)
    return confirmed / n, (confirmed + insufficient) / n, insufficient / n


def _key_hash(key: pl.DataFrame) -> str:
    """Розраховує криптографічний SHA-256 хеш канонічного зіставлення review_id та tender_id."""
    pairs = sorted(
        (int(row["review_id"]), str(row["tender_id"]))
        for row in key.select("review_id", "tender_id").iter_rows(named=True)
    )
    canonical = "\n".join(f"{review_id}\t{tender_id}" for review_id, tender_id in pairs)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _compute_precision_at_k(
    top_reviewed: Sequence[dict[str, Any]], ks: Sequence[int]
) -> dict[str, dict[str, float | int]]:
    """Обчислює граничні оцінки точності Precision@K для встановлених рівнів глибини топу."""
    precision_at_k: dict[str, dict[str, float | int]] = {}
    for k in ks:
        subset = [row for row in top_reviewed if row["rank"] is not None and row["rank"] <= k]
        if not subset:
            continue
        lower, upper, _ = _bounds([str(row["verdict"]) for row in subset])
        precision_at_k[str(k)] = {"n": len(subset), "lower": lower, "upper": upper}
    return precision_at_k


def _compute_dedup_precision(top_reviewed: Sequence[dict[str, Any]]) -> tuple[int, float, float]:
    """Оцінює точність після дедуплікації процедур за кластерами однакового замовника та CPV-коду."""
    dedup_best: dict[tuple[str, str], dict[str, Any]] = {}
    for row in sorted(top_reviewed, key=lambda item: item["rank"]):
        series_key = (str(row["buyer_id"]), str(row["cpv5"]))
        dedup_best.setdefault(series_key, row)

    dedup_verdicts = [str(row["verdict"]) for row in dedup_best.values()]
    dedup_lower, dedup_upper, _ = _bounds(dedup_verdicts)
    return len(dedup_verdicts), dedup_lower, dedup_upper


def compute_manual_review(review_path: Path, key_path: Path, ks: tuple[int, ...] = PRECISION_KS) -> ManualReviewReport:
    """Обчислює метрики точності моделі, базову частоту та відносний ліфт на основі експертних вердиктів."""
    review = _read_review(review_path)
    key = _read_key(key_path)
    rows = key.join(review, on="review_id", how="left").sort("review_id").to_dicts()

    invalid = {row["verdict"] for row in rows if row["verdict"] is not None} - _ALLOWED_VERDICTS
    if invalid:
        raise ManualReviewError(f"{_REVIEW_SOURCE}: неприпустимі значення verdict: {', '.join(sorted(invalid))}")

    top_rows = [row for row in rows if row["group"] == _GROUP_TOP]
    control_rows = [row for row in rows if row["group"] == _GROUP_CONTROL]
    top_reviewed = [row for row in top_rows if row["verdict"] is not None]
    control_reviewed = [row for row in control_rows if row["verdict"] is not None]

    if len(top_reviewed) < len(top_rows):
        raise ManualReviewError(
            f"{_REVIEW_SOURCE}: топ має бути переглянутий повністю - {len(top_reviewed)} з {len(top_rows)}"
        )
    if len(control_reviewed) < len(control_rows):
        raise ManualReviewError(
            f"{_REVIEW_SOURCE}: контрольна група має бути переглянута повністю - "
            f"{len(control_reviewed)} з {len(control_rows)}"
        )

    precision_lower, precision_upper, top_insufficient_share = _bounds([str(row["verdict"]) for row in top_reviewed])
    base_lower, base_upper, control_insufficient_share = _bounds([str(row["verdict"]) for row in control_reviewed])

    # Межі ліфта беруться навхрест: мінімальний чисельник над максимальним знаменником і навпаки.
    lift_lower = precision_lower / base_upper if base_upper > 0 else None
    lift_upper = precision_upper / base_lower if base_lower > 0 else None

    precision_at_k = _compute_precision_at_k(top_reviewed, ks)

    score_values = {row["score_final"] for row in top_rows}
    buyer_counts = Counter(row["buyer_id"] for row in top_rows)
    largest_buyer_share = max(buyer_counts.values()) / len(top_rows) if top_rows else 0.0
    series_groups = {(row["buyer_id"], row["cpv5"]) for row in top_rows}

    n_dedup, dedup_lower, dedup_upper = _compute_dedup_precision(top_reviewed)

    return ManualReviewReport(
        key_hash=_key_hash(key),
        n_top_total=len(top_rows),
        n_top_reviewed=len(top_reviewed),
        n_control_total=len(control_rows),
        n_control_reviewed=len(control_reviewed),
        precision_lower=precision_lower,
        precision_upper=precision_upper,
        top_insufficient_share=top_insufficient_share,
        base_rate_lower=base_lower,
        base_rate_upper=base_upper,
        control_insufficient_share=control_insufficient_share,
        lift_lower=lift_lower,
        lift_upper=lift_upper,
        reliable=top_insufficient_share <= _INSUFFICIENT_SHARE_LIMIT,
        control_reliable=control_insufficient_share <= _INSUFFICIENT_SHARE_LIMIT,
        insufficient_share_limit=_INSUFFICIENT_SHARE_LIMIT,
        precision_at_k=precision_at_k,
        n_unique_score_final=len(score_values),
        n_unique_buyer_id=len(buyer_counts),
        largest_buyer_share=largest_buyer_share,
        n_unique_series_proxy=len(series_groups),
        n_dedup_reviewed=n_dedup,
        dedup_precision_lower=dedup_lower,
        dedup_precision_upper=dedup_upper,
    )


def _read_review_context(path: Path) -> pl.DataFrame:
    """Зчитує сліпий датасет як текст для зіставлення наявності контекстних атрибутів."""
    if not path.exists():
        raise SchemaError(f"{_REVIEW_SOURCE}: файл не знайдено - {path}")
    try:
        frame = pl.read_csv(path, infer_schema=False, schema_overrides={"review_id": pl.Int64})
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc

    required = (*_REQUIRED_REVIEW_COLUMNS, *_CONTEXT_COLUMNS)
    missing = set(required) - set(frame.columns)
    if missing:
        raise SchemaError(f"{_REVIEW_SOURCE}: бракує колонок {', '.join(sorted(missing))}")
    return frame.select(required)


def _cell(value: object) -> str:
    """Приводить довільне значення поля до нормалізованого рядкового представлення."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def export_context_reenrichment(
    key_path: Path, mart_path: Path, review_path: Path, out_path: Path
) -> ContextReenrichment:
    """Вивантажує пропущені в рецензії атрибути з вітрини для процедур із невизначеним вердиктом."""
    _check_mart_schema(mart_path, ("tender_id", *_CONTEXT_COLUMNS))
    key = _read_key(key_path).select("review_id", "tender_id")
    review = _read_review_context(review_path).filter(pl.col("verdict") == _VERDICT_INSUFFICIENT)

    insufficient = review.join(key, on="review_id", how="inner").sort("review_id")
    tender_ids = insufficient.get_column("tender_id").to_list()

    mart = (
        pl.scan_parquet(mart_path)
        .select("tender_id", *_CONTEXT_COLUMNS)
        .filter(pl.col("tender_id").is_in(tender_ids))
        .collect()
    )
    mart_rows = {str(row["tender_id"]): row for row in mart.to_dicts()}

    records: list[dict[str, str | int]] = []
    recovered: set[int] = set()
    for row in insufficient.to_dicts():
        mart_row = mart_rows.get(str(row["tender_id"]))
        if mart_row is None:
            continue
        for column in _CONTEXT_COLUMNS:
            mart_value = _cell(mart_row[column])
            if _cell(row[column]) or not mart_value:
                continue
            records.append(
                {
                    "review_id": int(row["review_id"]),
                    "tender_id": str(row["tender_id"]),
                    "field": column,
                    "review_value": "",
                    "mart_value": mart_value,
                }
            )
            recovered.add(int(row["review_id"]))

    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        name: pl.Int64 if name == "review_id" else pl.String for name in _REENRICHMENT_COLUMNS
    }
    frame = pl.DataFrame(records, schema=schema).sort("review_id", "field")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(out_path)

    return ContextReenrichment(frame=frame, n_insufficient=insufficient.height, n_rows_recovered=len(recovered))
