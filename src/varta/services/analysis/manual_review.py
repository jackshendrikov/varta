import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import ManualReviewError, SchemaError

_MART_SOURCE: Final = "gold/mart_tender.parquet"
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
_TOP_CONTRIBUTORS_N: Final = 3
# Ключі контракту розкладки (domain/scoring/explanation.py). Внески лежать у вкладеному словнику,
# а не на верхньому рівні: там же стоять base_value і raw_score, які ознаками не є.
_CONTRIBUTIONS_KEY: Final = "contributions"
_CONTRIBUTION_KEY: Final = "contribution"
_GROUP_TOP: Final = "top"
_GROUP_CONTROL: Final = "control"

_REVIEW_SOURCE: Final = "data/external/manual_review.csv"
_KEY_SOURCE: Final = "reports/tables/manual_review_key.csv"
_REQUIRED_REVIEW_COLUMNS: Final[tuple[str, ...]] = ("review_id", "verdict")
_REQUIRED_KEY_COLUMNS: Final[tuple[str, ...]] = (
    "review_id",
    "tender_id",
    "group",
    "rank",
    "score_final",
    "buyer_id",
    "cpv5",
)
_ALLOWED_VERDICTS: Final[frozenset[str]] = frozenset({"risk_confirmed", "risk_not_confirmed", "insufficient_info"})
_MIN_TOP_REVIEWED: Final = 60
# Пороговий рівень зареєстровано в протоколі (reports/tables/manual_review_protocol.md)
# ДО перегляду - інакше вибір порогу заднім числом підганяється під отримане число.
_INSUFFICIENT_SHARE_LIMIT: Final = 0.30
PRECISION_KS: Final[tuple[int, ...]] = (10, 25, 50)


@dataclass(slots=True, frozen=True)
class ManualReviewExport:
    """Сліпий файл для рецензента (без балу й рангу) і ключ зіставлення для подальшого підрахунку."""

    blind_frame: pl.DataFrame
    key_frame: pl.DataFrame
    total_scored_rows: int


def export_blind_review(mart_path: Path, top_n: int, control_n: int, seed: int) -> ManualReviewExport:
    """Топ-N за score_final + control_n випадкових процедур сегмента A з решти, перемішані наосліп.

    Рецензент не бачить, який рядок топ, а який контроль - інакше оцінка підлаштовується під те,
    що модель уже назвала ризиковим. score_final/rank/indicators лишаються лише в ключі
    (manual_review_key.csv), який рецензент не відкриває до завершення перегляду.
    """
    _check_export_schema(mart_path)
    scored = pl.scan_parquet(mart_path).select(_MART_COLUMNS).filter(pl.col("score_final").is_not_null())
    total_scored_rows = int(scored.select(pl.len()).collect().item())

    # Єдиний tie-break протоколу: бал спадає, за рівних балів tender_id зростає. Сортування
    # лише за балом лишало склад топу на волю порядку читання parquet, а від нього залежить сама
    # вибірка на ручну перевірку.
    top = scored.sort(["score_final", "tender_id"], descending=[True, False]).head(top_n).collect()
    top = top.with_columns(pl.int_range(1, top.height + 1).alias("rank"), pl.lit(_GROUP_TOP).alias("group"))

    top_ids = frozenset(top.get_column("tender_id").to_list())
    control_pool = scored.filter(~pl.col("tender_id").is_in(top_ids)).collect()
    if control_pool.height < control_n:
        raise ManualReviewError(
            f"{_MART_SOURCE}: у решті сукупності лише {control_pool.height} рядків, "
            f"потрібно {control_n} для контрольної групи"
        )
    control = control_pool.sample(n=control_n, seed=seed)
    control = control.with_columns(pl.lit(None, dtype=pl.Int64).alias("rank"), pl.lit(_GROUP_CONTROL).alias("group"))

    combined = pl.concat([top, control], how="vertical").sample(fraction=1.0, shuffle=True, seed=seed)
    # Розкладка читається поза Polars: у python-UDF типізований виняток загорнувся б у ComputeError,
    # і зламаний контракт indicators виглядав би збоєм обчислення колонки. Рядків тут сотні.
    contributors = [_top_contributors(value) for value in combined.get_column("indicators")]
    combined = combined.with_columns(
        pl.int_range(1, combined.height + 1).alias("review_id"),
        pl.Series("top_contributors", contributors, dtype=pl.String),
    )

    blind_frame = combined.select(_BLIND_COLUMNS).with_columns(
        *(pl.lit(None, dtype=pl.String).alias(name) for name in _REVIEW_INPUT_COLUMNS)
    )
    key_frame = combined.select(_KEY_COLUMNS)
    return ManualReviewExport(blind_frame=blind_frame, key_frame=key_frame, total_scored_rows=total_scored_rows)


def _top_contributors(indicators_json: str) -> str:
    """Три ознаки з найбільшим внеском за модулем - контекст у ключі, чому бал високий."""
    ranked = sorted(_explanation_contributions(indicators_json).items(), key=lambda item: abs(item[1]), reverse=True)
    return "; ".join(f"{name}={value:+.3f}" for name, value in ranked[:_TOP_CONTRIBUTORS_N])


def _explanation_contributions(indicators_json: str) -> dict[str, float]:
    """Внески за ознаками з колонки indicators вітрини; форма поза контрактом розкладки зупиняє вивантаження.

    Мовчазне повернення порожнього рядка на нечитаній розкладці дало б рецензентові ключ без жодного
    контексту й приховало б, що вітрину побудовано іншою версією скорингу.
    """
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


def _check_export_schema(path: Path) -> None:
    """Перевіряє наявність потрібних колонок mart_tender перед читанням."""
    if not path.exists():
        raise SchemaError(f"{_MART_SOURCE}: файл не знайдено - {path}")
    try:
        present = set(pl.scan_parquet(path).collect_schema().names())
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc
    missing = [name for name in _MART_COLUMNS if name not in present]
    if missing:
        raise SchemaError(f"{_MART_SOURCE}: бракує колонок {', '.join(missing)}")


@dataclass(slots=True, frozen=True)
class ManualReviewReport:
    """Точність топу проти базової частки контролю, з межами трактування insufficient_info."""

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
        """Метрики кроку без службових полів: їх дописує CLI."""
        return {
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


def _read_review(path: Path) -> pl.DataFrame:
    """Читає заповнений сліпий CSV: лише review_id і verdict потрібні для підрахунку."""
    if not path.exists():
        raise SchemaError(f"{_REVIEW_SOURCE}: файл не знайдено - {path}")
    try:
        frame = pl.read_csv(path, schema_overrides={"review_id": pl.Int64, "verdict": pl.String}, null_values=[""])
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc
    missing = [name for name in _REQUIRED_REVIEW_COLUMNS if name not in frame.columns]
    if missing:
        raise SchemaError(f"{_REVIEW_SOURCE}: бракує колонок {', '.join(missing)}")
    return frame.select("review_id", "verdict")


def _read_key(path: Path) -> pl.DataFrame:
    """Читає ключ зіставлення review_id -> (група, ранг, бал, серія)."""
    if not path.exists():
        raise SchemaError(f"{_KEY_SOURCE}: файл не знайдено - спершу `varta analysis manual-review-export` - {path}")
    try:
        frame = pl.read_csv(
            path,
            schema_overrides={
                "review_id": pl.Int64,
                "rank": pl.Int64,
                "score_final": pl.Float64,
                # ЄДРПОУ може починатися з нуля (CLAUDE.md §4) - без явного типу CSV-інференс
                # прочитав би buyer_id як Int64 і мовчки згубив провідний нуль
                "buyer_id": pl.String,
                "cpv5": pl.String,
            },
        )
    except pl.exceptions.PolarsError as exc:
        raise SchemaError(f"{path.name}: не вдалося прочитати ({str(exc).strip().splitlines()[0]})") from exc
    missing = [name for name in _REQUIRED_KEY_COLUMNS if name not in frame.columns]
    if missing:
        raise SchemaError(f"{_KEY_SOURCE}: бракує колонок {', '.join(missing)}")
    return frame


def _bounds(verdicts: Sequence[str]) -> tuple[float, float, float]:
    """Нижня межа (insufficient_info=негатив), верхня межа (=позитив) і частка insufficient_info."""
    n = len(verdicts)
    confirmed = sum(1 for v in verdicts if v == "risk_confirmed")
    insufficient = sum(1 for v in verdicts if v == "insufficient_info")
    return confirmed / n, (confirmed + insufficient) / n, insufficient / n


def compute_manual_review(review_path: Path, key_path: Path, ks: tuple[int, ...] = PRECISION_KS) -> ManualReviewReport:
    """Рахує точність топу, базову частку контролю та ліфт за заповненим сліпим CSV.

    Контроль має бути переглянутий повністю (дешевий, 20 рядків - без нього базової частки
    немає взагалі). Топ - щонайменше _MIN_TOP_REVIEWED: рецензент не бачить рангу під час
    перегляду (файл перемішаний наосліп), тому вимога суцільності "з рангу 1" тут безглузда -
    perемішування саме й гарантує, що будь-яка переглянута підмножина топу непередбачена
    щодо рангу.
    """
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

    if len(top_reviewed) < _MIN_TOP_REVIEWED:
        raise ManualReviewError(
            f"{_REVIEW_SOURCE}: у топі заповнено {len(top_reviewed)} рядків, потрібно щонайменше {_MIN_TOP_REVIEWED}"
        )
    if len(control_reviewed) < len(control_rows):
        raise ManualReviewError(
            f"{_REVIEW_SOURCE}: контрольна група має бути переглянута повністю - "
            f"{len(control_reviewed)} з {len(control_rows)}"
        )

    precision_lower, precision_upper, top_insufficient_share = _bounds([row["verdict"] for row in top_reviewed])
    base_lower, base_upper, control_insufficient_share = _bounds([row["verdict"] for row in control_reviewed])
    lift_lower = precision_lower / base_lower if base_lower > 0 else None
    lift_upper = precision_upper / base_upper if base_upper > 0 else None

    precision_at_k: dict[str, dict[str, float | int]] = {}
    for k in ks:
        subset = [row for row in top_reviewed if row["rank"] is not None and row["rank"] <= k]
        if not subset:
            continue
        lower, upper, _ = _bounds([row["verdict"] for row in subset])
        precision_at_k[str(k)] = {"n": len(subset), "lower": lower, "upper": upper}

    # Концентрація рахується на всій топ-N (не лише переглянутій частині) - це властивість
    # самого рейтингу, не результату перегляду.
    score_values = {row["score_final"] for row in top_rows}
    buyer_counts = Counter(row["buyer_id"] for row in top_rows)
    largest_buyer_share = max(buyer_counts.values()) / len(top_rows)
    # Наближення поняття "серія": (buyer_id, cpv5) у топі - не той самий series_id, що в
    # індикаторі дроблення (IND), бо mart_tender його не несе. Явний проксі, не факт.
    series_groups = {(row["buyer_id"], row["cpv5"]) for row in top_rows}

    dedup_best: dict[tuple[str, str], dict[str, Any]] = {}
    for row in sorted(top_reviewed, key=lambda item: item["rank"]):
        series_key = (row["buyer_id"], row["cpv5"])
        dedup_best.setdefault(series_key, row)
    dedup_verdicts = [row["verdict"] for row in dedup_best.values()]
    dedup_lower, dedup_upper, _ = _bounds(dedup_verdicts)

    return ManualReviewReport(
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
        insufficient_share_limit=_INSUFFICIENT_SHARE_LIMIT,
        precision_at_k=precision_at_k,
        n_unique_score_final=len(score_values),
        n_unique_buyer_id=len(buyer_counts),
        largest_buyer_share=largest_buyer_share,
        n_unique_series_proxy=len(series_groups),
        n_dedup_reviewed=len(dedup_verdicts),
        dedup_precision_lower=dedup_lower,
        dedup_precision_upper=dedup_upper,
    )
