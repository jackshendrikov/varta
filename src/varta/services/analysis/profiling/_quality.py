from dataclasses import dataclass
from typing import Any, Final

import polars as pl

from varta.services.analysis.profiling._common import _UAH, _require_columns
from varta.services.analysis.verification import render_markdown

_MONEY_COLUMNS: Final[tuple[str, ...]] = (
    "tender_value",
    "award_value",
    "award_value_total",
    "award_value_max",
    "award_value_min",
    "award_value_mean",
    "award_value_std",
)
QUALITY_COLUMNS: Final[tuple[str, ...]] = ("tender_id", "currency", "number_of_awards", *_MONEY_COLUMNS)


@dataclass(slots=True, frozen=True)
class ColumnNulls:
    """Зберігає кількість та частку пропущених значень у колонці."""

    column: str
    n_null: int
    null_share: float


@dataclass(slots=True, frozen=True)
class AnomalyCount:
    """Зберігає кількісні показники виявленої семантичної аномалії."""

    code: str
    description: str
    n: int
    n_considered: int
    share: float


@dataclass(slots=True, frozen=True)
class QualityReport:
    """Зберігає результати профілювання якості даних аналітичного шару."""

    layer: str
    n_rows: int
    columns: tuple[ColumnNulls, ...]
    duplicate_tender_id: int
    anomalies: tuple[AnomalyCount, ...]

    def as_metrics(self) -> dict[str, Any]:
        """Серіалізує показники якості шару у словник метрик."""
        return {
            "layer": self.layer,
            "n_rows": self.n_rows,
            "duplicate_tender_id": self.duplicate_tender_id,
            "columns": {col.column: {"n_null": col.n_null, "null_share": col.null_share} for col in self.columns},
            "anomalies": [
                {
                    "code": item.code,
                    "description": item.description,
                    "n": item.n,
                    "n_considered": item.n_considered,
                    "share": item.share,
                }
                for item in self.anomalies
            ],
        }


def profile_quality(frame: pl.DataFrame, layer: str) -> QualityReport:
    """Профілює якість шару щодо пропусків, дублікатів ідентифікаторів та аномалій."""
    _require_columns(frame, QUALITY_COLUMNS, "quality")
    n_rows = frame.height
    nulls = frame.null_count()
    columns = tuple(
        ColumnNulls(
            column=name,
            n_null=int(nulls.get_column(name)[0]),
            null_share=int(nulls.get_column(name)[0]) / n_rows if n_rows else 0.0,
        )
        for name in frame.columns
    )
    duplicate = n_rows - int(frame.get_column("tender_id").n_unique())
    return QualityReport(
        layer=layer, n_rows=n_rows, columns=columns, duplicate_tender_id=duplicate, anomalies=_anomalies(frame, n_rows)
    )


def _anomalies(frame: pl.DataFrame, n_rows: int) -> tuple[AnomalyCount, ...]:
    """Виявляє семантичні аномалії значень та обчислює їхні частки."""
    frame_cols = set(frame.columns)
    money = [name for name in _MONEY_COLUMNS if name in frame_cols]
    negative = pl.any_horizontal([(pl.col(name) < 0).fill_null(value=False) for name in money])

    # Порівняння сум між етапами коректне лише за єдиної валюти UAH
    comparable = (
        pl.col("award_value").is_not_null() & pl.col("tender_value").is_not_null() & (pl.col("currency") == _UAH)
    )
    award_gt_tender = comparable & (pl.col("award_value") > pl.col("tender_value"))
    awarded = pl.col("award_value").is_not_null() & (pl.col("award_value") > 0)
    no_award_count = awarded & (pl.col("number_of_awards").is_null() | (pl.col("number_of_awards") == 0))

    agg = frame.select(
        negative.sum().alias("neg"),
        award_gt_tender.sum().alias("gt"),
        comparable.sum().alias("gt_den"),
        no_award_count.sum().alias("zero"),
        awarded.sum().alias("zero_den"),
    ).row(0, named=True)

    return (
        _anomaly("negative_money_value", "від'ємне значення в грошовій колонці", int(agg["neg"]), n_rows),
        _anomaly(
            "award_value_gt_tender_value",
            "сума договору перевищує очікувану вартість (обидва не порожні, UAH)",
            int(agg["gt"]),
            int(agg["gt_den"]),
        ),
        _anomaly(
            "awarded_without_award_count",
            "додатна сума договору за нульової або відсутньої кількості договорів",
            int(agg["zero"]),
            int(agg["zero_den"]),
        ),
    )


def _anomaly(code: str, description: str, n: int, n_considered: int) -> AnomalyCount:
    """Формує екземпляр AnomalyCount із розрахунком частки від бази порівняння."""
    return AnomalyCount(
        code=code,
        description=description,
        n=n,
        n_considered=n_considered,
        share=n / n_considered if n_considered else 0.0,
    )


def render_quality_markdown(report: QualityReport) -> str:
    """Рендерить звіт якості даних у формат Markdown."""
    summary = pl.DataFrame(
        {
            "показник": ["шар", "рядків", "дублікатів tender_id"],
            "значення": [report.layer, str(report.n_rows), str(report.duplicate_tender_id)],
        }
    )
    nulls = pl.DataFrame(
        {
            "колонка": [col.column for col in report.columns],
            "пропусків": [col.n_null for col in report.columns],
            "частка": [f"{col.null_share:.4%}" for col in report.columns],
        }
    )
    anomalies = pl.DataFrame(
        {
            "аномалія": [item.code for item in report.anomalies],
            "опис": [item.description for item in report.anomalies],
            "рядків": [item.n for item in report.anomalies],
            "зі знаменника": [item.n_considered for item in report.anomalies],
            "частка": [f"{item.share:.4%}" for item in report.anomalies],
        }
    )
    blocks = (("## Обсяг шару", summary), ("## Пропуски по колонках", nulls), ("## Семантичні аномалії", anomalies))
    return "\n\n".join(f"{title}\n\n{render_markdown(table)}" for title, table in blocks) + "\n"
