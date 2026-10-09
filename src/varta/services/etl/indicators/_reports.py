from dataclasses import dataclass
from typing import Any

from varta.domain.features import DEFAULT_FEATURE_SET_VERSION


@dataclass(slots=True, frozen=True)
class IndicatorsReport:
    """Зберігає зведені метрики генерації ознак, параметри масштабування та ресурси прогону."""

    total_rows: int
    train_window_rows: int
    null_share: dict[str, float]
    concentration_left_censored_share: float
    contract_date_signed_out_of_span_rows: int
    contract_date_signed_out_of_span_share: float
    # Виключення через агрегацію кількох лотів замість одиничного.
    threshold_multi_lot_excluded_rows: int
    threshold_multi_lot_excluded_share: float
    scaler: dict[str, dict[str, float | int]]
    scaler_n_fit_rows: int
    post_scaling_train_medians: dict[str, float | None]
    features_outside_internal_space: list[str]
    dating_shift: dict[str, Any]
    dating_sensitivity: "DatingSensitivityReport"
    out_path: str
    scaler_path: str
    registry_path: str
    duration_s: float
    peak_memory_bytes: int
    feature_set_version: str = DEFAULT_FEATURE_SET_VERSION.value
    vocabulary_path: str | None = None

    def as_metrics(self) -> dict[str, Any]:
        """Формує словник метрик для збереження звіту в JSON."""
        return {
            "total_rows": self.total_rows,
            "train_window_rows": self.train_window_rows,
            "null_share": self.null_share,
            "concentration_left_censored_share": self.concentration_left_censored_share,
            "contract_date_signed_out_of_span_rows": self.contract_date_signed_out_of_span_rows,
            "contract_date_signed_out_of_span_share": self.contract_date_signed_out_of_span_share,
            "threshold_multi_lot_excluded_rows": self.threshold_multi_lot_excluded_rows,
            "threshold_multi_lot_excluded_share": self.threshold_multi_lot_excluded_share,
            "scaler": {
                "n_fit_rows": self.scaler_n_fit_rows,
                "features": self.scaler,
                "post_scaling_train_medians": self.post_scaling_train_medians,
            },
            "features_outside_supervised_internal_space": self.features_outside_internal_space,
            "dating_shift": self.dating_shift,
            "out_path": self.out_path,
            "scaler_path": self.scaler_path,
            "registry_path": self.registry_path,
            "duration_s": self.duration_s,
            "peak_memory_bytes": self.peak_memory_bytes,
            "peak_memory_mb": self.peak_memory_bytes / 1024 / 1024,
            "feature_set_version": self.feature_set_version,
            "vocabulary_path": self.vocabulary_path,
        }


@dataclass(slots=True, frozen=True)
class DatingSensitivityReport:
    """Зберігає результати порівняльного аналізу чутливості показників концентрації до датування."""

    window_days: int
    focal_rows: int
    focal_by_regime_year: dict[str, int]
    comparable_by_regime_year: dict[str, dict[str, int]]
    left_censoring: dict[str, int | float | None]
    missingness: dict[str, Any]
    future_pairs: dict[str, int | float | str | None]
    comparisons: dict[str, dict[str, Any]]
    top_k: dict[str, dict[str, dict[str, int | float | None]]]
    scope: str
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        """Формує словник показників чутливості для серіалізації."""
        return {
            "window_days": self.window_days,
            "focal_rows": self.focal_rows,
            "focal_by_regime_year": self.focal_by_regime_year,
            "comparable_by_regime_year": self.comparable_by_regime_year,
            "left_censoring": self.left_censoring,
            "missingness": self.missingness,
            "future_pairs": self.future_pairs,
            "comparisons": self.comparisons,
            "top_k": self.top_k,
            "scope": self.scope,
            "interpretation": self.interpretation,
        }


def render_dating_sensitivity_markdown(report: DatingSensitivityReport) -> str:
    """Генерує Markdown-звіт із порівняльними таблицями узгодженості та стабільності топу."""
    lines: list[str] = [
        "# Діагностика датування HHI",
        "",
        f"Вікно портфеля: {report.window_days} днів. Рядків фокуса: {report.focal_rows}.",
        "",
        f"Область узагальнення: {report.scope}.",
        "",
        report.interpretation,
        "",
        "### Рядки фокуса за роком regime_date",
        "",
        "| Рік | Рядків фокуса | Спільних для axis_effect | Спільних для current_pair |",
        "|---|---|---|---|",
    ]

    for year, count in report.focal_by_regime_year.items():
        axis_eff = report.comparable_by_regime_year["axis_effect"][year]
        curr_pair = report.comparable_by_regime_year["current_pair"][year]
        lines.append(f"| {year} | {count} | {axis_eff} | {curr_pair} |")

    lines.extend(
        [
            "",
            "## Порівняння датувань",
            "",
            "| Порівняння | Ліва вісь | Права вісь | n ліва | n права | n пар | Pearson | Spearman |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )

    for name, block in report.comparisons.items():
        left_axis = block["left"]
        right_axis = block["right"]
        n_left = block["n_left"]
        n_right = block["n_right"]
        n_pairs = block["n"]
        pearson_val = _dating_cell(block["pearson"])
        spearman_val = _dating_cell(block["spearman"])
        lines.append(
            f"| {name} | {left_axis} | {right_axis} | {n_left} | {n_right} | "
            f"{n_pairs} | {pearson_val} | {spearman_val} |"
        )

    lines.extend(
        [
            "",
            "## Знаменники",
            "",
            "| Показник | Значення |",
            "|---|---|",
            f"| Активні UAH-award | {report.missingness['active_uah_awards']} |",
            f"| З них із датою договору | {report.missingness['with_contract_date_signed']} |",
            f"| Частка без дати договору | {_dating_cell(report.missingness['missing_share'])} |",
            f"| Фокус ліво-цензурований за віссю режиму | {_dating_cell(report.left_censoring['regime_axis_share'])} |",
            "| Фокус ліво-цензурований за віссю підпису | "
            f"{_dating_cell(report.left_censoring['signed_axis_share'])} |",
            f"| Пари портфеля з відомою датою підпису | {report.future_pairs['pairs_known']} |",
            f"| З них підписані після дати фокуса | {report.future_pairs['pairs_future']} |",
            f"| Частка таких пар | {_dating_cell(report.future_pairs['share'])} |",
            "",
            "### Частка без дати договору за роком regime_date",
            "",
            "| Рік | Активні UAH-award | З датою договору | Частка без дати |",
            "|---|---|---|---|",
        ]
    )

    for year, cell in report.missingness["by_regime_year"].items():
        missing_share = _dating_cell(cell["missing_share"])
        lines.append(f"| {year} | {cell['awards']} | {cell['with_contract_date_signed']} | {missing_share} |")

    lines.extend(
        [
            "",
            "## Стійкість top-k до зміни осі",
            "",
            "| Набір | Частка | k | n | Перетин | Jaccard |",
            "|---|---|---|---|---|---|",
        ]
    )

    for pair_name, blocks in report.top_k.items():
        for label, cell in blocks.items():
            jaccard_val = _dating_cell(cell["jaccard"])
            lines.append(
                f"| {pair_name} | {label} | {cell['k']} | {cell['n']} | {cell['intersection']} | {jaccard_val} |"
            )

    lines.extend(
        [
            "",
            "Це top-k самих значень HHI на спільній підтримці, із розв'язанням рівних значень за tender_id. "
            "Вплив концентрації на підсумковий модельний рейтинг цією діагностикою не оцінюється.",
            "",
        ]
    )

    return "\n".join(lines)


def _dating_cell(value: float | int | str | None) -> str:
    """Форматує значення комірки для виводу в таблицю Markdown."""
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    return f"{value:.6f}"
