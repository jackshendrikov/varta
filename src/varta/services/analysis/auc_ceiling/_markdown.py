import json
from datetime import datetime
from typing import Final

from ._audit_history import AucCeilingReport
from ._constants import (
    _LEARNING_CURVE_NOTE,
    _MIN_SLICE_CLASS_ROWS,
    _MIN_SLICE_ROWS,
    _SLICE_INSUFFICIENT,
    _SLICE_PUBLISHED,
    _VIOLATION_TYPE_NOTE,
)
from ._errors import ErrorSlice, TargetSlice
from ._sample_limited import LearningCurvePoint

__all__ = ["render_auc_ceiling_metrics_json", "render_auc_learning_curve_markdown", "render_model_errors_markdown"]

_EMPTY_CELL: Final[str] = "-"
_CURVE_HEADER: Final[str] = (
    "| Частка train | Рядків | Позитивних | Негативних | Замовників | Фітів | AUC-ROC (медіана) "
    "| 10-й перцентиль | 90-й перцентиль | AP (медіана) |"
)
_CURVE_DIVIDER: Final[str] = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
_ERROR_HEADER: Final[str] = "| Вимір | Значення | Рядків | Позитивних | Негативних | Частка позитивних | AUC-ROC | AP |"
_ERROR_DIVIDER: Final[str] = "|---|---|---:|---:|---:|---:|---:|---:|"
_TARGET_HEADER: Final[str] = "| Target | Рядків | Позитивних | Частка позитивних | AUC-ROC | AP |"
_TARGET_DIVIDER: Final[str] = "|---|---:|---:|---:|---:|---:|"


def _md_number(value: float | None) -> str:
    """Форматує числове значення метрики з фіксованою точністю до чотирьох знаків."""
    return _EMPTY_CELL if value is None else f"{value:.4f}"


def _md_signed(value: float | None) -> str:
    """Форматує числове значення зі знаком з точністю до чотирьох знаків."""
    return _EMPTY_CELL if value is None else f"{value:+.4f}"


def _render_curve_row(point: LearningCurvePoint) -> str:
    """Формує рядок таблиці метрик для однієї точки кривої навчання."""
    return (
        f"| {point.fraction:.0%} "
        f"| {point.train_rows} "
        f"| {point.train_positive} "
        f"| {point.train_negative} "
        f"| {point.train_buyers} "
        f"| {point.n_scored}/{point.n_fits} "
        f"| {_md_number(point.auc_median)} "
        f"| {_md_number(point.auc_p10)} "
        f"| {_md_number(point.auc_p90)} "
        f"| {_md_number(point.average_precision_median)} |"
    )


def _render_error_slice_row(item: ErrorSlice) -> str:
    """Формує рядок таблиці розкладу помилок для окремого зрізу спостережень."""
    pos_rate = item.n_positive / item.n if item.n else 0.0
    auc_str = _md_number(item.auc_roc) if item.status == _SLICE_PUBLISHED else _SLICE_INSUFFICIENT
    ap_str = _md_number(item.average_precision) if item.status == _SLICE_PUBLISHED else _SLICE_INSUFFICIENT
    return (
        f"| {item.dimension} "
        f"| `{item.value}` "
        f"| {item.n} "
        f"| {item.n_positive} "
        f"| {item.n_negative} "
        f"| {pos_rate:.4f} "
        f"| {auc_str} "
        f"| {ap_str} |"
    )


def _render_target_slice_row(item: TargetSlice) -> str:
    """Формує рядок таблиці чутливості до цільової мітки для окремого таргету."""
    pos_rate = item.n_positive / item.n if item.n else 0.0
    auc_str = _md_number(item.auc_roc) if item.status == _SLICE_PUBLISHED else _SLICE_INSUFFICIENT
    ap_str = _md_number(item.average_precision) if item.status == _SLICE_PUBLISHED else _SLICE_INSUFFICIENT
    return f"| `{item.target}` | {item.n} | {item.n_positive} | {pos_rate:.4f} | {auc_str} | {ap_str} |"


def render_auc_learning_curve_markdown(report: AucCeilingReport) -> str:
    """Генерує Markdown-звіт кривої навчання замороженої моделі без операцій введення-виведення."""
    verdict = report.sample_limited
    fractions_str = ", ".join(f"{val:.0%}" for val in report.learning_curve_fractions)
    seeds_str = ", ".join(str(val) for val in report.learning_curve_seeds)

    lines: list[str] = [
        "# Крива навчання замороженого адитивного кандидата",
        "",
        f"- Кандидат: `{report.reference_candidate}` ({len(report.context_feature_names)} ознак контексту), "
        f"набір `{report.feature_set_version}`",
        f"- Реєстр: версія `{report.registry_version}`, відбиток `{report.registry_fingerprint}`",
        f"- Частки навчальної вибірки: {fractions_str}; seed підвибірки: {seeds_str} "
        f"(повна вибірка рахується один раз, seed {report.random_state})",
        f"- {_LEARNING_CURVE_NOTE}",
    ]

    for block in report.block_ids:
        lines.extend(["", f"## Блок `{block}`", "", _CURVE_HEADER, _CURVE_DIVIDER])
        lines.extend(_render_curve_row(point) for point in report.learning_curve if point.block_id == block)

    gains_str = "; ".join(f"{b}: {_md_signed(v)}" for b, v in verdict.gain_by_block.items())
    drops_str = "; ".join(f"{b}: {_md_signed(v)}" for b, v in verdict.worst_drop_by_block.items())

    lines.extend(
        [
            "",
            "## Правило обмеженості обсягом",
            "",
            f"- Правило: {verdict.rule}",
            f"- Приріст 50 % -> 100 %: {gains_str}",
            f"- Найбільше падіння медіани на щаблях: {drops_str}",
            f"- Рішення: **sample_limited = {'так' if verdict.sample_limited else 'ні'}**",
            f"- {verdict.note}",
        ]
    )
    return "\n".join(lines) + "\n"


def render_model_errors_markdown(report: AucCeilingReport) -> str:
    """Генерує Markdown-звіт декомпозиції помилок та чутливості до цільової розмітки."""
    blocks_str = ", ".join(f"`{block}`" for block in report.block_ids)
    lines: list[str] = [
        "# Розклад помилок замороженого кандидата",
        "",
        f"- Бали: незмінні OOF-прогнози `{report.reference_candidate}` на блоках {blocks_str}; модель не перенавчалась",
        f"- Рядків у розкладі: {report.n_error_rows}",
        f"- Ворота публікації зрізу: n >= {_MIN_SLICE_ROWS} і щонайменше {_MIN_SLICE_CLASS_ROWS} рядків "
        "кожного класу; решта лишається в таблиці як відсутність підтримки",
        f"- {_VIOLATION_TYPE_NOTE}",
        "",
        "## Зрізи",
        "",
        _ERROR_HEADER,
        _ERROR_DIVIDER,
    ]
    lines.extend(_render_error_slice_row(item) for item in report.error_slices)
    lines.extend(["", "## Чутливість до визначення target", "", _TARGET_HEADER, _TARGET_DIVIDER])
    lines.extend(_render_target_slice_row(item) for item in report.target_sensitivity)

    phase = report.audit_history
    deltas_str = (
        "; ".join(f"{b}: {_md_signed(v)}" for b, v in phase.delta_auc_by_block.items())
        if phase.delta_auc_by_block
        else _EMPTY_CELL
    )
    lines.extend(
        [
            "",
            "## Фаза B: історія моніторингу замовника",
            "",
            f"- Стан збору: `{phase.status}` - {phase.reason}",
            f"- Правило: {phase.rule}",
            f"- ΔAUC за фолдами: {deltas_str}",
            f"- Рішення: **{phase.decision or 'не ухвалено'}**",
        ]
    )
    return "\n".join(lines) + "\n"


def render_auc_ceiling_metrics_json(report: AucCeilingReport, *, generated_at: datetime) -> str:
    """Серіалізує розраховані діагностичні метрики прогону у валідний рядок формату JSON."""
    payload = {"generated_at": generated_at.isoformat(), **report.as_metrics()}
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
