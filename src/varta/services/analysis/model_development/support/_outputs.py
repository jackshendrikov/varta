import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import polars as pl

from varta.core.exceptions import ScoringError
from varta.services.analysis.model_development import _md_interval, _md_number, _md_signed

from ._config import SupportCandidateConfig
from ._report import SupportBlock, SupportDevelopmentReport, SupportReusedReport

__all__ = [
    "DEVELOPMENT_STEP",
    "REUSED_STEP",
    "RunInfo",
    "SupportOutputPaths",
    "ensure_development_allowed",
    "ensure_reused_not_evaluated",
    "require_selected_candidate",
    "support_output_paths",
    "write_development_outputs",
    "write_reused_outputs",
]

DEVELOPMENT_STEP: Final[str] = "develop_support"
REUSED_STEP: Final[str] = "develop_support_reused_evaluation"
_DEVELOPMENT_STEM: Final[str] = "support_candidates"
_REUSED_STEM: Final[str] = "support_reused_2025"
_PREDICTIONS_SUFFIX: Final[str] = "_predictions.parquet"
_EMPTY: Final[str] = "-"
_TABLE_COLUMNS: Final[tuple[str, ...]] = (
    "block",
    "candidate",
    "role",
    "n_features",
    "n_evaluation",
    "n_positive",
    "auc",
    "auc_ci_low",
    "auc_ci_high",
    "average_precision",
    "delta_auc",
    "delta_row_low",
    "delta_row_high",
    "delta_buyer_low",
    "delta_buyer_high",
    "auc_value_stratum",
    "jaccard_top100",
    "jaccard_top1000",
    "auc_competition_core",
    "auc_competition_extended",
)


@dataclass(slots=True, frozen=True)
class SupportOutputPaths:
    """Нові файли звіту; жоден не збігається з артефактами замороженого комплекту."""

    metrics: Path
    table_md: Path
    table_csv: Path
    table_tex: Path
    predictions: Path
    reused_metrics: Path
    reused_md: Path
    reused_csv: Path
    reused_tex: Path
    reused_predictions: Path

    def development(self) -> tuple[Path, ...]:
        """Файли прогону на dev-фолдах."""
        return (self.metrics, self.table_md, self.table_csv, self.table_tex, self.predictions)

    def reused(self) -> tuple[Path, ...]:
        """Файли одноразової оцінки на reused_2025."""
        return (self.reused_metrics, self.reused_md, self.reused_csv, self.reused_tex, self.reused_predictions)

    def all(self) -> tuple[Path, ...]:
        """Усі файли, які крок має право створити."""
        return (*self.development(), *self.reused())


def support_output_paths(reports_dir: Path) -> SupportOutputPaths:
    """Розкладає вихідні файли кроку в reports/metrics і reports/tables."""
    metrics_dir = reports_dir / "metrics"
    tables_dir = reports_dir / "tables"
    return SupportOutputPaths(
        metrics=metrics_dir / f"{_DEVELOPMENT_STEM}.json",
        table_md=tables_dir / f"{_DEVELOPMENT_STEM}.md",
        table_csv=tables_dir / f"{_DEVELOPMENT_STEM}.csv",
        table_tex=tables_dir / f"{_DEVELOPMENT_STEM}.tex",
        predictions=tables_dir / f"{_DEVELOPMENT_STEM}{_PREDICTIONS_SUFFIX}",
        reused_metrics=metrics_dir / f"{_REUSED_STEM}.json",
        reused_md=tables_dir / f"{_REUSED_STEM}.md",
        reused_csv=tables_dir / f"{_REUSED_STEM}.csv",
        reused_tex=tables_dir / f"{_REUSED_STEM}.tex",
        reused_predictions=tables_dir / f"{_REUSED_STEM}{_PREDICTIONS_SUFFIX}",
    )


_ALLOWED_NAMES: Final[frozenset[str]] = frozenset(path.name for path in support_output_paths(Path()).all())


@dataclass(slots=True, frozen=True)
class RunInfo:
    """Походження запуску кроку для обов'язкових полів метрик."""

    step: str
    git_sha: str
    git_dirty: bool
    params: Mapping[str, Any]
    duration_s: float
    generated_at: datetime


def _checked(paths: Iterable[Path]) -> None:
    """Пропускає лише зареєстровані імена: запис у заморожені артефакти неможливий навіть через підмінений шлях."""
    rejected = [str(path) for path in paths if path.name not in _ALLOWED_NAMES]
    if rejected:
        raise ScoringError(
            f"support outputs: запис поза зареєстрованими файлами кроку заборонено: {', '.join(rejected)}"
        )


def _write_text(path: Path, text: str) -> None:
    """Записує текстовий артефакт у UTF-8 з LF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:  # noqa: PTH123
        handle.write(text)


def _metrics_payload(run: RunInfo, body: Mapping[str, Any], *, input_rows: int, output_rows: int) -> dict[str, Any]:
    """Додає до змістовних показників обов'язкові поля походження."""
    return {
        "step": run.step,
        "git_sha": run.git_sha,
        "git_dirty": run.git_dirty,
        "params": dict(run.params),
        "input_rows": input_rows,
        "output_rows": output_rows,
        "duration_s": float(run.duration_s),
        "generated_at": run.generated_at.isoformat(),
        **body,
    }


def _interval(item: Mapping[str, float | int] | None, key: str) -> float | None:
    """Межа інтервалу або None."""
    return None if item is None else float(item[key])


def _table_rows(blocks: Sequence[SupportBlock]) -> list[dict[str, Any]]:
    """Рядок на кожну пару блок × кандидат."""
    rows: list[dict[str, Any]] = []
    for block in blocks:
        deltas = {delta.candidate: delta for delta in block.deltas}
        for name, result in block.candidates.items():
            delta = deltas.get(name)
            topk = {item.k: item.mean_jaccard for item in result.topk}
            competition = {item.target: item.auc for item in result.competition}
            rows.append(
                {
                    "block": block.block_id,
                    "candidate": name,
                    "role": result.role,
                    "n_features": len(result.feature_names),
                    "n_evaluation": result.metrics.n_labeled,
                    "n_positive": result.metrics.n_positive,
                    "auc": result.metrics.auc_roc,
                    "auc_ci_low": _interval(result.metrics.auc_roc_ci, "low"),
                    "auc_ci_high": _interval(result.metrics.auc_roc_ci, "high"),
                    "average_precision": result.metrics.average_precision,
                    "delta_auc": None if delta is None else delta.delta_auc,
                    "delta_row_low": None if delta is None else _interval(delta.delta_auc_ci, "low"),
                    "delta_row_high": None if delta is None else _interval(delta.delta_auc_ci, "high"),
                    "delta_buyer_low": None if delta is None else _interval(delta.delta_auc_ci_by_buyer, "low"),
                    "delta_buyer_high": None if delta is None else _interval(delta.delta_auc_ci_by_buyer, "high"),
                    "auc_value_stratum": result.stratum.value.auc,
                    "jaccard_top100": topk.get(100),
                    "jaccard_top1000": topk.get(1000),
                    "auc_competition_core": competition.get("competition_core"),
                    "auc_competition_extended": competition.get("competition_extended"),
                }
            )
    return rows


def _render_markdown(title: str, blocks: Sequence[SupportBlock], footer: Sequence[str]) -> str:
    """Таблиця для перегляду: AUC з ДІ, парна ΔAUC проти референса, стійкість топ-K, описова конкуренція."""
    lines = [
        f"# {title}",
        "",
        "| Блок | Кандидат | Ознак | n | AUC [95 % ДІ] | AP | ΔAUC проти референса | ДІ рядковий | ДІ за замовниками "
        "| AUC ≥ страти | Jaccard топ-100 | Jaccard топ-1000 | AUC core | AUC extended |",
        "|---|---|---:|---:|---|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for block in blocks:
        deltas = {delta.candidate: delta for delta in block.deltas}
        for name, result in block.candidates.items():
            delta = deltas.get(name)
            topk = {item.k: item.mean_jaccard for item in result.topk}
            competition = {item.target: item.auc for item in result.competition}
            metrics = result.metrics
            lines.append(
                f"| {block.block_id} | {name} | {len(result.feature_names)} | {metrics.n_labeled} | "
                f"{_md_number(metrics.auc_roc)} {_md_interval(metrics.auc_roc_ci)} | "
                f"{_md_number(metrics.average_precision)} | "
                f"{_EMPTY if delta is None else _md_signed(delta.delta_auc)} | "
                f"{_EMPTY if delta is None else _md_interval(delta.delta_auc_ci)} | "
                f"{_EMPTY if delta is None else _md_interval(delta.delta_auc_ci_by_buyer)} | "
                f"{_md_number(result.stratum.value.auc)} | {_md_number(topk.get(100))} | "
                f"{_md_number(topk.get(1000))} | {_md_number(competition.get('competition_core'))} | "
                f"{_md_number(competition.get('competition_extended'))} |"
            )
    return "\n".join([*lines, "", *footer, ""])


def _tex_cell(value: Any) -> str:
    """Комірка LaTeX: число з чотирма знаками, текст з екранованим підкресленням."""
    if value is None:
        return "--"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("_", r"\_")


def _render_tex(rows: Sequence[Mapping[str, Any]]) -> str:
    """Таблиця для вставки в текст: tabular без заголовка, заголовок задає текст роботи."""
    columns = _TABLE_COLUMNS
    header = " & ".join(_tex_cell(name) for name in columns)
    body = [" & ".join(_tex_cell(row[name]) for name in columns) + r" \\" for row in rows]
    return "\n".join(
        [
            rf"\begin{{tabular}}{{{'l' * 3}{'r' * (len(columns) - 3)}}}",
            r"\hline",
            header + r" \\",
            r"\hline",
            *body,
            r"\hline",
            r"\end{tabular}",
            "",
        ]
    )


def _render_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """Таблиця для перевірки: той самий набір рядків, що й у md/tex."""
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        name: (pl.String if name in {"block", "candidate", "role"} else pl.Float64) for name in _TABLE_COLUMNS
    }
    schema.update({"n_features": pl.Int64, "n_evaluation": pl.Int64, "n_positive": pl.Int64})
    return pl.DataFrame(list(rows), schema=schema).write_csv()


def _write_tables(
    blocks: Sequence[SupportBlock], md: Path, csv: Path, tex: Path, title: str, footer: Sequence[str]
) -> None:
    """Пише таблицю одразу в трьох форматах."""
    rows = _table_rows(blocks)
    _write_text(md, _render_markdown(title, blocks, footer))
    _write_text(csv, _render_csv(rows))
    _write_text(tex, _render_tex(rows))


def write_development_outputs(report: SupportDevelopmentReport, paths: SupportOutputPaths, *, run: RunInfo) -> None:
    """Записує метрики, таблиці й прогнози dev-прогону лише у зареєстровані нові файли."""
    targets = paths.development()
    _checked(targets)
    payload = _metrics_payload(
        run, report.as_metrics(), input_rows=report.n_labeled_rows, output_rows=report.predictions.height
    )
    _write_text(paths.metrics, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    selection = report.selection
    footer = [
        f"Вибір: {selection.status}; обрано: {selection.selected or _EMPTY}; допустимі: "
        f"{', '.join(selection.eligible) or _EMPTY}.",
        f"Правило: {selection.rule}.",
        "Конкуренція - описова чутливість; на цих мітках моделі не навчалися й не обиралися.",
    ]
    _write_tables(
        report.blocks, paths.table_md, paths.table_csv, paths.table_tex, "Кандидати області підтримки", footer
    )
    paths.predictions.parent.mkdir(parents=True, exist_ok=True)
    report.predictions.write_parquet(paths.predictions, compression="zstd")


def write_reused_outputs(report: SupportReusedReport, paths: SupportOutputPaths, *, run: RunInfo) -> None:
    """Записує одноразову reused-оцінку лише у зареєстровані нові файли."""
    _checked(paths.reused())
    payload = _metrics_payload(
        run, report.as_metrics(), input_rows=report.n_labeled_rows, output_rows=report.predictions.height
    )
    _write_text(paths.reused_metrics, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    footer = [
        f"Обраний кандидат: {report.selected}; когорта reused_2025 уже використовувалася, оцінка не є confirmatory."
    ]
    _write_tables(report.blocks, paths.reused_md, paths.reused_csv, paths.reused_tex, "Повторна когорта 2025", footer)
    paths.reused_predictions.parent.mkdir(parents=True, exist_ok=True)
    report.predictions.write_parquet(paths.reused_predictions, compression="zstd")


def ensure_development_allowed(paths: SupportOutputPaths) -> None:
    """Забороняє повторний вибір після того, як обраного кандидата вже оцінено на reused_2025."""
    if paths.reused_metrics.exists():
        raise ScoringError(
            f"support: reused_2025 уже оцінено ({paths.reused_metrics}); повторний вибір після цього був би підгонкою"
        )


def ensure_reused_not_evaluated(paths: SupportOutputPaths) -> None:
    """Дозволяє оцінку на reused_2025 лише один раз."""
    if paths.reused_metrics.exists():
        raise ScoringError(f"support: reused_2025 уже оцінено один раз ({paths.reused_metrics}); повтор заборонено")


def file_sha256(path: Path) -> str:
    """Обчислює SHA-256 вмісту файлу."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require_selected_candidate(metrics_path: Path, config: SupportCandidateConfig) -> str:
    """Повертає кандидата, обраного в записаному dev-звіті під тією самою зареєстрованою конфігурацією."""
    if not metrics_path.exists():
        raise ScoringError(f"support: dev-звіт не знайдено ({metrics_path}); спочатку виконайте прогін на dev-фолдах")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    fingerprint = payload.get("config", {}).get("fingerprint")
    if fingerprint != config.fingerprint:
        raise ScoringError(
            f"support: відбиток конфігурації звіту {fingerprint} не збігається з поточним {config.fingerprint}"
        )
    selection = payload.get("selection", {})
    status = selection.get("status")
    if status != "selected":
        raise ScoringError(f"support: dev-звіт не обрав кандидата (статус {status}); reused_2025 не оцінюється")
    selected = str(selection.get("selected"))
    return config.candidate(selected).name
