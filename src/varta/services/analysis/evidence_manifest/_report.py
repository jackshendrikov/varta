from typing import Final

from varta.services.analysis.evidence_manifest._evaluation import EntryResult, ManifestReport
from varta.services.analysis.evidence_manifest._facts import _display_hash

_EMPTY_CELL: Final[str] = "—"
_TABLE_HEADER: Final[str] = (
    "| id | розділ | артефакт | популяція | вікно | label policy | модель | input hash | команда | статус |"
)
_TABLE_DIVIDER: Final[str] = "|---|---|---|---|---|---|---|---|---|---|"


def _render_entry_row(result: EntryResult) -> str:
    """Формує рядок Markdown-таблиці для окремого запису карти доказів."""
    entry = result.entry
    artifact_cell = "<br>".join(entry.artifact)
    input_hash = _display_hash(result.artifacts) or _EMPTY_CELL
    return (
        f"| {entry.id} | {entry.chapter} | {artifact_cell} | {entry.population} | {entry.window} | "
        f"{entry.label_policy} | {entry.model} | `{input_hash}` | `{entry.command}` | {result.status} |"
    )


def _render_attrition_section(attrition: dict[str, object]) -> list[str]:
    previous = attrition.get("previous")
    final = attrition.get("final")

    if not isinstance(previous, dict) or not isinstance(final, dict):
        missing_text = "немає попереднього прогону" if previous is None else "немає фінального прогону"
        return [f"Порівняння недоступне: {missing_text}", str(attrition.get("note", ""))]

    eval_delta = attrition.get("eval_rows_delta")
    intersect_delta = attrition.get("labeled_intersection_delta")
    summary = (
        f"eval rows {previous.get('n_evaluation_rows')} -> {final.get('n_evaluation_rows')} "
        f"(Δ {eval_delta}); labeled intersection "
        f"{previous.get('n_labeled_intersection')} -> {final.get('n_labeled_intersection')} "
        f"(Δ {intersect_delta})"
    )
    return [summary, str(attrition.get("note", ""))]


def render_markdown(report: ManifestReport) -> str:
    """Генерує Markdown-звіт маніфесту карти доказів."""
    dirty_suffix = " (dirty)" if report.git_dirty else ""
    source_prefix = report.source_sha256[:12] if report.source_sha256 else _EMPTY_CELL
    verdict = "accepted" if report.accepted else "НЕ ПРИЙНЯТО"

    lines: list[str] = [
        "# Карта доказів дисертації",
        "",
        f"Згенеровано: {report.generated_at} · git {report.git_sha or _EMPTY_CELL}{dirty_suffix} · "
        f"source_sha256 {source_prefix}",
        f"Вердикт: {verdict}",
        "",
        _TABLE_HEADER,
        _TABLE_DIVIDER,
    ]
    lines.extend(_render_entry_row(result) for result in report.entries)

    lines.extend(["", "## Атриція когорти reused_2025", ""])
    lines.extend(_render_attrition_section(report.attrition))

    if report.offenders:
        results_by_id = {result.entry.id: result for result in report.entries}
        lines.extend(["", "## Порушники", ""])
        for entry_id in report.offenders:
            if (entry_result := results_by_id.get(entry_id)) is not None:
                lines.extend(f"- {entry_id}: {reason}" for reason in entry_result.reasons)

    lines.extend(["", "## Виконані перевірки", ""])
    lines.extend(f"- {check}" for check in report.checks)

    return "\n".join(lines) + "\n"
