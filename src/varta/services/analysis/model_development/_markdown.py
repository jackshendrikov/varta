import json
from collections.abc import Mapping
from typing import Final

from ._constants import _PRACTICAL_DELTA_NOTE
from ._models import DevelopmentBlock, DevelopmentReport
from ._scope import ScopeSelection

__all__ = ["render_model_ablation_markdown", "render_model_development_trials_json"]

_EMPTY_CELL: Final[str] = "-"
_BLOCK_KIND_LABELS: Final[Mapping[str, str]] = {
    "chronological_fold": "хронологічний фолд",
    "buyer_disjoint": "розбиття за замовниками",
}

_CANDIDATE_HEADER: Final[str] = (
    "| Кандидат | Сімейство | Ознак | Мічених | Частка позитивних | AUC-ROC "
    "| 95 % ДІ (рядки) | 95 % ДІ (замовники) | AP | P@k | Ліфт@k |"
)
_CANDIDATE_DIVIDER: Final[str] = "|---|---|---:|---:|---:|---:|---|---|---:|---|---|"
_DELTA_HEADER: Final[str] = (
    "| Кандидат | Опорний | ΔAUC | 95 % ДІ різниці (рядки) "
    "| 95 % ДІ різниці (замовники) | ΔAP | Δліфт@k | Робочий поріг |"
)
_DELTA_DIVIDER: Final[str] = "|---|---|---:|---|---|---:|---|---|"
_IMPORTANCE_HEADER: Final[str] = "| Група | Ознак | AUC базовий | AUC після перестановки | Падіння AUC |"
_IMPORTANCE_DIVIDER: Final[str] = "|---|---:|---:|---:|---:|"
_SCOPE_HEADER: Final[str] = "| Крок | Претендент | Поточний щабель | ΔAUC за фолдами | Рішення |"
_SCOPE_DIVIDER: Final[str] = "|---:|---|---|---|---|"


def _md_number(value: float | None) -> str:  # TODO: дублювання
    """Форматує числове значення метрики до 4 знаків або повертає прочерк."""
    return _EMPTY_CELL if value is None else f"{value:.4f}"


def _md_signed(value: float | None) -> str:
    """Форматує різницю метрик із явним знаком або повертає прочерк."""
    return _EMPTY_CELL if value is None else f"{value:+.4f}"


def _md_interval(interval: Mapping[str, float | int] | None) -> str:  # TODO: дублювання
    """Форматує довірчий інтервал із кількістю підвибірок та кластерів."""
    if interval is None:
        return _EMPTY_CELL
    text = f"[{float(interval['low']):.4f}; {float(interval['high']):.4f}] n={int(interval['n_bootstrap'])}"
    clusters = interval.get("n_clusters")
    return text if clusters is None else f"{text}, кластерів {int(clusters)}"


def _md_at_k(values: Mapping[str, float], *, signed: bool = False) -> str:  # TODO: дублювання
    """Форматує словник метрик top-k в один рядок із сортуванням за числовим k."""
    if not values:
        return _EMPTY_CELL
    pattern = "{0}: {1:+.4f}" if signed else "{0}: {1:.4f}"
    return "; ".join(pattern.format(k, values[k]) for k in sorted(values, key=int))


def _render_candidate_rows(block: DevelopmentBlock) -> list[str]:
    """Генерує рядки таблиці метрик для кандидатів блоку."""
    lines: list[str] = []
    for name, result in block.candidates.items():
        metrics = result.metrics
        row = (
            f"| `{name}` | {result.family.value} | {len(result.feature_names)} | {metrics.n_labeled} "
            f"| {metrics.positive_rate:.4f} | {_md_number(metrics.auc_roc)} | {_md_interval(metrics.auc_roc_ci)} "
            f"| {_md_interval(result.buyer_cluster_auc_ci)} | {_md_number(metrics.average_precision)} "
            f"| {_md_at_k(metrics.precision_at_k)} | {_md_at_k(metrics.lift_at_k)} |"
        )
        lines.append(row)
    return lines


def _render_delta_rows(block: DevelopmentBlock) -> list[str]:
    """Генерує рядки таблиці парних різниць відносно опорної моделі."""
    lines = ["", "### Парні різниці", "", _DELTA_HEADER, _DELTA_DIVIDER]
    for delta in block.paired_deltas:
        verdict = "перевищено" if delta.exceeds_practical_threshold else "не перевищено"
        row = (
            f"| `{delta.candidate}` | `{delta.reference}` | {_md_signed(delta.delta_auc)} "
            f"| {_md_interval(delta.delta_auc_ci)} | {_md_interval(delta.delta_auc_ci_by_buyer)} "
            f"| {_md_signed(delta.delta_average_precision)} | {_md_at_k(delta.delta_lift_at_k, signed=True)} "
            f"| {verdict if delta.delta_auc is not None else _EMPTY_CELL} |"
        )
        lines.append(row)
    return lines


def _render_importance_rows(block: DevelopmentBlock) -> list[str]:
    """Генерує рядки таблиці важливості груп ознак першого кандидата."""
    if not block.group_importance:
        return []

    candidate = block.group_importance[0].candidate
    lines = ["", f"### Перестановочна важливість груп (`{candidate}`)", "", _IMPORTANCE_HEADER, _IMPORTANCE_DIVIDER]
    for item in block.group_importance:
        lines.append(
            f"| `{item.group}` | {item.n_features} | {_md_number(item.auc_base)} "
            f"| {_md_number(item.auc_permuted_mean)} | {_md_signed(item.delta_auc_mean)} |"
        )
    return lines


def _render_block(block: DevelopmentBlock) -> list[str]:
    """Формує звіт блоку валідації включно з кандидатами, дельтами та важливістю."""
    cutoff = _EMPTY_CELL if block.train_label_cutoff is None else block.train_label_cutoff.isoformat()
    lines = [
        "",
        f"## Блок `{block.block_id}` ({_BLOCK_KIND_LABELS[block.block_kind]})",
        "",
        f"- Навчання: {block.n_train_labeled} мічених рядків ({block.n_train_positive} позитивних), "
        f"замовників {block.n_train_buyers}; остання дата {block.train_max_date.isoformat()}",
        f"- Оцінювання: {block.n_evaluation_labeled} мічених рядків, замовників {block.n_evaluation_buyers}; "
        f"спільний перетин {block.n_labeled_intersection}; перша дата {block.evaluation_min_date.isoformat()}",
        f"- Межа доступності навчальних міток: {cutoff}",
        "",
        _CANDIDATE_HEADER,
        _CANDIDATE_DIVIDER,
    ]
    lines.extend(_render_candidate_rows(block))
    lines.extend(_render_delta_rows(block))
    lines.extend(_render_importance_rows(block))
    return lines


def _render_scope_selection(selection: ScopeSelection) -> list[str]:
    """Формує секцію вибору набору ознак із кроками та результатами переходу."""
    ladder_str = " -> ".join(f"`{name}`" for name in selection.ladder)
    lines = [
        "",
        "## Вибір feature scope",
        "",
        f"- Драбина: {ladder_str}",
        f"- Правило: {selection.rule}",
        f"- Обраний набір: `{selection.selected}`",
        "",
        _SCOPE_HEADER,
        _SCOPE_DIVIDER,
    ]
    for number, step in enumerate(selection.steps, start=1):
        by_block = "; ".join(f"{block}: {_md_signed(value)}" for block, value in step.delta_auc_by_block.items())
        verdict = "прийнято" if step.accepted else "відхилено"
        lines.append(f"| {number} | `{step.candidate}` | `{step.incumbent}` | {by_block or _EMPTY_CELL} | {verdict} |")
    return lines


def render_model_ablation_markdown(report: DevelopmentReport) -> str:
    """Генерує Markdown-звіт таблиці абляції моделей та їхньої стійкості."""
    excluded_str = ", ".join(f"`{name}`" for name in report.excluded_cohorts) or _EMPTY_CELL
    lines = [
        "# Порівняння кандидатів на development-вікні",
        "",
        "Реєстр кандидатів, опорна модель і робочий поріг користі зафіксовані до прогону.",
        "",
        f"- Набір ознак: `{report.feature_set_version}` ({len(report.feature_names)} ознак), "
        f"відбиток `{report.feature_fingerprint[:16]}`",
        f"- Реєстр кандидатів: версія `{report.registry_version}`, відбиток `{report.registry_fingerprint}`",
        f"- Сітка підбору: `{report.tuning_grid_version}`, бюджет {report.tuning_n_iter} конфігурацій, "
        f"seed {report.random_state}",
        f"- Опорний кандидат порівнянь: `{report.reference_candidate}`",
        f"- Мітки вікна оцінювання: `{report.evaluation_label_basis}`",
        f"- Робочий поріг практичної користі: ΔAUC = {report.practical_delta_auc:.3f}. {_PRACTICAL_DELTA_NOTE}",
        f"- Когорти поза порівнянням: {excluded_str} "
        "- на них не робиться жоден вибір, і в цьому звіті вони не оцінюються",
        "",
        "## Маніфест фолдів",
        "",
        "| Фолд | Навчання | Оцінювання | Статус когорти |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| `{fold.fold_id}` | {fold.train_start.isoformat()} - {fold.train_end.isoformat()} "
        f"| {fold.eval_start.isoformat()} - {fold.eval_end.isoformat()} | `{fold.cohort_status}` |"
        for fold in report.manifest
    )

    for block in report.blocks:
        lines.extend(_render_block(block))

    lines.extend(["", "## Кандидати без метрик", "", "| Кандидат | Сімейство | Причина |", "|---|---|---|"])
    if report.skipped:
        lines.extend(
            f"| `{item.name}` | {item.family.value} | не оцінювалось: {item.reason} |" for item in report.skipped
        )
    else:
        lines.append(f"| {_EMPTY_CELL} | {_EMPTY_CELL} | усі кандидати реєстру оцінені |")

    lines.extend(
        [
            "",
            "## Стійкість між фолдами",
            "",
            "| Кандидат | AUC за фолдами | Розмах | За замовниками |",
            "|---|---|---:|---:|",
        ]
    )
    for name, record in report.stability.items():
        by_block = record["auc_roc_by_block"]
        values = "; ".join(f"{block}: {_md_number(by_block[block])}" for block in by_block)
        lines.append(
            f"| `{name}` | {values} | {_md_number(record['auc_roc_spread'])} "
            f"| {_md_number(record['auc_roc_buyer_disjoint'])} |"
        )

    if report.scope_selection is not None:
        lines.extend(_render_scope_selection(report.scope_selection))

    decision = report.go_no_go
    qualifying = ", ".join(f"`{name}`" for name in decision.qualifying) or _EMPTY_CELL
    lines.extend(
        [
            "",
            "## Рішення",
            "",
            f"- Правило: {decision.rule}",
            f"- Кандидати, що його виконали: {qualifying}",
            f"- Рішення: **{decision.decision}**",
            f"- {decision.note}",
        ]
    )
    return "\n".join(lines) + "\n"


def render_model_development_trials_json(report: DevelopmentReport) -> str:
    """Серіалізує результати всіх підборів та випробувань у форматований JSON."""
    payload = {
        "registry_version": report.registry_version,
        "registry_fingerprint": report.registry_fingerprint,
        "feature_set_version": report.feature_set_version,
        "tuning_grid_version": report.tuning_grid_version,
        "tuning_n_iter": report.tuning_n_iter,
        "random_state": report.random_state,
        "input_sha256": dict(report.input_sha256),
        "blocks": {
            block: {name: dict(record) for name, record in items.items()} for block, items in report.trials.items()
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
