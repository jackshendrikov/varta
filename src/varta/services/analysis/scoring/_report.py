import json
from collections.abc import Mapping
from typing import Final

from ._folds_and_data import _REUSED_TEST_STATUS, _SEARCH_N_ITER, TuningGrid, tuning_fingerprint
from ._metrics_and_gbm import _sample_configurations
from ._protocol_types import _ADDITIVE_MODEL, _AMOUNT_RANK_FEATURE, EvaluationBlock, ProtocolReport

_BLOCK_KIND_LABELS: Final[Mapping[str, str]] = {
    "chronological_fold": "хронологічний фолд",
    "buyer_disjoint": "розбиття за замовниками",
}
_COHORT_LABELS: Final[Mapping[str, str]] = {
    "development": "розробка",
    "reused_test": "повторно використаний тест",
    "confirmatory": "конфірмаційна когорта",
}
_THRESHOLD_NOTE: Final[str] = (
    "Межу узгоджено до прогону, і вона фіксує лише те, яку різницю визнано вартою зміни моделі. "
    "Це не критерій статистичної значущості: поріг не контролює помилку першого роду й не робить "
    "різницю значущою. Довірчі інтервали читаються окремо від цього прапорця."
)
_REUSED_COHORT_NOTE: Final[str] = (
    "Вікно вже переглядалося, тому воно лишається контрольною точкою: жоден вибір ваг, ознак, "
    "підтипів чи порогів на ньому не робиться. Без окремої, жодного разу не переглянутої когорти "
    "сила висновку обмежена."
)
_REUSED_BLOCK_NOTE: Final[str] = (
    "Когорта повторно використаного тесту: рішення на цьому блоці не ухвалюються, він лишається контрольною точкою."
)
_FROZEN_SCORER_BLOCK_NOTE: Final[str] = (
    "Одноразове фінальне конфірмаційне оцінювання замороженого продуктового скорера: бал застосовано "
    "з артефакту без перенавчання. Різниця з гіпотетичним перенавчанням наведена як діагностика, а не як "
    "кандидат протоколу."
)
_METRIC_HEADER: Final[str] = (
    "| Модель | Мічених | Позитивних | Частка | AUC-ROC | ДІ 95 % (рядки) | ДІ 95 % (замовники) "
    "| AUC-PR | P@k | Ліфт@k |"
)
_METRIC_DIVIDER: Final[str] = "|---|---:|---:|---:|---:|---|---|---:|---|---|"
_DELTA_HEADER: Final[str] = "| Порівняння | Мічених | AUC A | AUC B | ΔAUC | Робочий поріг | ΔP@k |"
_DELTA_DIVIDER: Final[str] = "|---|---:|---:|---:|---:|---|---|"
_EMPTY_CELL: Final[str] = "-"


def _md_number(value: float | None) -> str:
    """Форматує числове значення метрики у фіксовану чотиризначну строку або порожній маркер."""
    return _EMPTY_CELL if value is None else f"{value:.4f}"


def _md_interval(interval: Mapping[str, float | int] | None) -> str:
    """Форматує межі довірчого інтервалу та розмір вибірки ресемплів для таблиць Markdown."""
    if interval is None:
        return _EMPTY_CELL
    text = f"[{float(interval['low']):.4f}; {float(interval['high']):.4f}] n={int(interval['n_bootstrap'])}"
    clusters = interval.get("n_clusters")
    return text if clusters is None else f"{text}, кластерів {int(clusters)}"


def _md_at_k(
    values: Mapping[str, float],
    *,
    signed: bool = False,
    intervals: Mapping[str, Mapping[str, float | int]] | None = None,
) -> str:
    """Форматує значення метрик топ-k та їхні довірчі інтервали у єдину комірку таблиці."""
    if not values:
        return _EMPTY_CELL
    pattern = "{0}: {1:+.4f}" if signed else "{0}: {1:.4f}"
    bounds = intervals or {}
    return "; ".join(
        pattern.format(k, values[k])
        + (f" [{float(bounds[k]['low']):.4f}; {float(bounds[k]['high']):.4f}]" if k in bounds else "")
        for k in sorted(values, key=int)
    )


def _render_block(block: EvaluationBlock) -> list[str]:
    """Генерує фрагмент розмітки Markdown для одного блоку оцінки з метриками та парними різницями."""
    cutoff = (
        "немає (розбиття ділить сукупність, а не час)"
        if block.train_label_cutoff is None
        else block.train_label_cutoff.isoformat()
    )
    lines = [
        "",
        f"## Блок `{block.block_id}` ({_BLOCK_KIND_LABELS[block.block_kind]}, {_COHORT_LABELS[block.cohort_status]})",
        "",
        f"- Навчання: {block.n_train_rows} рядків, мічених {block.n_train_labeled}, замовників {block.n_train_buyers}",
        f"- Оцінювання: {block.n_evaluation_rows} рядків, замовників {block.n_evaluation_buyers}; "
        f"мічений перетин {block.n_labeled_intersection} рядків",
        f"- Межа доступності навчальних міток: {cutoff}",
    ]
    if block.cohort_status == "reused_test":
        lines.extend(["", _REUSED_BLOCK_NOTE])
    if block.frozen_scorer_diagnostic is not None:
        diagnostic = block.frozen_scorer_diagnostic
        refit_auc = diagnostic.get("refit_auc")
        lines.extend(
            [
                "",
                _FROZEN_SCORER_BLOCK_NOTE,
                f"- Максимальна абсолютна різниця бала заморожений/перенавчений: "
                f"{float(diagnostic['frozen_vs_refit_max_abs_diff']):.6f}",
                f"- AUC-ROC перенавченої діагностичної версії: "
                f"{_md_number(None if refit_auc is None else float(refit_auc))}",
            ]
        )
    lines.extend(["", _METRIC_HEADER, _METRIC_DIVIDER])
    for name, evaluation in block.models.items():
        metrics = evaluation.metrics
        lines.append(
            f"| `{name}` | {metrics.n_labeled} | {metrics.n_positive} | {metrics.positive_rate:.4f} "
            f"| {_md_number(metrics.auc_roc)} | {_md_interval(metrics.auc_roc_ci)} "
            f"| {_md_interval(evaluation.buyer_cluster_auc_ci)} | {_md_number(metrics.average_precision)} "
            f"| {_md_at_k(metrics.precision_at_k, intervals=metrics.precision_at_k_ci)} "
            f"| {_md_at_k(metrics.lift_at_k)} |"
        )
    lines.extend(["", "### Парні різниці AUC", "", _DELTA_HEADER, _DELTA_DIVIDER])
    for delta in block.paired_deltas:
        verdict = (
            _EMPTY_CELL
            if delta.delta_auc is None
            else ("перевищено" if delta.exceeds_practical_threshold else "не перевищено")
        )
        signed_delta = _EMPTY_CELL if delta.delta_auc is None else f"{delta.delta_auc:+.4f}"
        lines.append(
            f"| `{delta.model_a}` проти `{delta.model_b}` | {delta.n_labeled} | {_md_number(delta.auc_a)} "
            f"| {_md_number(delta.auc_b)} | {signed_delta} | {verdict} "
            f"| {_md_at_k(delta.delta_precision_at_k, signed=True)} |"
        )
    return lines


def render_evaluation_protocol_markdown(report: ProtocolReport) -> str:
    """Рендерить результати виконання протоколу оцінки моделей у розмітку Markdown."""
    features = ", ".join(f"`{name}`" for name in report.feature_names)
    candidates = ", ".join(f"`{name}`" for name in report.models)
    reused_clause = (
        f" і на когорту «{_COHORT_LABELS[_REUSED_TEST_STATUS]}» не виходить"
        if any(block.cohort_status == _REUSED_TEST_STATUS for block in report.blocks)
        else ""
    )
    lines = [
        "# Протокол розвитку та оцінки моделей",
        "",
        "Протокол зафіксовано до порівняння кандидатів: межі фолдів, склад метрик і робочий поріг "
        "користі не переглядаються за результатами прогону.",
        "",
        f"- Простір ознак ({len(report.feature_names)}): {features}",
        f"- Кандидати ({len(report.models)}): {candidates}. Контекстний baseline `{_ADDITIVE_MODEL}` "
        f"перенавчається на train кожного блоку (C = {report.additive_logistic_c:.3f}, вага класу "
        f"`{report.additive_class_weight}`){reused_clause}; опорні лінії - випадковий ранг від "
        f"pipeline_seed і назви блоку та ранг за єдиною ознакою `{_AMOUNT_RANK_FEATURE}`",
        *(
            [
                "- На підтвердженому reused_test заморожений скорер має власний model_id; "
                "його development-метрики з історією аудитів наведено в auc_ceiling_diagnostic_v1.json. "
                "Метрики контекстного baseline не є development-метриками моделі з історією аудитів."
            ]
            if any(block.frozen_scorer_diagnostic is not None for block in report.blocks)
            else []
        ),
        "- GBM цього протоколу навчається на повному зазначеному feature space; "
        "GBM у scoring_models.json є окремим V1-сумісним baseline. Їх не об'єднувати в одну серію.",
        f"- Мітки вікна оцінювання: `{report.evaluation_label_basis}` - фінальні висновки незалежно "
        "від дати появи; навчальні мітки кожного блоку обрізані його межею доступності",
        "- GBM підбирається окремо на train кожного блоку; inner train містить лише мітки, "
        "доступні на кінець його власного часового вікна",
        f"- Робочий поріг практичної користі: ΔAUC = {report.practical_delta_auc:.3f}. {_THRESHOLD_NOTE}",
        "",
        "## Маніфест фолдів",
        "",
        "| Фолд | Навчання | Оцінювання | Статус когорти |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| `{fold.fold_id}` | {fold.train_start.isoformat()} - {fold.train_end.isoformat()} "
        f"| {fold.eval_start.isoformat()} - {fold.eval_end.isoformat()} "
        f"| {_COHORT_LABELS[fold.cohort_status]} (`{fold.cohort_status}`) |"
        for fold in report.manifest
    )
    reused = [fold.fold_id for fold in report.manifest if fold.cohort_status == "reused_test"]
    if reused:
        folds = ", ".join(f"`{fold_id}`" for fold_id in reused)
        lines.extend(["", f"Фолди зі статусом `reused_test`: {folds}. {_REUSED_COHORT_NOTE}"])
    for block in report.blocks:
        lines.extend(_render_block(block))
        search = report.tuning_by_block.get(block.block_id)
        if search is not None:
            lines.extend(
                [
                    "",
                    f"Підбір GBM: selected=`{json.dumps(search['selected'], sort_keys=True)}`; "
                    f"inner-фолдів з AUC {search['n_folds_scored']}/{search['n_folds']}; "
                    f"fingerprint=`{search['config_fingerprint']}`.",
                ]
            )
    return "\n".join(lines) + "\n"


def render_split_manifest_json(report: ProtocolReport) -> str:
    """Серіалізує параметри маніфесту розбиття та метадані блоків у формат JSON."""
    payload = {
        "practical_delta_auc": report.practical_delta_auc,
        "evaluation_label_basis": report.evaluation_label_basis,
        "feature_set_version": report.feature_set_version,
        "feature_fingerprint": report.feature_fingerprint,
        "feature_names": list(report.feature_names),
        "input_sha256": dict(report.input_sha256),
        "tuning_by_block": {name: dict(record) for name, record in report.tuning_by_block.items()},
        "folds": [fold.as_dict() for fold in report.manifest],
        "blocks": [
            {
                "block_id": block.block_id,
                "block_kind": block.block_kind,
                "cohort_status": block.cohort_status,
                "train_label_cutoff": (
                    None if block.train_label_cutoff is None else block.train_label_cutoff.isoformat()
                ),
                "n_train_rows": block.n_train_rows,
                "n_train_labeled": block.n_train_labeled,
                "n_train_buyers": block.n_train_buyers,
                "n_evaluation_rows": block.n_evaluation_rows,
                "n_evaluation_buyers": block.n_evaluation_buyers,
                "n_labeled_intersection": block.n_labeled_intersection,
            }
            for block in report.blocks
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def render_tuning_fingerprint_json(
    grid: TuningGrid, *, seed: int, n_iter: int = _SEARCH_N_ITER, report: ProtocolReport | None = None
) -> str:
    """Серіалізує відбиток простору конфігурацій та параметри сітки підбору у формат JSON."""
    configurations = _sample_configurations(grid, n_iter=n_iter, random_state=seed)
    payload = {
        "grid_version": grid.version,
        "seed": seed,
        "n_iter": n_iter,
        "n_configurations": len(configurations),
        "config_fingerprint": tuning_fingerprint(grid.source, seed=seed, configurations=configurations),
        "params": {name: list(values) for name, values in grid.params.items()},
    }
    if report is not None:
        payload["input_sha256"] = dict(report.input_sha256)
        payload["tuning_by_block"] = {name: dict(record) for name, record in report.tuning_by_block.items()}
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
