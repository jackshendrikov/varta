from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from varta.core.exceptions import SchemaError
from varta.viz.theme import (
    BAND,
    GRID,
    INK,
    SLATE,
    SLATE_LIGHT,
    TEAL,
    TEAL_DEEP,
    TEAL_LIGHT,
    TEAL_MID,
    TEAL_PALE,
    dot_ci,
    figure_style,
    fmt,
    halo,
    panel_title,
    save_png,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_DASH = (0, (5, 3))
_REFORM = date(2022, 10, 19)


@dataclass(frozen=True, slots=True)
class FigureInputs:
    """Каталоги готових метрик і артефактів моделі, з яких будуються рисунки."""

    reports_dir: Path
    models_dir: Path

    @property
    def metrics_dir(self) -> Path:
        return self.reports_dir / "metrics"

    def metrics(self, name: str) -> dict[str, Any]:
        return _read_json(self.metrics_dir / f"{name}.json")

    def table_json(self, name: str) -> dict[str, Any]:
        return _read_json(self.reports_dir / "tables" / f"{name}.json")


def _read_json(path: Path) -> dict[str, Any]:
    """Читає JSON-об'єкт і повідомляє, якого саме джерела бракує."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SchemaError(f"Не вдалося прочитати джерело рисунка: {path.name}") from exc
    if not isinstance(value, dict):
        raise SchemaError(f"Джерело {path.name} має містити JSON-об'єкт")
    return value


def _legend_below(fig_or_ax: Any, handles: list[Any], y: float, ncol: int, **kwargs: Any) -> None:  # noqa: ANN401
    """Ставить легенду під полем рисунка по центру."""
    fig_or_ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **kwargs)


def build_agreement(inp: FigureInputs) -> Figure:
    """Узгодженість полів базового набору з API на перевіреній вибірці з довірчими інтервалами."""
    labels = {
        "tender_value": "Очікувана вартість",
        "award_value": "Сума договору",
        "supplier_id": "Код постачальника",
        "buyer_id": "Код замовника",
        "main_cpv_code": "Повний код CPV",
        "main_cpv_4_digit": "Група CPV (4 цифри)",
        "published_date_vs_api_date": "Дата публікації та дата API",
        "published_date_vs_date_created": "Дата публікації та створення",
        "number_of_tenderers": "Кількість учасників",
        "number_of_bids": "Кількість пропозицій",
        "procurement_method": "Спосіб закупівлі",
        "main_procurement_category": "Категорія предмета",
    }
    rows = inp.metrics("verification")["fields"][: len(labels)]
    points = sorted(
        (
            (
                labels[r["field"]],
                r["agreement"]["share"] * 100,
                r["agreement"]["ci_low"] * 100,
                r["agreement"]["ci_high"] * 100,
            )
            for r in rows
        ),
        key=lambda item: -item[1],
    )
    fig = Figure(figsize=(9.0, 5))
    ax = fig.subplots()
    n = len(points)
    for i, (_, value, lo, hi) in enumerate(points):
        y = n - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color=BAND, zorder=0, lw=0)
        low = value < 95
        color = INK if low else TEAL
        dot_ci(ax, value, y, lo, hi, color=color, marker="D" if low else "o", size=12)
        ax.text(
            1.015,
            y,
            f"{fmt(value, 2)} %",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=14.5,
            fontweight="semibold",
            color=color,
        )
    ax.set_yticks(range(n), [p[0] for p in reversed(points)])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(84, 100.4)
    ax.set_xticks([85, 90, 95, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{fmt(v)} %"))
    ax.grid(axis="x")
    ax.set_xlabel("Частка збігів з відповіддю API, % (95 % інтервал Вілсона)")
    return fig


def build_histograms(inp: FigureInputs) -> Figure:
    """Розподіл сум навколо порога 100 тис. грн і навколо контрольної круглої суми."""
    rows = inp.metrics("thesis_database_evidence")["histogram"]
    fig = Figure(figsize=(9.2, 3.75))
    axes = fig.subplots(1, 2, sharey=True, gridspec_kw={"wspace": 0.12})
    panels = (("threshold_100k", 100, "Поріг 100 тис. грн"), ("control_75k", 75, "Контрольна сума 75 тис. грн"))
    for ax, (panel, threshold, title) in zip(axes, panels, strict=True):
        subset = sorted((r for r in rows if r["panel"] == panel), key=lambda r: r["lower_kop"])
        if not subset:
            raise SchemaError(f"Відсутня панель гістограми: {panel}")
        for r in subset:
            lo, hi = r["lower_kop"] / 1e5, r["upper_kop"] / 1e5
            near = threshold * 0.99 <= lo < threshold
            ax.bar(
                lo,
                r["n"],
                width=hi - lo,
                align="edge",
                color=TEAL if near else TEAL_LIGHT,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
                hatch="////" if near else None,
            )
        ax.axvline(threshold, color=INK, lw=2, ls=_DASH, zorder=5)
        ax.set_xlim(threshold * 0.8, threshold * 1.2)
        ax.set_xticks([threshold * k for k in (0.8, 0.9, 1.0, 1.1, 1.2)])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v, 0 if abs(v - round(v)) < 1e-9 else 1)))
        ax.set_xlabel("Сума договору, тис. грн")
        ax.grid(axis="y")
        panel_title(ax, title)
        top = max(r["n"] for r in subset)
        ax.text(
            threshold * 1.015,
            top * 1.04,
            f"{fmt(threshold)} тис.",
            fontsize=13.5,
            va="bottom",
            ha="left",
            fontweight="semibold",
        )
    axes[0].set_ylabel("Кількість договорів")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    axes[0].set_ylim(0, max(r["n"] for r in rows) * 1.14)
    handles = [
        Patch(fc=TEAL, ec="white", hatch="////", label="Смуга одразу під порогом (1 %)"),
        Patch(fc=TEAL_LIGHT, label="Решта смуг (крок 0,5 % суми)"),
    ]
    _legend_below(fig, handles, -0.075, 2)
    return fig


def _bunching_label(kop: int) -> str:
    """Підписує поріг у тисячах або мільйонах гривень."""
    thousands = kop / 100_000
    if thousands >= 1000:
        millions = thousands / 1000
        return f"{fmt(millions, 1 if millions % 1 else 0)} млн"
    return f"{fmt(thousands)} тис."


def build_bunching(inp: FigureInputs) -> Figure:
    """Коефіцієнти скупчення за роками для правових порогів і контрольних сум на одній осі."""
    data = inp.metrics("bunching")
    years = (2022, 2023, 2024, 2025)
    colors = {2022: TEAL_LIGHT, 2023: TEAL_MID, 2024: TEAL, 2025: TEAL_DEEP}
    markers = {2022: "o", 2023: "s", 2024: "D", 2025: "^"}
    salient = sorted({r["threshold_kop"] for r in data["salient"]})
    controls = sorted({r["threshold_kop"] for r in data["controls"]})
    fig = Figure(figsize=(10.2, 4.3))
    ax = fig.subplots()
    ticks: list[tuple[float, str]] = []
    position = 0.0
    salient_end = 0.0
    layout: list[tuple[int, str] | None] = [
        *((k, "salient") for k in salient),
        None,
        *((k, "controls") for k in controls),
    ]
    for entry in layout:
        if entry is None:
            salient_end = position - 0.5
            position += 0.7
            continue
        kop, key = entry
        ticks.append((position, _bunching_label(kop) + ("\nнижня оцінка" if kop == 5_000_000 else "")))
        for j, year in enumerate(years):
            row = next(
                (
                    r
                    for r in data[key]
                    if r["threshold_kop"] == kop and r.get("year") == year and r["density_ratio"] is not None
                ),
                None,
            )
            if row is not None:
                dot_ci(
                    ax,
                    position + (j - 1.5) * 0.19,
                    row["density_ratio"],
                    row["ci_low"],
                    row["ci_high"],
                    color=colors[year],
                    marker=markers[year],
                    size=8.5,
                    horizontal=False,
                    lw=4.2,
                )
        position += 1.0
    total = position - 0.5
    ax.axvspan(-0.5, salient_end, color=TEAL_PALE, zorder=0, lw=0)
    ax.axhline(1, color=INK, lw=1.8, ls=_DASH, zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(0.85, 9)
    ax.set_yticks([1, 1.5, 2, 3, 4, 6, 8])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v, 1 if v % 1 else 0)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y")
    ax.set_xlim(-0.5, total)
    ax.set_xticks([x for x, _ in ticks], [t for _, t in ticks])
    ax.tick_params(axis="x", labelsize=12, labelcolor=INK)
    ax.set_ylabel("Коефіцієнт скупчення B (лог. шкала)")
    for center, title in ((salient_end / 2, "Правові пороги"), ((salient_end + 0.7 + total) / 2, "Контрольні суми")):
        ax.text(
            center,
            1.075,
            title,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=15.5,
            fontweight="semibold",
        )
    ax.text(total + 0.08, 1, "B = 1:\nскупчення\nнемає", ha="left", va="center", fontsize=13, color=SLATE)
    handles = [
        Line2D([], [], marker=markers[y], color=colors[y], ls="none", ms=11, mec="white", mew=1.5, label=str(y))
        for y in years
    ]
    _legend_below(ax, handles, -0.13, 4, columnspacing=2.4, title="Рік за датою правового режиму", title_fontsize=14)
    return fig


def _num(day: date) -> float:
    """Переводить дату у числову координату осі часу."""
    return float(day.toordinal())


def _regime_segments(rows: list[dict[str, Any]]) -> list[list[tuple[date, dict[str, Any]]]]:
    """Розбиває місячний ряд на неперервні відрізки й ставить жовтень 2022 на дату зміни режиму."""
    segments: list[list[tuple[date, dict[str, Any]]]] = []
    current: list[tuple[date, dict[str, Any]]] = []
    for row in sorted(rows, key=lambda r: r["month"]):
        if row["ratio"] is None:
            if current:
                segments.append(current)
                current = []
            continue
        month = date.fromisoformat(str(row["month"])[:10])
        current.append((_REFORM if month == date(2022, 10, 1) else month, row))
    if current:
        segments.append(current)
    return segments


def build_regime(inp: FigureInputs) -> Figure:
    """Місячне відношення кількості процедур під порогом і над ним без періоду відкладеного розкриття."""
    rows = inp.metrics("thesis_database_evidence")["regime_monthly"]
    fig = Figure(figsize=(9.7, 4.1))
    ax = fig.subplots()
    deferred_start, deferred_end = _num(date(2022, 2, 28)), _num(date(2022, 10, 18))
    reform = _num(_REFORM)
    ax.axvspan(deferred_start, deferred_end, color=BAND, zorder=0, lw=0, hatch="///", ec=GRID)
    ax.axvline(reform, color=INK, lw=2, ls=_DASH, zorder=3)
    for segment in _regime_segments(rows):
        days = [_num(month) for month, _ in segment]
        ax.fill_between(
            days,
            [r["ci_low"] for _, r in segment],
            [r["ci_high"] for _, r in segment],
            color=TEAL,
            alpha=0.16,
            lw=0,
            zorder=2,
        )
        ax.plot(days, [r["ratio"] for _, r in segment], color=TEAL, lw=2.6, zorder=3, solid_capstyle="round")
        for month, r in segment:
            partial = bool(r.get("partial_month"))
            ax.plot(
                _num(month),
                r["ratio"],
                marker="D" if partial else "o",
                ms=10 if partial else 9,
                color=TEAL,
                mfc="white" if partial else TEAL,
                mec=TEAL if partial else "white",
                mew=2.2 if partial else 1.6,
                zorder=4,
            )
    before = next(
        (
            row
            for row in inp.metrics("regime_break")["density"]
            if row["period"] == "before_primary"
            and row["anchor_kop"] == 10_000_000
            and row["disclosure"] == "mandatory"
        ),
        None,
    )
    if before is None or before["density_ratio"] is None:
        raise SchemaError("Відсутня оцінка до зміни правил")
    start, end = _num(date.fromisoformat(before["start"])), _num(date.fromisoformat(before["end"]))
    midpoint = (start + end) / 2
    ratio = float(before["density_ratio"])
    ax.errorbar(
        midpoint,
        ratio,
        yerr=[[ratio - before["ci_low"]], [before["ci_high"] - ratio]],
        fmt="s",
        color=INK,
        ms=10,
        capsize=6,
        elinewidth=2.5,
        mec="white",
        mew=1.5,
        zorder=5,
        label="До зміни правил",
    )
    halo(
        ax.annotate(
            f"До зміни правил: B={fmt(ratio, 2)}\n01.01-27.02.2022",
            xy=(midpoint, ratio),
            xytext=(midpoint + 35, ratio + 1.9),
            fontsize=13.5,
            color=INK,
            va="bottom",
            arrowprops={"arrowstyle": "-", "color": SLATE, "lw": 1},
        )
    )
    ax.set_ylim(0, None)
    top = ax.get_ylim()[1]
    ax.text(
        deferred_start + (deferred_end - deferred_start) / 2,
        top * 0.95,
        "28.02–18.10.2022\nоприлюднення відкладено",
        ha="center",
        va="top",
        fontsize=13.5,
        color=SLATE,
    )
    ax.text(reform, top * 0.68, "19.10.2022  ", ha="right", va="center", fontsize=13.5, fontweight="semibold")
    ax.set_xticks([_num(date(y, m, 1)) for y in (2022, 2023) for m in (1, 4, 7, 10)] + [_num(date(2024, 1, 1))])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: date.fromordinal(round(v)).strftime("%m.%Y")))
    ax.set_xlim(_num(date(2021, 12, 15)), _num(date(2024, 1, 1)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v, 1)))
    ax.grid(axis="y")
    ax.set_ylabel("Процедур під порогом / над порогом")
    ax.set_xlabel("Місяць")
    handles = [
        Line2D([], [], marker="s", color=INK, ls="none", ms=10, label="До зміни правил (агрегат)"),
        Line2D([], [], marker="o", color=TEAL, lw=2.6, ms=9, mec="white", label="Повний місяць"),
        Line2D([], [], marker="D", color=TEAL, lw=0, ms=9, mfc="white", mew=2, label="Неповний місяць"),
        Patch(fc=TEAL, alpha=0.16, label="95 % довірчий інтервал"),
    ]
    _legend_below(ax, handles, -0.17, 2, columnspacing=2.4)
    return fig


_MODELS = (
    ("additive_context", "Адитивна модель"),
    ("gbm", "Градієнтний бустинг"),
    ("weighted_index", "Зважений індекс"),
    ("isolation_forest", "Ізоляційний ліс"),
    ("random_baseline", "Випадкове ранжування"),
    ("amount_threshold_rank", "Відношення суми до порогу"),
)


def build_models(inp: FigureInputs) -> Figure:
    """AUC чотирьох моделей і двох контрольних способів на двох розробних когортах з кластерними ДІ."""
    blocks = {b["block_id"]: b for b in inp.table_json("model_evaluation_protocol_v3_final")["blocks"]}
    fig = Figure(figsize=(11.5, 7.2))
    ax = fig.subplots()
    n = len(_MODELS)
    ax.axhspan(-0.6, 1.5, color=BAND, zorder=0, lw=0)
    for i, (key, _) in enumerate(_MODELS):
        y = n - 1 - i
        for offset, block, color, marker in ((0.17, "dev_2024h1", TEAL, "o"), (-0.17, "dev_2024h2", INK, "s")):
            row = blocks[block]["models"][key]
            ci = row["buyer_cluster_auc_ci"]
            dot_ci(ax, row["auc_roc"], y + offset, ci["low"], ci["high"], color=color, marker=marker)
            halo(
                ax.text(
                    ci["high"] + 0.007,
                    y + offset,
                    fmt(row["auc_roc"], 3),
                    va="center",
                    ha="left",
                    fontsize=13,
                    color=color,
                    fontweight="semibold",
                )
            )
    ax.axvline(0.5, color=SLATE, lw=1.8, ls=_DASH, zorder=1)
    halo(ax.text(0.5, n - 0.42, "випадковий рівень 0,5", ha="center", va="bottom", fontsize=13, color=SLATE))
    ax.axhline(1.5, color=SLATE_LIGHT, lw=1.2)
    ax.set_yticks(range(n), [label for _, label in reversed(_MODELS)])
    ax.set_ylim(-0.6, n - 0.2)
    ax.set_xlim(0.24, 0.90)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v, 2)))
    ax.grid(axis="x")
    ax.set_xlabel("AUC ROC (95 % кластерний довірчий інтервал за замовниками)")
    ax.text(0.895, 1.43, "Контрольні способи (затінено)", fontsize=13, color=SLATE, va="top", ha="right")
    handles = [
        Line2D([], [], marker="o", color=TEAL, ls="none", ms=11, mec="white", label="Розробка 1 (2024-I)"),
        Line2D([], [], marker="s", color=INK, ls="none", ms=11, mec="white", label="Розробка 2 (2024-II)"),
    ]
    _legend_below(ax, handles, -0.14, 2, columnspacing=3)
    return fig


_FEATURES = {
    "log_amount": "Логарифм суми",
    "distance_to_salient_threshold": "Відстань до найближчого порогу зверху",
    "audit_laplace_rate_365d": "Частка порушень ДАСУ (згладжена)",
    "audit_known_outcomes_365d": "Відомі висновки ДАСУ за рік",
    "audit_published_conclusions_365d": "Опубліковані висновки ДАСУ за рік",
    "pair_prior_count_365d": "Попередні договори пари за рік",
    "buyer_hhi_window": "Концентрація витрат замовника",
    "top_supplier_share_window": "Частка найбільшого постачальника",
    "series_length": "Кількість договорів серії",
    "audit_days_since_last_conclusion": "Дні після останнього висновку ДАСУ",
}
_CATEGORIES = {
    "method_code": "Вид процедури",
    "entity_kind_code": "Тип замовника",
    "buyer_region_code": "Регіон",
    "cpv2_code": "Розділ CPV",
    "cpv4_code": "Група CPV",
    "category_code": "Категорія предмета",
}
_CODES = {
    "reporting": "звіт про договір",
    "aboveThresholdUA": "відкриті торги",
    "aboveThreshold": "відкриті торги",
    "general": "звичайний",
    "special": "в окремих сферах",
    "central": "центральний",
    "authority": "орган влади",
}


def coefficient_points(model: dict[str, Any], vocabulary: dict[str, Any], limit: int = 12) -> list[tuple[str, float]]:
    """Відбирає найбільші за модулем коефіцієнти й підписує категорійні рівні українською."""
    top = sorted(model["coefficients"].items(), key=lambda item: (-abs(item[1]), item[0]))[:limit]
    points: list[tuple[str, float]] = []
    for name, value in top:
        if "==" not in name:
            points.append((_FEATURES.get(name, name), float(value)))
            continue
        feature, code = name.split("==")
        levels = vocabulary.get(feature, {}).get("codes", {})
        level = next((str(key) for key, number in levels.items() if number == int(code)), code)
        points.append((f"{_CATEGORIES[feature]}: {_CODES.get(level, level)}", float(value)))
    return points


def build_coefficients(inp: FigureInputs) -> Figure:
    """Коефіцієнти остаточної логістичної регресії; знак передано кольором і штрихуванням."""
    model_path = inp.models_dir / "scorer_additive_context_support_v2.json"
    vocabulary_path = inp.models_dir / "category_vocabulary_v6_v4.json"
    model, vocabulary = _read_json(model_path), _read_json(vocabulary_path)
    manifest = inp.metrics("support_scorer_manifest")
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest["artifact_sha256"]:
        raise SchemaError("Артефакт моделі не відповідає замороженому маніфесту")
    if hashlib.sha256(vocabulary_path.read_bytes()).hexdigest() != model["category_vocabulary_sha256"]:
        raise SchemaError("Словник категорій не відповідає моделі")
    points = coefficient_points(model, vocabulary)
    fig = Figure(figsize=(9.2, 4.6))
    ax = fig.subplots()
    n = len(points)
    vmax = max(abs(v) for _, v in points)
    for i, (_, value) in enumerate(points):
        y = n - 1 - i
        positive = value >= 0
        ax.barh(
            y,
            value,
            height=0.62,
            color=TEAL if positive else SLATE_LIGHT,
            edgecolor=TEAL if positive else SLATE,
            lw=1.4,
            hatch=None if positive else "////",
            zorder=3,
        )
        ax.text(
            value + (0.04 if positive else -0.04) * vmax,
            y,
            f"{'+' if positive else ''}{fmt(value, 2)}",
            va="center",
            ha="left" if positive else "right",
            fontsize=13.5,
            fontweight="semibold",
        )
    ax.axvline(0, color=INK, lw=1.6, zorder=4)
    ax.set_yticks(range(n), [label for label, _ in reversed(points)])
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-vmax * 1.28, vmax * 1.28)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v, 1)))
    ax.grid(axis="x")
    ax.set_xlabel("Коефіцієнт логістичної регресії (масштабовані ознаки)")
    handles = [
        Patch(fc=TEAL, ec=TEAL, label="Додатний: підвищує бал"),
        Patch(fc=SLATE_LIGHT, ec=SLATE, hatch="////", label="Від'ємний: знижує бал"),
    ]
    _legend_below(ax, handles, -0.21, 2, columnspacing=3)
    return fig


def build_levels(inp: FigureInputs) -> Figure:
    """Склад смуг очікуваної вартості за рівнями черги, включно з процедурами без рівня."""
    rows = inp.metrics("thesis_database_evidence")["amount_levels"]
    bins = sorted({(r["lower_kop"], r["upper_kop"]) for r in rows})
    spec = (
        (1, TEAL_DEEP, None, "Рівень I-1"),
        (2, TEAL, "\\\\\\\\", "Рівень I-2"),
        (3, TEAL_LIGHT, "////", "Рівень I-3"),
        (None, "#eef2f4", None, "Без рівня"),
    )
    fig = Figure(figsize=(10.0, 4.2))
    ax = fig.subplots()
    bottoms = [0.0] * len(bins)
    for level, color, hatch, label in spec:
        values: list[float] = []
        for lower, upper in bins:
            subset = [r for r in rows if r["lower_kop"] == lower and r["upper_kop"] == upper]
            total = sum(int(r["n"]) for r in subset)
            if total <= 0:
                raise SchemaError("Порожня смуга рівнів не має відсоткового складу")
            values.append(sum(int(r["n"]) for r in subset if r["level"] == level) / total * 100)
        edge = {1: "white", 2: TEAL_DEEP, 3: TEAL}.get(level or 0, "white")
        ax.bar(
            range(len(bins)),
            values,
            bottom=bottoms,
            width=0.78,
            color=color,
            hatch=hatch,
            edgecolor=edge,
            lw=1.0,
            label=label,
            zorder=3,
        )
        for i, (value, bottom) in enumerate(zip(values, bottoms, strict=True)):
            if value >= 7 or (level == 1 and value >= 3):
                text = ax.text(
                    i,
                    bottom + value / 2,
                    fmt(value),
                    ha="center",
                    va="center",
                    fontsize=12.5 if value >= 7 else 11.5,
                    fontweight="semibold",
                    color="white" if level in (1, 2) else INK,
                )
                if level in (2, 3):
                    halo(text, TEAL if level == 2 else TEAL_LIGHT, 3)
        bottoms = [a + b for a, b in zip(bottoms, values, strict=True)]
    ax.set_xticks(
        range(len(bins)), [f"{fmt(lo / 1e5)}–{fmt(hi / 1e5, 2 if hi % 100_000 else 0)}" for lo, hi in bins], fontsize=13
    )
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, len(bins) - 0.4)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{fmt(v)} %"))
    ax.grid(axis="y")
    ax.set_xlabel("Смуга очікуваної вартості, тис. грн")
    ax.set_ylabel("Частка процедур смуги")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, columnspacing=2.4)
    return fig


def build_performance(inp: FigureInputs) -> Figure:
    """Час трьох рушіїв обробки та p95 затримки API локально й на AWS."""
    engines = inp.metrics("benchmark_engines")["engines"]
    names = (
        ("pandas_insert", "Pandas + INSERT", SLATE),
        ("postgres_sql", "PostgreSQL", TEAL_MID),
        ("polars_duckdb", "Polars + DuckDB", TEAL_DEEP),
    )
    fig = Figure(figsize=(14, 6.2))
    left, right = fig.subplots(1, 2, gridspec_kw={"wspace": 0.55})
    for i, (key, _, color) in enumerate(names):
        row = engines[key]
        y = len(names) - 1 - i
        left.plot([0.1, row["median_seconds"]], [y, y], color=color, lw=5, solid_capstyle="round", alpha=0.45, zorder=2)
        left.plot([row["min_seconds"], row["max_seconds"]], [y, y], color=INK, lw=2.4, zorder=3)
        left.plot(row["median_seconds"], y, marker="o", ms=17, color=color, mec="white", mew=2.2, zorder=4)
        left.text(
            row["max_seconds"] * 1.6,
            y,
            f"{fmt(row['median_seconds'], 1)} с",
            va="center",
            ha="left",
            fontsize=14,
            fontweight="semibold",
        )
    left.set_xscale("log")
    left.set_xlim(0.1, 20000)
    left.set_xticks([0.1, 1, 10, 100, 1000])
    left.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v, 1 if v < 1 else 0)))
    left.xaxis.set_minor_formatter(NullFormatter())
    left.set_yticks(range(len(names)), [label for _, label, _ in reversed(names)])
    left.set_ylim(-0.6, len(names) - 0.4)
    left.grid(axis="x")
    left.set_xlabel("Час виконання, с (медіана, діапазон трьох повторів)")
    panel_title(left, "Рушії обробки (1 млн рядків)")

    depths = (1, 100, 1000)
    series = {
        key: {r["name"]: r for r in inp.metrics(key)["measurements"] if r["phase"] == "warm" and r["concurrency"] == 1}
        for key in ("api_latency", "api_latency_aws_vm")
    }
    for i, depth in enumerate(depths):
        y = len(depths) - 1 - i
        name = f"tenders_scored_depth_{depth}"
        cells = [series[key][name]["p95_ms"] for key in ("api_latency", "api_latency_aws_vm")]
        if any(cell is None for cell in cells):
            raise SchemaError("У зіставній клітинці API відсутній p95")
        local, aws = cells
        right.plot([local, aws], [y, y], color=SLATE_LIGHT, lw=4, zorder=2, solid_capstyle="round")
        right.plot(local, y, marker="o", ms=13, color=TEAL, mec="white", mew=2, zorder=4)
        right.plot(aws, y, marker="s", ms=13, color=INK, mec="white", mew=2, zorder=4)
        for value, color, dy, va in ((local, TEAL, -0.22, "top"), (aws, INK, 0.22, "bottom")):
            right.text(
                value, y + dy, f"{fmt(value)} мс", ha="center", va=va, fontsize=13, color=color, fontweight="semibold"
            )
    right.set_xscale("log")
    right.set_xlim(8, 4000)
    right.set_xticks([10, 100, 1000])
    right.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    right.xaxis.set_minor_formatter(NullFormatter())
    right.set_yticks(range(len(depths)), ["1 запис" if d == 1 else f"{fmt(d)} запис." for d in reversed(depths)])
    right.set_ylim(-0.6, len(depths) - 0.35)
    right.grid(axis="x")
    right.set_xlabel("p95 затримки, мс")
    right.set_ylabel("Глибина сторінки стрічки з балом")
    panel_title(right, "Затримка API (прогрітий кеш)")
    handles = [
        Line2D([], [], marker="o", color=TEAL, ls="none", ms=12, mec="white", label="Локально"),
        Line2D([], [], marker="s", color=INK, ls="none", ms=12, mec="white", label="AWS VM"),
    ]
    _legend_below(right, handles, -0.2, 2, columnspacing=3)
    return fig


def build_deciles(inp: FigureInputs) -> Figure:
    """Частка порушень серед мічених процедур за десятими частинами бала остаточної моделі, 2025 рік."""
    validity = inp.metrics("support_validation")["external_validity"]
    bins = sorted(validity["bins"], key=lambda r: r["bin"])
    if len(bins) != 10:
        raise SchemaError("Очікується десять частин бала")
    base = validity["base_rate"] * 100
    fig = Figure(figsize=(9.2, 3.8))
    ax = fig.subplots()
    xs = [r["bin"] for r in bins]
    values = [r["addressed_share"] * 100 for r in bins]
    ax.bar(xs, values, width=0.68, color=TEAL, edgecolor="white", zorder=3)
    for x, value, row in zip(xs, values, bins, strict=True):
        ax.text(x, value + 1.5, fmt(value), ha="center", va="bottom", fontsize=13.5, fontweight="semibold")
        ax.text(
            x, 4, f"n={row['n_labeled']}", ha="center", va="bottom", fontsize=10, color="white", fontweight="semibold"
        )
    ax.hlines(base, 0.4, 10.38, color=INK, lw=1.8, ls=_DASH, zorder=4)
    ax.text(10.45, base, f"усі мічені:\n{fmt(base, 1)} %", ha="left", va="center", fontsize=12.5, color=SLATE)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.set_xlim(0.4, 10.6)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{fmt(v)} %"))
    ax.grid(axis="y")
    ax.set_xlabel("Десята частина оцінених процедур за зростанням бала")
    ax.set_ylabel("Процедур з порушенням")
    return fig


FIGURES: dict[str, Callable[[FigureInputs], Figure]] = {
    "рис_3_01_api_agreement": build_agreement,
    "рис_3_02_contract_amount_histogram": build_histograms,
    "рис_3_03_bunching_by_year": build_bunching,
    "рис_3_04_regime_break": build_regime,
    "рис_3_05_score_deciles": build_deciles,
    "рис_3_06_model_coefficients": build_coefficients,
    "рис_3_07_levels_by_amount": build_levels,
}


def generate_figures(inp: FigureInputs, out_dir: Path, only: frozenset[str] | None = None) -> list[Path]:
    """Будує вибрані або всі рисунки з готових метрик і зберігає PNG у каталог результатів."""
    unknown = (only or frozenset()) - FIGURES.keys()
    if unknown:
        raise SchemaError(f"Невідомі рисунки: {', '.join(sorted(unknown))}")
    written: list[Path] = []
    with figure_style():
        for stem, build in FIGURES.items():
            if only is None or stem in only:
                written.append(save_png(build(inp), out_dir, stem))
    return written
