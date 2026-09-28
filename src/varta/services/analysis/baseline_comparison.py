from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from varta.core.exceptions import SchemaError
from varta.domain.scoring.baseline_cri import (
    CARDINAL_R018_SOURCE,
    CARDINAL_R048_SOURCE,
    r018_single_bid,
    r048_proxy_flag,
    r048_upper_fence,
)
from varta.services.analysis.scoring import _unified_metrics


def _path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def _metrics(rows: list[tuple[str, int, float]], seed: int, repeats: int) -> dict[str, Any]:
    if not rows:
        return {"n_labeled": 0, "reason": "немає визначених мічених рядків"}
    ids = [row[0] for row in rows]
    y = np.asarray([row[1] for row in rows], dtype=np.int8)
    scores = np.asarray([row[2] for row in rows], dtype=np.float64)
    return _unified_metrics(y, scores, ids, random_state=seed, bootstrap_repeats=repeats, ks=(100, 500, 1000)).as_dict()


def compute_baseline_comparison(
    silver_path: Path,
    bronze_path: Path,
    scores_path: Path,
    labels_path: Path,
    *,
    train_start: date,
    train_end: date,
    seed: int,
    bootstrap_repeats: int = 2000,
    memory_limit: str = "4GB",
) -> dict[str, Any]:
    """Порівнює фінальний бал з історичним CPV-проксі R048 на спільних мічених рядках."""
    for path in (silver_path, bronze_path, scores_path, labels_path):
        if not path.is_file():
            raise SchemaError(f"Порівняння з індикатором: немає вхідного файлу {path}")
    if bootstrap_repeats < 1:
        raise SchemaError("Порівняння з індикатором: bootstrap_repeats має бути додатним")
    if train_start > train_end:
        raise SchemaError("Порівняння з індикатором: початок навчання пізніший за кінець")
    test_end = date(train_end.year + 1, 12, 31)
    con = duckdb.connect()
    try:
        con.execute("SET memory_limit = ?", [memory_limit])
        con.execute("SET threads = 2")
        con.execute("CREATE VIEW silver AS SELECT * FROM read_parquet('" + _path(silver_path) + "')")
        con.execute("CREATE VIEW bronze AS SELECT * FROM read_parquet('" + _path(bronze_path) + "')")
        con.execute("CREATE VIEW scores AS SELECT * FROM read_parquet('" + _path(scores_path) + "')")
        con.execute("CREATE VIEW labels AS SELECT * FROM read_parquet('" + _path(labels_path) + "')")
        # CPV у silver належить процедурі, а не позиції присудженого контракту: це проксі, не Cardinal R048.
        con.execute(
            """
            CREATE TEMP TABLE supplier_history AS
            SELECT supplier_id, count(DISTINCT id) AS n_processes,
                   count(DISTINCT cpv2) AS variety
            FROM silver
            WHERE regime_date BETWEEN ? AND ? AND disclosure = 'mandatory'
              AND supplier_id IS NOT NULL AND supplier_id <> ''
              AND cpv2 IS NOT NULL AND cpv2 <> '' AND list_count(supplier_ids) = 1
            GROUP BY supplier_id
            """,
            [train_start, train_end],
        )
        fence_rows = con.execute("SELECT variety FROM supplier_history WHERE n_processes >= 20").fetchall()
        varieties = [int(row[0]) for row in fence_rows]
        fence = r048_upper_fence(varieties)
        rows = con.execute(
            """
            SELECT s.tender_id, cast(l.primary_label AS INTEGER), cast(s.score_final AS DOUBLE),
                   cast(h.variety AS DOUBLE), cast(h.n_processes AS INTEGER)
            FROM scores s JOIN silver t ON t.id = s.tender_id
            JOIN labels l ON l.tender_id = s.tender_id
            LEFT JOIN supplier_history h ON h.supplier_id = t.supplier_id
                AND h.n_processes >= 20 AND list_count(t.supplier_ids) = 1
            WHERE t.regime_date > ? AND t.regime_date <= ? AND s.score_final IS NOT NULL
              AND l.primary_label IN (0, 1)
            ORDER BY s.tender_id
            """,
            [train_end, test_end],
        ).fetchall()
        if len({str(row[0]) for row in rows}) != len(rows):
            raise SchemaError("Порівняння з індикатором: дублікати tender_id у спільному міченому перетині")
        common_flags = [
            (row, flag)
            for row in rows
            if (flag := r048_proxy_flag(int(row[3]) if row[3] is not None else None, fence)) is not None
        ]
        common = [row for row, _ in common_flags]
        model_rows = [(str(row[0]), int(row[1]), float(row[2])) for row in common]
        proxy_rows = [(str(row[0]), int(row[1]), float(flag)) for row, flag in common_flags]
        # R018 визначений для open/selective і відомої кількості учасників. На конкурентній
        # сукупності фінального score немає, тому цей зріз не є head-to-head порівнянням.
        competitive = con.execute(
            """
            SELECT b.tender_id, cast(l.primary_label AS INTEGER),
                   b.procurement_method, b.number_of_tenderers
            FROM bronze b JOIN silver t ON t.id = b.tender_id
            JOIN labels l ON l.tender_id = b.tender_id
            WHERE t.regime_date > ? AND t.regime_date <= ? AND l.primary_label IN (0, 1)
            ORDER BY b.tender_id
            """,
            [train_end, test_end],
        ).fetchall()
        if len({str(row[0]) for row in competitive}) != len(competitive):
            raise SchemaError("Порівняння з індикатором: дублікати tender_id у конкурентному перетині")
        competitive_rows = [
            (str(row[0]), int(row[1]), float(flag))
            for row in competitive
            if (flag := r018_single_bid(row[2], int(row[3]) if row[3] is not None else None)) is not None
        ]
        competitive_count = con.execute(
            "SELECT count(*), count(b.number_of_tenderers) FROM bronze b "
            "JOIN silver t ON t.id = b.tender_id "
            "WHERE t.regime_date > ? AND t.regime_date <= ? "
            "AND b.procurement_method IN ('open', 'selective')",
            [train_end, test_end],
        ).fetchone()
        if competitive_count is None:
            raise SchemaError("Порівняння з індикатором: не вдалося порахувати конкурентну сукупність")
        n_competitive = int(competitive_count[0])
        n_competitive_defined = int(competitive_count[1])
        coverage = con.execute(
            """
            SELECT count(*), count(h.variety)
            FROM scores s JOIN silver t ON t.id = s.tender_id
            LEFT JOIN supplier_history h ON h.supplier_id = t.supplier_id
                AND h.n_processes >= 20 AND list_count(t.supplier_ids) = 1
            WHERE t.regime_date > ? AND t.regime_date <= ? AND s.score_final IS NOT NULL
            """,
            [train_end, test_end],
        ).fetchone()
        if coverage is None:
            raise SchemaError("Порівняння з індикатором: не вдалося порахувати покриття проксі")
        return {
            "baseline": "Cardinal R048-inspired CPV-of-tender proxy; R018 on competitive only",
            "sources": {"R048": CARDINAL_R048_SOURCE, "R018": CARDINAL_R018_SOURCE},
            "train_start": train_start.isoformat(),
            "train_end": train_end.isoformat(),
            "test_end": test_end.isoformat(),
            "label_policy": "primary_label",
            "proxy_note": (
                "R048 Cardinal використовує класифікації позицій активних присуджень. Тут доступний лише cpv2 "
                "процедури; тому оцінено окремий історичний проксі, не точну реалізацію Cardinal. "
                "Поріг Тьюкі й визначеність оцінено лише для постачальників із ≥20 обов'язкових "
                "процедур у вікні навчання; відкладене розкриття виключено."
            ),
            "comparison_note": "Обидві метрики на тому самому визначеному міченому перетині; P@k понад n не визначена.",
            "tie_note": (
                "Однакові бали впорядковано за tender_id, як у фінальному протоколі. "
                "R048-проксі та R018 бінарні: P@k усередині великої групи однакових балів залежить від цього tie-break."
            ),
            "selection_note": (
                "Мітки ДАСУ утворюють відібрану, не випадкову сукупність; оцінки не є популяційною precision."
            ),
            "n_scored_population": int(coverage[0]),
            "n_proxy_defined_population": int(coverage[1]) if fence is not None else 0,
            "n_proxy_undefined_population": int(coverage[0]) - (int(coverage[1]) if fence is not None else 0),
            "n_labeled_scored": len(rows),
            "n_labeled_common": len(common),
            "n_undefined_proxy_labeled": len(rows) - len(common),
            "coverage_labeled": len(common) / len(rows) if rows else None,
            "n_fence_suppliers": len(varieties),
            "r048_proxy_fence": fence,
            "n_r048_proxy_flagged_common": sum(flag == 1 for _, flag in common_flags),
            "same_cohort": {
                "final_scorer": _metrics(model_rows, seed, bootstrap_repeats),
                "r048_proxy": _metrics(proxy_rows, seed, bootstrap_repeats),
            },
            "competitive_r018": {
                "n_population": n_competitive,
                "n_defined_population": n_competitive_defined,
                "n_labeled": len(competitive_rows),
                "n_single_bid_labeled": sum(int(row[2]) for row in competitive_rows),
                "r018": _metrics(competitive_rows, seed, bootstrap_repeats),
                "final_scorer": None,
                "note": "Фінальний скорер визначений лише для неконкурентних процедур; пряме порівняння тут неможливе.",
            },
        }
    except duckdb.Error as exc:
        raise SchemaError(f"Порівняння з індикатором: помилка читання або розрахунку: {exc}") from exc
    finally:
        con.close()


def render_baseline_markdown(report: Mapping[str, Any]) -> str:
    """Створює таблицю лише з порівнюваних оцінок і окремий конкурентний зріз."""

    def cell(metrics: Mapping[str, Any], k: str) -> str:
        value = metrics.get("precision_at_k", {}).get(k)
        if not isinstance(value, int | float):
            return "—"
        interval = metrics.get("precision_at_k_ci", {}).get(k)
        if interval is None:
            return f"{value:.3f}"
        return f"{value:.3f} [{interval['low']:.3f}; {interval['high']:.3f}]"

    def lift(metrics: Mapping[str, Any], k: str) -> str:
        value = metrics.get("lift_at_k", {}).get(k)
        return f"{value:.2f}" if isinstance(value, int | float) else "—"

    shared = report["same_cohort"]
    lines = [
        "# Порівняння з літературним індикатором",
        "",
        str(report["proxy_note"]),
        "",
        f"Мічених scored: {report['n_labeled_scored']}; спільний визначений зріз: {report['n_labeled_common']}; "
        f"невизначений проксі: {report['n_undefined_proxy_labeled']}.",
        f"У всій скорованій популяції проксі не визначений на "
        f"{report['n_proxy_undefined_population']} із {report['n_scored_population']} процедур.",
        "",
        "| Модель | P@100 (95 % ДІ) | Lift@100 | P@500 (95 % ДІ) | Lift@500 | P@1000 (95 % ДІ) | Lift@1000 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in shared.items():
        lines.append(
            f"| {name} | {cell(metrics, '100')} | {lift(metrics, '100')} | "
            f"{cell(metrics, '500')} | {lift(metrics, '500')} | "
            f"{cell(metrics, '1000')} | {lift(metrics, '1000')} |"
        )
    lines.extend(
        [
            "",
            "ROC-AUC, AP, точні інтервали та provenance наведено в `reports/metrics/baseline_comparison.json`.",
            str(report["tie_note"]),
            str(report["selection_note"]),
            "",
            "## Конкурентний зріз",
            "",
            str(report["competitive_r018"]["note"]),
            f"R018: {report['competitive_r018']['n_labeled']} мічених із "
            f"{report['competitive_r018']['n_population']} конкурентних процедур; "
            f"визначений на {report['competitive_r018']['n_defined_population']} процедурах.",
            "",
            "| Індикатор | P@100 (95 % ДІ) | Lift@100 | P@500 (95 % ДІ) | Lift@500 | P@1000 (95 % ДІ) | Lift@1000 |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| R018 | {cell(report['competitive_r018']['r018'], '100')} | "
            f"{lift(report['competitive_r018']['r018'], '100')} | "
            f"{cell(report['competitive_r018']['r018'], '500')} | "
            f"{lift(report['competitive_r018']['r018'], '500')} | "
            f"{cell(report['competitive_r018']['r018'], '1000')} | "
            f"{lift(report['competitive_r018']['r018'], '1000')} |",
            "",
        ]
    )
    return "\n".join(lines)
