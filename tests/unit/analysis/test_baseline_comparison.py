from datetime import date
from pathlib import Path

import polars as pl
import pytest
from pytest import MonkeyPatch

from varta.core.exceptions import SchemaError
from varta.services.analysis import baseline_comparison
from varta.services.analysis.baseline_comparison import compute_baseline_comparison

_START = date(2022, 10, 19)
_END = date(2024, 12, 31)


def _row(
    name: str, supplier: str, when: date, cpv: str, disclosure: str = "mandatory", suppliers: list[str] | None = None
) -> dict[str, object]:
    return {
        "id": name,
        "supplier_id": supplier,
        "supplier_ids": suppliers or [supplier],
        "regime_date": when,
        "cpv2": cpv,
        "disclosure": disclosure,
    }


def _files(
    root: Path,
    silver: list[dict[str, object]],
    bronze: list[dict[str, object]],
    scores: list[dict[str, object]],
    labels: list[dict[str, object]],
) -> tuple[Path, Path, Path, Path]:
    paths = root / "silver.parquet", root / "bronze.parquet", root / "scores.parquet", root / "labels.parquet"
    for path, rows in zip(paths, (silver, bronze, scores, labels), strict=True):
        pl.DataFrame(rows).write_parquet(path)
    return paths


def test_baseline_metrics_when_shared_cohort_available_then_precision_and_coverage_are_exact(tmp_path: Path) -> None:
    silver = [
        _row(f"old-{supplier}-{i}", supplier, date(2024, 1, 1), f"{i % variety + 1:02d}")
        for supplier, variety in (("A", 1), ("B", 2), ("C", 3), ("D", 10))
        for i in range(20)
    ]
    silver += [_row(f"old-Z-{i}", "Z", date(2022, 5, 1), "09", "deferred") for i in range(20)]
    silver += [_row(f"old-W-{i}", "W", date(2022, 10, 18), "09") for i in range(20)]
    silver.append(_row("old-E", "E", date(2024, 1, 1), "09"))
    scored = [(f"new-A-{i}", "A", 0, 0.9) for i in range(100)] + [(f"new-D-{i}", "D", 1, 0.1) for i in range(100)]
    scored += [(f"new-{supplier}", supplier, 0, 0.3) for supplier in ("E", "Z", "W")]
    scored.append(("new-multi", "A", 0, 0.3))
    silver += [
        _row(name, supplier, date(2025, 3, 1), "01", suppliers=["A", "C"] if name == "new-multi" else None)
        for name, supplier, _, _ in scored
    ]
    paths = _files(
        tmp_path,
        silver,
        [{"tender_id": "new-A-0", "year": 2025, "procurement_method": "limited", "number_of_tenderers": 1}],
        [{"tender_id": name, "score_final": score} for name, _, _, score in scored],
        [{"tender_id": name, "primary_label": label} for name, _, label, _ in scored],
    )
    report = compute_baseline_comparison(*paths, train_start=_START, train_end=_END, seed=7, bootstrap_repeats=3)

    assert report["n_labeled_scored"] == 204
    assert report["n_labeled_common"] == 200
    assert report["n_proxy_defined_population"] == 200
    assert report["n_fence_suppliers"] == 4
    assert report["n_r048_proxy_flagged_common"] == 100
    assert report["same_cohort"]["final_scorer"]["precision_at_k"]["100"] == 0.0
    assert report["same_cohort"]["r048_proxy"]["precision_at_k"]["100"] == 1.0


def test_baseline_metrics_when_fence_undefined_then_proxy_coverage_is_zero(tmp_path: Path) -> None:
    silver = [
        _row(f"old-{supplier}-{i}", supplier, date(2024, 1, 1), "01") for supplier in ("A", "B") for i in range(20)
    ]
    silver.append(_row("new-A", "A", date(2025, 1, 1), "01"))
    paths = _files(
        tmp_path,
        silver,
        [{"tender_id": "new-A", "year": 2025, "procurement_method": "limited", "number_of_tenderers": 1}],
        [{"tender_id": "new-A", "score_final": 0.9}],
        [{"tender_id": "new-A", "primary_label": 1}],
    )
    report = compute_baseline_comparison(*paths, train_start=_START, train_end=_END, seed=7, bootstrap_repeats=2)
    assert report["r048_proxy_fence"] is None
    assert report["n_proxy_defined_population"] == 0
    assert report["n_labeled_common"] == 0


def test_competitive_cohort_when_bronze_year_differs_then_date_and_domain_rule_apply(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    cases = [(f"single-{i}", 1, 1) for i in range(100)] + [(f"double-{i}", 2, 0) for i in range(100)]
    cases += [("missing", None, 0), ("limited", 1, 0)]
    silver = [_row(name, "S", date(2025, 2, 1), "01") for name, _, _ in cases]
    bronze = [
        {
            "tender_id": name,
            "year": 2020,
            "procurement_method": "limited" if name == "limited" else "open",
            "number_of_tenderers": count,
        }
        for name, count, _ in cases
    ]
    paths = _files(
        tmp_path,
        silver,
        bronze,
        [{"tender_id": "single-0", "score_final": 0.5}],
        [{"tender_id": name, "primary_label": label} for name, _, label in cases],
    )
    calls: list[tuple[str | None, int | None]] = []
    original = baseline_comparison.r018_single_bid

    def tracked(method: str | None, count: int | None) -> int | None:
        calls.append((method, count))
        return original(method, count)

    monkeypatch.setattr(baseline_comparison, "r018_single_bid", tracked)
    report = compute_baseline_comparison(*paths, train_start=_START, train_end=_END, seed=7, bootstrap_repeats=3)
    assert report["competitive_r018"]["n_population"] == 201
    assert report["competitive_r018"]["n_defined_population"] == 200
    assert report["competitive_r018"]["n_labeled"] == 200
    assert report["competitive_r018"]["r018"]["precision_at_k"]["100"] == 1.0
    assert ("open", None) in calls
    assert ("limited", 1) in calls


def test_baseline_metrics_when_tender_id_duplicated_in_scores_then_schema_error(tmp_path: Path) -> None:
    silver = [_row("new-A", "A", date(2025, 1, 1), "01")]
    paths = _files(
        tmp_path,
        silver,
        [{"tender_id": "new-A", "year": 2025, "procurement_method": "open", "number_of_tenderers": 1}],
        [{"tender_id": "new-A", "score_final": 0.9}, {"tender_id": "new-A", "score_final": 0.8}],
        [{"tender_id": "new-A", "primary_label": 1}],
    )

    with pytest.raises(SchemaError):
        compute_baseline_comparison(*paths, train_start=_START, train_end=_END, seed=7, bootstrap_repeats=2)


def test_baseline_metrics_when_train_window_inverted_then_schema_error(tmp_path: Path) -> None:
    silver = [_row("new-A", "A", date(2025, 1, 1), "01")]
    paths = _files(
        tmp_path,
        silver,
        [{"tender_id": "new-A", "year": 2025, "procurement_method": "open", "number_of_tenderers": 1}],
        [{"tender_id": "new-A", "score_final": 0.9}],
        [{"tender_id": "new-A", "primary_label": 1}],
    )

    with pytest.raises(SchemaError):
        compute_baseline_comparison(*paths, train_start=_END, train_end=_START, seed=7, bootstrap_repeats=2)
