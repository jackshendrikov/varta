import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from varta.core.exceptions import ManualReviewError, SchemaError
from varta.services.analysis.manual_review import (
    PRECISION_KS,
    _top_contributors,
    compute_manual_review,
    export_blind_review,
    export_context_reenrichment,
)

_SEED = 42

_MART_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "tender_id": pl.String,
    "tender_code": pl.String,
    "published_date": pl.Date,
    "procurement_method_type": pl.String,
    "category": pl.String,
    "cpv5": pl.String,
    "region": pl.String,
    "buyer_id": pl.String,
    "buyer_name": pl.String,
    "supplier_name": pl.String,
    "supplier_name_masked": pl.Boolean,
    "tender_value": pl.Decimal(18, 2),
    "award_value": pl.Decimal(18, 2),
    "currency": pl.String,
    "cause_title": pl.String,
    "disclosure": pl.String,
    "score_final": pl.Float64,
    "indicators": pl.String,
}


def _explanation_json(**contributions: float) -> str:
    """Колонка indicators у контракті розкладки log-odds: base_value + Σвнесків == raw_score."""
    base_value = -1.0
    return json.dumps(
        {
            "model_id": "additive_context",
            "explanation_space": "log_odds",
            "base_value": base_value,
            "raw_score": base_value + sum(contributions.values()),
            "output_link": "sigmoid",
            "contributions": {
                name: {"value": 1.0, "contribution": value, "observed": True} for name, value in contributions.items()
            },
        },
        sort_keys=True,
    )


def _row(tender_id: str, score_final: float | None, **overrides: Any) -> dict[str, Any]:
    """Мінімальний рядок mart_tender, потрібний для вивантаження ручної перевірки."""
    base: dict[str, Any] = {
        "tender_id": tender_id,
        "tender_code": f"UA-{tender_id}",
        "published_date": date(2024, 1, 1),
        "procurement_method_type": "reporting",
        "category": "A",
        "cpv5": "45000",
        "region": "Київська область",
        "buyer_id": f"B{tender_id}",
        "buyer_name": "Тестовий замовник",
        "supplier_name": "Тестовий постачальник",
        "supplier_name_masked": False,
        "tender_value": Decimal("100000.00"),
        "award_value": Decimal("100000.00"),
        "currency": "UAH",
        "cause_title": None,
        "disclosure": "mandatory",
        "score_final": score_final,
        "indicators": _explanation_json(log_amount=0.4, december_weight=-0.2),
    }
    base.update(overrides)
    return base


def _write_mart(tmp_path: Path, *rows: dict[str, Any]) -> Path:
    """Матеріалізує синтетичний зріз gold/mart_tender.parquet зі схемою export_blind_review."""
    path = tmp_path / "mart_tender.parquet"
    pl.DataFrame(list(rows), schema=_MART_SCHEMA).write_parquet(path)
    return path


def test_export_blind_review_when_mart_missing_then_schema_error(tmp_path: Path) -> None:
    with pytest.raises(SchemaError):
        export_blind_review(tmp_path / "absent.parquet", top_n=3, control_n=2, seed=_SEED)


def test_export_blind_review_when_columns_missing_then_schema_error(tmp_path: Path) -> None:
    path = tmp_path / "mart_tender.parquet"
    pl.DataFrame({"tender_id": ["1"]}, schema={"tender_id": pl.String}).write_parquet(path)

    with pytest.raises(SchemaError):
        export_blind_review(path, top_n=3, control_n=2, seed=_SEED)


def test_export_blind_review_when_control_pool_too_small_then_manual_review_error(tmp_path: Path) -> None:
    path = _write_mart(tmp_path, _row("1", 0.9), _row("2", 0.8))

    with pytest.raises(ManualReviewError):
        export_blind_review(path, top_n=1, control_n=5, seed=_SEED)


def test_export_blind_review_when_enough_rows_then_groups_sized_correctly(tmp_path: Path) -> None:
    rows = [_row(str(i), float(i)) for i in range(10)]
    path = _write_mart(tmp_path, *rows)

    export = export_blind_review(path, top_n=3, control_n=2, seed=_SEED)

    assert export.total_scored_rows == 10
    assert export.blind_frame.height == 5
    assert export.key_frame.height == 5
    assert set(export.key_frame.get_column("review_id").to_list()) == {1, 2, 3, 4, 5}
    assert export.key_frame.get_column("group").value_counts().sort("group").get_column("count").to_list() == [2, 3]


def test_export_blind_review_when_built_then_blind_frame_hides_score_and_group(tmp_path: Path) -> None:
    rows = [_row(str(i), float(i)) for i in range(10)]
    path = _write_mart(tmp_path, *rows)

    export = export_blind_review(path, top_n=3, control_n=2, seed=_SEED)

    leaking_columns = {"score_final", "rank", "group", "indicators", "top_contributors"}
    assert leaking_columns.isdisjoint(export.blind_frame.columns)
    for column in ("verdict", "reviewer", "reviewed_at", "note"):
        assert export.blind_frame.get_column(column).null_count() == export.blind_frame.height


def test_export_blind_review_when_same_seed_then_deterministic(tmp_path: Path) -> None:
    rows = [_row(str(i), float(i)) for i in range(20)]
    path = _write_mart(tmp_path, *rows)

    first = export_blind_review(path, top_n=5, control_n=3, seed=_SEED)
    second = export_blind_review(path, top_n=5, control_n=3, seed=_SEED)

    assert first.key_frame.equals(second.key_frame)
    assert first.blind_frame.equals(second.blind_frame)


def test_export_blind_review_when_top_group_then_rank_matches_score_order(tmp_path: Path) -> None:
    rows = [_row(str(i), float(i)) for i in range(10)]
    path = _write_mart(tmp_path, *rows)

    export = export_blind_review(path, top_n=3, control_n=2, seed=_SEED)

    top_key = export.key_frame.filter(pl.col("group") == "top").sort("rank")
    assert top_key.get_column("tender_id").to_list() == ["9", "8", "7"]
    assert top_key.get_column("rank").to_list() == [1, 2, 3]
    control_key = export.key_frame.filter(pl.col("group") == "control")
    assert control_key.get_column("rank").is_null().all()


def test_export_blind_review_when_scores_tie_then_top_list_breaks_tie_by_tender_id(tmp_path: Path) -> None:
    # Arrange: три процедури з однаковим балом 0,9 при top_n=2 - від порядку в зв'язці залежить сам
    # склад топу, а отже й вибірка на ручну перевірку. Єдиний tie-break замороженого протоколу оцінки моделей:
    # бал спадає, за рівних балів tender_id зростає, тож беруться "1" і "2", а не "3".
    rows = [_row("3", 0.9), _row("1", 0.9), _row("2", 0.9), *(_row(str(i), 0.1) for i in range(4, 10))]
    path = _write_mart(tmp_path, *rows)

    export = export_blind_review(path, top_n=2, control_n=2, seed=_SEED)

    top_key = export.key_frame.filter(pl.col("group") == "top").sort("rank")
    assert top_key.get_column("tender_id").to_list() == ["1", "2"]


def test_top_contributors_when_indicators_json_then_top_three_by_abs_contribution() -> None:
    # Arrange: внески -1,0 / +0,9 / +0,1 / +0,05 - за модулем це b, d, a, і лише c не входить у трійку.
    # base_value і raw_score лежать на тому самому рівні, що й contributions, але ознаками не є.
    indicators = _explanation_json(a=0.1, b=-1.0, c=0.05, d=0.9)

    assert _top_contributors(indicators) == "b=-1.000; d=+0.900; a=+0.100"


def test_top_contributors_when_explanation_has_no_contributions_then_manual_review_error() -> None:
    # Arrange: плоска форма розкладки до зміни контракту - ітерація по ключах верхнього рівня
    # натикалася тут на base_value: float і падала нетипізованим TypeError
    indicators = json.dumps({"model_id": "additive_context", "base_value": -1.0, "raw_score": -0.95})

    with pytest.raises(ManualReviewError, match="contributions"):
        _top_contributors(indicators)


def test_top_contributors_when_contribution_is_not_a_number_then_manual_review_error() -> None:
    # Arrange: ознака є, але її внесок не число - ранжування за модулем на такому вході невизначене
    indicators = json.dumps({"contributions": {"a": {"value": 1.0, "observed": True}}})

    with pytest.raises(ManualReviewError, match="'a'"):
        _top_contributors(indicators)


def test_top_contributors_when_indicators_json_is_malformed_then_manual_review_error() -> None:
    with pytest.raises(ManualReviewError, match="JSON"):
        _top_contributors("{not json")


def test_export_blind_review_when_indicators_have_pre_contract_shape_then_manual_review_error(tmp_path: Path) -> None:
    # Arrange: вітрина, побудована попереднім контрактом розкладки, має зупинити вивантаження
    # типізованою помилкою, а не впасти всередині обчислення колонки top_contributors
    flat = json.dumps({"a": {"value": 1.0, "weight": 0.1, "contribution": 0.1}})
    rows = [_row(str(i), float(i), indicators=flat) for i in range(10)]
    path = _write_mart(tmp_path, *rows)

    with pytest.raises(ManualReviewError, match="contributions"):
        export_blind_review(path, top_n=3, control_n=2, seed=_SEED)


def _key_row(
    review_id: int, group: str, rank: int | None, score_final: float, buyer_id: str, cpv5: str = "45000"
) -> dict[str, Any]:
    return {
        "review_id": review_id,
        "tender_id": f"T{review_id}",
        "group": group,
        "rank": rank,
        "score_final": score_final,
        "buyer_id": buyer_id,
        "cpv5": cpv5,
        "top_contributors": "",
    }


def _write_key(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "manual_review_key.csv"
    pl.DataFrame(rows).write_csv(path)
    return path


def _write_review(tmp_path: Path, verdicts: dict[int, str | None]) -> Path:
    """Матеріалізує заповнений сліпий CSV: review_id у зворотному порядку, як після реального перемішування."""
    review_ids = sorted(verdicts, reverse=True)
    path = tmp_path / "manual_review.csv"
    pl.DataFrame({"review_id": review_ids, "verdict": [verdicts[i] for i in review_ids]}).write_csv(path)
    return path


def _pattern_top_rows(
    n_confirmed_1: int, n_not_confirmed: int, n_confirmed_2: int, n_insufficient: int
) -> tuple[list[dict[str, Any]], dict[int, str | None]]:
    """60 (за замовчуванням) рядків топу з унікальними buyer_id - для тестів точності/меж без ефекту дублювання."""
    key_rows: list[dict[str, Any]] = []
    verdicts: dict[int, str | None] = {}
    review_id = 1
    rank = 1
    blocks = (
        (n_confirmed_1, "risk_confirmed"),
        (n_not_confirmed, "risk_not_confirmed"),
        (n_confirmed_2, "risk_confirmed"),
        (n_insufficient, "insufficient_info"),
    )
    for count, verdict in blocks:
        for _ in range(count):
            key_rows.append(_key_row(review_id, "top", rank, score_final=100.0 - rank, buyer_id=f"B{rank}"))
            verdicts[review_id] = verdict
            review_id += 1
            rank += 1
    return key_rows, verdicts


def _control_rows(start_review_id: int, verdicts_list: list[str]) -> tuple[list[dict[str, Any]], dict[int, str]]:
    key_rows = []
    verdicts = {}
    review_id = start_review_id
    for i, verdict in enumerate(verdicts_list):
        key_rows.append(_key_row(review_id, "control", None, score_final=1.0, buyer_id=f"C{i}"))
        verdicts[review_id] = verdict
        review_id += 1
    return key_rows, verdicts


def test_compute_manual_review_when_review_file_missing_then_schema_error(tmp_path: Path) -> None:
    key_path = _write_key(tmp_path, [_key_row(1, "top", 1, 1.0, "B1")])

    with pytest.raises(SchemaError):
        compute_manual_review(tmp_path / "absent.csv", key_path)


def test_compute_manual_review_when_key_file_missing_then_schema_error(tmp_path: Path) -> None:
    review_path = _write_review(tmp_path, {1: "risk_confirmed"})

    with pytest.raises(SchemaError):
        compute_manual_review(review_path, tmp_path / "absent.csv")


def test_compute_manual_review_when_key_column_missing_then_schema_error(tmp_path: Path) -> None:
    key_path = tmp_path / "manual_review_key.csv"
    pl.DataFrame({"review_id": [1]}).write_csv(key_path)
    review_path = _write_review(tmp_path, {1: "risk_confirmed"})

    with pytest.raises(SchemaError):
        compute_manual_review(review_path, key_path)


def test_compute_manual_review_when_invalid_verdict_then_manual_review_error(tmp_path: Path) -> None:
    top_rows, top_verdicts = _pattern_top_rows(60, 0, 0, 0)
    control_rows, control_verdicts = _control_rows(61, ["risk_confirmed"])
    key_path = _write_key(tmp_path, top_rows + control_rows)
    top_verdicts[1] = "definitely_a_violation"
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})

    with pytest.raises(ManualReviewError):
        compute_manual_review(review_path, key_path)


def test_compute_manual_review_when_fewer_than_min_top_reviewed_then_manual_review_error(tmp_path: Path) -> None:
    top_rows, top_verdicts = _pattern_top_rows(59, 0, 0, 0)
    top_rows.append(_key_row(60, "top", 60, 1.0, "B60"))  # review_id 60 лишається без вердикту
    control_rows, control_verdicts = _control_rows(61, ["risk_confirmed"])
    key_path = _write_key(tmp_path, top_rows + control_rows)
    review_path = _write_review(tmp_path, {**top_verdicts, 60: None, **control_verdicts})

    with pytest.raises(ManualReviewError):
        compute_manual_review(review_path, key_path)


def test_compute_manual_review_when_control_not_fully_reviewed_then_manual_review_error(tmp_path: Path) -> None:
    top_rows, top_verdicts = _pattern_top_rows(60, 0, 0, 0)
    control_rows, control_verdicts = _control_rows(61, ["risk_confirmed", "risk_not_confirmed"])
    key_path = _write_key(tmp_path, top_rows + control_rows)
    control_verdicts[62] = None
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})

    with pytest.raises(ManualReviewError):
        compute_manual_review(review_path, key_path)


def test_compute_manual_review_when_known_verdicts_then_precision_and_lift_match_expected(tmp_path: Path) -> None:
    # ранг 1-10 confirmed, 11-25 not_confirmed, 26-50 confirmed, 51-60 insufficient_info
    top_rows, top_verdicts = _pattern_top_rows(10, 15, 25, 10)
    # контроль: 2 з 20 confirmed -> базова частка 0.10
    control_verdicts_list = ["risk_confirmed"] * 2 + ["risk_not_confirmed"] * 18
    control_rows, control_verdicts = _control_rows(61, control_verdicts_list)
    key_path = _write_key(tmp_path, top_rows + control_rows)
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})

    report = compute_manual_review(review_path, key_path, ks=PRECISION_KS)

    assert report.n_top_reviewed == 60
    assert report.n_control_reviewed == 20
    assert report.precision_lower == pytest.approx(35 / 60)
    assert report.precision_upper == pytest.approx(45 / 60)
    assert report.top_insufficient_share == pytest.approx(10 / 60)
    assert report.reliable is True
    assert report.base_rate_lower == pytest.approx(2 / 20)
    assert report.base_rate_upper == pytest.approx(2 / 20)
    assert report.lift_lower == pytest.approx((35 / 60) / (2 / 20))
    assert report.lift_upper == pytest.approx((45 / 60) / (2 / 20))
    assert report.precision_at_k["10"] == {"n": 10, "lower": pytest.approx(1.0), "upper": pytest.approx(1.0)}
    assert report.precision_at_k["25"] == {"n": 25, "lower": pytest.approx(0.4), "upper": pytest.approx(0.4)}
    assert report.precision_at_k["50"] == {"n": 50, "lower": pytest.approx(0.7), "upper": pytest.approx(0.7)}


def test_compute_manual_review_when_all_top_insufficient_then_unreliable(tmp_path: Path) -> None:
    top_rows, top_verdicts = _pattern_top_rows(0, 0, 0, 60)
    control_rows, control_verdicts = _control_rows(61, ["risk_not_confirmed"] * 5)
    key_path = _write_key(tmp_path, top_rows + control_rows)
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})

    report = compute_manual_review(review_path, key_path)

    assert report.precision_lower == pytest.approx(0.0)
    assert report.precision_upper == pytest.approx(1.0)
    assert report.top_insufficient_share == pytest.approx(1.0)
    assert report.reliable is False


def test_compute_manual_review_when_control_has_zero_confirmed_and_zero_insufficient_then_lift_undefined(
    tmp_path: Path,
) -> None:
    top_rows, top_verdicts = _pattern_top_rows(60, 0, 0, 0)
    control_rows, control_verdicts = _control_rows(61, ["risk_not_confirmed"] * 5)
    key_path = _write_key(tmp_path, top_rows + control_rows)
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})

    report = compute_manual_review(review_path, key_path)

    assert report.base_rate_lower == pytest.approx(0.0)
    assert report.base_rate_upper == pytest.approx(0.0)
    assert report.lift_lower is None
    assert report.lift_upper is None


def test_compute_manual_review_when_buyer_dominates_top_then_dedup_precision_differs_from_raw(tmp_path: Path) -> None:
    key_rows: list[dict[str, Any]] = []
    verdicts: dict[int, str | None] = {}
    review_id = 1
    # ранги 1-10: один замовник, одна серія (cpv 11111), усі confirmed
    for rank in range(1, 11):
        key_rows.append(_key_row(review_id, "top", rank, 100.0 - rank, "DOM", cpv5="11111"))
        verdicts[review_id] = "risk_confirmed"
        review_id += 1
    # ранги 11-20: той самий замовник, інша серія (cpv 22222), усі confirmed
    for rank in range(11, 21):
        key_rows.append(_key_row(review_id, "top", rank, 100.0 - rank, "DOM", cpv5="22222"))
        verdicts[review_id] = "risk_confirmed"
        review_id += 1
    # ранги 21-30: унікальні замовники, confirmed
    for rank in range(21, 31):
        key_rows.append(_key_row(review_id, "top", rank, 100.0 - rank, f"UNQ{rank}", cpv5="99999"))
        verdicts[review_id] = "risk_confirmed"
        review_id += 1
    # ранги 31-60: унікальні замовники, not_confirmed
    for rank in range(31, 61):
        key_rows.append(_key_row(review_id, "top", rank, 100.0 - rank, f"UNQ{rank}", cpv5="99999"))
        verdicts[review_id] = "risk_not_confirmed"
        review_id += 1
    control_rows, control_verdicts = _control_rows(review_id, ["risk_confirmed"] * 2 + ["risk_not_confirmed"] * 3)

    key_path = _write_key(tmp_path, key_rows + control_rows)
    review_path = _write_review(tmp_path, {**verdicts, **control_verdicts})

    report = compute_manual_review(review_path, key_path)

    assert report.n_unique_buyer_id == 41  # DOM + 40 унікальних UNQ
    assert report.largest_buyer_share == pytest.approx(20 / 60)
    assert report.n_unique_series_proxy == 42  # (DOM,11111) + (DOM,22222) + 40 унікальних UNQ
    assert report.precision_lower == pytest.approx(30 / 60)  # сира точність: 10+10+10 confirmed із 60
    assert report.dedup_precision_lower == pytest.approx(12 / 42)  # 1+1+10 confirmed груп із 42
    assert report.n_dedup_reviewed == 42


def test_compute_manual_review_when_control_has_confirmed_and_insufficient_then_lift_bounds_are_crossed(
    tmp_path: Path,
) -> None:
    # Arrange: топ 30 confirmed + 20 not_confirmed + 10 insufficient -> точність 0,50-0,6667;
    # контроль 2 confirmed + 5 insufficient + 13 not_confirmed -> базова частка 0,10-0,35.
    # Обидві межі контролю різні, тому симетрична пара (lower/lower, upper/upper) дала б
    # 5,00 і 1,90 - нижня межа більша за верхню.
    top_rows, top_verdicts = _pattern_top_rows(30, 20, 0, 10)
    control_verdicts_list = ["risk_confirmed"] * 2 + ["insufficient_info"] * 5 + ["risk_not_confirmed"] * 13
    control_rows, control_verdicts = _control_rows(61, control_verdicts_list)
    key_path = _write_key(tmp_path, top_rows + control_rows)
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})

    report = compute_manual_review(review_path, key_path)

    assert report.precision_lower == pytest.approx(0.5)
    assert report.precision_upper == pytest.approx(0.6666666666666666)
    assert report.base_rate_lower == pytest.approx(0.1)
    assert report.base_rate_upper == pytest.approx(0.35)
    assert report.control_insufficient_share == pytest.approx(0.25)
    assert report.lift_lower == pytest.approx(1.4285714285714286)  # 0,50 / 0,35
    assert report.lift_upper == pytest.approx(6.666666666666667)  # 0,6667 / 0,10
    assert report.lift_lower is not None
    assert report.lift_upper is not None
    assert report.lift_lower <= report.lift_upper


def test_compute_manual_review_when_control_undefined_and_top_defined_then_both_lift_bounds_none(
    tmp_path: Path,
) -> None:
    # Arrange: контроль без жодного confirmed і без insufficient_info -> обидві межі базової
    # частки нульові, тоді як точність топу визначена (40 з 60)
    top_rows, top_verdicts = _pattern_top_rows(40, 20, 0, 0)
    control_rows, control_verdicts = _control_rows(61, ["risk_not_confirmed"] * 20)
    key_path = _write_key(tmp_path, top_rows + control_rows)
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})

    report = compute_manual_review(review_path, key_path)

    assert report.precision_lower == pytest.approx(0.6666666666666666)
    assert report.precision_upper == pytest.approx(0.6666666666666666)
    assert report.base_rate_lower == pytest.approx(0.0)
    assert report.base_rate_upper == pytest.approx(0.0)
    assert report.lift_lower is None
    assert report.lift_upper is None


def test_compute_manual_review_when_key_rows_reordered_then_key_hash_unchanged(tmp_path: Path) -> None:
    top_rows, top_verdicts = _pattern_top_rows(60, 0, 0, 0)
    control_rows, control_verdicts = _control_rows(61, ["risk_confirmed"] * 2 + ["risk_not_confirmed"] * 3)
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})
    straight_path = _write_key(tmp_path / "straight", top_rows + control_rows)
    reversed_path = _write_key(tmp_path / "reversed", list(reversed(top_rows + control_rows)))

    straight = compute_manual_review(review_path, straight_path)
    reversed_report = compute_manual_review(review_path, reversed_path)

    assert len(straight.key_hash) == 64
    assert straight.key_hash == straight.key_hash.lower()
    assert straight.key_hash == reversed_report.key_hash


def test_compute_manual_review_when_key_tender_id_changed_then_key_hash_differs(tmp_path: Path) -> None:
    top_rows, top_verdicts = _pattern_top_rows(60, 0, 0, 0)
    control_rows, control_verdicts = _control_rows(61, ["risk_confirmed"] * 2 + ["risk_not_confirmed"] * 3)
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})
    original_path = _write_key(tmp_path / "original", top_rows + control_rows)
    patched_rows = [{**row, "tender_id": "T999"} if row["review_id"] == 7 else row for row in top_rows + control_rows]
    patched_path = _write_key(tmp_path / "patched", patched_rows)

    original = compute_manual_review(review_path, original_path)
    patched = compute_manual_review(review_path, patched_path)

    assert original.key_hash != patched.key_hash


def test_compute_manual_review_when_control_mostly_insufficient_then_only_control_unreliable(tmp_path: Path) -> None:
    # Arrange: у топі жодного insufficient_info (частка 0), у контролі 10 з 20 (частка 0,50 > 0,30)
    top_rows, top_verdicts = _pattern_top_rows(30, 30, 0, 0)
    control_verdicts_list = ["risk_confirmed"] * 2 + ["insufficient_info"] * 10 + ["risk_not_confirmed"] * 8
    control_rows, control_verdicts = _control_rows(61, control_verdicts_list)
    key_path = _write_key(tmp_path, top_rows + control_rows)
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})

    report = compute_manual_review(review_path, key_path)

    assert report.top_insufficient_share == pytest.approx(0.0)
    assert report.control_insufficient_share == pytest.approx(0.5)
    assert report.reliable is True
    assert report.control_reliable is False


def test_compute_manual_review_when_top_mostly_insufficient_then_only_top_unreliable(tmp_path: Path) -> None:
    # Arrange: дзеркальний випадок - 40 з 60 у топі insufficient_info, контроль заповнений повністю
    top_rows, top_verdicts = _pattern_top_rows(10, 10, 0, 40)
    control_rows, control_verdicts = _control_rows(61, ["risk_confirmed"] * 2 + ["risk_not_confirmed"] * 18)
    key_path = _write_key(tmp_path, top_rows + control_rows)
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})

    report = compute_manual_review(review_path, key_path)

    assert report.top_insufficient_share == pytest.approx(40 / 60)
    assert report.control_insufficient_share == pytest.approx(0.0)
    assert report.reliable is False
    assert report.control_reliable is True


def test_compute_manual_review_when_report_built_then_metrics_expose_key_hash_and_control_reliable(
    tmp_path: Path,
) -> None:
    top_rows, top_verdicts = _pattern_top_rows(60, 0, 0, 0)
    control_rows, control_verdicts = _control_rows(61, ["risk_confirmed"] * 2 + ["risk_not_confirmed"] * 3)
    key_path = _write_key(tmp_path, top_rows + control_rows)
    review_path = _write_review(tmp_path, {**top_verdicts, **control_verdicts})

    metrics = compute_manual_review(review_path, key_path).as_metrics()

    assert metrics["key_hash"] == compute_manual_review(review_path, key_path).key_hash
    assert metrics["control_reliable"] is True


_CONTEXT_FIELDS: tuple[str, ...] = (
    "published_date",
    "procurement_method_type",
    "category",
    "cpv5",
    "region",
    "buyer_name",
    "supplier_name",
    "supplier_name_masked",
    "tender_value",
    "award_value",
    "currency",
    "cause_title",
    "disclosure",
)


def _blind_row(review_id: int, verdict: str, blank: tuple[str, ...] = ()) -> dict[str, Any]:
    """Рядок сліпого CSV: поля з blank порожні, решта заповнені (значення для порівняння неістотні)."""
    row: dict[str, Any] = {"review_id": review_id, "verdict": verdict}
    for name in _CONTEXT_FIELDS:
        row[name] = "" if name in blank else "заповнено"
    return row


def _write_blind_review(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "manual_review.csv"
    pl.DataFrame(rows).write_csv(path)
    return path


def test_export_context_reenrichment_when_mart_fills_blank_field_then_row_is_listed(tmp_path: Path) -> None:
    # Arrange: у T1 вітрина вже має cause_title, у T2 підстава відсутня в обох джерелах
    mart_path = _write_mart(tmp_path, _row("T1", 0.9, cause_title="Відсутність конкуренції"), _row("T2", 0.8))
    key_path = _write_key(tmp_path, [_key_row(1, "top", 1, 0.9, "B1"), _key_row(2, "top", 2, 0.8, "B2")])
    review_path = _write_blind_review(
        tmp_path,
        [
            _blind_row(1, "insufficient_info", blank=("cause_title",)),
            _blind_row(2, "insufficient_info", blank=("cause_title",)),
        ],
    )
    out_path = tmp_path / "manual_review_reenrichment.csv"

    result = export_context_reenrichment(key_path, mart_path, review_path, out_path)

    assert result.n_insufficient == 2
    assert result.n_rows_recovered == 1
    assert result.frame.to_dicts() == [
        {
            "review_id": 1,
            "tender_id": "T1",
            "field": "cause_title",
            "review_value": "",
            "mart_value": "Відсутність конкуренції",
        }
    ]
    assert pl.read_csv(out_path).height == 1


def test_export_context_reenrichment_when_verdict_is_not_insufficient_then_row_ignored(tmp_path: Path) -> None:
    # Arrange: підстава з'явилася у вітрині, але рецензент уже виніс висновок - добирати нема чого
    mart_path = _write_mart(tmp_path, _row("T1", 0.9, cause_title="Відсутність конкуренції"))
    key_path = _write_key(tmp_path, [_key_row(1, "top", 1, 0.9, "B1")])
    review_path = _write_blind_review(tmp_path, [_blind_row(1, "risk_confirmed", blank=("cause_title",))])
    out_path = tmp_path / "manual_review_reenrichment.csv"

    result = export_context_reenrichment(key_path, mart_path, review_path, out_path)

    assert result.n_insufficient == 0
    assert result.frame.height == 0


def test_export_context_reenrichment_when_mart_adds_nothing_then_empty_result_written(tmp_path: Path) -> None:
    # Arrange: усі поля протоколу заповнені в перегляді - вітрина не додає нічого нового
    mart_path = _write_mart(tmp_path, _row("T1", 0.9, cause_title="Відсутність конкуренції"))
    key_path = _write_key(tmp_path, [_key_row(1, "top", 1, 0.9, "B1")])
    review_path = _write_blind_review(tmp_path, [_blind_row(1, "insufficient_info")])
    out_path = tmp_path / "manual_review_reenrichment.csv"

    result = export_context_reenrichment(key_path, mart_path, review_path, out_path)

    assert result.n_insufficient == 1
    assert result.n_rows_recovered == 0
    assert result.frame.height == 0
    assert out_path.exists()
    assert pl.read_csv(out_path).columns == ["review_id", "tender_id", "field", "review_value", "mart_value"]


def test_export_context_reenrichment_when_several_fields_blank_then_listed_one_per_field(tmp_path: Path) -> None:
    # Arrange: region у вітрині теж порожній, тому з трьох порожніх полів повертаються лише два
    mart_path = _write_mart(tmp_path, _row("T1", 0.9, cause_title="Відсутність конкуренції", region=None))
    key_path = _write_key(tmp_path, [_key_row(1, "top", 1, 0.9, "B1")])
    review_path = _write_blind_review(
        tmp_path, [_blind_row(1, "insufficient_info", blank=("cause_title", "tender_value", "region"))]
    )
    out_path = tmp_path / "manual_review_reenrichment.csv"

    result = export_context_reenrichment(key_path, mart_path, review_path, out_path)

    assert result.n_rows_recovered == 1
    assert result.frame.get_column("field").to_list() == ["cause_title", "tender_value"]
    assert result.frame.get_column("mart_value").to_list() == ["Відсутність конкуренції", "100000.00"]


def test_export_context_reenrichment_when_tender_absent_from_mart_then_row_skipped(tmp_path: Path) -> None:
    mart_path = _write_mart(tmp_path, _row("T2", 0.8, cause_title="Відсутність конкуренції"))
    key_path = _write_key(tmp_path, [_key_row(1, "top", 1, 0.9, "B1")])
    review_path = _write_blind_review(tmp_path, [_blind_row(1, "insufficient_info", blank=("cause_title",))])
    out_path = tmp_path / "manual_review_reenrichment.csv"

    result = export_context_reenrichment(key_path, mart_path, review_path, out_path)

    assert result.n_insufficient == 1
    assert result.n_rows_recovered == 0


def test_export_context_reenrichment_when_review_lacks_protocol_column_then_schema_error(tmp_path: Path) -> None:
    mart_path = _write_mart(tmp_path, _row("T1", 0.9, cause_title="Відсутність конкуренції"))
    key_path = _write_key(tmp_path, [_key_row(1, "top", 1, 0.9, "B1")])
    row = _blind_row(1, "insufficient_info")
    del row["cause_title"]
    review_path = _write_blind_review(tmp_path, [row])

    with pytest.raises(SchemaError, match="cause_title"):
        export_context_reenrichment(key_path, mart_path, review_path, tmp_path / "out.csv")


def test_export_context_reenrichment_when_mart_lacks_protocol_column_then_schema_error(tmp_path: Path) -> None:
    thin_path = tmp_path / "thin.parquet"
    pl.DataFrame({"tender_id": ["T1"]}, schema={"tender_id": pl.String}).write_parquet(thin_path)
    key_path = _write_key(tmp_path, [_key_row(1, "top", 1, 0.9, "B1")])
    review_path = _write_blind_review(tmp_path, [_blind_row(1, "insufficient_info", blank=("cause_title",))])

    with pytest.raises(SchemaError, match="cause_title"):
        export_context_reenrichment(key_path, thin_path, review_path, tmp_path / "out.csv")


def test_compute_manual_review_when_top_has_tied_scores_then_unique_score_final_counts_ties(tmp_path: Path) -> None:
    key_rows: list[dict[str, Any]] = []
    verdicts: dict[int, str | None] = {}
    for review_id in range(1, 59):
        key_rows.append(_key_row(review_id, "top", review_id, 5.0, f"B{review_id}"))
        verdicts[review_id] = "risk_confirmed"
    for review_id in (59, 60):
        key_rows.append(_key_row(review_id, "top", review_id, 3.0, f"B{review_id}"))
        verdicts[review_id] = "risk_confirmed"
    control_rows, control_verdicts = _control_rows(61, ["risk_not_confirmed"])

    key_path = _write_key(tmp_path, key_rows + control_rows)
    review_path = _write_review(tmp_path, {**verdicts, **control_verdicts})

    report = compute_manual_review(review_path, key_path)

    assert report.n_unique_score_final == 2
