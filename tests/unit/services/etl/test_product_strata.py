from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from tests.product_fixtures import TenderSpec, population_sources, product_sources
from varta.services.etl._product_models import ProductOptions
from varta.services.etl._product_strata import Stratification, amount_bands
from varta.services.etl.product_views import build_product_views, verify_product_bundle

_SHARED_BUYERS = [f"{30_000_000 + n:08d}" for n in range(10)]


def _population() -> list[TenderSpec]:
    """Страта X: 200 рядків, Y: 100 вищих балів, B-страти: мала й зі зв'язаною верхівкою, два без бала."""
    specs = [
        TenderSpec(score=0.499 - n / 1000, buyer="11111111" if n < 2 else _SHARED_BUYERS[n % 10]) for n in range(200)
    ]
    specs += [
        TenderSpec(score=0.699 - n / 1000, value=Decimal("150000.00"), buyer=_SHARED_BUYERS[n % 10]) for n in range(100)
    ]
    specs += [
        TenderSpec(score=0.9, segment="B", value=Decimal("300000.00"), buyer=_SHARED_BUYERS[n % 10]) for n in range(2)
    ]
    specs += [
        TenderSpec(score=0.5 - n / 1000, segment="B", value=Decimal("300000.00"), buyer=_SHARED_BUYERS[n % 10])
        for n in range(98)
    ]
    specs += [TenderSpec(score=0.4 + n / 1000, segment="B", buyer="1234567890") for n in range(5)]
    specs += [TenderSpec(score=None), TenderSpec(score=None, segment="B")]
    return specs


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    sources = population_sources(tmp_path_factory.mktemp("strata"), _population())
    return build_product_views(sources, tmp_path_factory.mktemp("products"), ProductOptions())


@pytest.fixture(scope="module")
def fact(bundle: Path) -> pl.DataFrame:
    return pl.read_parquet(bundle / "fact_tender.parquet")


@pytest.fixture(scope="module")
def buyers(bundle: Path) -> pl.DataFrame:
    return pl.read_parquet(bundle / "buyer_summary.parquet")


def _stratum(fact: pl.DataFrame, label: str) -> pl.DataFrame:
    return fact.filter(pl.col("stratum") == label).sort("score_final", descending=True)


def test_amount_bands_when_listed_then_cover_all_values_without_gaps() -> None:
    bands = amount_bands()

    assert bands[0][1] is None and bands[-1][2] is None
    assert all(previous[2] == current[1] for previous, current in zip(bands, bands[1:], strict=False))


def test_stratum_when_segment_and_amount_band_then_label_combines_both(fact: pl.DataFrame) -> None:
    labels = dict(fact.select("tender_code", "stratum").iter_rows())

    assert labels["SYNTHETIC-1"] == "A:50k_100k"
    assert labels["SYNTHETIC-201"] == "A:100k_200k"
    assert labels["SYNTHETIC-301"] == "B:200k_1m"
    assert labels["SYNTHETIC-401"] == "B:50k_100k"


def test_reference_when_two_strata_then_top_share_is_computed_inside_each(fact: pl.DataFrame) -> None:
    x, y = _stratum(fact, "A:50k_100k"), _stratum(fact, "A:100k_200k")

    assert x["stratum_n"].unique().to_list() == [200] and y["stratum_n"].unique().to_list() == [100]
    assert x["tail_count"][:3].to_list() == [1, 2, 3] and y["tail_count"][0] == 1
    assert x["tail_share"][0] == pytest.approx(0.005)
    assert x["top_1pct"].sum() == 2 and y["top_1pct"].sum() == 1
    assert x["top_1pct"][0] is True and y["top_1pct"][0] is True


def test_percentile_when_scores_distinct_then_top_is_one_and_bottom_is_zero(fact: pl.DataFrame) -> None:
    x = _stratum(fact, "A:50k_100k")

    assert x["stratum_percentile"][0] == 1.0
    assert x["stratum_percentile"][1] == pytest.approx(198 / 199)
    assert x["stratum_percentile"][-1] == 0.0
    assert x["stratum_percentile"].is_sorted(descending=True)


def test_band_when_boundaries_crossed_then_a_to_b_to_c_by_share(fact: pl.DataFrame) -> None:
    x, y = _stratum(fact, "A:50k_100k"), _stratum(fact, "A:100k_200k")

    assert x["priority_band"].to_list() == ["A"] * 2 + ["B"] * 8 + ["C"] * 190
    assert y["priority_band"].to_list() == ["A"] + ["B"] * 4 + ["C"] * 95


def test_band_when_top_scores_tied_over_boundary_then_whole_plateau_gets_lower_band(fact: pl.DataFrame) -> None:
    w = _stratum(fact, "B:200k_1m")

    assert w["tail_count"][:2].to_list() == [2, 2]
    assert w["top_1pct"].sum() == 0
    assert w["priority_band"][:2].to_list() == ["B", "B"]
    assert w["stratum_percentile"][:2].to_list() == [pytest.approx(98 / 99)] * 2


def test_unscored_when_no_score_then_stratification_columns_null(fact: pl.DataFrame) -> None:
    unscored = fact.filter(pl.col("score_final").is_null())

    assert unscored.height == 2
    for column in (
        "stratum",
        "stratum_n",
        "stratum_percentile",
        "priority_band",
        "buyer_rank",
        "top_1pct",
        "tail_count",
    ):
        assert unscored[column].null_count() == 2, column


def test_buyer_rank_when_ties_and_strata_then_rank_follows_default_product_order(fact: pl.DataFrame) -> None:
    scored = fact.filter(pl.col("buyer_id").is_not_null() & pl.col("score_final").is_not_null())
    expected: dict[str, int] = {}
    for _, group in scored.group_by("buyer_id"):
        ordered = group.sort(["stratum_percentile", "score_final", "tender_id"], descending=True)
        expected.update({tender: rank for rank, tender in enumerate(ordered["tender_id"], start=1)})

    assert dict(scored.select("tender_id", "buyer_rank").iter_rows()) == expected
    assert max(expected.values()) > 3


def test_buyer_rank_when_strata_differ_then_it_is_not_the_raw_score_rank(fact: pl.DataFrame) -> None:
    scored = fact.filter(pl.col("buyer_id").is_not_null() & pl.col("score_final").is_not_null())
    by_score: dict[str, int] = {}
    for _, group in scored.group_by("buyer_id"):
        ordered = group.sort(["score_final", "tender_id"], descending=True)
        by_score.update({tender: rank for rank, tender in enumerate(ordered["tender_id"], start=1)})

    assert dict(scored.select("tender_id", "buyer_rank").iter_rows()) != by_score


def test_buyer_rank_when_buyer_unknown_then_null_so_never_deduplicated(fact: pl.DataFrame) -> None:
    unknown = fact.filter(pl.col("buyer_id").is_null() & pl.col("score_final").is_not_null())

    assert unknown.height == 5
    assert unknown["buyer_rank"].null_count() == 5


def test_reason_when_scored_then_null_and_when_unscored_then_present(fact: pl.DataFrame) -> None:
    assert fact.filter(pl.col("score_final").is_not_null())["score_unavailable_reason"].null_count() == 405
    assert fact.filter(pl.col("score_final").is_null())["score_unavailable_reason"].to_list() == [
        "insufficient_inputs",
        "outside_model_support",
    ]


def test_buyer_rate_when_enough_scored_then_smoothed_share_else_null(buyers: pl.DataFrame) -> None:
    rows = {row["buyer_id"]: row for row in buyers.iter_rows(named=True)}

    assert rows["11111111"]["priority_rate"] is None and rows["11111111"]["n_scored"] == 2
    for buyer in _SHARED_BUYERS:
        row = rows[buyer]
        assert row["n_scored"] >= 20
        assert row["priority_rate"] == pytest.approx((row["n_top_1pct"] + 1) / (row["n_scored"] + 100))


def test_buyer_rate_when_few_scored_but_all_top_then_below_buyer_with_support(buyers: pl.DataFrame) -> None:
    rows = {row["buyer_id"]: row for row in buyers.iter_rows(named=True)}

    assert rows["11111111"]["n_top_1pct"] == 2 and rows["11111111"]["top_share"] == 1.0
    assert rows["11111111"]["priority_rate"] is None


_REASON_CASES = [
    (TenderSpec(score=0.5), None),
    (TenderSpec(score=None, disclosure="voluntary"), "outside_model_support"),
    (TenderSpec(score=None, value=Decimal("5000.00")), "outside_model_support"),
    (TenderSpec(score=None, value=Decimal("900000.00")), "outside_model_support"),
    (TenderSpec(score=None, currency="EUR"), "outside_model_support"),
    (TenderSpec(score=None, currency=None), "insufficient_inputs"),
    (TenderSpec(score=None, value=None), "insufficient_inputs"),
    (TenderSpec(score=None, disclosure=None), "insufficient_inputs"),
    (TenderSpec(score=None), "insufficient_inputs"),
    (TenderSpec(score=None, disclosure="voluntary", value=None, currency=None), "outside_model_support"),
    (TenderSpec(score=None, value=Decimal("10000.00")), "insufficient_inputs"),
    (TenderSpec(score=None, value=Decimal("500000.00")), "insufficient_inputs"),
    (TenderSpec(score=None, segment="B"), "outside_model_support"),
    (TenderSpec(score=None, segment="C", value=None), "outside_model_support"),
]


def test_reason_when_support_bounds_given_then_each_case_gets_specific_reason(tmp_path: Path) -> None:
    sources = population_sources(tmp_path / "in", [spec for spec, _ in _REASON_CASES])
    options = ProductOptions(
        stratification=Stratification(support_amount_min=Decimal("10000.00"), support_amount_max=Decimal("500000.00"))
    )

    bundle = build_product_views(sources, tmp_path / "products", options)

    frame = pl.read_parquet(bundle / "fact_tender.parquet").sort("tender_code")
    by_code = dict(frame.select("tender_code", "score_unavailable_reason").iter_rows())
    assert [by_code[f"SYNTHETIC-{n + 1}"] for n in range(len(_REASON_CASES))] == [r for _, r in _REASON_CASES]


def test_reason_when_support_bounds_absent_then_amount_never_excludes(tmp_path: Path) -> None:
    specs = [TenderSpec(score=None, value=Decimal("5000.00")), TenderSpec(score=None, value=Decimal("900000.00"))]
    sources = population_sources(tmp_path / "in", specs)

    bundle = build_product_views(sources, tmp_path / "products", ProductOptions())

    frame = pl.read_parquet(bundle / "fact_tender.parquet")
    assert frame["score_unavailable_reason"].to_list() == ["insufficient_inputs", "insufficient_inputs"]


def test_dataset_id_when_stratification_differs_then_distinct_publication_and_manifest_records_it(
    tmp_path: Path,
) -> None:
    sources = product_sources(tmp_path / "in")
    default = build_product_views(sources, tmp_path / "products", ProductOptions())
    changed = build_product_views(
        sources, tmp_path / "products", ProductOptions(stratification=Stratification(band_a_edge_bp=200))
    )

    assert default != changed
    assert verify_product_bundle(changed).stratification == Stratification(band_a_edge_bp=200)


@pytest.mark.parametrize(
    "values",
    [
        {"band_a_edge_bp": 600, "band_b_edge_bp": 500},
        {"support_amount_min": Decimal("10.00"), "support_amount_max": Decimal("5.00")},
        {"buyer_smoothing_b": 0},
        {"buyer_min_scored": 0},
    ],
)
def test_stratification_when_inconsistent_then_rejected(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Stratification.model_validate(values)
