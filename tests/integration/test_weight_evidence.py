"""Числа, якими обґрунтовані ваги config/scoring_weights_v2.csv, проти реальних артефактів на диску.

Примітки у довіднику ваг посилаються на частку пропуску ознаки на НАВЧАЛЬНОМУ вікні. До повного
прогону `just score` цього числа немає в жодному файлі під git: reports/metrics/scoring_models.json
лишається версією до переоцінки ваг скорингу. Тест закриває розрив - він перераховує частку прямо з
data/gold/indicators.parquet x data/silver/tenders.parquet і звіряє з тим, що записано в примітках,
тож посилання спирається на перевірюване число, а не на майбутній файл (рев'ю переоцінки ваг скорингу, другий раунд).
"""

from datetime import date
from pathlib import Path

import polars as pl
import pytest

pytestmark = pytest.mark.integration

_ROOT = Path(__file__).resolve().parents[2]
_INDICATORS = _ROOT / "data" / "gold" / "indicators.parquet"
_SILVER = _ROOT / "data" / "silver" / "tenders.parquet"

_TRAIN_START = date(2022, 10, 19)
_TRAIN_END = date(2024, 12, 31)
_TEST_YEAR = 2025

# Виміряно на прогоні 2026-09-15; ті самі числа стоять у примітках config/scoring_weights_v2.csv
# у відсотках із двома знаками. Навчальне вікно - 7 114 715 рядків неконкурентної популяції.
_EXPECTED_TRAIN_NULL_SHARE = {
    "distance_to_salient_threshold": 0.005293,
    "in_salient_band_1pct": 0.005293,
    "series_length": 0.005028,
    "series_sum_crosses_threshold": 0.005028,
    "buyer_hhi_window": 0.289611,
    "top_supplier_share_window": 0.289611,
    "top_supplier_share_cpv5_window": 0.949154,
    "december_weight": 0.014505,
    "q4_weight": 0.014505,
    "days_to_award": 0.997952,
    "supplier_age_days": 0.997952,
    "is_cross_region": 0.997181,
}
_EXPECTED_TRAIN_ROWS = 7_114_715

# Заповненість contract_date_signed на ПОВНІСТЮ збагачених рядках сегмента A за роком regime_date
# (кількість заповнених, усього). Числа стоять у примітках days_to_award і supplier_age_days
# config/scoring_weights_v2.csv як доказ того, що причина пропуску - обрив самого поля в джерелі,
# а не охоплення ярусу 2 (рев'ю переоцінки ваг скорингу, третій раунд).
_EXPECTED_SIGNED_BY_YEAR = {2022: (6900, 6900), 2023: (9721, 9721), 2024: (2280, 9090), 2025: (0, 9488)}


def _null_share(window: str) -> tuple[int, dict[str, float]]:
    """Частка пропуску кожної ознаки в заданому вікні неконкурентної популяції."""
    names = list(_EXPECTED_TRAIN_NULL_SHARE)
    silver = pl.scan_parquet(_SILVER).select("id", "segment", "regime_date").rename({"id": "tender_id"})
    joined = (
        pl.scan_parquet(_INDICATORS)
        .select("tender_id", *names)
        .join(silver, on="tender_id", how="inner")
        .filter(pl.col("segment") == "A", pl.col("regime_date").is_not_null())
    )
    if window == "train":
        joined = joined.filter(pl.col("regime_date").is_between(_TRAIN_START, _TRAIN_END))
    else:
        joined = joined.filter(pl.col("regime_date").dt.year() == _TEST_YEAR)
    row = (
        joined.select([pl.len().alias("n_rows")] + [pl.col(name).null_count().alias(name) for name in names])
        .collect(engine="streaming")
        .row(0, named=True)
    )
    n_rows = int(row["n_rows"])
    return n_rows, {name: row[name] / n_rows for name in names}


@pytest.fixture(scope="module")
def train_null_share() -> tuple[int, dict[str, float]]:
    """Один перерахунок на модуль: join двох parquet на 7,1 млн рядків - не безкоштовний."""
    if not (_INDICATORS.exists() and _SILVER.exists()):
        pytest.skip(f"{_INDICATORS} або {_SILVER} відсутній - прогони `just indicators` перед цим тестом")
    return _null_share("train")


def test_weights_v2_when_notes_cite_train_coverage_then_numbers_match_gold_and_silver(
    train_null_share: tuple[int, dict[str, float]],
) -> None:
    # Arrange: примітки довідника ваг v2 - єдине обґрунтування перерозподілу ваги з ознак ярусу
    # збагачення; кожне число там має походити з цього перерахунку, а не з тестового року
    n_rows, measured = train_null_share

    # Act / Assert
    assert n_rows == _EXPECTED_TRAIN_ROWS
    for name, expected in _EXPECTED_TRAIN_NULL_SHARE.items():
        assert measured[name] == pytest.approx(expected, abs=5e-7), name


def test_weights_v2_when_feature_needs_enrichment_tier_then_train_coverage_is_below_one_percent(
    train_null_share: tuple[int, dict[str, float]],
) -> None:
    # Arrange: блок counterparty і days_to_award отримали номінальну вагу саме тому, що обидві
    # ознаки визначені менш ніж на 1 % навчального вікна; поріг перевіряється, а не декларується.
    # Сама частка однакова, а причини різні: is_cross_region обмежений охопленням ярусу 2,
    # days_to_award і supplier_age_days - обривом contract_date_signed (тест нижче).
    _, measured = train_null_share

    # Act / Assert
    assert measured["days_to_award"] > 0.99
    assert measured["supplier_age_days"] > 0.99
    assert measured["is_cross_region"] > 0.99
    # концентрація портфеля, навпаки, визначена на 71 % вікна - саме туди перенесено вагу
    assert measured["buyer_hhi_window"] == pytest.approx(0.2896, abs=1e-4)


def test_weights_v2_when_cross_region_train_share_compared_with_test_then_windows_differ_in_seventh_digit(
    train_null_share: tuple[int, dict[str, float]],
) -> None:
    # Arrange: train-частка is_cross_region (0,9971809) округлюється до тих самих 99,72 %, що й
    # test-частка з reports/metrics/scoring_models.json (0,9971804). Збіг після округлення викликав
    # підозру в копіюванні числа між вікнами (рев'ю переоцінки ваг скорингу), тому різниця фіксується тестом: вікна
    # справді різні, а покриття ярусу збагачення майже стале в часі - кошик CPV 09130 збирався
    # суцільно за весь період, тому дає ту саму частку і в 2022-2024, і в 2025 роках.
    _, train_measured = train_null_share
    _, test_measured = _null_share("test")

    train_share, test_share = train_measured["is_cross_region"], test_measured["is_cross_region"]

    assert train_share != test_share
    assert round(train_share, 4) == round(test_share, 4)
    assert abs(train_share - test_share) < 1e-6


def _signed_by_year() -> dict[int, tuple[int, int]]:
    """Заповненість contract_date_signed по роках на збагачених рядках сегмента A."""
    rows = (
        pl.scan_parquet(_SILVER)
        .filter(pl.col("segment") == "A", pl.col("enriched"), pl.col("regime_date").is_not_null())
        .group_by(pl.col("regime_date").dt.year().alias("year"))
        .agg(pl.len().alias("n_rows"), pl.col("contract_date_signed").is_not_null().sum().alias("n_signed"))
        .collect(engine="streaming")
    )
    return {int(row["year"]): (int(row["n_signed"]), int(row["n_rows"])) for row in rows.iter_rows(named=True)}


def test_weights_v2_when_days_to_award_note_blames_source_field_then_enriched_rows_confirm_the_break() -> None:
    # Arrange: примітка пояснює 100 % пропуску days_to_award на тестовому році обривом самого поля
    # contract_date_signed, а не межами збору. Відрізнити одне від одного можна лише на рядках, які
    # ЗБАГАЧЕНІ: якщо причина в охопленні ярусу 2, тут поле має бути заповнене в усі роки
    if not _SILVER.exists():
        pytest.skip(f"{_SILVER} відсутній - прогони `just silver` перед цим тестом")

    measured = _signed_by_year()

    # Act / Assert: 2022-2023 заповнені повністю, 2024 обірваний посеред року, 2025 порожній
    for year, expected in _EXPECTED_SIGNED_BY_YEAR.items():
        assert measured[year] == expected, year


def test_weights_v2_when_enrichment_tier_coverage_checked_on_test_year_then_only_signed_date_is_missing() -> None:
    # Arrange: негативний контроль до попереднього тесту. supplier_region приходить тим самим
    # запитом API, що й contract_date_signed; якби 2025 рік був незібраний, порожніми були б обидва
    if not _SILVER.exists():
        pytest.skip(f"{_SILVER} відсутній - прогони `just silver` перед цим тестом")

    row = (
        pl.scan_parquet(_SILVER)
        .filter(pl.col("segment") == "A", pl.col("enriched"), pl.col("regime_date").dt.year() == _TEST_YEAR)
        .select(
            pl.len().alias("n_rows"),
            pl.col("contract_date_signed").is_not_null().sum().alias("n_signed"),
            pl.col("supplier_region").is_not_null().sum().alias("n_region"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )

    # Act / Assert
    assert row["n_rows"] == 9488
    assert row["n_signed"] == 0
    assert row["n_region"] == 9104
