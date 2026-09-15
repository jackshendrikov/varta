import hashlib
import hmac
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import SecretStr

from varta.core.exceptions import IngestError, SchemaError
from varta.domain.features import FEATURES, FeatureSource
from varta.domain.thresholds import ThresholdResolver, ThresholdRow
from varta.services.etl.external import load_edrpou_placeholders, load_threshold_rows
from varta.services.etl.indicators import (
    _EMITTED,
    _concentration_frame,
    _concentration_sweep,
    _deferred_calendar_months,
    _splitting_features,
    _supplier_filter_sql,
    _temporal_features,
    build_ind_tender,
)

_PEPPER_TEXT = "test-pepper"
_HASHED_ZERO = hmac.new(_PEPPER_TEXT.encode(), (b"0" * 10), hashlib.sha256).hexdigest()

_ROOT = Path(__file__).resolve().parents[4]
_EXTERNAL = _ROOT / "data" / "external"
_SPLIT_SQL = _ROOT / "sql" / "indicators_splitting.sql"
_CONC_SQL = _ROOT / "sql" / "indicators_concentration.sql"
_PEPPER = SecretStr(_PEPPER_TEXT)
_TRAIN_START = date(2022, 10, 19)
_TRAIN_END = date(2024, 12, 31)

_SILVER_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.String,
    "buyer_id": pl.String,
    "supplier_id": pl.String,
    "cpv5": pl.String,
    "currency": pl.String,
    "regime_date": pl.Date,
    "category": pl.String,
    "tender_value_kop": pl.Int64,
    "award_value_kop": pl.Int64,
    "value_source": pl.String,
    "n_lots": pl.Int64,
    "contract_date_signed": pl.Date,
    "published_date": pl.Datetime("us", "UTC"),
    "supplier_region": pl.String,
    "procuring_entity_region": pl.String,
    "segment": pl.String,
    "threshold_ambiguous": pl.Boolean,
}


def _row(**overrides: Any) -> dict[str, Any]:
    """Мінімальний рядок silver зі значущими за замовчуванням полями (UAH, категорія, дата в навчальному вікні)."""
    base: dict[str, Any] = {
        "id": "t",
        "buyer_id": "10000000",
        "supplier_id": "20000001",
        "cpv5": "45000",
        "currency": "UAH",
        "regime_date": date(2023, 6, 1),
        "category": "goods",
        "tender_value_kop": 4_000_000,
        "award_value_kop": 4_000_000,
        "value_source": "tender",
        "n_lots": 0,
        "contract_date_signed": None,
        "published_date": datetime(2023, 6, 1, 9, tzinfo=UTC),
        "supplier_region": "Львівська область",
        "procuring_entity_region": "м. Київ",
        "segment": "C",
        "threshold_ambiguous": False,
    }
    return base | overrides


def _build(
    tmp_path: Path, rows: list[dict[str, Any]], *, scaler_version: str = "v1"
) -> tuple[Any, pl.DataFrame, Path, Path]:
    silver_path = tmp_path / "silver.parquet"
    pl.DataFrame(rows, schema=_SILVER_SCHEMA).write_parquet(silver_path)
    out_path = tmp_path / "indicators.parquet"
    scaler_path = tmp_path / "models" / f"scaler_{scaler_version}.json"
    registry_path = tmp_path / "feature_registry.md"
    report = build_ind_tender(
        silver_path,
        _EXTERNAL,
        _SPLIT_SQL,
        _CONC_SQL,
        out_path,
        scaler_path,
        registry_path,
        train_start=_TRAIN_START,
        train_end=_TRAIN_END,
        concentration_window_days=365,
        scaler_version=scaler_version,
        pii_hash_pepper=_PEPPER,
    )
    return report, pl.read_parquet(out_path), scaler_path, registry_path


def _by_id(frame: pl.DataFrame) -> dict[str, dict[str, Any]]:
    return {row["tender_id"]: row for row in frame.iter_rows(named=True)}


def _silver_path(tmp_path: Path, rows: list[dict[str, Any]], name: str = "silver.parquet") -> Path:
    """silver.parquet мінімально для прямих тестів _concentration_sweep, без повного build_ind_tender."""
    path = tmp_path / name
    pl.DataFrame(rows, schema=_SILVER_SCHEMA).write_parquet(path)
    return path


def _conc_by_id(frame: pl.DataFrame) -> dict[str, dict[str, Any]]:
    return {row["tender_id"]: row for row in frame.iter_rows(named=True)}


# ── happy path ──────────────────────────────────────────────────────────────


def test_ind_tender_when_built_then_one_row_per_silver_row_with_unique_tender_id(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(id=f"t{i}") for i in range(5)]

    # Act
    report, frame, _, _ = _build(tmp_path, rows)

    # Assert
    assert frame.height == 5
    assert report.total_rows == 5
    assert frame.get_column("tender_id").n_unique() == 5


def test_ind_tender_columns_when_built_then_all_non_precomputed_features_present(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(id="t1")]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert
    assert set(frame.columns) == {"tender_id", *_EMITTED}
    precomputed = {name for name, spec in FEATURES.items() if spec.source is FeatureSource.PRECOMPUTED}
    assert not (set(frame.columns) & precomputed)


def test_deferred_columns_when_built_then_emitted_as_null(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(id="t1")]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert
    row = frame.row(0, named=True)
    assert row["distance_to_category_threshold"] is None
    assert row["in_category_band_1pct"] is None
    assert row["local_density_loo_ratio"] is None


def test_salient_threshold_when_value_below_ladder_then_distance_is_normalised_gap(tmp_path: Path) -> None:
    # Arrange: значущі пороги 2023-06-01 = (5M, 10M, 20M, 150M) коп; 2,5M коп -> найближчий зверху 5M
    rows = [_row(id="t1", tender_value_kop=2_500_000)]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert
    assert frame.row(0, named=True)["distance_to_salient_threshold"] == pytest.approx(0.5)


def test_series_length_when_three_awards_in_30_days_then_last_row_is_three(tmp_path: Path) -> None:
    # Arrange: серія з 3 у межах 19 днів, четвертий договір - через 42 дні (поза вікном)
    dates = [date(2023, 6, 1), date(2023, 6, 10), date(2023, 6, 20), date(2023, 8, 1)]
    rows = [
        _row(id=f"s{i}", buyer_id="BS", supplier_id="20000009", tender_value_kop=400_000, regime_date=day)
        for i, day in enumerate(dates, start=1)
    ]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert
    by_id = _by_id(frame)
    assert by_id["s3"]["series_length"] == 3
    assert by_id["s4"]["series_length"] == 1


def test_concentration_when_known_portfolio_in_2024_then_exact_hhi_and_top_share(tmp_path: Path) -> None:
    # Arrange: портфель B1 у вікні перед 2024-06-01 - S1 на 60 %, S2 на 40 %
    rows = [
        _row(id="tg", buyer_id="B1", regime_date=date(2024, 6, 1), contract_date_signed=None),
        _row(
            id="a1",
            buyer_id="B1",
            supplier_id="30000001",
            regime_date=date(2024, 3, 1),
            contract_date_signed=date(2024, 3, 1),
            award_value_kop=6_000,
        ),
        _row(
            id="a2",
            buyer_id="B1",
            supplier_id="30000002",
            regime_date=date(2024, 4, 1),
            contract_date_signed=date(2024, 4, 1),
            award_value_kop=4_000,
        ),
    ]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert
    target = _by_id(frame)["tg"]
    assert target["buyer_hhi_window"] == pytest.approx(0.52)
    assert target["top_supplier_share_window"] == pytest.approx(0.6)
    assert target["top_supplier_share_cpv5_window"] == pytest.approx(0.6)


# ── _concentration_sweep: заміна equi-self-join двома вказівниками ─────────


def test_concentration_sweep_when_two_suppliers_in_window_then_exact_hhi_and_top_share(tmp_path: Path) -> None:
    # Arrange: портфель B1 перед 2024-06-01 - S1 60 %, S2 40 %, обидва тим самим cpv5, що й фокус
    rows = [
        _row(id="tg", buyer_id="B1", regime_date=date(2024, 6, 1)),
        _row(id="a1", buyer_id="B1", supplier_id="30000001", regime_date=date(2024, 3, 1), award_value_kop=6_000),
        _row(id="a2", buyer_id="B1", supplier_id="30000002", regime_date=date(2024, 4, 1), award_value_kop=4_000),
    ]
    silver_path = _silver_path(tmp_path, rows)

    # Act
    frame = _concentration_sweep(silver_path, 365, frozenset(), ())

    # Assert
    target = _conc_by_id(frame)["tg"]
    assert target["left_censored"] is False
    assert target["buyer_hhi_window"] == pytest.approx(0.52)
    assert target["top_supplier_share_window"] == pytest.approx(0.6)
    assert target["top_supplier_share_cpv5_window"] == pytest.approx(0.6)


def test_concentration_sweep_when_award_on_window_start_boundary_then_included_one_day_earlier_excluded(
    tmp_path: Path,
) -> None:
    # Arrange: вікно 365 днів; award рівно на regime_date - 365 (>=) входить, award на день раніше - ні
    d = date(2024, 6, 1)
    window_days = 365
    boundary_in = d - timedelta(days=window_days)
    boundary_out = boundary_in - timedelta(days=1)
    rows = [
        _row(id="t", buyer_id="B2", regime_date=d),
        _row(id="in", buyer_id="B2", supplier_id="30000010", regime_date=boundary_in, award_value_kop=1_000),
        _row(id="out", buyer_id="B2", supplier_id="30000011", regime_date=boundary_out, award_value_kop=9_000),
    ]
    silver_path = _silver_path(tmp_path, rows)

    # Act
    frame = _concentration_sweep(silver_path, window_days, frozenset(), ())

    # Assert: якби "out" потрапив у вікно, top_share був би 9000/10000 = 0.9, а не 1.0
    target = _conc_by_id(frame)["t"]
    assert target["top_supplier_share_window"] == pytest.approx(1.0)
    assert target["buyer_hhi_window"] == pytest.approx(1.0)


def test_concentration_sweep_when_award_on_own_tender_date_then_excluded_but_enters_next_tender_window(
    tmp_path: Path,
) -> None:
    # Arrange: award-рядок "early" датований так само, як власний тендер - award_date == D не входить у D,
    # але той самий рядок (той самий фізичний award) входить у вікно наступного тендера з пізнішою датою
    d1 = date(2023, 6, 1)
    d2 = d1 + timedelta(days=10)
    rows = [
        _row(id="early", buyer_id="B3", supplier_id="30000020", regime_date=d1, award_value_kop=5_000),
        _row(id="later", buyer_id="B3", regime_date=d2),
    ]
    silver_path = _silver_path(tmp_path, rows)

    # Act
    frame = _concentration_sweep(silver_path, 365, frozenset(), ())

    # Assert
    by_id = _conc_by_id(frame)
    assert by_id["early"]["buyer_hhi_window"] is None
    assert by_id["early"]["top_supplier_share_window"] is None
    assert by_id["later"]["top_supplier_share_window"] == pytest.approx(1.0)
    assert by_id["later"]["buyer_hhi_window"] == pytest.approx(1.0)


def test_concentration_sweep_when_left_censored_then_all_three_null_despite_matching_award(tmp_path: Path) -> None:
    # Arrange: D - 365 < 2022-01-01 - left_censored, навіть якщо в межах вікна є award-збіг
    rows = [
        _row(id="lc", buyer_id="B4", regime_date=date(2022, 3, 1)),
        _row(id="lc-award", buyer_id="B4", supplier_id="30000030", regime_date=date(2022, 2, 1), award_value_kop=7_000),
    ]
    silver_path = _silver_path(tmp_path, rows)

    # Act
    frame = _concentration_sweep(silver_path, 365, frozenset(), ())

    # Assert
    row = _conc_by_id(frame)["lc"]
    assert row["left_censored"] is True
    assert row["buyer_hhi_window"] is None
    assert row["top_supplier_share_window"] is None
    assert row["top_supplier_share_cpv5_window"] is None


def test_concentration_sweep_when_buyer_never_awarded_then_all_three_null_and_not_left_censored(tmp_path: Path) -> None:
    # Arrange: єдиний рядок замовника - award-фільтр (award_value_kop) на нього ж не дає власного збігу
    rows = [_row(id="solo", buyer_id="B5", regime_date=date(2023, 6, 1))]
    silver_path = _silver_path(tmp_path, rows)

    # Act
    frame = _concentration_sweep(silver_path, 365, frozenset(), ())

    # Assert
    row = _conc_by_id(frame)["solo"]
    assert row["left_censored"] is False
    assert row["buyer_hhi_window"] is None
    assert row["top_supplier_share_window"] is None
    assert row["top_supplier_share_cpv5_window"] is None


def test_concentration_sweep_when_cpv5_diverges_then_window_and_cpv5_share_differ(tmp_path: Path) -> None:
    # Arrange: awards Sa (cpv5=11111, 1000) і Sb (cpv5=22222, 9000); фокус tc має cpv5=11111, td - 33333
    d = date(2024, 6, 1)
    rows = [
        _row(id="tc", buyer_id="B6", cpv5="11111", regime_date=d),
        _row(id="td", buyer_id="B6", cpv5="33333", regime_date=d),
        _row(
            id="sa",
            buyer_id="B6",
            supplier_id="30000040",
            cpv5="11111",
            regime_date=date(2024, 3, 1),
            award_value_kop=1_000,
        ),
        _row(
            id="sb",
            buyer_id="B6",
            supplier_id="30000041",
            cpv5="22222",
            regime_date=date(2024, 3, 15),
            award_value_kop=9_000,
        ),
    ]
    silver_path = _silver_path(tmp_path, rows)

    # Act
    frame = _concentration_sweep(silver_path, 365, frozenset(), ())

    # Assert: спільний buyer_hhi_window для обох фокусів (той самий портфель), cpv5-частка розходиться
    by_id = _conc_by_id(frame)
    assert by_id["tc"]["buyer_hhi_window"] == pytest.approx(0.82)
    assert by_id["tc"]["top_supplier_share_window"] == pytest.approx(0.9)
    assert by_id["tc"]["top_supplier_share_cpv5_window"] == pytest.approx(1.0)
    assert by_id["td"]["buyer_hhi_window"] == pytest.approx(0.82)
    assert by_id["td"]["top_supplier_share_cpv5_window"] is None


def test_concentration_sweep_when_supplier_is_placeholder_then_excluded_from_portfolio(tmp_path: Path) -> None:
    # Arrange: award заглушкового коду (_HASHED_ZERO) не бере участі в портфелі, легітимний - бере
    rows = [
        _row(id="tp", buyer_id="B7", regime_date=date(2024, 6, 1)),
        _row(id="ph", buyer_id="B7", supplier_id=_HASHED_ZERO, regime_date=date(2024, 3, 1), award_value_kop=5_000),
        _row(id="ok", buyer_id="B7", supplier_id="30000050", regime_date=date(2024, 4, 1), award_value_kop=3_000),
    ]
    silver_path = _silver_path(tmp_path, rows)

    # Act
    frame = _concentration_sweep(silver_path, 365, frozenset({_HASHED_ZERO}), ())

    # Assert: портфель складається лише з "ok" - top_share = 1.0, а не 3000/8000
    row = _conc_by_id(frame)["tp"]
    assert row["top_supplier_share_window"] == pytest.approx(1.0)
    assert row["buyer_hhi_window"] == pytest.approx(1.0)


def test_concentration_sweep_when_two_buyers_then_no_cross_contamination(tmp_path: Path) -> None:
    # Arrange: B8a і B8b мають перекривні дати, але різних постачальників і суми - не повинні впливати одне на одне
    rows = [
        _row(id="t8a", buyer_id="B8a", regime_date=date(2024, 6, 1)),
        _row(id="a8a", buyer_id="B8a", supplier_id="30000060", regime_date=date(2024, 3, 1), award_value_kop=2_000),
        _row(id="t8b", buyer_id="B8b", regime_date=date(2024, 6, 1)),
        _row(id="a8b", buyer_id="B8b", supplier_id="30000061", regime_date=date(2024, 3, 1), award_value_kop=8_000),
    ]
    silver_path = _silver_path(tmp_path, rows)

    # Act
    frame = _concentration_sweep(silver_path, 365, frozenset(), ())

    # Assert: обидва портфелі - монопольні (top_share=1.0) кожен зі своєю сумою, суми не змішалися
    by_id = _conc_by_id(frame)
    assert by_id["t8a"]["top_supplier_share_window"] == pytest.approx(1.0)
    assert by_id["t8b"]["top_supplier_share_window"] == pytest.approx(1.0)


def test_concentration_sweep_when_award_value_is_zero_then_no_keyerror_on_exit(tmp_path: Path) -> None:
    # Arrange: постачальник BZ/30000009 з двома award у вікні - 100 коп і 0 коп (нуль - легітимне
    # значення, concentration.py:exclusions - "нуль відома сума, а не її відсутність"). Фокус-тендер
    # достатньо пізній, щоб обидва award вийшли з вікна в тій самій ітерації: перший видаляє суму до 0,
    # другий (нульовий внесок) раніше падав KeyError на видаленому ключі того самого постачальника.
    rows = [
        _row(id="a1", buyer_id="BZ", supplier_id="30000009", regime_date=date(2023, 1, 1), award_value_kop=100),
        _row(id="a2", buyer_id="BZ", supplier_id="30000009", regime_date=date(2023, 1, 2), award_value_kop=0),
        _row(id="tg", buyer_id="BZ", regime_date=date(2023, 3, 1)),
    ]
    silver_path = _silver_path(tmp_path, rows)

    # Act
    frame = _concentration_sweep(silver_path, 30, frozenset(), ())

    # Assert: не падає; обидва award за межею 30-денного вікна - портфель порожній, а не збій
    target = _conc_by_id(frame)["tg"]
    assert target["buyer_hhi_window"] is None
    assert target["top_supplier_share_window"] is None


def test_concentration_sweep_when_compared_to_duckdb_join_then_matches_on_synthetic_frame(tmp_path: Path) -> None:
    # Arrange: суміш звичайних, ліво-цензурованих, cpv5-розбіжних і заглушкових рядків кількох замовників -
    # regression проти старого DuckDB-шляху; малий обсяг - порівняння на повному масиві недосяжне за пам'яттю
    rows = [
        _row(id="tg", buyer_id="B1", regime_date=date(2024, 6, 1)),
        _row(id="a1", buyer_id="B1", supplier_id="30000001", regime_date=date(2024, 3, 1), award_value_kop=6_000),
        _row(id="a2", buyer_id="B1", supplier_id="30000002", regime_date=date(2024, 4, 1), award_value_kop=4_000),
        _row(id="lc", buyer_id="B4", regime_date=date(2022, 3, 1)),
        _row(id="lc-award", buyer_id="B4", supplier_id="30000030", regime_date=date(2022, 2, 1), award_value_kop=7_000),
        _row(id="tc", buyer_id="B6", cpv5="11111", regime_date=date(2024, 6, 1)),
        _row(id="td", buyer_id="B6", cpv5="33333", regime_date=date(2024, 6, 1)),
        _row(
            id="sa",
            buyer_id="B6",
            supplier_id="30000040",
            cpv5="11111",
            regime_date=date(2024, 3, 1),
            award_value_kop=1_000,
        ),
        _row(
            id="sb",
            buyer_id="B6",
            supplier_id="30000041",
            cpv5="22222",
            regime_date=date(2024, 3, 15),
            award_value_kop=9_000,
        ),
        _row(id="tp", buyer_id="B7", regime_date=date(2024, 6, 1)),
        _row(id="ph", buyer_id="B7", supplier_id=_HASHED_ZERO, regime_date=date(2024, 3, 1), award_value_kop=5_000),
        _row(id="ok", buyer_id="B7", supplier_id="30000050", regime_date=date(2024, 4, 1), award_value_kop=3_000),
        _row(id="solo", buyer_id="B5", regime_date=date(2023, 6, 1)),
    ]
    silver_path = _silver_path(tmp_path, rows)
    literals = frozenset({_HASHED_ZERO})

    # Act
    sweep = _concentration_sweep(silver_path, 365, literals, ())
    legacy = _concentration_frame(silver_path, _CONC_SQL, 365, _supplier_filter_sql(literals, ()))

    # Assert
    sweep_by_id = _conc_by_id(sweep)
    legacy_by_id = _conc_by_id(legacy)
    assert set(sweep_by_id) == set(legacy_by_id)
    for tid, expected in legacy_by_id.items():
        actual = sweep_by_id[tid]
        assert actual["left_censored"] == expected["left_censored"]
        for column in ("buyer_hhi_window", "top_supplier_share_window", "top_supplier_share_cpv5_window"):
            if expected[column] is None:
                assert actual[column] is None, f"{tid}.{column}"
            else:
                assert actual[column] == pytest.approx(expected[column]), f"{tid}.{column}"


def _resolver_and_placeholders() -> tuple[ThresholdResolver, list[Any]]:
    """Реальний резолвер порогів і довідник заглушок ЄДРПОУ для прямих тестів _splitting_features/_temporal_features."""
    resolver = ThresholdResolver(load_threshold_rows(_EXTERNAL / "thresholds.csv"))
    placeholders = load_edrpou_placeholders(_EXTERNAL / "edrpou_placeholders.csv")
    return resolver, placeholders


# ── _splitting_features / _temporal_features: pl.DataFrame замість dict на всі tender_id ───


def test_splitting_features_when_three_awards_in_30_days_then_dataframe_contract_and_values(tmp_path: Path) -> None:
    # Arrange: та сама серія, що й у test_series_length_when_three_awards_in_30_days_then_last_row_is_three
    dates = [date(2023, 6, 1), date(2023, 6, 10), date(2023, 6, 20), date(2023, 8, 1)]
    rows = [
        _row(id=f"s{i}", buyer_id="BS", supplier_id="20000009", tender_value_kop=400_000, regime_date=day)
        for i, day in enumerate(dates, start=1)
    ]
    silver_path = _silver_path(tmp_path, rows)
    resolver, placeholders = _resolver_and_placeholders()

    # Act
    frame = _splitting_features(silver_path, _SPLIT_SQL, resolver, placeholders, frozenset(), ())

    # Assert: контракт колонок (dtype) і точні значення для відомих tender_id, не просто "не None"
    assert set(frame.columns) == {"tender_id", "series_length", "series_sum_crosses_threshold"}
    assert frame.schema["series_length"] == pl.Int64
    assert frame.schema["series_sum_crosses_threshold"] == pl.Int8
    by_id = {row["tender_id"]: row for row in frame.iter_rows(named=True)}
    assert by_id["s3"]["series_length"] == 3
    assert by_id["s4"]["series_length"] == 1


def test_splitting_features_when_supplier_is_hashed_zero_placeholder_then_null_row_kept_in_frame(
    tmp_path: Path,
) -> None:
    # Arrange: заглушковий постачальник -> NULL значення, рядок при цьому лишається в frame (1 на id)
    rows = [_row(id="h1", buyer_id="BH", supplier_id=_HASHED_ZERO, tender_value_kop=400_000)]
    silver_path = _silver_path(tmp_path, rows)
    resolver, placeholders = _resolver_and_placeholders()

    # Act
    frame = _splitting_features(silver_path, _SPLIT_SQL, resolver, placeholders, frozenset({_HASHED_ZERO}), ())

    # Assert
    assert frame.height == 1
    row = frame.row(0, named=True)
    assert row["series_length"] is None
    assert row["series_sum_crosses_threshold"] is None


def test_temporal_features_when_known_portfolio_then_dataframe_contract_and_december_weight(tmp_path: Path) -> None:
    # Arrange: картина замовника BA з test_december_weight_when_buyer_empty_across_deferred_window...
    rows = [
        _row(id="ba-jan", buyer_id="BA", regime_date=date(2022, 1, 15)),
        *(_row(id=f"ba-dec-{i}", buyer_id="BA", regime_date=date(2022, 12, 5)) for i in range(3)),
    ]
    silver = pl.DataFrame(rows, schema=_SILVER_SCHEMA)
    threshold_rows = load_threshold_rows(_EXTERNAL / "thresholds.csv")
    resolver = ThresholdResolver(threshold_rows)
    blackout_months = _deferred_calendar_months(threshold_rows)
    days = [day for day in silver.get_column("regime_date").unique().to_list() if day is not None]
    floors = {day: resolver.floor_disclosure(day) for day in days}

    # Act
    frame, out_of_span_rows, signed_rows = _temporal_features(silver, floors, blackout_months)

    # Assert: контракт колонок (dtype) і те саме число, що дає build_ind_tender на цій картині (IND-5b)
    assert set(frame.columns) == {
        "tender_id",
        "december_weight",
        "q4_weight",
        "days_to_award",
        "supplier_age_days",
        "is_cross_region",
    }
    assert frame.schema["is_cross_region"] == pl.Int8
    row = frame.filter(pl.col("tender_id") == "ba-dec-0").row(0, named=True)
    assert row["december_weight"] == pytest.approx(1.0)
    assert out_of_span_rows == 0
    assert signed_rows == 0


def test_train_window_rows_when_built_then_matches_explicit_regime_date_filter_height(tmp_path: Path) -> None:
    # Arrange: 3 рядки навчального вікна (2023), по одному до і після його меж
    rows = [
        _row(id="in1", tender_value_kop=1_000_000, regime_date=date(2023, 6, 1)),
        _row(id="in2", tender_value_kop=2_500_000, regime_date=date(2023, 6, 1)),
        _row(id="in3", tender_value_kop=4_000_000, regime_date=date(2023, 6, 1)),
        _row(id="out-early", tender_value_kop=1_000_000, regime_date=date(2022, 1, 1)),
        _row(id="out-late", tender_value_kop=1_000_000, regime_date=date(2025, 6, 1)),
    ]

    # Act
    report, _, _, _ = _build(tmp_path, rows)

    # Assert: те саме число, що дає незалежний explicit filter().height на тих самих межах _TRAIN_START/_TRAIN_END
    silver = pl.DataFrame(rows, schema=_SILVER_SCHEMA)
    expected = silver.filter(pl.col("regime_date").is_between(_TRAIN_START, _TRAIN_END)).height
    assert report.train_window_rows == expected == 3


def test_scaler_fit_when_row_outside_train_window_then_center_is_train_only_median(tmp_path: Path) -> None:
    # Arrange: три рядки у вікні дають distance 0.8 / 0.5 / 0.2; рядок 2025 року з distance ~0 - поза вікном
    rows = [
        _row(id="w1", tender_value_kop=1_000_000, regime_date=date(2023, 6, 1)),
        _row(id="w2", tender_value_kop=2_500_000, regime_date=date(2023, 6, 1)),
        _row(id="w3", tender_value_kop=4_000_000, regime_date=date(2023, 6, 1)),
        _row(id="out", tender_value_kop=4_999_999, regime_date=date(2025, 6, 1)),
    ]

    # Act
    report, _, _, _ = _build(tmp_path, rows)

    # Assert
    assert report.scaler_n_fit_rows == 3
    assert report.scaler["distance_to_salient_threshold"]["center"] == pytest.approx(0.5)


def test_scaler_fit_when_enrichment_features_present_then_days_to_award_and_supplier_age_scaled(tmp_path: Path) -> None:
    # Arrange: три рядки навчального вікна зі збагаченням (contract_date_signed) - days_to_award 4/9/14
    rows = [
        _row(
            id=f"e{i}",
            supplier_id=f"2000000{i}",
            regime_date=date(2023, 6, 1),
            contract_date_signed=date(2023, 6, 1 + offset),
        )
        for i, offset in enumerate((4, 9, 14), start=1)
    ]

    # Act
    report, _, _, _ = _build(tmp_path, rows)

    # Assert: SCR-1 читав ці ознаки медіаною тестової популяції, бо скейлер IND-5 їх не покривав
    assert report.scaler["days_to_award"]["center"] == pytest.approx(9.0)
    assert report.scaler["days_to_award"]["n_observed"] == 3
    assert report.scaler["supplier_age_days"]["n_observed"] == 3


def test_post_scaling_train_medians_when_built_then_close_to_zero(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(id=f"t{i}", tender_value_kop=v) for i, v in enumerate((1_000_000, 2_500_000, 4_000_000, 4_500_000))]

    # Act
    report, _, _, _ = _build(tmp_path, rows)

    # Assert
    median_distance = report.post_scaling_train_medians["distance_to_salient_threshold"]
    assert median_distance == pytest.approx(0.0, abs=1e-9)


def test_feature_registry_when_built_then_file_lists_feature_names(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(id="t1")]

    # Act
    _, _, _, registry_path = _build(tmp_path, rows)

    # Assert
    text = registry_path.read_text(encoding="utf-8")
    assert "distance_to_salient_threshold" in text
    assert "series_length" in text


def test_metrics_when_built_then_shape_is_complete_and_null_shares_bounded(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(id=f"t{i}") for i in range(3)]

    # Act
    report, _, _, _ = _build(tmp_path, rows)
    metrics = report.as_metrics()

    # Assert
    assert set(metrics) >= {
        "total_rows",
        "train_window_rows",
        "null_share",
        "concentration_left_censored_share",
        "contract_date_signed_out_of_span_rows",
        "contract_date_signed_out_of_span_share",
        "threshold_multi_lot_excluded_rows",
        "threshold_multi_lot_excluded_share",
        "scaler",
        "features_outside_supervised_internal_space",
        "dating_shift",
    }
    assert set(metrics["null_share"]) == set(_EMITTED)
    assert all(0.0 <= share <= 1.0 for share in metrics["null_share"].values())
    assert all("n_observed" in cell for cell in metrics["scaler"]["features"].values())
    shift = metrics["dating_shift"]
    assert set(shift) >= {
        "signed_slice_rows",
        "days_contract_minus_regime_by_segment",
        "days_published_minus_regime_by_segment",
        "future_award_pairs",
        "buyer_hhi_window_dating_agreement",
    }
    assert "note" in shift["future_award_pairs"]


def test_dating_shift_when_signed_slice_present_then_distribution_and_future_share_measured(tmp_path: Path) -> None:
    # Arrange: сегмент A (звітність) - договір підписано до оприлюднення, тож days_cds від'ємний
    rows = [
        _row(
            id="f",
            buyer_id="BA",
            supplier_id="50000001",
            segment="A",
            regime_date=date(2024, 6, 1),
            contract_date_signed=date(2024, 5, 20),
            award_value_kop=5_000,
        ),
        _row(
            id="p",
            buyer_id="BA",
            supplier_id="50000002",
            segment="A",
            regime_date=date(2024, 3, 1),
            contract_date_signed=date(2024, 2, 15),
            award_value_kop=5_000,
        ),
    ]

    # Act
    report, _, _, _ = _build(tmp_path, rows)

    # Assert
    shift = report.dating_shift
    assert shift["signed_slice_rows"] == 2
    segment_a = shift["days_contract_minus_regime_by_segment"]["A"]
    assert segment_a["n"] == 2
    assert segment_a["max"] == -12
    assert shift["future_award_pairs"]["pairs_with_known_sign_date"] == 1
    assert shift["future_award_pairs"]["share"] == 0.0
    assert "pearson" in shift["buyer_hhi_window_dating_agreement"]


def test_dating_shift_when_no_signed_rows_then_slice_empty_and_insufficient_n_marker(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(id=f"t{i}") for i in range(3)]

    # Act
    report, _, _, _ = _build(tmp_path, rows)

    # Assert
    shift = report.dating_shift
    assert shift["signed_slice_rows"] == 0
    assert shift["future_award_pairs"]["share"] is None
    # #11: явний маркер замість None - розрізняє «мало точок» і «сталий ряд»
    assert shift["buyer_hhi_window_dating_agreement"]["pearson"] == "insufficient_n"
    assert shift["buyer_hhi_window_dating_agreement"]["spearman"] == "insufficient_n"


def test_deferred_calendar_months_when_real_reference_book_then_february_to_october_2022() -> None:
    # Arrange: дві смуги-підлоги deferred у thresholds.csv - 28.02-28.06.2022 і 29.06-18.10.2022;
    # місяць із частковим покриттям (лютий, жовтень) входить цілком
    rows = load_threshold_rows(_EXTERNAL / "thresholds.csv")

    # Act
    result = _deferred_calendar_months(rows)

    # Assert
    assert result == {(2022, month) for month in range(2, 11)}


def test_deferred_calendar_months_when_window_row_has_no_valid_to_then_schema_error() -> None:
    # Arrange: відкрите вікно deferred - дефект довідника: множина місяців нескінченна
    rows = [
        ThresholdRow(
            valid_from=date(2022, 2, 28),
            valid_to=None,
            category="all",
            buyer_kind="general",
            threshold_uah=0,
            obligation="report",
            disclosure="deferred",
            legal_source="Постанова КМУ від 28.02.2022 № 169",
        )
    ]

    # Act / Assert
    with pytest.raises(SchemaError, match="valid_to"):
        _deferred_calendar_months(rows)


def test_december_weight_when_buyer_empty_across_deferred_window_then_matches_deferred_row_twin(tmp_path: Path) -> None:
    # Arrange: BA не має жодного рядка в лютому-жовтні 2022 - у вікні постанови 169 прямі договори
    # не оприлюднювалися, тому цих місяців у даних немає. BD має там рядки, видимі як deferred.
    # Видима картина в обох однакова: січень (1) + грудень (3), листопад порожній.
    # Рядки 2022-01 лежать поза навчальним вікном, але ознака рахується для всіх рядків
    rows = [
        _row(id="ba-jan", buyer_id="BA", regime_date=date(2022, 1, 15)),
        *(_row(id=f"ba-dec-{i}", buyer_id="BA", regime_date=date(2022, 12, 5)) for i in range(3)),
        _row(id="bd-jan", buyer_id="BD", regime_date=date(2022, 1, 15)),
        *(_row(id=f"bd-{month}", buyer_id="BD", regime_date=date(2022, month, 5)) for month in range(3, 11)),
        *(_row(id=f"bd-dec-{i}", buyer_id="BD", regime_date=date(2022, 12, 5)) for i in range(3)),
    ]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert: база обох - [1 (січень), 0 (листопад)] + грудень 3, медіана 1, вага (3-1)/(1+1) = 1,0
    by_id = _by_id(frame)
    assert by_id["ba-dec-0"]["december_weight"] == pytest.approx(1.0)
    assert by_id["ba-dec-0"]["december_weight"] == by_id["bd-dec-0"]["december_weight"]


def test_december_weight_when_empty_months_lie_outside_deferred_window_then_they_stay_measured_zeros(
    tmp_path: Path,
) -> None:
    # Arrange: BE - та сама видима картина, але цілком у 2023, де порожні місяці справді виміряні
    rows = [
        _row(id="ba-jan", buyer_id="BA", regime_date=date(2022, 1, 15)),
        *(_row(id=f"ba-dec-{i}", buyer_id="BA", regime_date=date(2022, 12, 5)) for i in range(3)),
        _row(id="be-jan", buyer_id="BE", regime_date=date(2023, 1, 15)),
        *(_row(id=f"be-dec-{i}", buyer_id="BE", regime_date=date(2023, 12, 5)) for i in range(3)),
    ]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert: у BE база [1, 0*10] має медіану 0 і дає (3-0)/(0+1) = 3,0; у BA невидимі місяці вікна
    # з бази виключені, тому 1,0 - різницю саме цих двох чисел і ховав дефект
    by_id = _by_id(frame)
    assert by_id["be-dec-0"]["december_weight"] == pytest.approx(3.0)
    assert by_id["ba-dec-0"]["december_weight"] == pytest.approx(1.0)


def test_q4_weight_when_row_in_disclosed_tail_of_october_2022_then_null(tmp_path: Path) -> None:
    # Arrange: жовтень 2022 - deferred до 18-го, voluntary з 19-го (резолвер). Рядок 25.10 розкритий,
    # але 18 днів місяця в даних відсутні. Раніше q4_weight рахувався на видимому "хвості" й відкривав
    # навчальне вікно (train_start=19.10.2022); тепер місяць у blackout, тому ваги NULL
    rows = [
        _row(id="jan", buyer_id="BT", regime_date=date(2022, 1, 15)),
        _row(id="oct-tail", buyer_id="BT", regime_date=date(2022, 10, 25)),
    ]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert
    row = _by_id(frame)["oct-tail"]
    assert row["q4_weight"] is None
    assert row["december_weight"] is None


# ── негативні / граничні ────────────────────────────────────────────────────


def test_concentration_when_regime_date_in_2022_then_window_features_null(tmp_path: Path) -> None:
    # Arrange: вікно рядка 2022-05-01 починається до 2022-01-01 - ліво-цензуровано
    rows = [
        _row(id="lc", buyer_id="B1", regime_date=date(2022, 5, 1)),
        _row(
            id="a1",
            buyer_id="B1",
            supplier_id="30000001",
            regime_date=date(2022, 3, 1),
            contract_date_signed=date(2022, 3, 1),
            award_value_kop=6_000,
        ),
    ]

    # Act
    report, frame, _, _ = _build(tmp_path, rows)

    # Assert
    row = _by_id(frame)["lc"]
    assert row["buyer_hhi_window"] is None
    assert row["top_supplier_share_window"] is None
    assert row["top_supplier_share_cpv5_window"] is None
    assert report.concentration_left_censored_share > 0.0


def test_supplier_age_when_contract_date_out_of_span_then_first_seen_not_shifted(tmp_path: Path) -> None:
    # Arrange: рік 2019 поза каркасом -> як None; вік іншого договору того самого постачальника не роздутий
    rows = [
        _row(id="dirty", supplier_id="40000001", regime_date=date(2023, 1, 5), contract_date_signed=date(2019, 1, 1)),
        _row(id="first", supplier_id="40000001", regime_date=date(2024, 2, 25), contract_date_signed=date(2024, 2, 25)),
        _row(id="later", supplier_id="40000001", regime_date=date(2024, 3, 1), contract_date_signed=date(2024, 3, 1)),
    ]

    # Act
    report, frame, _, _ = _build(tmp_path, rows)

    # Assert: перша поява = 2024-02-25 (рік 2019 відкинуто), вік договору 2024-03-01 = 5 днів
    assert _by_id(frame)["later"]["supplier_age_days"] == 5
    assert report.contract_date_signed_out_of_span_rows == 1


def test_floor_disclosure_when_deferred_window_then_threshold_features_null_without_disclosure_column(
    tmp_path: Path,
) -> None:
    # Arrange: silver-схема тут не містить колонки disclosure - режим береться лише з резолвера
    assert "disclosure" not in _SILVER_SCHEMA
    rows = [_row(id="d1", regime_date=date(2022, 4, 1))]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert
    row = frame.row(0, named=True)
    assert row["distance_to_salient_threshold"] is None
    assert row["in_salient_band_1pct"] is None


def test_threshold_features_when_currency_not_uah_then_null(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(id="eur", currency="EUR")]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert
    row = frame.row(0, named=True)
    assert row["distance_to_salient_threshold"] is None
    assert row["series_sum_crosses_threshold"] is None


def test_threshold_features_when_value_is_multi_lot_sum_then_null_and_counted(tmp_path: Path) -> None:
    # Arrange: value_source='lot' і n_lots>1 - сума кількох лотів, IND-1 виключає такий рядок
    rows = [
        _row(id="ml", tender_value_kop=2_500_000, value_source="lot", n_lots=3),
        _row(id="ok", tender_value_kop=2_500_000, value_source="tender", n_lots=1),
    ]

    # Act
    report, frame, _, _ = _build(tmp_path, rows)

    # Assert
    by_id = _by_id(frame)
    assert by_id["ml"]["distance_to_salient_threshold"] is None
    assert by_id["ml"]["in_salient_band_1pct"] is None
    assert by_id["ok"]["distance_to_salient_threshold"] == pytest.approx(0.5)
    assert report.threshold_multi_lot_excluded_rows == 1
    assert report.threshold_multi_lot_excluded_share == pytest.approx(0.5)


def test_series_features_when_supplier_is_hashed_zero_placeholder_then_excluded(tmp_path: Path) -> None:
    # Arrange: три «договори» одного захешованого нульового коду в межах 30 днів - не серія дроблення,
    # а троє непов'язаних контрагентів під однією заглушкою (те саме правило, що й у SQL-фільтрі концентрації)
    dates = [date(2023, 6, 1), date(2023, 6, 10), date(2023, 6, 20)]
    rows = [
        _row(id=f"h{i}", buyer_id="BH", supplier_id=_HASHED_ZERO, tender_value_kop=400_000, regime_date=day)
        for i, day in enumerate(dates, start=1)
    ]

    # Act
    _, frame, _, _ = _build(tmp_path, rows)

    # Assert
    for row in frame.iter_rows(named=True):
        assert row["series_length"] is None
        assert row["series_sum_crosses_threshold"] is None


def test_write_scaler_when_version_exists_with_different_numbers_then_raises(tmp_path: Path) -> None:
    # Arrange: перший прогін пише scaler_v1.json
    _build(tmp_path, [_row(id="a", tender_value_kop=1_000_000)], scaler_version="v1")

    # Act / Assert: другий прогін тих самих даних, але з іншим розподілом ознаки -> помилка, не тихе затирання
    with pytest.raises(IngestError, match="SCALER_VERSION"):
        _build(tmp_path, [_row(id="b", tender_value_kop=4_500_000)], scaler_version="v1")


def test_build_when_scaler_version_row_count_differs_then_raises_before_heavy_work(tmp_path: Path) -> None:
    # Arrange: перший прогін пише scaler_v1.json з n_fit_rows=1
    _build(tmp_path, [_row(id="a", tender_value_kop=1_000_000)], scaler_version="v1")

    # Act / Assert: інша кількість рядків навчального вікна під тією самою версією - рання перевірка
    # (_check_scaler_version_early) ловить розбіжність за n_fit_rows до важких обчислень ознак, не після них
    with pytest.raises(IngestError, match="SCALER_VERSION"):
        _build(
            tmp_path,
            [_row(id="a", tender_value_kop=1_000_000), _row(id="b", tender_value_kop=2_000_000)],
            scaler_version="v1",
        )


def test_write_scaler_when_rerun_with_same_data_then_file_not_rewritten(tmp_path: Path) -> None:
    # Arrange
    rows = [_row(id=f"t{i}", tender_value_kop=v) for i, v in enumerate((1_000_000, 2_500_000, 4_000_000))]
    _, _, scaler_path, _ = _build(tmp_path, rows, scaler_version="v2")
    first_mtime = scaler_path.stat().st_mtime_ns
    first_bytes = scaler_path.read_bytes()

    # Act
    _build(tmp_path, rows, scaler_version="v2")

    # Assert: ідемпотентність - той самий вміст, файл не переписано (mtime не змінився)
    assert scaler_path.read_bytes() == first_bytes
    assert scaler_path.stat().st_mtime_ns == first_mtime
    assert b"\r\n" not in first_bytes


def test_build_when_silver_missing_column_then_schema_error(tmp_path: Path) -> None:
    # Arrange
    silver_path = tmp_path / "silver.parquet"
    pl.DataFrame({"id": ["t1"]}, schema={"id": pl.String}).write_parquet(silver_path)

    # Act / Assert
    with pytest.raises(Exception, match="бракує колонок"):
        build_ind_tender(
            silver_path,
            _EXTERNAL,
            _SPLIT_SQL,
            _CONC_SQL,
            tmp_path / "out.parquet",
            tmp_path / "scaler.json",
            tmp_path / "registry.md",
            train_start=_TRAIN_START,
            train_end=_TRAIN_END,
            concentration_window_days=365,
            scaler_version="v1",
            pii_hash_pepper=_PEPPER,
        )
