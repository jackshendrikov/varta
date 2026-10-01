from collections.abc import Mapping, Sequence
from math import ceil
from pathlib import Path
from statistics import StatisticsError, correlation, median, quantiles
from tempfile import TemporaryDirectory
from typing import Any, Final, Literal

import polars as pl

from varta.core.sql_utils import as_literal as _as_literal

from ._constants import _DATING_SEGMENTS
from ._db import _bounded_connection
from ._reports import DatingSensitivityReport

__all__ = ["_dating_missingness", "_dating_sensitivity", "_dating_shift"]

_DATING_SHIFT_SQL: Final[str] = """
SET TimeZone='Europe/Kyiv';
COPY (
    WITH s AS (SELECT * FROM read_parquet('__SILVER__')),
    awards AS (
        SELECT buyer_id, supplier_id, regime_date AS ad_regime,
               CAST(contract_date_signed AS DATE) AS ad_signed,
               CAST(award_value_kop AS HUGEINT) AS v
        FROM s
        WHERE currency = 'UAH' AND regime_date IS NOT NULL
          AND award_value_kop IS NOT NULL AND award_value_kop >= 0
          AND __SUPPLIER_FILTER__
    ),
    focal AS (
        SELECT id, buyer_id, segment, regime_date,
               CAST(contract_date_signed AS DATE) AS cds,
               CAST(published_date AS DATE) AS pub
        FROM s
        WHERE contract_date_signed IS NOT NULL
          AND CAST(contract_date_signed AS DATE) BETWEEN DATE '2022-01-01' AND DATE '2025-12-31'
    ),
    sig AS (
        SELECT f.id, a.supplier_id, SUM(a.v) AS sv
        FROM focal f JOIN awards a
          ON a.buyer_id = f.buyer_id
         AND a.ad_signed IS NOT NULL
         AND a.ad_signed < f.regime_date
         AND a.ad_signed >= f.regime_date - __WINDOW__
        GROUP BY f.id, a.supplier_id
    ),
    sig_h AS (
        SELECT id, CAST(SUM(sv * sv) AS DOUBLE) / (CAST(SUM(sv) AS DOUBLE) * CAST(SUM(sv) AS DOUBLE)) AS hhi
        FROM sig GROUP BY id HAVING SUM(sv) > 0
    ),
    reg_pairs AS (
        SELECT f.id,
               COUNT(*) FILTER (WHERE a.ad_signed IS NOT NULL) AS known,
               COUNT(*) FILTER (WHERE a.ad_signed IS NOT NULL AND a.ad_signed > f.regime_date) AS future
        FROM focal f JOIN awards a
          ON a.buyer_id = f.buyer_id
         AND a.ad_regime < f.regime_date
         AND a.ad_regime >= f.regime_date - __WINDOW__
        GROUP BY f.id
    )
    SELECT f.id AS tender_id, f.segment AS segment,
           (f.cds - f.regime_date) AS days_cds,
           (f.pub - f.regime_date) AS days_pub,
           sh.hhi AS hhi_signed,
           COALESCE(rp.known, 0) AS pairs_known,
           COALESCE(rp.future, 0) AS pairs_future
    FROM focal f
    LEFT JOIN sig_h sh ON sh.id = f.id
    LEFT JOIN reg_pairs rp ON rp.id = f.id
) TO '__STAGE__' (FORMAT PARQUET, CODEC 'zstd');
"""

_DATING_SENSITIVITY_SQL: Final[str] = """
SET TimeZone='Europe/Kyiv';
COPY (
    WITH s AS (SELECT * FROM read_parquet('__SILVER__')),
    base AS (
        SELECT buyer_id, supplier_id, regime_date AS ad_regime,
               CAST(contract_date_signed AS DATE) AS ad_signed,
               CAST(award_value_kop AS HUGEINT) AS v
        FROM s
        WHERE currency = 'UAH' AND regime_date IS NOT NULL
          AND award_value_kop IS NOT NULL AND award_value_kop >= 0
          AND __SUPPLIER_FILTER__
    ),
    matched AS (
        SELECT * FROM base
        WHERE ad_signed IS NOT NULL
          AND ad_signed BETWEEN DATE '2022-01-01' AND DATE '2025-12-31'
    ),
    focal AS (
        SELECT id, buyer_id, regime_date, CAST(contract_date_signed AS DATE) AS cds
        FROM s
        WHERE regime_date IS NOT NULL AND contract_date_signed IS NOT NULL
          AND CAST(contract_date_signed AS DATE) BETWEEN DATE '2022-01-01' AND DATE '2025-12-31'
    ),
    reg_m AS (
        SELECT f.id AS id, a.supplier_id AS supplier_id, SUM(a.v) AS sv
        FROM focal f JOIN matched a
          ON a.buyer_id = f.buyer_id
         AND a.ad_regime < f.regime_date
         AND a.ad_regime >= f.regime_date - __WINDOW__
        GROUP BY 1, 2
    ),
    reg_m_h AS (
        SELECT id, CAST(SUM(sv * sv) AS DOUBLE) / (CAST(SUM(sv) AS DOUBLE) * CAST(SUM(sv) AS DOUBLE)) AS hhi
        FROM reg_m GROUP BY id HAVING SUM(sv) > 0
    ),
    sgn_m AS (
        SELECT f.id AS id, a.supplier_id AS supplier_id, SUM(a.v) AS sv
        FROM focal f JOIN matched a
          ON a.buyer_id = f.buyer_id
         AND a.ad_signed < f.cds
         AND a.ad_signed >= f.cds - __WINDOW__
        GROUP BY 1, 2
    ),
    sgn_m_h AS (
        SELECT id, CAST(SUM(sv * sv) AS DOUBLE) / (CAST(SUM(sv) AS DOUBLE) * CAST(SUM(sv) AS DOUBLE)) AS hhi
        FROM sgn_m GROUP BY id HAVING SUM(sv) > 0
    ),
    sgn_o AS (
        SELECT f.id AS id, a.supplier_id AS supplier_id, SUM(a.v) AS sv
        FROM focal f JOIN base a
          ON a.buyer_id = f.buyer_id
         AND a.ad_signed IS NOT NULL
         AND a.ad_signed < f.regime_date
         AND a.ad_signed >= f.regime_date - __WINDOW__
        GROUP BY 1, 2
    ),
    sgn_o_h AS (
        SELECT id, CAST(SUM(sv * sv) AS DOUBLE) / (CAST(SUM(sv) AS DOUBLE) * CAST(SUM(sv) AS DOUBLE)) AS hhi
        FROM sgn_o GROUP BY id HAVING SUM(sv) > 0
    ),
    fut AS (
        SELECT f.id AS id,
               COUNT(*) AS pairs_known,
               COUNT(*) FILTER (WHERE a.ad_signed > f.regime_date) AS pairs_future
        FROM focal f JOIN matched a
          ON a.buyer_id = f.buyer_id
         AND a.ad_regime < f.regime_date
         AND a.ad_regime >= f.regime_date - __WINDOW__
        GROUP BY 1
    )
    SELECT f.id AS tender_id,
           CAST(EXTRACT(year FROM f.regime_date) AS INTEGER) AS regime_year,
           (f.regime_date - DATE '2022-01-01') < __WINDOW__ AS regime_censored,
           (f.cds - DATE '2022-01-01') < __WINDOW__ AS signed_censored,
           rm.hhi AS regime_matched,
           sm.hhi AS signed_matched,
           so.hhi AS signed_observed,
           COALESCE(fp.pairs_known, 0) AS pairs_known,
           COALESCE(fp.pairs_future, 0) AS pairs_future
    FROM focal f
    LEFT JOIN reg_m_h rm ON rm.id = f.id
    LEFT JOIN sgn_m_h sm ON sm.id = f.id
    LEFT JOIN sgn_o_h so ON so.id = f.id
    LEFT JOIN fut fp ON fp.id = f.id
) TO '__STAGE__' (FORMAT PARQUET, CODEC 'zstd');
"""

_DATING_MISSINGNESS_SQL: Final[str] = """
SELECT CAST(EXTRACT(year FROM regime_date) AS INTEGER) AS y,
       COUNT(*) AS awards,
       COUNT(*) FILTER (
           WHERE contract_date_signed IS NOT NULL
             AND CAST(contract_date_signed AS DATE) BETWEEN DATE '2022-01-01' AND DATE '2025-12-31'
       ) AS signed_known
FROM read_parquet('__SILVER__')
WHERE currency = 'UAH' AND regime_date IS NOT NULL
  AND award_value_kop IS NOT NULL AND award_value_kop >= 0
  AND __SUPPLIER_FILTER__
GROUP BY 1 ORDER BY 1
"""

_TOP_K_SHARES: Final[tuple[tuple[str, float], ...]] = (("1pct", 0.01), ("5pct", 0.05), ("10pct", 0.10))

_DATING_SCOPE_BASE: Final[str] = (
    "focal-зріз - лише рядки silver із заповненою contract_date_signed у каркасі 2022-2025; "
    "розкриття дати договору самовідібране, тому результат узагальнюється на сукупність розкритих "
    "договорів, а не на всі процедури"
)
_DATING_SCOPE: Final[str] = _DATING_SCOPE_BASE


def _dating_shift(
    silver_path: Path, window_days: int, supplier_filter: str, concentration: pl.DataFrame
) -> dict[str, Any]:
    """Вимірює часовий зсув між regime_date та фактичною датою підписання договору."""
    with TemporaryDirectory() as tmp_dir:
        stage_path = Path(tmp_dir) / "dating_shift.parquet"
        sql = (
            _DATING_SHIFT_SQL.replace("__SILVER__", _as_literal(silver_path))
            .replace("__STAGE__", _as_literal(stage_path))
            .replace("__SUPPLIER_FILTER__", supplier_filter)
            .replace("__WINDOW__", str(int(window_days)))
        )
        connection = _bounded_connection(tmp_dir)
        try:
            connection.execute(sql)
        finally:
            connection.close()
        frame = pl.read_parquet(stage_path)

    frame = frame.join(concentration, on="tender_id", how="left")

    by_segment_cds: dict[str, dict[str, float | int | None]] = {}
    by_segment_pub: dict[str, dict[str, float | int | None]] = {}
    for segment in _DATING_SEGMENTS:
        segment_frame = frame.filter(pl.col("segment") == segment)
        by_segment_cds[segment] = _summary_stats(segment_frame.get_column("days_cds").drop_nulls().to_list())
        by_segment_pub[segment] = _summary_stats(segment_frame.get_column("days_pub").drop_nulls().to_list())

    pairs_known = int(frame.get_column("pairs_known").sum() or 0)
    pairs_future = int(frame.get_column("pairs_future").sum() or 0)

    regime_values: list[float] = []
    signed_values: list[float] = []
    for regime, signed in zip(
        frame.get_column("buyer_hhi_window").to_list(), frame.get_column("hhi_signed").to_list(), strict=True
    ):
        if regime is not None and signed is not None:
            regime_values.append(float(regime))
            signed_values.append(float(signed))

    return {
        "signed_slice_rows": frame.height,
        "note": "зріз малий на data/samples; репрезентативне число - на першому повному прогоні",
        "days_contract_minus_regime_by_segment": by_segment_cds,
        "days_published_minus_regime_by_segment": by_segment_pub,
        "future_award_pairs": {
            "pairs_with_known_sign_date": pairs_known,
            "future": pairs_future,
            "share": pairs_future / pairs_known if pairs_known else None,
            "note": (
                f"share рахується на pairs_with_known_sign_date (тут {pairs_known}); "
                "репрезентативне лише на повному прогоні, де дата підпису відома в багатьох записах портфеля"
            ),
        },
        "buyer_hhi_window_dating_agreement": {
            "n": len(regime_values),
            "pearson": _correlation_or_marker(regime_values, signed_values, method="linear"),
            "spearman": _correlation_or_marker(regime_values, signed_values, method="ranked"),
        },
    }


def _dating_scope(focal_by_regime_year: Mapping[str, int]) -> str:
    """Формує опис обмежень вибірки з урахуванням наявності записів за 2025 рік."""
    if focal_by_regime_year.get("2025", 0) == 0:
        return (
            f"{_DATING_SCOPE_BASE}; у focal-зрізі немає процедур із regime_date 2025 року, "
            "тому висновок про осі не узагальнюється на процедури 2025 року"
        )
    return _DATING_SCOPE_BASE


def _dating_sensitivity(
    silver_path: Path, window_days: int, supplier_filter: str, concentration: pl.DataFrame
) -> DatingSensitivityReport:
    """Оцінює чутливість показників концентрації до вибору дати та повноти портфеля."""
    with TemporaryDirectory() as tmp_dir:
        stage_path = Path(tmp_dir) / "dating_sensitivity.parquet"
        sql = (
            _DATING_SENSITIVITY_SQL.replace("__SILVER__", _as_literal(silver_path))
            .replace("__STAGE__", _as_literal(stage_path))
            .replace("__SUPPLIER_FILTER__", supplier_filter)
            .replace("__WINDOW__", str(int(window_days)))
        )
        missingness_sql = _DATING_MISSINGNESS_SQL.replace("__SILVER__", _as_literal(silver_path)).replace(
            "__SUPPLIER_FILTER__", supplier_filter
        )

        connection = _bounded_connection(tmp_dir)
        try:
            connection.execute(sql)
            missingness_rows = connection.execute(missingness_sql).fetchall()
        finally:
            connection.close()
        frame = pl.read_parquet(stage_path)

    frame = frame.join(concentration.rename({"buyer_hhi_window": "regime_full"}), on="tender_id", how="left")

    frame = frame.with_columns(
        pl.when(pl.col("regime_censored"))
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("regime_matched"))
        .alias("regime_matched"),
        pl.when(pl.col("signed_censored"))
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("signed_matched"))
        .alias("signed_matched"),
        pl.when(pl.col("regime_censored"))
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("signed_observed"))
        .alias("signed_observed"),
    )

    rows = frame.height
    observed_years = dict(frame.group_by("regime_year").len().iter_rows())
    all_years = sorted({2022, 2023, 2024, 2025} | {y for y in observed_years if y is not None})
    focal_by_regime_year: dict[str, int] = {str(year): observed_years.get(year, 0) for year in all_years}

    comparable_by_regime_year = {
        name: {
            year: frame.filter(
                (pl.col("regime_year") == int(year)) & pl.col(left).is_not_null() & pl.col(right).is_not_null()
            ).height
            for year in focal_by_regime_year
        }
        for name, left, right in (
            ("axis_effect", "regime_matched", "signed_matched"),
            ("current_pair", "regime_full", "signed_observed"),
        )
    }

    regime_censored = int(frame.get_column("regime_censored").sum() or 0)
    signed_censored = int(frame.get_column("signed_censored").sum() or 0)
    pairs_known = int(frame.get_column("pairs_known").sum() or 0)
    pairs_future = int(frame.get_column("pairs_future").sum() or 0)

    return DatingSensitivityReport(
        window_days=window_days,
        focal_rows=rows,
        focal_by_regime_year=focal_by_regime_year,
        comparable_by_regime_year=comparable_by_regime_year,
        left_censoring={
            "regime_axis_rows": regime_censored,
            "regime_axis_share": regime_censored / rows if rows else None,
            "signed_axis_rows": signed_censored,
            "signed_axis_share": signed_censored / rows if rows else None,
        },
        missingness=_dating_missingness(missingness_rows),
        future_pairs={
            "pairs_known": pairs_known,
            "pairs_future": pairs_future,
            "share": pairs_future / pairs_known if pairs_known else None,
            "note": (
                "знаменник - пари (фокус, award) портфеля regime_matched, у яких дата підпису відома "
                "за побудовою M; future - award, підписаний уже після дати фокуса"
            ),
        },
        comparisons={
            "axis_effect": _dating_pair(frame, "regime_matched", "signed_matched"),
            "coverage_effect": _dating_pair(frame, "regime_full", "regime_matched"),
            "current_pair": _dating_pair(frame, "regime_full", "signed_observed"),
        },
        top_k={
            "matched": _dating_top_k(frame, "regime_matched", "signed_matched"),
            "full_observed": _dating_top_k(frame, "regime_full", "signed_observed"),
        },
        scope=_dating_scope(focal_by_regime_year),
        interpretation=(
            "M — договори з відомою датою підпису в каркасі 2022–2025. Сукупність M однакова, "
            f"але склад {window_days}-денного вікна за двома осями може відрізнятися. "
            "`axis_effect` змінює також дату фокуса; `current_pair` для обох сторін зберігає "
            "дату фокуса `regime_date`. Кореляції мають різні спільні підтримки й не утворюють "
            "адитивного розкладу. Причина залишкової різниці між ними без окремого аналізу невідома."
        ),
    )


def _dating_missingness(rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Обчислює частку договорів без заповненої дати підписання у розрізі років."""
    by_year: dict[str, dict[str, int | float | None]] = {}
    total_awards = total_signed = 0
    for year, awards, signed in rows:
        awards_int = int(awards)
        signed_int = int(signed)
        total_awards += awards_int
        total_signed += signed_int
        by_year[str(int(year))] = {
            "awards": awards_int,
            "with_contract_date_signed": signed_int,
            "missing_share": (awards_int - signed_int) / awards_int if awards_int else None,
        }
    return {
        "active_uah_awards": total_awards,
        "with_contract_date_signed": total_signed,
        "missing_share": (total_awards - total_signed) / total_awards if total_awards else None,
        "by_regime_year": by_year,
        "note": (
            "активний UAH-award: відома regime_date, сума невід'ємна, код постачальника не заглушковий; "
            "дата підпису поза каркасом 2022-2025 рахується відсутньою"
        ),
    }


def _dating_pair(frame: pl.DataFrame, left: str, right: str) -> dict[str, Any]:
    """Розраховує метрики узгодженості та кореляції між двома варіантами датування."""
    left_values: list[float] = []
    right_values: list[float] = []
    for a, b in zip(frame.get_column(left).to_list(), frame.get_column(right).to_list(), strict=True):
        if a is not None and b is not None:
            left_values.append(float(a))
            right_values.append(float(b))

    return {
        "left": left,
        "right": right,
        "n_left": int(frame.get_column(left).is_not_null().sum()),
        "n_right": int(frame.get_column(right).is_not_null().sum()),
        "n": len(left_values),
        "pearson": _correlation_or_marker(left_values, right_values, method="linear"),
        "spearman": _correlation_or_marker(left_values, right_values, method="ranked"),
    }


def _dating_top_k(frame: pl.DataFrame, left: str, right: str) -> dict[str, dict[str, int | float | None]]:
    """Обчислює метрику Жаккара для перетину верхніх квантилів двох датувань."""
    common = frame.filter(pl.col(left).is_not_null() & pl.col(right).is_not_null())
    n = common.height
    result: dict[str, dict[str, int | float | None]] = {}

    for label, share in _TOP_K_SHARES:
        k = min(max(ceil(n * share), 1), n) if n else 0
        if k == 0:
            result[label] = {"k": 0, "n": 0, "intersection": 0, "jaccard": None}
            continue

        left_top = frozenset(_dating_top_ids(common, left, k))
        right_top = frozenset(_dating_top_ids(common, right, k))
        intersection = len(left_top & right_top)
        union = len(left_top | right_top)

        result[label] = {
            "k": k,
            "n": n,
            "intersection": intersection,
            "jaccard": intersection / union if union else None,
        }
    return result


def _dating_top_ids(frame: pl.DataFrame, column: str, k: int) -> list[str]:
    """Повертає ідентифікатори k найбільш концентрованих закупівель за заданою колонкою."""
    ordered = frame.sort([column, "tender_id"], descending=[True, False]).head(k)
    return [str(value) for value in ordered.get_column("tender_id").to_list()]


def _summary_stats(values: list[int]) -> dict[str, float | int | None]:
    """Обчислює зведені статистичні характеристики числового розподілу."""
    n_values = len(values)
    if n_values == 0:
        return {"n": 0, "median": None, "p10": None, "p90": None, "max": None}
    if n_values < 2:
        val = values[0]
        return {"n": 1, "median": val, "p10": val, "p90": val, "max": val}

    deciles = quantiles(values, n=10)
    return {"n": n_values, "median": median(values), "p10": deciles[0], "p90": deciles[8], "max": max(values)}


def _correlation_or_marker(x: list[float], y: list[float], *, method: Literal["linear", "ranked"]) -> float | str:
    """Обчислює коефіцієнт кореляції або повертає діагностичний маркер."""
    if len(x) < 2:
        return "insufficient_n"
    try:
        return correlation(x, y, method=method)
    except StatisticsError:
        return "constant_series"
