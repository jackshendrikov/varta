from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import polars as pl

from varta.core.sql_utils import as_literal as _as_literal
from varta.domain.indicators.concentration import herfindahl

from ._constants import _CONCENTRATION_FLOOR, _UAH
from ._db import _bounded_connection
from ._scaling import _is_placeholder_code

__all__ = ["_concentration_frame", "_concentration_sweep"]

_CONCENTRATION_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "buyer_id",
    "cpv5",
    "regime_date",
    "supplier_id",
    "currency",
    "award_value_kop",
)
# Сентінел замість NULL для UInt32-кодів: недосяжний як реальний ідентифікатор у вибірці.
_NULL_CODE: Final[int] = 2**32 - 1
_EPOCH: Final[date] = date(1970, 1, 1)
_CONCENTRATION_FLOOR_ORDINAL: Final[int] = (_CONCENTRATION_FLOOR - _EPOCH).days


def _concentration_frame(silver_path: Path, sql_path: Path, window_days: int, supplier_filter: str) -> pl.DataFrame:
    """Виконує SQL-розрахунок концентрації у DuckDB через проміжний Parquet та повертає результат."""
    template = sql_path.read_text(encoding="utf-8")
    with TemporaryDirectory() as tmp_dir:
        stage_path = Path(tmp_dir) / "concentration.parquet"
        sql = (
            template.replace("__SILVER__", _as_literal(silver_path))
            .replace("__STAGE__", _as_literal(stage_path))
            .replace("__SUPPLIER_FILTER__", supplier_filter)
            .replace("__WINDOW__", str(int(window_days)))
        )
        connection = _bounded_connection(tmp_dir)
        try:
            connection.execute(sql)
        finally:
            connection.close()
        return pl.read_parquet(stage_path)


def _shared_enum(*columns: pl.Series) -> pl.Enum:
    """Створює спільний детермінований словник категорій для вирівнювання кодів між фреймами."""
    values = pl.concat([col.rename("v").drop_nulls().unique() for col in columns]).unique().sort()
    return pl.Enum(values)


def _enum_code(column: str, categories: pl.Enum) -> pl.Expr:
    """Конвертує рядкову колонку в числовий код спільного словника з заповненням сентінелом для null."""
    return pl.col(column).cast(categories).to_physical().cast(pl.UInt32).fill_null(_NULL_CODE)


def _prepare_awards(
    frame: pl.DataFrame, placeholder_literals: frozenset[str], placeholder_patterns: tuple[str, ...]
) -> pl.DataFrame:
    """Фільтрує валідні договори та відсіює постачальників-плейсхолдерів через векторизований lookup."""
    eligible = frame.filter(
        (pl.col("currency") == _UAH)
        & pl.col("regime_date").is_not_null()
        & pl.col("award_value_kop").is_not_null()
        & (pl.col("award_value_kop") >= 0)
        & pl.col("buyer_id").is_not_null()
        & pl.col("supplier_id").is_not_null()
    ).select(
        "buyer_id",
        pl.col("cpv5").alias("award_cpv5"),
        "supplier_id",
        pl.col("regime_date").alias("award_date"),
        "award_value_kop",
    )

    unique_suppliers = eligible.get_column("supplier_id").unique()
    placeholder_flags = [
        _is_placeholder_code(code, placeholder_literals, placeholder_patterns) for code in unique_suppliers.to_list()
    ]
    # Явний Boolean запобігає виведенню Null-типу на порожніх вибірках.
    placeholder_lookup = pl.DataFrame(
        {"supplier_id": unique_suppliers, "is_placeholder": pl.Series(placeholder_flags, dtype=pl.Boolean)}
    )

    return (
        eligible.join(placeholder_lookup, on="supplier_id", how="left")
        .filter(~pl.col("is_placeholder"))
        .drop("is_placeholder")
    )


def _build_buyer_bounds(award_buyers: list[int]) -> dict[int, tuple[int, int]]:
    """Обчислює діапазони індексів (start, end) для кожного покупця у відсортованому списку договорів."""
    bounds: dict[int, tuple[int, int]] = {}
    total = len(award_buyers)
    if total == 0:
        return bounds

    start = 0
    for i in range(1, total + 1):
        if i == total or award_buyers[i] != award_buyers[start]:
            bounds[award_buyers[start]] = (start, i)
            start = i
    return bounds


def _compute_sweep_metrics(
    tender_buyers: list[int],
    tender_dates: list[int | None],
    tender_cpv5s: list[int],
    award_dates: list[int],
    award_suppliers: list[int],
    award_cpv5s: list[int],
    award_values: list[int],
    buyer_bounds: dict[int, tuple[int, int]],
    window_days: int,
) -> tuple[list[bool], list[float | None], list[float | None], list[float | None]]:
    """Обчислює HHI та частки найбільших постачальників за алгоритмом ковзного вікна."""
    out_left_censored: list[bool] = []
    out_hhi: list[float | None] = []
    out_top_share: list[float | None] = []
    out_top_share_cpv5: list[float | None] = []

    active: dict[int, int] = {}
    active_by_cpv5: dict[int, dict[int, int]] = {}
    enter_idx = exit_idx = group_start = group_end = 0
    current_buyer = -1

    for i, buyer in enumerate(tender_buyers):
        if buyer != current_buyer:
            current_buyer = buyer
            active.clear()
            active_by_cpv5.clear()
            group_start, group_end = buyer_bounds.get(buyer, (0, 0))
            enter_idx = exit_idx = group_start

        day = tender_dates[i]
        if day is None:
            out_left_censored.append(False)
            out_hhi.append(None)
            out_top_share.append(None)
            out_top_share_cpv5.append(None)
            continue

        floor_ord = day - window_days

        while enter_idx < group_end and award_dates[enter_idx] < day:
            supp = award_suppliers[enter_idx]
            cpv = award_cpv5s[enter_idx]
            val = award_values[enter_idx]

            active[supp] = active.get(supp, 0) + val
            if cpv != _NULL_CODE:
                sub = active_by_cpv5.setdefault(cpv, {})
                sub[supp] = sub.get(supp, 0) + val
            enter_idx += 1

        while exit_idx < enter_idx and award_dates[exit_idx] < floor_ord:
            supp = award_suppliers[exit_idx]
            cpv = award_cpv5s[exit_idx]
            val = award_values[exit_idx]

            # Ключ не видаляється при нульовій сумі заради коректної обробки award_value_kop=0.
            active[supp] -= val
            if cpv != _NULL_CODE:
                active_by_cpv5[cpv][supp] -= val
            exit_idx += 1

        left_censored = floor_ord < _CONCENTRATION_FLOOR_ORDINAL
        out_left_censored.append(left_censored)
        if left_censored:
            out_hhi.append(None)
            out_top_share.append(None)
            out_top_share_cpv5.append(None)
            continue

        total = sum(active.values())
        if total > 0:
            out_hhi.append(herfindahl(active.values()))
            out_top_share.append(max(active.values()) / total)
        else:
            out_hhi.append(None)
            out_top_share.append(None)

        cpv_code = tender_cpv5s[i]
        cpv5_group = active_by_cpv5.get(cpv_code) if cpv_code != _NULL_CODE else None
        if cpv5_group:
            total_cpv5 = sum(cpv5_group.values())
            out_top_share_cpv5.append(max(cpv5_group.values()) / total_cpv5 if total_cpv5 > 0 else None)
        else:
            out_top_share_cpv5.append(None)

    return out_left_censored, out_hhi, out_top_share, out_top_share_cpv5


def _concentration_sweep(
    silver_path: Path, window_days: int, placeholder_literals: frozenset[str], placeholder_patterns: tuple[str, ...]
) -> pl.DataFrame:
    """Обчислює метрики ринкової концентрації замовників у ковзному часовому вікні."""
    frame = pl.scan_parquet(silver_path).select(_CONCENTRATION_COLUMNS).collect()
    tenders = frame.select("id", "buyer_id", "cpv5", "regime_date")
    awards = _prepare_awards(frame, placeholder_literals, placeholder_patterns)
    del frame

    # pl.Enum гарантує детерміновані спільні фізичні коди між різними DataFrame.
    buyer_enum = _shared_enum(tenders.get_column("buyer_id"), awards.get_column("buyer_id"))
    cpv5_enum = _shared_enum(tenders.get_column("cpv5"), awards.get_column("award_cpv5"))
    supplier_enum = _shared_enum(awards.get_column("supplier_id"))

    tenders = tenders.with_columns(
        _enum_code("buyer_id", buyer_enum).alias("buyer_code"), _enum_code("cpv5", cpv5_enum).alias("cpv5_code")
    ).sort(["buyer_code", "regime_date", "id"])

    awards = awards.with_columns(
        _enum_code("buyer_id", buyer_enum).alias("buyer_code"),
        _enum_code("award_cpv5", cpv5_enum).alias("cpv5_code"),
        _enum_code("supplier_id", supplier_enum).alias("supplier_code"),
    ).sort(["buyer_code", "award_date", "cpv5_code", "supplier_code", "award_value_kop"])

    tender_id = tenders.get_column("id")
    tender_buyers: list[int] = tenders.get_column("buyer_code").to_list()
    tender_dates: list[int | None] = tenders.get_column("regime_date").to_physical().to_list()
    tender_cpv5s: list[int] = tenders.get_column("cpv5_code").to_list()
    del tenders

    award_buyers: list[int] = awards.get_column("buyer_code").to_list()
    award_dates: list[int] = awards.get_column("award_date").to_physical().to_list()
    award_suppliers: list[int] = awards.get_column("supplier_code").to_list()
    award_cpv5s: list[int] = awards.get_column("cpv5_code").to_list()
    award_values: list[int] = awards.get_column("award_value_kop").to_list()
    del awards

    buyer_bounds = _build_buyer_bounds(award_buyers)

    left_censored, hhi, top_share, top_share_cpv5 = _compute_sweep_metrics(
        tender_buyers=tender_buyers,
        tender_dates=tender_dates,
        tender_cpv5s=tender_cpv5s,
        award_dates=award_dates,
        award_suppliers=award_suppliers,
        award_cpv5s=award_cpv5s,
        award_values=award_values,
        buyer_bounds=buyer_bounds,
        window_days=window_days,
    )

    return pl.DataFrame(
        {
            "tender_id": tender_id,
            "left_censored": left_censored,
            "buyer_hhi_window": hhi,
            "top_supplier_share_window": top_share,
            "top_supplier_share_cpv5_window": top_share_cpv5,
        },
        schema={
            "tender_id": pl.String,
            "left_censored": pl.Boolean,
            "buyer_hhi_window": pl.Float64,
            "top_supplier_share_window": pl.Float64,
            "top_supplier_share_cpv5_window": pl.Float64,
        },
    )
