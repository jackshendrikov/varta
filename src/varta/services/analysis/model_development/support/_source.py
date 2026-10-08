from collections.abc import Collection
from datetime import date
from typing import Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.domain.features import FEATURES
from varta.domain.scoring.support import ModelSupport
from varta.services.analysis.audit_history_features import AUDIT_HISTORY_FEATURES, build_audit_history_features
from varta.services.etl.bronze import org_id_expr

from ._config import SupportCandidateConfig
from ._metrics import SupportCoverage
from ._preprocessor import CURRENCY_COLUMN, DISCLOSURE_COLUMN, VALUE_COLUMN, in_support_expr

__all__ = ["BASE_COLUMNS", "ORG_CODE_COLUMNS", "PopulationSource", "normalize_org_codes", "required_feature_columns"]

ORG_CODE_COLUMNS: Final[tuple[str, ...]] = ("buyer_id", "procuring_entity_id", "supplier_id", "bidder_id")

BASE_COLUMNS: Final[tuple[str, ...]] = (
    "tender_id",
    "regime_date",
    "buyer_id",
    VALUE_COLUMN,
    CURRENCY_COLUMN,
    DISCLOSURE_COLUMN,
)
_SORT: Final[list[str]] = ["regime_date", "tender_id"]
_UAH: Final[str] = "UAH"
_UNKNOWN_DISCLOSURE: Final[str] = "unknown"
_AUDIT: Final[frozenset[str]] = frozenset(AUDIT_HISTORY_FEATURES)


def normalize_org_codes[FrameT: (pl.DataFrame, pl.LazyFrame)](frame: FrameT, columns: Collection[str]) -> FrameT:
    """Читає коди організацій рядками й доповнює нулями зліва до 8 знаків тим самим правилом, що й bronze-шар."""
    names = [name for name in ORG_CODE_COLUMNS if name in columns]
    return frame.with_columns(pl.col(name).cast(pl.String) for name in names).with_columns(
        org_id_expr(name) for name in names
    )


def required_feature_columns(config: SupportCandidateConfig) -> tuple[str, ...]:
    """Перелічує ознаки, що читаються зі сховища; історія моніторингів рахується на дату процедури окремо."""
    needed = {
        *config.reference.feature_names,
        *(name for candidate in config.candidates for name in candidate.feature_names),
    }
    return tuple(name for name in FEATURES if name in needed and name not in _AUDIT)


class PopulationSource:
    """Доступ до сукупності сегмента A: мічені рядки, сукупність ранжування й суцільне покриття підтримки."""

    def __init__(self, base: pl.LazyFrame, conclusions: pl.DataFrame) -> None:
        """Приймає лінивий кадр базових колонок і ознак та висновки моніторингів для історії замовника."""
        present = set(base.collect_schema().names())
        missing = [name for name in BASE_COLUMNS if name not in present]
        if missing:
            raise SchemaError(f"support population: бракує колонок {', '.join(missing)}")
        # Обидві сторони з'єднання історії нормалізуються одним правилом: ЄДРПОУ з провідним нулем не губиться
        self._base = normalize_org_codes(base, present)
        self._conclusions = normalize_org_codes(conclusions, conclusions.columns)

    def _with_audit_history(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Приєднує історію моніторингів замовника, доступну до дати процедури."""
        history = build_audit_history_features(frame.select("tender_id", "buyer_id", "regime_date"), self._conclusions)
        return frame.join(history, on="tender_id", how="left").sort(_SORT)

    def _window(self, start: date, end: date) -> pl.LazyFrame:
        """Обмежує сукупність вікном дат режиму включно."""
        return self._base.filter(pl.col("regime_date").is_between(start, end))

    def labeled(self, tender_ids: Collection[str], *, start: date, end: date) -> pl.DataFrame:
        """Повертає мічені процедури вікна з ознаками; рядки поза вікном не читаються взагалі."""
        keep = sorted({str(value) for value in tender_ids})
        frame = self._window(start, end).filter(pl.col("tender_id").is_in(keep)).collect()
        return self._with_audit_history(frame)

    def ranking(self, start: date, end: date, support: ModelSupport) -> pl.DataFrame:
        """Повертає всі процедури вікна в області підтримки, мічені й немічені, для стійкості топ-K."""
        frame = self._window(start, end).filter(in_support_expr(support)).collect()
        return self._with_audit_history(frame)

    def coverage(self, start: date, end: date, support: ModelSupport) -> SupportCoverage:
        """Рахує суцільне покриття вікна підтримкою за кількістю й гривневою сумою."""
        window = self._window(start, end)
        value = pl.col(VALUE_COLUMN)
        uah = (pl.col(CURRENCY_COLUMN) == _UAH).fill_null(value=False) & value.is_not_null() & (value >= 0)
        inside = in_support_expr(support)
        totals = window.select(
            pl.len().alias("n_total"),
            inside.sum().alias("n_in_support"),
            value.filter(uah).sum().alias("value_total"),
            value.filter(inside).sum().alias("value_in_support"),
        ).collect()
        by_disclosure = (
            window.group_by(pl.col(DISCLOSURE_COLUMN).fill_null(_UNKNOWN_DISCLOSURE))
            .len()
            .sort(DISCLOSURE_COLUMN)
            .collect()
        )
        row = totals.row(0, named=True)
        return SupportCoverage(
            n_total=int(row["n_total"]),
            n_in_support=int(row["n_in_support"] or 0),
            value_total_uah_kop=int(row["value_total"] or 0),
            value_in_support_kop=int(row["value_in_support"] or 0),
            n_by_disclosure={
                str(item[DISCLOSURE_COLUMN]): int(item["len"]) for item in by_disclosure.iter_rows(named=True)
            },
        )
