from dataclasses import dataclass
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError

# Фіксована ширина CPV-префіксу
_CPV2_RE: Final = r"^\d{2}$"
_CPV4_RE: Final = r"^\d{4}$"
_CPV5_RE: Final = r"^\d{5}$"

_SEGMENT_LETTERS: Final = frozenset({"A", "B", "C", "X"})

# award_value_* - завжди невід'ємні агрегати; price_change_amount навмисно відсутній - це знакова дельта ціни
_NON_NEGATIVE_MONEY_COLUMNS: Final = (
    "tender_value",
    "award_value",
    "award_value_total",
    "award_value_max",
    "award_value_min",
    "award_value_mean",
    "award_value_std",
)

_POLARS_COMPUTE_ERRORS: Final = (
    pl.exceptions.ComputeError,
    pl.exceptions.InvalidOperationError,
    pl.exceptions.SchemaError,
)


@dataclass(slots=True, frozen=True)
class ColumnRule:
    """Одне правило контракту для колонки: тип, обов'язковість, формат або діапазон значень."""

    column: str
    nullable: bool = True
    dtype: pl.DataType | type[pl.DataType] | None = None
    regex: str | None = None
    min_value: int | None = None
    max_value: int | None = None
    date_year_range: tuple[int, int] | None = None
    allowed: frozenset[str] | None = None
    not_null_when: str | None = None
    max_violation_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.regex is not None and (self.min_value is not None or self.max_value is not None):
            raise ValueError(f"{self.column}: regex і числовий діапазон в одному правилі не поєднуються")
        if self.date_year_range is not None and (self.min_value is not None or self.max_value is not None):
            raise ValueError(f"{self.column}: date_year_range і min/max в одному правилі не поєднуються")
        if self.allowed is not None and (
            self.regex is not None
            or self.min_value is not None
            or self.max_value is not None
            or self.date_year_range is not None
        ):
            raise ValueError(f"{self.column}: allowed і regex/діапазон в одному правилі не поєднуються")


@dataclass(slots=True, frozen=True)
class LayerContract:
    """Набір правил контракту для одного шару конвеєра (bronze, silver, ...)."""

    name: str
    rules: tuple[ColumnRule, ...]


@dataclass(slots=True, frozen=True)
class RuleViolation:
    """Порушення одного правила: скільки рядків і чи перевищено допустиму частку."""

    column: str
    kind: str
    count: int
    total_rows: int
    fraction: float
    allowed_fraction: float

    @property
    def is_fatal(self) -> bool:
        return self.fraction > self.allowed_fraction


@dataclass(slots=True, frozen=True)
class ContractReport:
    """Підсумок перевірки шару за контрактом - для reports/metrics/contracts_<layer>.json."""

    layer: str
    total_rows: int
    rules_checked: tuple[str, ...]
    violations: tuple[RuleViolation, ...]

    @property
    def fatal(self) -> tuple[RuleViolation, ...]:
        return tuple(violation for violation in self.violations if violation.is_fatal)

    def as_metrics(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "total_rows": self.total_rows,
            "passed": not self.fatal,
            "rules_checked": list(self.rules_checked),
            "violations": [
                {
                    "column": violation.column,
                    "kind": violation.kind,
                    "count": violation.count,
                    "fraction": violation.fraction,
                    "allowed_fraction": violation.allowed_fraction,
                    "fatal": violation.is_fatal,
                }
                for violation in self.violations
            ],
        }


BRONZE_CONTRACT: Final = LayerContract(
    name="bronze",
    rules=(
        ColumnRule("tender_id", nullable=False, dtype=pl.String),
        ColumnRule("ocid", nullable=False, dtype=pl.String),
        ColumnRule("published_date", nullable=False, date_year_range=(2022, 2025)),
        ColumnRule("year", nullable=False, dtype=pl.Int64),
        ColumnRule("procurement_method", nullable=False, dtype=pl.String),
        ColumnRule("main_procurement_category", nullable=False, max_violation_fraction=0.001),
        ColumnRule("currency", nullable=False, dtype=pl.String),
        ColumnRule("main_cpv_2_digit", dtype=pl.String, regex=_CPV2_RE),
        ColumnRule("main_cpv_4_digit", dtype=pl.String, regex=_CPV4_RE),
        ColumnRule("buyer_id", dtype=pl.String),
        ColumnRule("procuring_entity_id", dtype=pl.String),
        ColumnRule("supplier_id", dtype=pl.String),
        *(ColumnRule(column, dtype=pl.Int64, min_value=0) for column in _NON_NEGATIVE_MONEY_COLUMNS),
    ),
)


SILVER_CONTRACT: Final = LayerContract(
    name="silver",
    rules=(
        ColumnRule("id", nullable=False, dtype=pl.String),
        ColumnRule("cpv5", dtype=pl.String, regex=_CPV5_RE),
        ColumnRule("cpv2", dtype=pl.String, regex=_CPV2_RE),
        ColumnRule("cpv4", dtype=pl.String, regex=_CPV4_RE),
        ColumnRule("segment", nullable=False, dtype=pl.String, allowed=_SEGMENT_LETTERS),
        ColumnRule("tender_value_kop", dtype=pl.Int64, min_value=0),
        ColumnRule("threshold_applied_kop", dtype=pl.Int64, not_null_when="threshold_applicable"),
        ColumnRule("is_above_salient_threshold", dtype=pl.Boolean, not_null_when="threshold_applicable"),
        ColumnRule("regime_date", nullable=False, dtype=pl.Date),
    ),
)


def validate_layer(contract: LayerContract, frame: pl.DataFrame) -> ContractReport:
    """Перевіряє frame за контрактом шару; порушення понад допустиму частку зупиняє крок SchemaError."""
    total_rows = frame.height
    schema = frame.schema

    for rule in contract.rules:
        if rule.column not in schema:
            raise SchemaError(f"Контракт {contract.name}: колонка '{rule.column}' відсутня у шарі")
        if rule.dtype is not None and schema[rule.column] != rule.dtype:
            raise SchemaError(
                f"Контракт {contract.name}: колонка '{rule.column}' має тип {schema[rule.column]}, очікано {rule.dtype}"
            )

    checks = [(rule, kind, expr) for rule in contract.rules for kind, expr in _rule_exprs(rule)]

    try:
        sums = (
            frame.lazy().select([expr.sum().alias(str(i)) for i, (_, _, expr) in enumerate(checks)]).collect()
            if checks
            else None
        )
    except _POLARS_COMPUTE_ERRORS as exc:
        raise SchemaError(f"Контракт {contract.name}: не вдалося обчислити правило ({_brief(exc)})") from exc

    violations: list[RuleViolation] = []
    if sums is not None:
        for i, (rule, kind, _) in enumerate(checks):
            count = int(sums[0, str(i)])
            if count:
                violations.append(_violation(rule, kind, count, total_rows))

    report = ContractReport(
        layer=contract.name,
        total_rows=total_rows,
        rules_checked=tuple(f"{rule.column}:{kind}" for rule, kind, _ in checks),
        violations=tuple(violations),
    )
    fatal = report.fatal
    if fatal:
        details = "; ".join(
            f"{v.column} ({v.kind}): {v.count}/{v.total_rows} рядків ({v.fraction:.4%}) "
            f"> допустимих {v.allowed_fraction:.4%}"
            for v in fatal
        )
        raise SchemaError(f"Контракт {contract.name}: перевищено допустиму частку порушень - {details}")
    return report


def _rule_exprs(rule: ColumnRule) -> list[tuple[str, pl.Expr]]:
    """Повертає пари (тип_порушення, вираз "рядок порушує правило") для одного правила."""
    col = pl.col(rule.column)
    exprs: list[tuple[str, pl.Expr]] = []

    if not rule.nullable:
        exprs.append(("null", col.is_null()))

    if rule.regex is not None:
        exprs.append(("regex", col.is_not_null() & ~col.cast(pl.String).str.contains(rule.regex)))

    if rule.allowed is not None:
        exprs.append(("not_allowed", col.is_not_null() & ~col.is_in(rule.allowed)))

    if rule.not_null_when is not None:
        # Порушення: службовий предикат каже "поріг застосовний", а значення відсутнє
        exprs.append(("conditional_null", pl.col(rule.not_null_when) & col.is_null()))

    range_expr = _range_violation_expr(col, rule)
    if range_expr is not None:
        exprs.append(("range", range_expr))

    if rule.date_year_range is not None:
        low, high = rule.date_year_range
        year = col.dt.year()
        exprs.append(("date_year_range", col.is_not_null() & ((year < low) | (year > high))))

    return exprs


def _range_violation_expr(col: pl.Expr, rule: ColumnRule) -> pl.Expr | None:
    """Вираз "значення поза [min, max]" для наявних меж; None, якщо для колонки меж не задано."""
    if rule.min_value is None and rule.max_value is None:
        return None
    out_of_range = pl.lit(False)
    if rule.min_value is not None:
        out_of_range = out_of_range | (col < rule.min_value)
    if rule.max_value is not None:
        out_of_range = out_of_range | (col > rule.max_value)
    return col.is_not_null() & out_of_range


def _violation(rule: ColumnRule, kind: str, count: int, total_rows: int) -> RuleViolation:
    fraction = count / total_rows if total_rows else 0.0
    return RuleViolation(
        column=rule.column,
        kind=kind,
        count=count,
        total_rows=total_rows,
        fraction=fraction,
        allowed_fraction=rule.max_violation_fraction,
    )


def _brief(exc: Exception) -> str:
    """Повертає перший рядок повідомлення Polars - решта, зазвичай, лише службові підказки бібліотеки."""
    return str(exc).strip().splitlines()[0]
