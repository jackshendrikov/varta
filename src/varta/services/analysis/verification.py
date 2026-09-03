import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any, Final

import polars as pl

from varta.core.exceptions import SchemaError


class AgreementClass(StrEnum):
    """Клас відповідності значення каркаса значенню в API."""

    EXACT = "exact"
    WITHIN_TOLERANCE = "within_tolerance"
    MISMATCH = "mismatch"
    MISSING_IN_API = "missing_in_api"
    INCOMPARABLE = "incomparable"


class CategoryOrigin(StrEnum):
    """Походження значення категорії предмета закупівлі."""

    AUTHENTIC = "authentic"
    DERIVED_FROM_CPV = "derived_from_cpv"
    UNUSABLE = "unusable"
    UNMAPPED = "unmapped"
    ABSENT_IN_BOTH = "absent_in_both"
    ABSENT_IN_DATASET = "absent_in_dataset"


_UAH: Final = "UAH"
_EDR_SCHEME: Final = "UA-EDR"
_TOLERANCE_KOP: Final = 1
_EXAMPLE_LIMIT: Final = 3
_ORG_CODE_WIDTH: Final = 8
_PERSON_CODE_WIDTH: Final = 10
_CPV_DIVISION_WIDTH: Final = 2
_CPV_GROUP_WIDTH: Final = 4
Z_95: Final = 1.959963984540054
_CLASS_PREFIX: Final = "cls__"
_DIMENSIONS: Final = ("procurement_method", "procurement_method_type")
_TENDER_ID_YEAR: Final = r"^UA-(\d{4})-"

_FRAME_COLUMNS: Final = (
    "id",
    "published_date",
    "buyer_id",
    "supplier_id",
    "procurement_method",
    "main_procurement_category",
    "main_cpv_code",
    "main_cpv_2_digit",
    "main_cpv_4_digit",
    "tender_value",
    "award_value",
    "currency",
    "number_of_tenderers",
    "number_of_bids",
)
_API_COLUMNS: Final = (
    "id",
    "tender_id",
    "procurement_method",
    "procurement_method_type",
    "main_procurement_category",
    "date",
    "date_created",
    "date_modified",
    "value_amount_kop",
    "value_currency",
    "procuring_entity_id",
    "procuring_entity_scheme",
    "procuring_entity_kind",
    "n_bids",
    "n_tenderers",
    "n_awards",
    "award_statuses",
    "award_amount_kop",
    "supplier_ids",
    "supplier_schemes",
    "cause_scheme",
)
_ITEM_COLUMNS: Final = ("id", "item_index", "classification_id", "unit_value_amount_kop")
_CPV_MAP_COLUMNS: Final = ("cpv_division", "category")


@dataclass(slots=True, frozen=True)
class FieldAgreement:
    """Підсумок звірки однієї колонки каркаса з відповідним полем API."""

    field: str
    frame_column: str
    api_column: str
    counts: dict[str, int]
    examples: dict[str, tuple[str, ...]]

    @property
    def total(self) -> int:
        """Кількість перевірених процедур."""
        return sum(self.counts.values())

    @property
    def agreed(self) -> int:
        """Кількість точних збігів і збігів у межах допуску."""
        return self.counts[AgreementClass.EXACT] + self.counts[AgreementClass.WITHIN_TOLERANCE]


@dataclass(slots=True, frozen=True)
class StratumAgreement:
    """Підсумок звірки колонки в межах однієї страти розрізу."""

    dimension: str
    stratum: str
    field: str
    counts: dict[str, int]

    @property
    def total(self) -> int:
        """Кількість перевірених процедур у страті."""
        return sum(self.counts.values())

    @property
    def agreed(self) -> int:
        """Кількість точних збігів і збігів у межах допуску."""
        return self.counts[AgreementClass.EXACT] + self.counts[AgreementClass.WITHIN_TOLERANCE]


@dataclass(slots=True, frozen=True)
class CategoryOutcome:
    """Кількість процедур із визначеним походженням категорії."""

    origin: str
    n: int
    examples: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class CategoryCell:
    """Клітинка матриці значень із трьох джерел: датасет, API і довідник CPV."""

    dataset: str | None
    api: str | None
    cpv_map: str | None
    origin: str
    n: int


@dataclass(slots=True, frozen=True)
class CategoryAnalysis:
    """Розкладання поля main_procurement_category за трьома джерелами значення."""

    total: int
    outcomes: tuple[CategoryOutcome, ...] = ()
    matrix: tuple[CategoryCell, ...] = ()


@dataclass(slots=True, frozen=True)
class PublishedDateAnalysis:
    """Перевірка гіпотези, що published_date каркаса відповідає dateModified, а не даті оприлюднення."""

    total: int
    equal_api_date: int
    equal_date_modified: int
    equal_date_created: int
    tender_id_year_parsed: int
    tender_id_year_differs: int
    lag_min_days: int | None = None
    lag_median_days: float | None = None
    lag_p90_days: float | None = None
    lag_max_days: int | None = None
    lag_positive: int = 0
    lag_over_30: int = 0
    lag_over_180: int = 0

    @property
    def conclusion(self) -> str:
        """Формує текстовий висновок за виміряними частками."""
        if self.total == 0:
            return "Порівняння не виконано: жодна процедура каркаса не зіставилася з первинним джерелом."
        to_date = _share(self.equal_api_date, self.total) * 100
        to_modified = _share(self.equal_date_modified, self.total) * 100
        to_created = _share(self.equal_date_created, self.total) * 100
        shifted = _share(self.tender_id_year_differs, self.tender_id_year_parsed) * 100
        verdict = (
            "published_date відповідає даті останньої зміни запису (dateModified), а не даті оприлюднення"
            if max(to_date, to_modified) > to_created
            else "published_date ближча до дати створення процедури, ніж до дат зміни запису"
        )
        return (
            f"published_date збігається з полем API date у {to_date:.2f} % процедур "
            f"і з dateModified у {to_modified:.2f} %, а з dateCreated - лише у {to_created:.2f} %; "
            f"у {shifted:.2f} % процедур рік у tenderID не збігається з роком published_date. "
            f"Отже, {verdict}; для прив'язки процедури до режиму регулювання її слід відносити "
            f"до періоду за dateCreated."
        )


@dataclass(slots=True, frozen=True)
class AwardShape:
    """Форма рішень про переможця: пояснює розбіжності скалярного award_value каркаса."""

    total: int
    multi_award: int
    non_active_award: int
    affected: int
    examples: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class CauseSchemeCheck:
    """Розподіл схем підстави закупівлі після початку обов'язкового розкриття."""

    eligible: int
    with_scheme: int
    decree1178: int
    law922: int
    other: int


@dataclass(slots=True, frozen=True)
class VerificationReport:
    """Результат звірки вибіркового каркаса з первинним джерелом на перетині ключа."""

    api_rows: int
    matched_rows: int
    unmatched_api_rows: int
    fields: tuple[FieldAgreement, ...]
    strata: tuple[StratumAgreement, ...]
    category: CategoryAnalysis
    published_date: PublishedDateAnalysis
    award_shape: AwardShape
    cause_scheme: CauseSchemeCheck
    defense_entities: int
    decree1178_start: date

    def as_metrics(self) -> dict[str, Any]:
        """Повертає метрики для verification.json."""
        return {
            "api_rows": self.api_rows,
            "matched_rows": self.matched_rows,
            "unmatched_api_rows": self.unmatched_api_rows,
            "tolerance_kop": _TOLERANCE_KOP,
            "sampling": {
                "strata_proportional": False,
                "population_generalization": "deferred_to_VER-2",
                "interval": "wilson_95_srs",
                "note": (
                    "Страти вибірки непропорційні до сукупності: наведені частки описують вибірку, "
                    "а не генеральну сукупність. Інтервали Вілсона обчислено за припущенням простої "
                    "випадкової вибірки і в цій задачі є лише нижньою межею невизначеності."
                ),
            },
            "fields": [_field_metrics(item) for item in self.fields],
            "by_procurement_method": [_stratum_metrics(row) for row in self.strata if row.dimension == _DIMENSIONS[0]],
            "by_procurement_method_type": [
                _stratum_metrics(row) for row in self.strata if row.dimension == _DIMENSIONS[1]
            ],
            "main_procurement_category": self._category_metrics(),
            "published_date_analysis": self._published_date_metrics(),
            "defense_share": _share_block(self.defense_entities, self.matched_rows),
            "award_shape": {
                "multi_award": _share_block(self.award_shape.multi_award, self.award_shape.total),
                "non_active_award": _share_block(self.award_shape.non_active_award, self.award_shape.total),
                "affected": _share_block(self.award_shape.affected, self.award_shape.total),
                "examples": list(self.award_shape.examples),
            },
            "cause_scheme_check": {
                "cutoff_date": self.decree1178_start.isoformat(),
                "eligible": self.cause_scheme.eligible,
                "with_scheme": self.cause_scheme.with_scheme,
                "decree1178": _share_block(self.cause_scheme.decree1178, self.cause_scheme.with_scheme),
                "law922": _share_block(self.cause_scheme.law922, self.cause_scheme.with_scheme),
                "other": self.cause_scheme.other,
            },
        }

    def as_agreement_table(self) -> pl.DataFrame:
        """Повертає довгу таблицю класів відповідності."""
        rows = [
            {
                "field": item.field,
                "frame_column": item.frame_column,
                "api_column": item.api_column,
                "class": str(name),
                "n": item.counts[name],
                "share": _share(item.counts[name], item.total),
            }
            for item in self.fields
            for name in AgreementClass
        ]
        return pl.DataFrame(
            rows,
            schema={
                "field": pl.String,
                "frame_column": pl.String,
                "api_column": pl.String,
                "class": pl.String,
                "n": pl.Int64,
                "share": pl.Float64,
            },
        )

    def _category_metrics(self) -> dict[str, Any]:
        """Формує метрики тристоронньої матриці категорій."""
        observed = {outcome.origin: outcome for outcome in self.category.outcomes}
        return {
            "total": self.category.total,
            "origins": {
                str(origin): {
                    **_share_block(observed[origin].n if origin in observed else 0, self.category.total),
                    "examples": list(observed[origin].examples) if origin in observed else [],
                }
                for origin in CategoryOrigin
            },
            "matrix": [
                {"dataset": cell.dataset, "api": cell.api, "cpv_map": cell.cpv_map, "origin": cell.origin, "n": cell.n}
                for cell in self.category.matrix
            ],
        }

    def _published_date_metrics(self) -> dict[str, Any]:
        """Формує метрики перевірки published_date."""
        analysis = self.published_date
        return {
            "total": analysis.total,
            "equal_api_date": _share_block(analysis.equal_api_date, analysis.total),
            "equal_date_modified": _share_block(analysis.equal_date_modified, analysis.total),
            "equal_date_created": _share_block(analysis.equal_date_created, analysis.total),
            "tender_id_year_parsed": analysis.tender_id_year_parsed,
            "tender_id_year_differs": _share_block(analysis.tender_id_year_differs, analysis.tender_id_year_parsed),
            "lag_days": {
                "min": analysis.lag_min_days,
                "median": analysis.lag_median_days,
                "p90": analysis.lag_p90_days,
                "max": analysis.lag_max_days,
                "over_0": _share_block(analysis.lag_positive, analysis.total),
                "over_30": _share_block(analysis.lag_over_30, analysis.total),
                "over_180": _share_block(analysis.lag_over_180, analysis.total),
            },
            "conclusion": analysis.conclusion,
        }


@dataclass(slots=True, frozen=True)
class _FieldSpec:
    """Опис поля, яке підлягає перевірці."""

    name: str
    frame_column: str
    api_column: str
    expr: pl.Expr


def wilson_interval(successes: float, total: float, z: float = Z_95) -> tuple[float, float]:
    """Обчислює двобічний 95-відсотковий інтервал Вілсона; дробові аргументи - ефективний обсяг стратифікації."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def compare(
    frame: pl.DataFrame, api: pl.DataFrame, items: pl.DataFrame, cpv_map: pl.DataFrame, decree1178_start: date
) -> VerificationReport:
    """Перевіряє каркас на перетині id з даними API."""
    _require_columns(frame, _FRAME_COLUMNS, "каркас")
    _require_columns(api, _API_COLUMNS, "api_tenders")
    _require_columns(items, _ITEM_COLUMNS, "api_items")
    _require_columns(cpv_map, _CPV_MAP_COLUMNS, "cpv_category_map")
    _reject_duplicate_ids(api, "api_tenders")

    joined = _join(frame, api, items, cpv_map)
    _reject_duplicate_ids(joined, "каркас у перетині ключа")
    specs = _field_specs()
    classified = joined.with_columns([spec.expr.alias(_CLASS_PREFIX + spec.name) for spec in specs])
    long = _unpivot_classes(classified, specs)

    matched_keys = frame.select("id").unique().join(api.select("id").unique(), on="id", how="semi").height
    return VerificationReport(
        api_rows=api.height,
        matched_rows=joined.height,
        unmatched_api_rows=api.select("id").n_unique() - matched_keys,
        fields=_field_agreements(long, specs),
        strata=_stratum_agreements(long, specs),
        category=_category_analysis(classified),
        published_date=_published_date_analysis(classified),
        award_shape=_award_shape(classified),
        cause_scheme=_cause_scheme_check(classified, decree1178_start),
        defense_entities=int(classified.select((pl.col("api_entity_kind") == "defense").sum()).item()),
        decree1178_start=decree1178_start,
    )


def render_markdown(table: pl.DataFrame) -> str:
    """Рендерить таблицю відповідності у Markdown."""
    header = f"| {' | '.join(table.columns)} |"
    divider = f"| {' | '.join('---' for _ in table.columns)} |"
    body = [f"| {' | '.join(_cell(value) for value in row)} |" for row in table.iter_rows()]
    return "\n".join([header, divider, *body]) + "\n"


def render_latex(table: pl.DataFrame) -> str:
    """Рендерить таблицю відповідності в оточенні LaTeX tabular."""
    alignment = "".join("r" if table.schema[name].is_numeric() else "l" for name in table.columns)
    lines = [
        f"\\begin{{tabular}}{{{alignment}}}",
        "\\hline",
        " & ".join(_latex(name) for name in table.columns) + " \\\\",
        "\\hline",
    ]
    lines.extend(" & ".join(_latex(_cell(value)) for value in row) + " \\\\" for row in table.iter_rows())
    lines.extend(["\\hline", "\\end{tabular}"])
    return "\n".join(lines) + "\n"


def _require_columns(table: pl.DataFrame, columns: Sequence[str], source: str) -> None:
    """Перевіряє наявність обов'язкових колонок."""
    missing = [name for name in columns if name not in table.columns]
    if missing:
        raise SchemaError(f"{source}: бракує колонок {', '.join(missing)}")


def _reject_duplicate_ids(table: pl.DataFrame, source: str) -> None:
    """Відхиляє таблицю з дубльованими ідентифікаторами процедур."""
    duplicates = table.height - table.select("id").n_unique()
    if duplicates:
        raise SchemaError(f"{source}: {duplicates} дубльованих id")


def _join(frame: pl.DataFrame, api: pl.DataFrame, items: pl.DataFrame, cpv_map: pl.DataFrame) -> pl.DataFrame:
    """Об'єднує каркас, API, позиції та довідник CPV на рівні процедури."""
    frame_side = frame.select(_FRAME_COLUMNS)
    api_side = api.select(
        pl.col("id"),
        pl.col("tender_id").alias("api_tender_id"),
        pl.col("procurement_method").alias("api_procurement_method"),
        pl.col("procurement_method_type"),
        pl.col("main_procurement_category").alias("api_category"),
        pl.col("date").alias("api_date"),
        pl.col("date_created").alias("api_date_created"),
        pl.col("date_modified").alias("api_date_modified"),
        pl.col("value_amount_kop").alias("api_value_kop"),
        pl.col("value_currency").alias("api_currency"),
        pl.col("procuring_entity_id").alias("api_entity_id"),
        pl.col("procuring_entity_scheme").alias("api_entity_scheme"),
        pl.col("procuring_entity_kind").alias("api_entity_kind"),
        pl.col("n_bids").alias("api_n_bids"),
        pl.col("n_tenderers").alias("api_n_tenderers"),
        pl.col("n_awards").alias("api_n_awards"),
        pl.col("award_statuses").alias("api_award_statuses"),
        pl.col("award_amount_kop").alias("api_award_kop"),
        pl.col("supplier_ids").alias("api_supplier_ids"),
        pl.col("supplier_schemes").alias("api_supplier_schemes"),
        pl.col("cause_scheme").alias("api_cause_scheme"),
    )
    map_side = cpv_map.select(
        pl.col("cpv_division").str.zfill(_CPV_DIVISION_WIDTH).alias("map_division"),
        pl.col("category").alias("map_category"),
    ).unique(subset=["map_division"], keep="first", maintain_order=True)

    return (
        frame_side.join(api_side, on="id", how="inner")
        .join(_modal_cpv(items), on="id", how="left")
        .join(map_side, left_on="main_cpv_2_digit", right_on="map_division", how="left")
        .with_columns(
            pl.col("api_supplier_ids").list.eval(_pad_supplier(pl.element())).alias("api_supplier_padded"),
            _pad_org(pl.col("api_entity_id")).alias("api_entity_padded"),
        )
        .sort("id")
    )


def _modal_cpv(items: pl.DataFrame) -> pl.DataFrame:
    """Визначає модальний CPV процедури з детермінованим розв'язанням нічиї."""
    grouped = (
        items.select(_ITEM_COLUMNS)
        .group_by("id", "classification_id")
        .agg(
            pl.len().alias("item_count"),
            # Вартість позиції заповнена рідко: відсутнє значення не має вигравати нічию, тому опускається в кінець
            pl.col("unit_value_amount_kop").max().fill_null(-1).alias("top_unit_value"),
            pl.col("item_index").min().alias("first_index"),
        )
    )
    return (
        grouped.sort(["id", "item_count", "top_unit_value", "first_index"], descending=[False, True, True, False])
        .unique(subset=["id"], keep="first", maintain_order=True)
        .select(pl.col("id"), pl.col("classification_id").alias("modal_cpv"))
    )


def _pad_org(expr: pl.Expr) -> pl.Expr:
    """Доповнює код ЄДРПОУ до восьми символів."""
    return pl.when(expr.is_null() | (expr == "")).then(None).otherwise(expr.str.zfill(_ORG_CODE_WIDTH))


def _pad_supplier(expr: pl.Expr) -> pl.Expr:
    """Доповнює код постачальника до 8 або 10 символів за його довжиною."""
    padded = (
        pl.when(expr.str.len_chars() > _ORG_CODE_WIDTH)
        .then(expr.str.zfill(_PERSON_CODE_WIDTH))
        .otherwise(expr.str.zfill(_ORG_CODE_WIDTH))
    )
    return pl.when(expr.is_null() | (expr == "")).then(None).otherwise(padded)


def _field_specs() -> tuple[_FieldSpec, ...]:
    """Повертає перелік полів для перевірки."""
    return (
        _FieldSpec("tender_value", "tender_value", "value_amount_kop", _money_class("tender_value", "api_value_kop")),
        _FieldSpec("award_value", "award_value", "award_amount_kop", _money_class("award_value", "api_award_kop")),
        _FieldSpec("supplier_id", "supplier_id", "supplier_ids", _supplier_class()),
        _FieldSpec("buyer_id", "buyer_id", "procuring_entity_id", _buyer_class()),
        _FieldSpec("main_cpv_code", "main_cpv_code", "classification_id", _cpv_class("main_cpv_code", None)),
        _FieldSpec(
            "main_cpv_4_digit",
            "main_cpv_4_digit",
            "classification_id",
            _cpv_class("main_cpv_4_digit", _CPV_GROUP_WIDTH),
        ),
        _FieldSpec("published_date_vs_api_date", "published_date", "date", _date_class("api_date")),
        _FieldSpec("published_date_vs_date_created", "published_date", "date_created", _date_class("api_date_created")),
        _FieldSpec(
            "number_of_tenderers",
            "number_of_tenderers",
            "n_tenderers",
            _count_class("number_of_tenderers", "api_n_tenderers"),
        ),
        _FieldSpec("number_of_bids", "number_of_bids", "n_bids", _count_class("number_of_bids", "api_n_bids")),
        _FieldSpec(
            "procurement_method",
            "procurement_method",
            "procurement_method",
            _equality_class(pl.col("procurement_method"), pl.col("api_procurement_method")),
        ),
        _FieldSpec(
            "main_procurement_category",
            "main_procurement_category",
            "main_procurement_category",
            _equality_class(pl.col("main_procurement_category"), pl.col("api_category")),
        ),
    )


def _money_class(frame_column: str, api_column: str) -> pl.Expr:
    """Порівнює грошові поля з допуском в одну копійку."""
    frame_value, api_value = pl.col(frame_column), pl.col(api_column)
    difference = (frame_value - api_value).abs()
    return (
        pl.when((pl.col("currency") != _UAH) | (pl.col("api_currency") != _UAH))
        .then(pl.lit(AgreementClass.INCOMPARABLE.value))
        .when(frame_value.is_null() & api_value.is_null())
        .then(pl.lit(AgreementClass.EXACT.value))
        .when(api_value.is_null())
        .then(pl.lit(AgreementClass.MISSING_IN_API.value))
        .when(frame_value.is_null())
        .then(pl.lit(AgreementClass.MISMATCH.value))
        .when(difference == 0)
        .then(pl.lit(AgreementClass.EXACT.value))
        .when(difference <= _TOLERANCE_KOP)
        .then(pl.lit(AgreementClass.WITHIN_TOLERANCE.value))
        .otherwise(pl.lit(AgreementClass.MISMATCH.value))
    )


def _count_class(frame_column: str, api_column: str) -> pl.Expr:
    """Порівнює дискретні лічильники без допуску."""
    return _equality_class(pl.col(frame_column), pl.col(api_column))


def _date_class(api_column: str) -> pl.Expr:
    """Порівнює дати на рівні календарної дати."""
    return _equality_class(pl.col("published_date").dt.date(), pl.col(api_column).dt.date())


def _cpv_class(frame_column: str, width: int | None) -> pl.Expr:
    """Порівнює CPV каркаса з модальним CPV позицій."""
    modal = pl.col("modal_cpv") if width is None else pl.col("modal_cpv").str.slice(0, width)
    return (
        pl.when(pl.col("modal_cpv").is_null())
        .then(pl.lit(AgreementClass.INCOMPARABLE.value))
        .otherwise(_equality_class(pl.col(frame_column), modal))
    )


def _supplier_class() -> pl.Expr:
    """Порівнює supplier_id з кодами постачальників у чинних рішеннях."""
    padded = pl.col("api_supplier_padded")
    frame_value = pl.col("supplier_id")
    # Замаскована пропозиція дає список [null]: коду в API немає так само, як і в порожньому списку
    no_api_code = (pl.col("api_supplier_ids").list.len() == 0) | pl.col("api_supplier_ids").list.eval(
        pl.element().is_null()
    ).list.all()
    # Схема відсутня або не UA-EDR -> реєстр інший, числове ядро коду непорівнянне
    foreign = (
        pl.col("api_supplier_schemes").list.eval(pl.element().is_null() | (pl.element() != _EDR_SCHEME)).list.any()
    )
    bad_width = ~padded.list.eval(pl.element().str.len_chars().is_in([_ORG_CODE_WIDTH, _PERSON_CODE_WIDTH])).list.all()
    return (
        pl.when(no_api_code & frame_value.is_null())
        .then(pl.lit(AgreementClass.EXACT.value))
        .when(no_api_code)
        .then(pl.lit(AgreementClass.MISSING_IN_API.value))
        .when(foreign | bad_width)
        .then(pl.lit(AgreementClass.INCOMPARABLE.value))
        .when(frame_value.is_null())
        .then(pl.lit(AgreementClass.MISMATCH.value))
        .when(padded.list.contains(frame_value))
        .then(pl.lit(AgreementClass.EXACT.value))
        .otherwise(pl.lit(AgreementClass.MISMATCH.value))
    )


def _buyer_class() -> pl.Expr:
    """Порівнює buyer_id з ідентифікатором замовника."""
    padded = pl.col("api_entity_padded")
    frame_padded = _pad_org(pl.col("buyer_id"))
    off_form = (
        pl.col("api_entity_scheme").is_null()
        | (pl.col("api_entity_scheme") != _EDR_SCHEME)
        | (padded.is_not_null() & (padded.str.len_chars() != _ORG_CODE_WIDTH))
        | (frame_padded.is_not_null() & (frame_padded.str.len_chars() != _ORG_CODE_WIDTH))
    )
    return (
        pl.when(off_form)
        .then(pl.lit(AgreementClass.INCOMPARABLE.value))
        .otherwise(_equality_class(frame_padded, padded))
    )


def _equality_class(frame_value: pl.Expr, api_value: pl.Expr) -> pl.Expr:
    """Порівнює значення за точною рівністю."""
    return (
        pl.when(frame_value.is_null() & api_value.is_null())
        .then(pl.lit(AgreementClass.EXACT.value))
        .when(api_value.is_null())
        .then(pl.lit(AgreementClass.MISSING_IN_API.value))
        .when(frame_value.is_null())
        .then(pl.lit(AgreementClass.MISMATCH.value))
        .when(frame_value == api_value)
        .then(pl.lit(AgreementClass.EXACT.value))
        .otherwise(pl.lit(AgreementClass.MISMATCH.value))
    )


def _unpivot_classes(classified: pl.DataFrame, specs: Sequence[_FieldSpec]) -> pl.DataFrame:
    """Розгортає класи відповідності в довгий формат."""
    columns = [_CLASS_PREFIX + spec.name for spec in specs]
    return (
        classified.select("id", *_DIMENSIONS_COLUMNS, *columns)
        .unpivot(on=columns, index=["id", *_DIMENSIONS_COLUMNS], variable_name="field", value_name="class")
        .with_columns(pl.col("field").str.strip_prefix(_CLASS_PREFIX))
    )


_DIMENSIONS_COLUMNS: Final = ("api_procurement_method", "procurement_method_type")


def _field_agreements(long: pl.DataFrame, specs: Sequence[_FieldSpec]) -> tuple[FieldAgreement, ...]:
    """Агрегує класи відповідності за кожним полем."""
    grouped = long.group_by("field", "class").agg(
        pl.len().alias("n"), pl.col("id").head(_EXAMPLE_LIMIT).alias("examples")
    )
    counts = {(row[0], row[1]): (row[2], tuple(row[3])) for row in grouped.iter_rows()}
    return tuple(
        FieldAgreement(
            field=spec.name,
            frame_column=spec.frame_column,
            api_column=spec.api_column,
            counts={str(name): counts.get((spec.name, str(name)), (0, ()))[0] for name in AgreementClass},
            examples={str(name): counts.get((spec.name, str(name)), (0, ()))[1] for name in AgreementClass},
        )
        for spec in specs
    )


def _stratum_agreements(long: pl.DataFrame, specs: Sequence[_FieldSpec]) -> tuple[StratumAgreement, ...]:
    """Агрегує класи відповідності за методом і типом процедури."""
    rows: list[StratumAgreement] = []
    for dimension, column in zip(_DIMENSIONS, _DIMENSIONS_COLUMNS, strict=True):
        grouped = long.group_by(column, "field", "class").agg(pl.len().alias("n")).sort(column, "field", "class")
        counts: dict[tuple[str, str], dict[str, int]] = {}
        for stratum, name, agreement_class, n in grouped.iter_rows():
            counts.setdefault((str(stratum), name), dict.fromkeys((str(item) for item in AgreementClass), 0))[
                agreement_class
            ] = n
        rows.extend(
            StratumAgreement(dimension=dimension, stratum=stratum, field=name, counts=values)
            for (stratum, name), values in counts.items()
        )
    order = {spec.name: index for index, spec in enumerate(specs)}
    return tuple(sorted(rows, key=lambda row: (row.dimension, row.stratum, order[row.field])))


def _category_analysis(classified: pl.DataFrame) -> CategoryAnalysis:
    """Визначає походження категорії за трьома джерелами."""
    origin = (
        pl.when(pl.col("main_procurement_category").is_null() & pl.col("api_category").is_null())
        .then(pl.lit(CategoryOrigin.ABSENT_IN_BOTH.value))
        .when(pl.col("main_procurement_category").is_null())
        .then(pl.lit(CategoryOrigin.ABSENT_IN_DATASET.value))
        .when(pl.col("api_category").is_not_null() & (pl.col("main_procurement_category") == pl.col("api_category")))
        .then(pl.lit(CategoryOrigin.AUTHENTIC.value))
        .when(pl.col("map_category").is_null())
        .then(pl.lit(CategoryOrigin.UNMAPPED.value))
        .when(pl.col("main_procurement_category") == pl.col("map_category"))
        .then(pl.lit(CategoryOrigin.DERIVED_FROM_CPV.value))
        .otherwise(pl.lit(CategoryOrigin.UNUSABLE.value))
    )
    tagged = classified.select(
        "id", "main_procurement_category", "api_category", "map_category", origin.alias("origin")
    )
    outcomes = (
        tagged.group_by("origin")
        .agg(pl.len().alias("n"), pl.col("id").head(_EXAMPLE_LIMIT).alias("examples"))
        .sort("n", "origin", descending=[True, False])
    )
    matrix = (
        tagged.group_by("main_procurement_category", "api_category", "map_category", "origin")
        .agg(pl.len().alias("n"))
        .sort("n", "origin", descending=[True, False])
    )
    return CategoryAnalysis(
        total=classified.height,
        outcomes=tuple(
            CategoryOutcome(origin=row[0], n=row[1], examples=tuple(row[2])) for row in outcomes.iter_rows()
        ),
        matrix=tuple(
            CategoryCell(dataset=row[0], api=row[1], cpv_map=row[2], origin=row[3], n=row[4])
            for row in matrix.iter_rows()
        ),
    )


def _published_date_analysis(classified: pl.DataFrame) -> PublishedDateAnalysis:
    """Порівнює published_date з датами API та обчислює часовий лаг."""
    prepared = classified.select(
        (pl.col("published_date").dt.date() == pl.col("api_date").dt.date()).alias("equal_date"),
        (pl.col("published_date").dt.date() == pl.col("api_date_modified").dt.date()).alias("equal_modified"),
        (pl.col("published_date").dt.date() == pl.col("api_date_created").dt.date()).alias("equal_created"),
        pl.col("api_tender_id").str.extract(_TENDER_ID_YEAR, 1).cast(pl.Int64).alias("tender_id_year"),
        pl.col("published_date").dt.year().alias("published_year"),
        (pl.col("published_date") - pl.col("api_date_created")).dt.total_days().alias("lag_days"),
    )
    lag = prepared.get_column("lag_days")
    parsed = prepared.get_column("tender_id_year")
    return PublishedDateAnalysis(
        total=prepared.height,
        equal_api_date=int(prepared.get_column("equal_date").sum() or 0),
        equal_date_modified=int(prepared.get_column("equal_modified").sum() or 0),
        equal_date_created=int(prepared.get_column("equal_created").sum() or 0),
        tender_id_year_parsed=int(parsed.is_not_null().sum()),
        tender_id_year_differs=int(
            prepared.select(
                (pl.col("tender_id_year").is_not_null() & (pl.col("tender_id_year") != pl.col("published_year"))).sum()
            ).item()
        ),
        lag_min_days=_optional_int(lag.min()),
        lag_median_days=_optional_float(lag.median()),
        lag_p90_days=_optional_float(lag.quantile(0.9, interpolation="nearest")),
        lag_max_days=_optional_int(lag.max()),
        lag_positive=int((lag > 0).sum()),
        lag_over_30=int((lag > 30).sum()),
        lag_over_180=int((lag > 180).sum()),
    )


def _award_shape(classified: pl.DataFrame) -> AwardShape:
    """Обчислює частку процедур із кількома або неактивними рішеннями."""
    multi = pl.col("api_n_awards") > 1
    non_active = (pl.col("api_award_statuses").list.len() > 0) & ~pl.col("api_award_statuses").list.eval(
        pl.element() == "active"
    ).list.all()
    tagged = classified.select("id", multi.alias("multi"), non_active.alias("non_active"))
    affected = tagged.filter(pl.col("multi") | pl.col("non_active"))
    return AwardShape(
        total=classified.height,
        multi_award=int(tagged.get_column("multi").sum() or 0),
        non_active_award=int(tagged.get_column("non_active").sum() or 0),
        affected=affected.height,
        examples=tuple(affected.get_column("id").head(_EXAMPLE_LIMIT).to_list()),
    )


def _cause_scheme_check(classified: pl.DataFrame, decree1178_start: date) -> CauseSchemeCheck:
    """Рахує схеми підстави серед процедур, створених після набуття чинності постановою № 1178."""
    eligible = classified.filter(pl.col("api_date_created").dt.date() >= decree1178_start)
    with_scheme = eligible.filter(pl.col("api_cause_scheme").is_not_null())
    schemes = with_scheme.get_column("api_cause_scheme")
    decree = int((schemes == "DECREE1178").sum())
    law = int((schemes == "LAW922").sum())
    return CauseSchemeCheck(
        eligible=eligible.height,
        with_scheme=with_scheme.height,
        decree1178=decree,
        law922=law,
        other=with_scheme.height - decree - law,
    )


def _field_metrics(item: FieldAgreement) -> dict[str, Any]:
    """Формує метрики одного поля."""
    return {
        "field": item.field,
        "frame_column": item.frame_column,
        "api_column": item.api_column,
        "total": item.total,
        "counts": dict(item.counts),
        "shares": {name: _share(value, item.total) for name, value in item.counts.items()},
        "agreement": _share_block(item.agreed, item.total),
        "examples": {name: list(values) for name, values in item.examples.items() if values},
    }


def _stratum_metrics(row: StratumAgreement) -> dict[str, Any]:
    """Формує метрики поля в страті."""
    return {
        "stratum": row.stratum,
        "field": row.field,
        "total": row.total,
        "counts": dict(row.counts),
        "agreement": _share_block(row.agreed, row.total),
    }


def _share_block(part: int, whole: int) -> dict[str, Any]:
    """Формує абсолютну кількість, частку та інтервал Вілсона."""
    low, high = wilson_interval(part, whole)
    return {"n": part, "total": whole, "share": _share(part, whole), "ci_low": low, "ci_high": high}


def _share(part: int, whole: int) -> float:
    """Обчислює частку, повертаючи 0 для порожнього знаменника."""
    return part / whole if whole else 0.0


def _optional_int(value: Any) -> int | None:
    """Перетворює агрегат Polars на int без втрати null."""
    return None if value is None else int(value)


def _optional_float(value: Any) -> float | None:
    """Перетворює агрегат Polars на float без втрати null."""
    return None if value is None else float(value)


def _cell(value: Any) -> str:
    """Форматує значення клітинки таблиці."""
    if isinstance(value, float):
        return f"{value:.4f}"
    return "" if value is None else str(value)


def _latex(value: str) -> str:
    """Екранує спеціальні символи LaTeX."""
    return value.replace("_", r"\_")
