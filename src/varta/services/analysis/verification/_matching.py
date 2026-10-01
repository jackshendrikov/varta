from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from typing import Final

import polars as pl

from varta.core.exceptions import SchemaError
from varta.services.analysis._schema import require_columns as _require_columns
from varta.services.analysis.verification._stats import _optional_float, _optional_int
from varta.services.analysis.verification._types import (
    AgreementClass,
    AwardShape,
    CategoryAnalysis,
    CategoryCell,
    CategoryOrigin,
    CategoryOutcome,
    CauseSchemeCheck,
    FieldAgreement,
    PublishedDateAnalysis,
    StratumAgreement,
    VerificationReport,
    _FieldSpec,
)

_UAH: Final = "UAH"
_EDR_SCHEME: Final = "UA-EDR"
_TOLERANCE_KOP: Final = 1
_EXAMPLE_LIMIT: Final = 3
_ORG_CODE_WIDTH: Final = 8
_PERSON_CODE_WIDTH: Final = 10
_CPV_DIVISION_WIDTH: Final = 2
_CPV_GROUP_WIDTH: Final = 4
_CLASS_PREFIX: Final = "cls__"
_DIMENSIONS: Final[tuple[str, ...]] = ("procurement_method", "procurement_method_type")
_TENDER_ID_YEAR: Final = r"^UA-(\d{4})-"
_DIMENSIONS_COLUMNS: Final[tuple[str, ...]] = ("api_procurement_method", "procurement_method_type")

_FRAME_COLUMNS: Final[tuple[str, ...]] = (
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
_API_COLUMNS: Final[tuple[str, ...]] = (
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
_ITEM_COLUMNS: Final[tuple[str, ...]] = ("id", "item_index", "classification_id", "unit_value_amount_kop")
_CPV_MAP_COLUMNS: Final[tuple[str, ...]] = ("cpv_division", "category")


def compare(
    frame: pl.DataFrame, api: pl.DataFrame, items: pl.DataFrame, cpv_map: pl.DataFrame, decree1178_start: date
) -> VerificationReport:
    """Звіряє поля аналітичного каркаса з даними API та формує звіт валідації."""
    _require_columns(frame, _FRAME_COLUMNS, "каркас")
    _require_columns(api, _API_COLUMNS, "api_tenders")
    _require_columns(items, _ITEM_COLUMNS, "api_items")
    _require_columns(cpv_map, _CPV_MAP_COLUMNS, "cpv_category_map")
    _reject_duplicate_ids(api, "api_tenders")

    joined = _join(frame, api, items, cpv_map)
    _reject_duplicate_ids(joined, "каркас у перетині ключа")
    specs = _field_specs()
    classified = joined.with_columns(spec.expr.alias(_CLASS_PREFIX + spec.name) for spec in specs)
    long = _unpivot_classes(classified, specs)

    matched_keys = frame.select("id").unique().join(api.select("id").unique(), on="id", how="semi").height
    defense_entities_count = int(classified.select((pl.col("api_entity_kind") == "defense").sum()).item())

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
        defense_entities=defense_entities_count,
        decree1178_start=decree1178_start,
    )


def _reject_duplicate_ids(table: pl.DataFrame, source: str) -> None:
    """Перевіряє унікальність ідентифікаторів процедур у таблиці або підіймає SchemaError."""
    duplicates = table.height - table.select("id").n_unique()
    if duplicates:
        raise SchemaError(f"{source}: {duplicates} дубльованих id")


def _join(frame: pl.DataFrame, api: pl.DataFrame, items: pl.DataFrame, cpv_map: pl.DataFrame) -> pl.DataFrame:
    """Об'єднує дані аналітичного каркаса, тендерів API, позицій та мапінгу CPV за id."""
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
    """Визначає модальний код класифікації CPV для процедур за пріоритетом частоти та ціни."""
    grouped = (
        items.select(_ITEM_COLUMNS)
        .group_by("id", "classification_id")
        .agg(
            pl.len().alias("item_count"),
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
    """Доповнює непорожній код організації провідними нулями до фіксованої довжини ЄДРПОУ."""
    return pl.when(expr.is_null() | (expr == "")).then(None).otherwise(expr.str.zfill(_ORG_CODE_WIDTH))


def _pad_supplier(expr: pl.Expr) -> pl.Expr:
    """Нормалізує довжину коду постачальника до 8 або 10 символів залежно від його вихідного розміру."""
    padded = (
        pl.when(expr.str.len_chars() > _ORG_CODE_WIDTH)
        .then(expr.str.zfill(_PERSON_CODE_WIDTH))
        .otherwise(expr.str.zfill(_ORG_CODE_WIDTH))
    )
    return pl.when(expr.is_null() | (expr == "")).then(None).otherwise(padded)


def _field_specs() -> tuple[_FieldSpec, ...]:
    """Повертає конфігурації верифікації полів каркаса проти джерела API."""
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
    """Порівнює фінансові показники каркаса та API з урахуванням валюти та допуску в 1 копійку."""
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
    """Порівнює цілочисельні лічильники каркаса та API."""
    return _equality_class(pl.col(frame_column), pl.col(api_column))


def _date_class(api_column: str) -> pl.Expr:
    """Порівнює дату публікації каркаса з відповідним полем дати в API."""
    return _equality_class(pl.col("published_date").dt.date(), pl.col(api_column).dt.date())


def _cpv_class(frame_column: str, width: int | None) -> pl.Expr:
    """Порівнює CPV каркаса з модальним або зрізаним CPV позицій."""
    modal = pl.col("modal_cpv") if width is None else pl.col("modal_cpv").str.slice(0, width)
    return (
        pl.when(pl.col("modal_cpv").is_null())
        .then(pl.lit(AgreementClass.INCOMPARABLE.value))
        .otherwise(_equality_class(pl.col(frame_column), modal))
    )


def _supplier_class() -> pl.Expr:
    """Перевіряє наявність коду постачальника серед валідних рішень процедури."""
    padded = pl.col("api_supplier_padded")
    frame_value = pl.col("supplier_id")
    no_api_code = (pl.col("api_supplier_ids").list.len() == 0) | pl.col("api_supplier_ids").list.eval(
        pl.element().is_null()
    ).list.all()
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
    """Порівнює нормалізовані коди ЄДРПОУ замовника між каркасом та API."""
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
    """Генерує класифікацію відповідності двох виразів за прямою еквівалентністю."""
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
    """Трансформує класифікаційні стовпчики полів у довгий формат для групування."""
    columns = [_CLASS_PREFIX + spec.name for spec in specs]
    return (
        classified.select("id", *_DIMENSIONS_COLUMNS, *columns)
        .unpivot(on=columns, index=["id", *_DIMENSIONS_COLUMNS], variable_name="field", value_name="class")
        .with_columns(pl.col("field").str.strip_prefix(_CLASS_PREFIX))
    )


def _field_agreements(long: pl.DataFrame, specs: Sequence[_FieldSpec]) -> tuple[FieldAgreement, ...]:
    """Агрегує розподіл класів відповідності та приклади ідентифікаторів для кожного поля."""
    grouped = long.group_by("field", "class").agg(
        pl.len().alias("n"), pl.col("id").head(_EXAMPLE_LIMIT).alias("examples")
    )
    counts = {(row[0], row[1]): (row[2], tuple(row[3])) for row in grouped.iter_rows()}
    agreement_classes = tuple(str(name) for name in AgreementClass)

    return tuple(
        FieldAgreement(
            field=spec.name,
            frame_column=spec.frame_column,
            api_column=spec.api_column,
            counts={name: counts.get((spec.name, name), (0, ()))[0] for name in agreement_classes},
            examples={name: counts.get((spec.name, name), (0, ()))[1] for name in agreement_classes},
        )
        for spec in specs
    )


def _stratum_agreements(long: pl.DataFrame, specs: Sequence[_FieldSpec]) -> tuple[StratumAgreement, ...]:
    """Агрегує підсумки узгодженості полів за розрізами методу та типу процедури."""
    rows: list[StratumAgreement] = []
    agreement_names = tuple(str(item) for item in AgreementClass)

    for dimension, column in zip(_DIMENSIONS, _DIMENSIONS_COLUMNS, strict=True):
        grouped = long.group_by(column, "field", "class").agg(pl.len().alias("n")).sort(column, "field", "class")
        counts: defaultdict[tuple[str, str], dict[str, int]] = defaultdict(lambda: dict.fromkeys(agreement_names, 0))
        for stratum, name, agreement_class, n in grouped.iter_rows():
            counts[(str(stratum), name)][agreement_class] = n

        rows.extend(
            StratumAgreement(dimension=dimension, stratum=stratum, field=name, counts=values)
            for (stratum, name), values in counts.items()
        )

    order = {spec.name: index for index, spec in enumerate(specs)}
    return tuple(sorted(rows, key=lambda row: (row.dimension, row.stratum, order[row.field])))


def _category_analysis(classified: pl.DataFrame) -> CategoryAnalysis:
    """Класифікує джерело та достовірність категорії закупівлі між каркасом, API та довідником CPV."""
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
    """Аналізує узгодженість дати оприлюднення каркаса з датами API та розподіл часового лагу."""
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

    year_diff_count = int(
        prepared.select(
            (pl.col("tender_id_year").is_not_null() & (pl.col("tender_id_year") != pl.col("published_year"))).sum()
        ).item()
    )

    return PublishedDateAnalysis(
        total=prepared.height,
        equal_api_date=int(prepared.get_column("equal_date").sum() or 0),
        equal_date_modified=int(prepared.get_column("equal_modified").sum() or 0),
        equal_date_created=int(prepared.get_column("equal_created").sum() or 0),
        tender_id_year_parsed=int(parsed.is_not_null().sum()),
        tender_id_year_differs=year_diff_count,
        lag_min_days=_optional_int(lag.min()),
        lag_median_days=_optional_float(lag.median()),
        lag_p90_days=_optional_float(lag.quantile(0.9, interpolation="nearest")),
        lag_max_days=_optional_int(lag.max()),
        lag_positive=int((lag > 0).sum()),
        lag_over_30=int((lag > 30).sum()),
        lag_over_180=int((lag > 180).sum()),
    )


def _award_shape(classified: pl.DataFrame) -> AwardShape:
    """Обчислює кількість процедур з множинними або неактивними рішеннями (awards)."""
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
    """Перевіряє застосування схем правових підстав закупівлі з дати набрання чинності постановою № 1178."""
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
