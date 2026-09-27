import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import duckdb
import polars as pl

from varta.core.exceptions import IngestError, SchemaError
from varta.domain.identifiers import MASKED_SUPPLIER_NAME, IdentifierClassifier, should_mask_supplier_name
from varta.services.etl.bronze import org_id_expr
from varta.services.etl.external import load_edrpou_validation_rows

_STAGE_NAME: Final = "_stage_mart_tender.parquet"

_STAGE_ERRORS: Final[tuple[type[Exception], ...]] = (pl.exceptions.PolarsError, duckdb.Error)


@dataclass(slots=True, frozen=True)
class GoldReport:
    """Підсумок побудови gold/mart_tender.parquet: обсяг, покриття скорингом, маскування ПІБ ФОП.

    masked_supplier_names - скільки НАЗВ реально замінено плейсхолдером (мало, часто 0 - dim_supplier_name
    ключується сирим кодом, а silver хешує саме той код, що потребує маскування, тож JOIN зазвичай не
    збігається). masked_predicate_rows - скільки рядків структурно класифіковано як не-LEGAL_ENTITY
    (незалежно від того, чи була відома назва) - справжній масштаб частки контрагентів-фізосіб/
    непідтверджених юросіб у сукупності.
    """

    total_rows: int
    unscored_rows: int
    unscored_share: float
    masked_supplier_names: int
    masked_predicate_rows: int
    dim_buyer_name_rows: int
    dim_supplier_name_rows: int
    supplier_pair_mismatch_rows: int
    duration_s: float

    def as_metrics(self) -> dict[str, Any]:
        """Метрики у форматі reports/metrics/gold.json."""
        return {
            "total_rows": self.total_rows,
            "unscored_rows": self.unscored_rows,
            "unscored_share": self.unscored_share,
            "masked_supplier_names": self.masked_supplier_names,
            "masked_predicate_rows": self.masked_predicate_rows,
            "dim_buyer_name_rows": self.dim_buyer_name_rows,
            "dim_supplier_name_rows": self.dim_supplier_name_rows,
            "supplier_pair_mismatch_rows": self.supplier_pair_mismatch_rows,
            "duration_s": self.duration_s,
        }


def build_gold(
    silver_path: Path,
    bronze_path: Path,
    scores_path: Path,
    census_path: Path,
    api_tenders_path: Path,
    external_dir: Path,
    out_dir: Path,
    sql_path: Path,
) -> GoldReport:
    """silver + scores + перепис + довідники імен -> gold/mart_tender.parquet, маскування ПІБ ФОП (CORE-8)."""
    inputs = {
        "silver": silver_path,
        "bronze": bronze_path,
        "scores": scores_path,
        "census": census_path,
        "api_tenders": api_tenders_path,
        "sql": sql_path,
    }
    missing = [f"{name}={path}" for name, path in inputs.items() if not path.exists()]
    if missing:
        raise IngestError(f"Gold: не знайдено вхідних файлів: {', '.join(missing)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    dim_buyer_path = out_dir / "dim_buyer_name.parquet"
    dim_supplier_path = out_dir / "dim_supplier_name.parquet"
    stage_path = out_dir / _STAGE_NAME
    out_path = out_dir / "mart_tender.parquet"
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    classifier = IdentifierClassifier(load_edrpou_validation_rows(external_dir / "edrpou_validation.csv"))

    started = time.perf_counter()
    try:
        dim_buyer = _build_buyer_name_dim(api_tenders_path)
        dim_supplier, supplier_pair_mismatch_rows = _build_supplier_name_dim(api_tenders_path)
        dim_buyer.write_parquet(dim_buyer_path, compression="zstd")
        dim_supplier.write_parquet(dim_supplier_path, compression="zstd")

        _run_stage_sql(sql_path, silver_path, census_path, scores_path, dim_buyer_path, dim_supplier_path, stage_path)

        silver_rows = int(pl.scan_parquet(silver_path).select(pl.len()).collect().item())
        stage_rows = int(pl.scan_parquet(stage_path).select(pl.len()).collect().item())
        if stage_rows != silver_rows:
            raise SchemaError(
                f"Gold: {stage_rows} рядків проти {silver_rows} у silver - LEFT join розмножив рядки "
                "(дублікати ключа в scores/dim/census)"
            )

        frame, masked_count, predicate_count = _mask_supplier_names(
            pl.read_parquet(stage_path), bronze_path, classifier
        )
        frame.write_parquet(tmp_path, compression="zstd")

        duration_s = time.perf_counter() - started
        total_rows = frame.height
        unscored_rows = int(frame.get_column("score_final").is_null().sum())
        report = GoldReport(
            total_rows=total_rows,
            unscored_rows=unscored_rows,
            unscored_share=unscored_rows / total_rows if total_rows else 0.0,
            masked_supplier_names=masked_count,
            masked_predicate_rows=predicate_count,
            dim_buyer_name_rows=dim_buyer.height,
            dim_supplier_name_rows=dim_supplier.height,
            supplier_pair_mismatch_rows=supplier_pair_mismatch_rows,
            duration_s=duration_s,
        )
        tmp_path.replace(out_path)
        return report
    except _STAGE_ERRORS as exc:
        raise SchemaError(f"Gold: не вдалося побудувати вітрину ({_brief(exc)})") from exc
    finally:
        stage_path.unlink(missing_ok=True)
        tmp_path.unlink(missing_ok=True)


def _build_buyer_name_dim(api_tenders_path: Path) -> pl.DataFrame:
    """Довідник назв замовників без агрегатів: один рядок на buyer_id, тай-брейк - найновіший date_modified."""
    lf = (
        pl.scan_parquet(api_tenders_path)
        .select(
            pl.col("procuring_entity_id").alias("buyer_id"),
            pl.col("procuring_entity_name").alias("buyer_name"),
            "date_modified",
        )
        .filter(pl.col("buyer_id").is_not_null() & (pl.col("buyer_id") != "") & pl.col("buyer_name").is_not_null())
        .with_columns(org_id_expr("buyer_id"))
    )
    return _dedup_by_id(lf, "buyer_id")


def _build_supplier_name_dim(api_tenders_path: Path) -> tuple[pl.DataFrame, int]:
    """Довідник назв постачальників: позиційні пари (id, name) з того самого активного award.

    У реальному API трапляються рядки, де кількість ідентифікаторів і назв різна. Polars
    навмисно відхиляє паралельний ``explode`` таких списків. Беремо лише спільний позиційний
    префікс: це зберігає підтверджені пари й не приписує зайвому ID чужу назву.
    """
    source = pl.scan_parquet(api_tenders_path).select("supplier_ids", "supplier_names", "date_modified")
    mismatch_rows = int(
        source.select(
            (pl.col("supplier_ids").list.len().fill_null(0) != pl.col("supplier_names").list.len().fill_null(0)).sum()
        )
        .collect()
        .item()
    )
    lf = (
        source.with_columns(
            pl.int_ranges(
                0, pl.min_horizontal(pl.col("supplier_ids").list.len(), pl.col("supplier_names").list.len())
            ).alias("_pair_index")
        )
        .explode("_pair_index", empty_as_null=True)
        .with_columns(
            pl.col("supplier_ids").list.get(pl.col("_pair_index"), null_on_oob=True).alias("supplier_id"),
            pl.col("supplier_names").list.get(pl.col("_pair_index"), null_on_oob=True).alias("supplier_name"),
        )
        .select("supplier_id", "supplier_name", "date_modified")
        .filter(
            pl.col("supplier_id").is_not_null() & (pl.col("supplier_id") != "") & pl.col("supplier_name").is_not_null()
        )
        .with_columns(org_id_expr("supplier_id"))
    )
    return _dedup_by_id(lf, "supplier_id"), mismatch_rows


def _dedup_by_id(lf: pl.LazyFrame, id_col: str) -> pl.DataFrame:
    """Один рядок на id: найновіший date_modified серед непорожніх імен.

    `maintain_order=True` на sort() обов'язковий: за замовчуванням Polars сортує багатопотоково
    (`multithreaded=True`) і не гарантує порядок серед рядків з однаковим date_modified - без
    стабільного сортування `.unique(keep="first")` міг би обирати різний рядок для того самого id
    у різних прогонах, і повторний just gold переставав би бути ідемпотентним.
    """
    return (
        lf.sort("date_modified", descending=True, nulls_last=True, maintain_order=True)
        .unique(subset=id_col, keep="first", maintain_order=True)
        .drop("date_modified")
        .collect()
    )


def _run_stage_sql(
    sql_path: Path, silver: Path, census: Path, scores: Path, dim_buyer: Path, dim_supplier: Path, stage: Path
) -> None:
    """Виконує mart_tender.sql у DuckDB in-memory зі стрімом у проміжний Parquet без матеріалізації фрейму."""
    template = sql_path.read_text(encoding="utf-8")
    sql = (
        template.replace("__SILVER__", _as_literal(silver))
        .replace("__CENSUS__", _as_literal(census))
        .replace("__SCORES__", _as_literal(scores))
        .replace("__DIM_BUYER__", _as_literal(dim_buyer))
        .replace("__DIM_SUPPLIER__", _as_literal(dim_supplier))
        .replace("__STAGE__", _as_literal(stage))
    )
    connection = duckdb.connect()
    try:
        connection.execute(sql)
    finally:
        connection.close()


def _as_literal(path: Path) -> str:
    """Шлях у формі, придатній для вставки в одинарні лапки рядкового літерала DuckDB."""
    return path.as_posix().replace("'", "''")


def _mask_supplier_names(
    frame: pl.DataFrame, bronze_path: Path, classifier: IdentifierClassifier
) -> tuple[pl.DataFrame, int, int]:
    """Ворота маскування ПІБ ФОП: предикат рахується за СИРИМ (до хешування silver) supplier_id з bronze.

    Класифікація йде по DISTINCT кодах (як silver._with_pii), не по рядку: різних кодів на порядки
    менше за рядки (Python-виклик should_mask_supplier_name на повному масиві інакше - пік у кілька
    ГБ і десятки хвилин у циклі по 12,9М рядків). Приєднаний код лише транзитний для обчислення
    прапорця - у фінальний mart_tender.parquet не пишеться (CLAUDE.md §4).

    `supplier_name_masked` - структурна класифікація коду (не LEGAL_ENTITY), рахується завжди й
    незалежно від того, чи є `supplier_name`. Сама назва замінюється на плейсхолдер лише коли
    щось ІСНУЄ, що треба приховати: якщо `supplier_name` вже NULL (dim_supplier_name не має
    цього коду - типово для неенрічених рядків, а для маскованих кодів JOIN систематично не
    збігається, бо silver._with_pii хешує supplier_id саме для тієї ж множини кодів), безумовна
    заміна перетворила б "даних немає" на видиму, але фіктивну заяву "це ФОП з такою назвою".
    Прапорець і так несе всю інформацію про класифікацію коду - плейсхолдер у назві не додає їй
    нічого, крім оманливого вигляду заповненого поля.

    Повертає (фрейм, скільки НАЗВ реально замінено, скільки рядків класифіковано як masked
    незалежно від наявності назви) - друге число показує справжній масштаб частки контрагентів,
    не підтверджених як юрособа, перше - наскільки рідко для них взагалі відома назва.
    """
    raw = pl.scan_parquet(bronze_path).select(pl.col("id").alias("tender_id"), pl.col("supplier_id").alias("_raw"))
    joined = frame.lazy().join(raw, on="tender_id", how="left").collect()
    if joined.height != frame.height:
        raise SchemaError("Gold: приєднання сирого supplier_id з bronze розмножило рядки mart_tender")

    distinct_codes = joined.get_column("_raw").drop_nulls().unique().to_list()
    mask_map = {code: should_mask_supplier_name(code, classifier) for code in distinct_codes}
    should_mask_expr = (
        pl.col("_raw").replace_strict(mask_map, default=False, return_dtype=pl.Boolean).fill_null(value=False)
    )
    had_name_expr = pl.col("supplier_name").is_not_null()
    masked_name = (
        pl.when(should_mask_expr & had_name_expr).then(pl.lit(MASKED_SUPPLIER_NAME)).otherwise(pl.col("supplier_name"))
    )
    result = joined.with_columns(
        masked_name.alias("supplier_name"), should_mask_expr.alias("supplier_name_masked")
    ).drop("_raw")

    masked_flag = result.get_column("supplier_name_masked")
    masked_count = int((masked_flag & joined.get_column("supplier_name").is_not_null()).sum())
    predicate_count = int(masked_flag.sum())
    return result, masked_count, predicate_count


def _brief(exc: Exception) -> str:
    """Повертає перший рядок повідомлення - решта, зазвичай, службові підказки бібліотеки."""
    text = str(exc).strip()
    return text.splitlines()[0] if text else exc.__class__.__name__
