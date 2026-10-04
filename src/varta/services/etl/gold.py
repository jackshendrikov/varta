import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import duckdb
import polars as pl

from varta.core.error_text import brief_exception_or_type as _brief
from varta.core.exceptions import IngestError, SchemaError
from varta.core.sql_utils import as_literal as _as_literal
from varta.domain.identifiers import MASKED_SUPPLIER_NAME, IdentifierClassifier, should_mask_supplier_name
from varta.services.etl.bronze import org_id_expr
from varta.services.etl.dimensions import build_dimensions
from varta.services.etl.external import load_edrpou_validation_rows

_STAGE_NAME: Final = "_stage_mart_tender.parquet"
_STAGE_ERRORS: Final[tuple[type[Exception], ...]] = (pl.exceptions.PolarsError, duckdb.Error)


@dataclass(slots=True, frozen=True)
class GoldReport:
    """Зберігає результати збирання, метрики якості та статистику маскування вітрини gold."""

    total_rows: int
    unscored_rows: int
    unscored_share: float
    masked_supplier_names: int
    masked_predicate_rows: int
    dim_buyer_name_rows: int
    dim_supplier_name_rows: int
    supplier_pair_mismatch_rows: int
    dimension_coverage: dict[str, Any]
    duration_s: float

    def as_metrics(self) -> dict[str, Any]:
        """Формує словник розрахованих метрик для серіалізації у звіт."""
        return {
            "total_rows": self.total_rows,
            "unscored_rows": self.unscored_rows,
            "unscored_share": self.unscored_share,
            "masked_supplier_names": self.masked_supplier_names,
            "masked_predicate_rows": self.masked_predicate_rows,
            "dim_buyer_name_rows": self.dim_buyer_name_rows,
            "dim_supplier_name_rows": self.dim_supplier_name_rows,
            "supplier_pair_mismatch_rows": self.supplier_pair_mismatch_rows,
            "dimension_coverage": self.dimension_coverage,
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
    """Будує підсумкову вітрину mart_tender.parquet та нормалізовані довідники найменувань."""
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
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")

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
        coverage = build_dimensions(tmp_path, external_dir, out_dir)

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
            dimension_coverage=coverage,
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
    """Створює дедуплікований довідник замовників за останнім часом модифікації."""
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
    """Створює дедуплікований довідник постачальників за спільним позиційним префіксом списків."""
    source = pl.scan_parquet(api_tenders_path).select("supplier_ids", "supplier_names", "date_modified")
    mismatch_rows = int(
        source.select(
            (pl.col("supplier_ids").list.len().fill_null(0) != pl.col("supplier_names").list.len().fill_null(0)).sum()
        )
        .collect()
        .item()
    )
    # Зберігає лише спільний позиційний префікс пар для запобігання зміщенню зв'язків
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
    """Залишає найновіший запис для кожного ідентифікатора зі збереженням детермінованого порядку."""
    # maintain_order гарантує детермінованість вибору при однакових датах модифікації
    return (
        lf.sort("date_modified", descending=True, nulls_last=True, maintain_order=True)
        .unique(subset=id_col, keep="first", maintain_order=True)
        .drop("date_modified")
        .collect()
    )


def _run_stage_sql(
    sql_path: Path, silver: Path, census: Path, scores: Path, dim_buyer: Path, dim_supplier: Path, stage: Path
) -> None:
    """Виконує трансформацію вітрини в пам'яті DuckDB зі збереженням у проміжний Parquet."""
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


def _mask_supplier_names(
    frame: pl.DataFrame, bronze_path: Path, classifier: IdentifierClassifier
) -> tuple[pl.DataFrame, int, int]:
    """Визначає контрагентів-фізосіб за сирим ЄДРПОУ з bronze та маскує наявні імена."""
    raw = pl.scan_parquet(bronze_path).select(pl.col("id").alias("tender_id"), pl.col("supplier_id").alias("_raw"))
    joined = frame.lazy().join(raw, on="tender_id", how="left").collect()
    if joined.height != frame.height:
        raise SchemaError("Gold: приєднання сирого supplier_id з bronze розмножило рядки mart_tender")

    # Класифікація унікальних кодів усуває ресурсомісткий виклик Python-функції для мільйонів рядків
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
