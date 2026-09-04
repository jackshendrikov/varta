import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final

import polars as pl
import typer

from varta.cli._common import not_implemented
from varta.core.exceptions import VartaError
from varta.core.pipeline import pipeline_step
from varta.services.etl.bronze import BronzeReport, build_bronze
from varta.services.etl.contracts import BRONZE_CONTRACT, SILVER_CONTRACT, ContractReport, LayerContract, validate_layer
from varta.services.etl.silver import SilverReport, build_silver
from varta.services.prozorro.parser import ParseReport, TenderParser, write_cause_details

_LAYER_CONTRACTS: dict[str, LayerContract] = {"bronze": BRONZE_CONTRACT, "silver": SILVER_CONTRACT}
_SILVER_SQL: Final = Path(__file__).resolve().parents[3] / "sql" / "silver_tenders.sql"
_ENRICHED_DRIFT_TOLERANCE: Final = 0.001


def _layer_path(settings: "Settings", layer: str) -> Path:
    """Шлях до Parquet шару: bronze у bronze_dir, silver у data_dir/silver."""
    if layer == "silver":
        return settings.paths.data_dir / "silver" / "tenders.parquet"
    return settings.paths.bronze_dir / "tenders.parquet"


def _contract_columns(contract: LayerContract) -> list[str]:
    """Колонки, потрібні для перевірки контракту: цільові плюс предикати not_null_when."""
    columns = {rule.column for rule in contract.rules}
    columns |= {rule.not_null_when for rule in contract.rules if rule.not_null_when is not None}
    return sorted(columns)


if TYPE_CHECKING:
    from varta.core.config import Settings

app = typer.Typer(no_args_is_help=True, help="Конвеєр оброблення даних")


@pipeline_step("bronze")
def _bronze(frame_paths: list[Path], out_path: Path) -> BronzeReport:
    """Крок конвеєра: сирі CSV каркаса -> типізований Parquet bronze."""
    return build_bronze(frame_paths, out_path)


@app.command()
def bronze(
    ctx: typer.Context,
    frame_dir: Annotated[
        Path | None, typer.Option("--frame-dir", help="каталог із tenders_*.csv замість data/raw/kaggle")
    ] = None,
) -> None:
    """raw -> bronze: нормалізація сирих CSV у типізований Parquet."""
    settings: Settings = ctx.obj
    source_dir = frame_dir if frame_dir is not None else settings.paths.kaggle_dir
    frame_paths = sorted(source_dir.glob("tenders_*.csv"))
    out_path = settings.paths.bronze_dir / "tenders.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "bronze.json"

    if not frame_paths:
        typer.echo(f"Каркас не знайдено: {source_dir}/tenders_*.csv", err=True)
        raise typer.Exit(1)

    try:
        report = _bronze(frame_paths, out_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report.as_metrics(), handle, ensure_ascii=False, indent=2)

    mismatch = "; ".join(
        f"{name}: очікувано {expected}, фактично {actual}"
        for name, (expected, actual) in report.expected_mismatch.items()
    )
    if mismatch:
        if frame_dir is None:
            typer.echo(f"Bronze: недобір рядків відносно очікуваного - {mismatch}", err=True)
            raise typer.Exit(1)
        typer.echo(f"Bronze: попередження - розбіжність із очікуваним (--frame-dir): {mismatch}", err=True)

    typer.echo(
        f"Bronze: {report.total_rows} рядків {report.rows_by_year}, "
        f"пікова пам'ять {report.peak_memory_bytes / 1024 / 1024:.0f} МБ, "
        f"Parquet {report.parquet_bytes / 1024 / 1024:.1f} МБ проти CSV {report.csv_bytes / 1024 / 1024:.1f} МБ"
    )


@pipeline_step("parse")
def _parse(raw_root: Path, out_tenders: Path, out_items: Path, out_cause_details: Path) -> ParseReport:
    """Крок конвеєра: сирі відповіді API -> api_tenders/api_items + емпіричний довідник підстав."""
    parser = TenderParser(raw_root)
    report = parser.run(out_tenders, out_items)
    write_cause_details(parser.tender_rows, out_cause_details)
    return report


@app.command()
def parse(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/raw/api")] = "verification",
) -> None:
    """raw -> bronze: розбір сирих відповідей API у таблиці процедур і позицій."""
    settings: Settings = ctx.obj
    raw_root = settings.paths.raw_api_dir / plan
    out_dir = settings.paths.bronze_dir / "api" / plan
    out_tenders = out_dir / "tenders.parquet"
    out_items = out_dir / "items.parquet"
    metrics_dir = settings.paths.reports_dir / "metrics"
    metrics_path = metrics_dir / f"parse_{plan}.json"
    cause_path = metrics_dir / f"cause_details_{plan}.json"

    if not raw_root.is_dir():
        typer.echo(f"Сирі відповіді плану '{plan}' не знайдено: {raw_root}", err=True)
        raise typer.Exit(1)

    try:
        report = _parse(raw_root, out_tenders, out_items, cause_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report.as_metrics(), handle, ensure_ascii=False, indent=2)

    unknown = "; ".join(f"{field}: {', '.join(values)}" for field, values in report.unknown_enums.items() if values)
    typer.echo(
        f"Parse [{plan}]: {report.tenders} процедур і {report.items} позицій із {report.files} файлів "
        f"за {report.duration_s:.1f} с у {out_dir}; підстава відома у {report.tenders_with_cause}; "
        f"значення поза переліком - {unknown or 'немає'}"
    )


@pipeline_step("contracts")
def _validate_layer(layer: str, layer_path: Path) -> ContractReport:
    """Крок конвеєра: перевірка Parquet шару за контрактом даних."""
    contract = _LAYER_CONTRACTS[layer]
    # silver ширший за контракт, тому читаємо лише потрібні колонки й не тримаємо решту в пам'яті
    if layer == "silver":
        frame = pl.read_parquet(layer_path, columns=_contract_columns(contract))
    else:
        frame = pl.read_parquet(layer_path)
    return validate_layer(contract, frame)


@app.command()
def contracts(
    ctx: typer.Context,
    layer: Annotated[str, typer.Option("--layer", help="назва шару: " + ", ".join(_LAYER_CONTRACTS))] = "bronze",
) -> None:
    """Перевіряє Parquet шару за контрактом даних; зіпсовані рядки понад допуск валять крок."""
    settings: Settings = ctx.obj
    if layer not in _LAYER_CONTRACTS:
        typer.echo(f"Невідомий шар: {layer} (доступні: {', '.join(_LAYER_CONTRACTS)})", err=True)
        raise typer.Exit(1)

    layer_path = _layer_path(settings, layer)
    if not layer_path.exists():
        typer.echo(f"Не знайдено Parquet шару: {layer_path}", err=True)
        raise typer.Exit(1)

    metrics_path = settings.paths.reports_dir / "metrics" / f"contracts_{layer}.json"

    try:
        report = _validate_layer(layer, layer_path)
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report.as_metrics(), handle, ensure_ascii=False, indent=2)

    typer.echo(f"Контракт {layer}: {report.total_rows} рядків, порушень - {len(report.violations)}")


@pipeline_step("silver")
def _silver(
    bronze_path: Path,
    census_path: Path,
    api_tenders_path: Path,
    external_dir: Path,
    out_path: Path,
    sql_path: Path,
    expected_enriched: int,
) -> SilverReport:
    """Крок конвеєра: bronze + перепис + збагачення API -> silver."""
    return build_silver(
        bronze_path,
        census_path,
        api_tenders_path,
        external_dir,
        out_path,
        sql_path,
        expected_enriched=expected_enriched,
    )


def _expected_enriched(settings: "Settings", api_tenders_path: Path) -> int:
    """Очікувана кількість збагачених рядків: зіставлені ключі верифікації або, як запас, рядки API-Parquet."""
    verification_path = settings.paths.reports_dir / "metrics" / "verification.json"
    if verification_path.exists():
        payload = json.loads(verification_path.read_text(encoding="utf-8"))
        matched = payload.get("matched_rows")
        if isinstance(matched, int):
            return matched
    if api_tenders_path.exists():
        return int(pl.scan_parquet(api_tenders_path).select(pl.len()).collect().item())
    return 0


@app.command()
def silver(
    ctx: typer.Context,
    plan: Annotated[str, typer.Option("--plan", help="назва плану збору в data/bronze/api")] = "verification",
) -> None:
    """bronze -> silver: сегмент, категорія предмета, вартісні пороги, знеособлення кодів фізосіб."""
    settings: Settings = ctx.obj
    bronze_path = settings.paths.bronze_dir / "tenders.parquet"
    census_path = settings.paths.bronze_dir / "census" / "feed_census.parquet"
    api_tenders_path = settings.paths.bronze_dir / "api" / plan / "tenders.parquet"
    external_dir = settings.paths.data_dir / "external"
    out_path = settings.paths.data_dir / "silver" / "tenders.parquet"
    metrics_path = settings.paths.reports_dir / "metrics" / "silver.json"

    expected_enriched = _expected_enriched(settings, api_tenders_path)

    try:
        report = _silver(
            bronze_path, census_path, api_tenders_path, external_dir, out_path, _SILVER_SQL, expected_enriched
        )
    except VartaError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report.as_metrics(), handle, ensure_ascii=False, indent=2)

    if plan == "verification" and report.total_rows:
        expected_share = report.expected_enriched_rows / report.total_rows
        drift = abs(report.enriched_share - expected_share)
        if drift > _ENRICHED_DRIFT_TOLERANCE:
            typer.echo(
                f"Silver: частка збагачених {report.enriched_share:.4f} відхиляється від очікуваної "
                f"{expected_share:.4f} на {drift:.4f}",
                err=True,
            )

    typer.echo(
        f"Silver: {report.total_rows} рядків, сегменти {report.rows_by_segment}, "
        f"збагачено {report.enriched_rows} ({report.enriched_share:.1%}), "
        f"покриття значущих порогів {report.threshold_salient_coverage:.3f}, "
        f"пікова пам'ять {report.peak_memory_bytes / 1024 / 1024:.0f} МБ"
    )


@app.command()
def indicators() -> None:
    """silver -> індикатори ризику."""
    not_implemented("etl indicators")


@app.command()
def score() -> None:
    """індикатори -> підсумковий скоринг."""
    not_implemented("etl score")


@app.command()
def load() -> None:
    """gold -> PostgreSQL (COPY)."""
    not_implemented("etl load")
