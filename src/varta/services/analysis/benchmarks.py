import hashlib
import os
import platform
import statistics
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Final

import duckdb
import polars as pl
import psutil
import psycopg

from varta.core.exceptions import SchemaError

_ENGINE_NAMES: Final[tuple[str, ...]] = ("pandas_insert", "postgres_sql", "polars_duckdb")
_POSTGRES_SCHEMA: Final[str] = "(id TEXT, buyer_id TEXT, supplier_id TEXT, cpv2 TEXT)"
_AGGREGATE_SQL_FRAGMENT: Final[str] = (
    "b AS (SELECT buyer_id, count(id) AS n FROM {source} WHERE buyer_id IS NOT NULL GROUP BY buyer_id), "
    "p AS (SELECT supplier_id, count(DISTINCT cpv2) AS n FROM {source} "
    "WHERE supplier_id IS NOT NULL AND cpv2 IS NOT NULL GROUP BY supplier_id) "
    "SELECT count(*), cast(sum(coalesce(b.n, 0)) AS BIGINT), cast(sum(coalesce(p.n, 0)) AS BIGINT) "
    "FROM {source} s LEFT JOIN b USING (buyer_id) LEFT JOIN p USING (supplier_id)"
)


def _quoted(path: Path) -> str:
    """Екранує одинарні лапки в абсолютному шляху до Parquet-файлу для вставки в SQL-запит."""
    return path.resolve().as_posix().replace("'", "''")


def _sample(bronze_path: Path, output: Path, rows: int) -> int:
    """Створює детерміновану тестову підвибірку процедур заданого розміру у форматі Parquet."""
    con = duckdb.connect()
    try:
        con.execute("SET memory_limit = '3GB'")
        con.execute(
            f"COPY (SELECT tender_id, buyer_id, supplier_id, main_cpv_2_digit AS cpv2 "
            f"FROM read_parquet('{_quoted(bronze_path)}') ORDER BY hash(tender_id), tender_id LIMIT ?) "
            f"TO '{_quoted(output)}' (FORMAT PARQUET)",
            [rows],
        )
        result = con.execute(f"SELECT count(*) FROM read_parquet('{_quoted(output)}')").fetchone()
        if result is None:
            raise SchemaError("Benchmark: не вдалося порахувати рядки підвибірки")
        return int(result[0])
    finally:
        con.close()


def _pandas(path: Path, dsn: str) -> tuple[int, int, int]:
    """Виконує базовий бенчмарк агрегації в pandas із порядковим завантаженням у PostgreSQL."""
    import pandas as pd  # type: ignore[import-untyped]  # noqa: PLC0415

    con = duckdb.connect()
    try:
        frame = con.execute(f"SELECT * FROM read_parquet('{_quoted(path)}')").df()
    finally:
        con.close()

    silver = pd.DataFrame(
        {
            "id": frame["tender_id"].astype("string"),
            "buyer_id": frame["buyer_id"].astype("string"),
            "supplier_id": frame["supplier_id"].astype("string"),
            "cpv2": frame["cpv2"].astype("string"),
        }
    )
    buyer = silver.groupby("buyer_id", dropna=True)["id"].count()
    supplier = silver.dropna(subset=["supplier_id", "cpv2"]).groupby("supplier_id")["cpv2"].nunique()

    with psycopg.connect(dsn, connect_timeout=10) as pg, pg.cursor() as cursor:
        cursor.execute(f"CREATE TEMP TABLE ben_pandas {_POSTGRES_SCHEMA} ON COMMIT DROP")
        for row in silver.itertuples(index=False, name=None):
            cursor.execute(
                "INSERT INTO ben_pandas VALUES (%s, %s, %s, %s)",
                tuple(None if value is pd.NA else value for value in row),
            )

    return (
        len(silver),
        int(silver["buyer_id"].map(buyer).fillna(0).sum()),
        int(silver["supplier_id"].map(supplier).fillna(0).sum()),
    )


def _polars_duckdb(path: Path, output: Path) -> tuple[int, int, int]:
    """Проєктує атрибути через Polars та розраховує аналітичні агрегати в DuckDB."""
    silver = pl.scan_parquet(path).select(pl.col("tender_id").alias("id"), "buyer_id", "supplier_id", "cpv2")
    silver.sink_parquet(output)

    con = duckdb.connect()
    try:
        query = f"WITH s AS (SELECT * FROM read_parquet('{_quoted(output)}')), " + _AGGREGATE_SQL_FRAGMENT.format(
            source="s"
        )
        result = con.execute(query).fetchone()
        if result is None:
            raise SchemaError("Benchmark: DuckDB не повернув контрольну суму")
        return int(result[0]), int(result[1]), int(result[2])
    finally:
        con.close()


def _postgres(path: Path, dsn: str) -> tuple[int, int, int]:
    """Завантажує дані пакетами в PostgreSQL та виконує розрахунок контрольних агрегатів."""
    with psycopg.connect(dsn, connect_timeout=10) as pg, pg.cursor() as cursor:
        cursor.execute(f"CREATE TEMP TABLE ben_silver {_POSTGRES_SCHEMA} ON COMMIT DROP")
        con = duckdb.connect()
        try:
            reader = con.execute(f"SELECT * FROM read_parquet('{_quoted(path)}')")
            while batch := reader.fetchmany(2000):
                for row in batch:
                    cursor.execute("INSERT INTO ben_silver VALUES (%s, %s, %s, %s)", row)
        finally:
            con.close()

        query = "WITH " + _AGGREGATE_SQL_FRAGMENT.format(source="ben_silver")
        result = cursor.execute(query).fetchone()
        if result is None:
            raise SchemaError("Benchmark: PostgreSQL не повернув контрольну суму")
        return int(result[0]), int(result[1]), int(result[2])


def _timed(run: Callable[[], tuple[int, int, int]]) -> dict[str, Any]:
    """Вимірює тривалість виконання функції та пікове споживання пам'яті RSS поточного процесу."""
    process = psutil.Process()
    peak = process.memory_info().rss
    stop = threading.Event()

    def sample() -> None:
        nonlocal peak
        while not stop.wait(0.05):
            peak = max(peak, process.memory_info().rss)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    start = time.perf_counter()
    try:
        checksum = run()
    finally:
        stop.set()
        thread.join()

    return {
        "seconds": time.perf_counter() - start,
        "peak_client_rss_mb": peak / 1048576,
        "checksum": checksum,
        "worker_pid": os.getpid(),
    }


def _engine_child(name: str, sample: Path, dsn: str, output: Path, pipe: Connection) -> None:
    """Запускає ізольоване виконання обраного рушія й передає результат вимірювання через канал IPC."""
    try:
        if name == "pandas_insert":
            run = partial(_pandas, sample, dsn)
        elif name == "postgres_sql":
            run = partial(_postgres, sample, dsn)
        elif name == "polars_duckdb":
            run = partial(_polars_duckdb, sample, output)
        else:
            raise SchemaError(f"Невідомий рушій: {name}")
        pipe.send(_timed(run))
    except Exception as exc:
        pipe.send({"error_type": type(exc).__name__, "error": str(exc)})
    finally:
        pipe.close()


def _isolated_run(name: str, sample: Path, dsn: str, output: Path) -> dict[str, Any]:
    """Запускає бенчмарк в окремому процесі для запобігання перехресному впливу виділення пам'яті."""
    context = get_context("spawn")
    receiving, sending = context.Pipe(duplex=False)
    process = context.Process(target=_engine_child, args=(name, sample, dsn, output, sending))
    process.start()
    sending.close()

    try:
        while not receiving.poll(0.25):
            if not process.is_alive():
                raise SchemaError(f"Рушій {name} завершився без результату (exit={process.exitcode})")
        result: dict[str, Any] = receiving.recv()
        if "error_type" in result:
            raise SchemaError(f"Рушій {name}: {result['error_type']}: {result['error']}")
        return result
    finally:
        receiving.close()
        if process.is_alive():
            process.terminate()
        process.join()


def _get_engine_order(repeat_index: int, engines: Sequence[str]) -> list[str]:
    """Визначає черговість запуску рушіїв зі зсувом для мінімізації впливу порядку виконання."""
    shift = repeat_index % len(engines)
    return list(engines[shift:]) + list(engines[:shift])


def _calculate_comparison(results: dict[str, list[dict[str, Any]]], medians: dict[str, float]) -> dict[str, Any]:
    """Обчислює співвідношення швидкодії найшвидшого та найповільнішого рушіїв."""
    fastest = min(medians, key=medians.__getitem__)
    slowest = max(medians, key=medians.__getitem__)
    fastest_times = [run["seconds"] for run in results[fastest]]
    slowest_times = [run["seconds"] for run in results[slowest]]

    return {
        "fastest": fastest,
        "slowest": slowest,
        "median_ratio_slowest_to_fastest": medians[slowest] / medians[fastest],
        "ratio_range": [min(slowest_times) / max(fastest_times), max(slowest_times) / min(fastest_times)],
    }


def _collect_environment_metadata(dsn: str) -> dict[str, Any]:
    """Збирає відомості про версії бібліотек, операційну систему та характеристики обладнання."""
    with psycopg.connect(dsn, connect_timeout=10) as pg, pg.cursor() as cursor:
        server_version = cursor.execute("SHOW server_version").fetchone()

    return {
        "platform": platform.platform(),
        "cpu_count": psutil.cpu_count(logical=True),
        "physical_ram_gb": round(psutil.virtual_memory().total / 1073741824, 2),
        "pandas": version("pandas"),
        "polars": pl.__version__,
        "duckdb": duckdb.__version__,
        "postgresql": str(server_version[0]) if server_version else None,
    }


def compute_engine_benchmark(bronze_path: Path, dsn: str, *, rows: int = 1_000_000, repeats: int = 3) -> dict[str, Any]:
    """Проводить порівняльне тестування швидкодії та використання пам'яті аналітичних конвеєрів."""
    if not bronze_path.is_file() or rows < 1 or repeats < 1:
        raise SchemaError("Benchmark: потрібен bronze Parquet і додатні rows/repeats")

    dsn = dsn.replace("postgresql+psycopg://", "postgresql://", 1)

    with tempfile.TemporaryDirectory(prefix="varta_ben1_") as directory:
        root = Path(directory)
        sample_path = root / "sample.parquet"
        n_sample = _sample(bronze_path, sample_path, rows)
        if n_sample != rows:
            raise SchemaError(f"Benchmark: у джерелі лише {n_sample} рядків, запитано {rows}")

        results: dict[str, list[dict[str, Any]]] = {name: [] for name in _ENGINE_NAMES}
        for repeat in range(repeats):
            for name in _get_engine_order(repeat, _ENGINE_NAMES):
                out_path = root / f"silver_{repeat}.parquet"
                results[name].append(_isolated_run(name, sample_path, dsn, out_path))

        expected = results["pandas_insert"][0]["checksum"]
        if any(run["checksum"] != expected for engine in results.values() for run in engine):
            raise SchemaError("Benchmark: рушії дали різні контрольні суми, порівняння невалідне")

        medians = {name: statistics.median(run["seconds"] for run in runs) for name, runs in results.items()}

        with sample_path.open("rb") as stream:
            sample_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

        return {
            "n_rows": n_sample,
            "repeats": repeats,
            "workload": (
                "Проєкція silver(id,buyer_id,supplier_id,cpv2), кількість процедур замовника, "
                "різноманіття CPV2 постачальника"
            ),
            "scope_note": (
                "Контрольоване ядро оброблення, не повна доменна збірка silver з резолвером порогів. "
                "Pandas-шлях читає Parquet через DuckDB .df(); цей час входить у замір."
            ),
            "memory_note": (
                "Кожен повтор має окремий Python-процес; RSS охоплює лише цей процес. "
                "Сервер PostgreSQL поза процесом, "
                "тому RAM між рушіями напряму не порівнюється."
            ),
            "sample_rule": (
                "Підвибірка за DuckDB hash(tender_id) детермінована лише для зафіксованої версії DuckDB; "
                "її SHA-256 записано нижче. Створення підвибірки не входить у час."
            ),
            "sample_sha256": sample_sha256,
            "checksum": expected,
            "comparison": _calculate_comparison(results, medians),
            "environment": _collect_environment_metadata(dsn),
            "engines": {
                name: {
                    "runs": runs,
                    "median_seconds": medians[name],
                    "min_seconds": min(run["seconds"] for run in runs),
                    "max_seconds": max(run["seconds"] for run in runs),
                    "median_client_rss_mb": statistics.median(run["peak_client_rss_mb"] for run in runs),
                }
                for name, runs in results.items()
            },
        }


def render_engine_markdown(report: dict[str, Any]) -> str:
    """Генерує звіту порівняння рушіїв у форматі Markdown із показниками часу та використання пам'яті."""
    lines = [
        "# Порівняння рушіїв",
        "",
        f"Рядків: {report['n_rows']}; повторів: {report['repeats']}.",
        str(report["workload"]),
        "",
        "| Рушій | Медіана, с | Мін-макс, с | Медіана RSS клієнта, МБ |",
        "|---|---:|---:|---:|",
    ]

    for name, data in report["engines"].items():
        lines.append(
            f"| {name} | {data['median_seconds']:.2f} | "
            f"{data['min_seconds']:.2f}-{data['max_seconds']:.2f} | {data['median_client_rss_mb']:.0f} |"
        )

    fastest = min(report["engines"], key=lambda name: report["engines"][name]["median_seconds"])
    comparison = report["comparison"]
    lines.extend(
        [
            "",
            f"Найменша медіана часу: {fastest}. Медіана найповільнішого рушія в "
            f"{comparison['median_ratio_slowest_to_fastest']:.2f} раза більша; "
            f"діапазон відношення мін-макс повторів "
            f"[{comparison['ratio_range'][0]:.2f}; {comparison['ratio_range'][1]:.2f}].",
            str(report["scope_note"]),
            str(report["memory_note"]),
            str(report["sample_rule"]),
            "",
        ]
    )

    return "\n".join(lines)
