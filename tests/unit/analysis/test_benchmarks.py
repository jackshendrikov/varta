from pathlib import Path
from unittest.mock import MagicMock

import polars as pl
from pytest import MonkeyPatch

from varta.services.analysis import benchmarks
from varta.services.analysis.benchmarks import _isolated_run, _pandas, _polars_duckdb, _sample


def test_workload_when_sampled_then_two_indicators_share_rows(tmp_path: Path) -> None:
    bronze = tmp_path / "bronze.parquet"
    sample = tmp_path / "sample.parquet"
    output = tmp_path / "silver.parquet"
    pl.DataFrame(
        {
            "tender_id": ["b", "a", "c"],
            "buyer_id": ["X", "X", "Y"],
            "supplier_id": ["S", "S", "T"],
            "main_cpv_2_digit": ["01", "02", "03"],
        }
    ).write_parquet(bronze)
    assert _sample(bronze, sample, 3) == 3
    assert _polars_duckdb(sample, output) == (3, 5, 5)


def test_pandas_engine_when_run_then_uses_row_inserts_and_matches_checksum(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    path = tmp_path / "sample.parquet"
    pl.DataFrame(
        {
            "tender_id": ["a", "b", "c"],
            "buyer_id": ["X", "X", None],
            "supplier_id": ["S", "S", None],
            "cpv2": ["01", "02", None],
        }
    ).write_parquet(path)
    connection = MagicMock()
    cursor = connection.__enter__.return_value.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(benchmarks.psycopg, "connect", lambda *_args, **_kwargs: connection)
    assert _pandas(path, "postgresql://unused") == (3, 4, 4)
    inserts = [call for call in cursor.execute.call_args_list if call.args[0].startswith("INSERT")]
    assert len(inserts) == 3
    assert inserts[-1].args[1] == ("c", None, None, None)


def test_engine_memory_when_repeated_then_each_run_has_new_process(tmp_path: Path) -> None:
    sample = tmp_path / "sample.parquet"
    pl.DataFrame(
        {"tender_id": ["a", "b"], "buyer_id": ["X", "X"], "supplier_id": ["S", "S"], "cpv2": ["01", "02"]}
    ).write_parquet(sample)
    first = _isolated_run("polars_duckdb", sample, "", tmp_path / "first.parquet")
    second = _isolated_run("polars_duckdb", sample, "", tmp_path / "second.parquet")
    assert first["checksum"] == second["checksum"] == (2, 4, 4)
    assert first["worker_pid"] != second["worker_pid"]
    assert first["peak_client_rss_mb"] > 0
    assert second["peak_client_rss_mb"] > 0
