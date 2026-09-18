from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.services.etl.enrichment_union import build_enrichment_union


def _source(path: Path, rows: list[tuple[str, int, str | None]]) -> Path:
    pl.DataFrame(
        [(key, datetime(2024, 1, day, tzinfo=UTC), value) for key, day, value in rows],
        schema={"id": pl.String, "date_modified": pl.Datetime("us", "UTC"), "value": pl.String},
        orient="row",
    ).write_parquet(path)
    return path


def test_union_preserves_disjoint_ids_and_selects_whole_latest_row(tmp_path: Path):
    sources = {
        "verification": _source(tmp_path / "v.parquet", [("shared", 1, "old"), ("verified", 1, "v")]),
        "full": _source(tmp_path / "f.parquet", [("shared", 2, None), ("new", 1, "n"), ("outside", 1, "x")]),
    }
    frame = tmp_path / "frame.parquet"
    pl.DataFrame({"id": ["shared", "verified", "new", "no-api"]}).write_parquet(frame)
    out = tmp_path / "union.parquet"
    report = build_enrichment_union(sources, dict.fromkeys(sources, "0" * 64), out, frame)
    result = pl.read_parquet(out)
    assert result["id"].to_list() == ["new", "outside", "shared", "verified"]
    assert result.filter(pl.col("id") == "shared")["value"].item() is None
    assert result.filter(pl.col("id") == "shared")["api_source_plan"].item() == "full"
    assert result["api_observed_at"].null_count() == 4
    assert report["expected_enriched_rows"] == 3
    assert report["outside_frame_ids"] == 1
    assert report["conflicting_payload_ids"] == report["duplicate_ids_across_plans"] == 1


def test_ties_and_input_order_are_deterministic(tmp_path: Path):
    sources = {
        "z": _source(tmp_path / "z.parquet", [("same", 1, "z")]),
        "a": _source(tmp_path / "a.parquet", [("same", 1, "a")]),
    }
    frame = tmp_path / "frame.parquet"
    pl.DataFrame({"id": ["same"]}).write_parquet(frame)
    out = tmp_path / "out.parquet"
    hashes = dict.fromkeys(sources, "1" * 64)
    first = build_enrichment_union(sources, hashes, out, frame)
    before = out.read_bytes()
    second = build_enrichment_union(dict(reversed(list(sources.items()))), hashes, out, frame)
    assert first == second
    assert before == out.read_bytes()
    assert pl.read_parquet(out)["value"].item() == "a"


def test_duplicate_ids_inside_one_plan_fail_without_overwriting_output(tmp_path: Path):
    source = _source(tmp_path / "source.parquet", [("same", 1, "a"), ("same", 2, "b")])
    out = tmp_path / "out.parquet"
    out.write_bytes(b"previous accepted output")
    with pytest.raises(SchemaError, match="дублікати"):
        build_enrichment_union({"v": source}, {"v": "0" * 64}, out, source)
    assert out.read_bytes() == b"previous accepted output"


def test_older_optional_name_schema_is_explicitly_nullable(tmp_path: Path):
    source = _source(tmp_path / "source.parquet", [("old", 1, "a")])
    named = tmp_path / "named.parquet"
    pl.read_parquet(source).with_columns(
        pl.lit("new").alias("id"), pl.lit("Synthetic buyer").alias("procuring_entity_name")
    ).write_parquet(named)
    out = tmp_path / "out.parquet"
    report = build_enrichment_union({"old": source, "new": named}, {"old": "0" * 64, "new": "1" * 64}, out, source)
    assert report["optional_columns_absent_by_plan"]["old"] == ["procuring_entity_name"]
    assert pl.read_parquet(out).filter(pl.col("id") == "old")["procuring_entity_name"].item() is None
