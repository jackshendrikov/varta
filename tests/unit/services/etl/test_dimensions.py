import json
import shutil
from pathlib import Path

import polars as pl
import pytest

from varta.core.exceptions import SchemaError
from varta.services.etl.dimensions import build_dimensions, dimension_coverage

_EXTERNAL = Path(__file__).resolve().parents[4] / "data/external"


def test_dimensions_when_known_and_unknown_keys_then_cover_catalog_without_invented_names(tmp_path: Path) -> None:
    mart = tmp_path / "mart.parquet"
    pl.DataFrame(
        {"cpv5": ["09130", "09134", "99999", None], "region": ["м. Київ", "Київська область", "0000000", None]}
    ).write_parquet(mart)

    report = build_dimensions(mart, _EXTERNAL, tmp_path / "dimensions")
    cpv = pl.read_parquet(tmp_path / "dimensions/dim_cpv.parquet")
    region = pl.read_parquet(tmp_path / "dimensions/dim_region.parquet")

    assert cpv.filter(pl.col("cpv5") == "09130")["name_uk"][0] == "Нафта і дистиляти"
    assert cpv.filter(pl.col("cpv5") == "09134")["name_uk"][0] == "Газойлі"
    assert cpv.filter(pl.col("cpv5") == "99999")["name_uk"][0] is None
    assert region.filter(pl.col("region") == "м. Київ")["name_uk"][0] == "м. Київ"
    assert region.filter(pl.col("region") == "0000000")["name_uk"][0] is None
    assert report["cpv"]["uncovered_keys"] == 0
    assert report["cpv"]["unknown_names"] == 1
    assert report["region"]["missing_rows"] == 1
    contracts = json.loads((tmp_path / "dimensions/contracts_gold.json").read_text(encoding="utf-8"))
    assert contracts["scope"] == "dimensions"
    assert contracts["dim_cpv.parquet"]["passed"] is True
    assert contracts["dim_region.parquet"]["passed"] is True


def test_dimensions_when_region_spacing_differs_then_preserve_raw_key_with_canonical_name(tmp_path: Path) -> None:
    mart = tmp_path / "mart.parquet"
    pl.DataFrame({"cpv5": ["09130"], "region": ["  м.   Київ  "]}).write_parquet(mart)

    build_dimensions(mart, _EXTERNAL, tmp_path / "dimensions")

    dimension = pl.read_parquet(tmp_path / "dimensions/dim_region.parquet")
    assert dimension.filter(pl.col("region") == "  м.   Київ  ")["name_uk"][0] == "м. Київ"


def test_dimensions_when_pinned_source_changed_then_rejects(tmp_path: Path) -> None:
    external = tmp_path / "external"
    shutil.copytree(_EXTERNAL, external)
    (external / "ua_regions.json").write_text('["invented"]', encoding="utf-8")
    mart = tmp_path / "mart.parquet"
    pl.DataFrame({"cpv5": ["09130"], "region": ["м. Київ"]}).write_parquet(mart)

    with pytest.raises(SchemaError, match="Контрольна сума"):
        build_dimensions(mart, external, tmp_path / "dimensions")


def test_dimensions_when_only_descendant_has_name_then_group_stays_unknown(tmp_path: Path) -> None:
    mart = tmp_path / "mart.parquet"
    pl.DataFrame({"cpv5": ["34511"], "region": [""]}).write_parquet(mart)

    report = build_dimensions(mart, _EXTERNAL, tmp_path / "dimensions")

    dimension = pl.read_parquet(tmp_path / "dimensions/dim_cpv.parquet")
    assert dimension.filter(pl.col("cpv5") == "34511")["name_uk"][0] is None
    assert report["cpv"]["unknown_names"] == 1
    assert report["region"]["missing_rows"] == 1


def test_coverage_when_fixture_dimensions_miss_catalog_keys_then_rejects(tmp_path: Path) -> None:
    mart = tmp_path / "mart.parquet"
    pl.DataFrame({"cpv5": ["99999"], "region": ["0000000"]}).write_parquet(mart)
    cpv = pl.DataFrame({"cpv5": ["09130"], "name_uk": ["Нафта і дистиляти"]})
    region = pl.DataFrame({"region": ["м. Київ"], "name_uk": ["м. Київ"]})

    with pytest.raises(SchemaError, match="не покриває"):
        dimension_coverage(mart, cpv, region)
