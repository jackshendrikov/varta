from pathlib import Path

import pytest
from typer.testing import CliRunner

from varta.cli.main import app


def test_product_views_when_memory_below_minimum_then_cli_rejects(cli_home: Path) -> None:
    result = CliRunner().invoke(app, ["etl", "product-views", "--memory-limit-mb", "127"])

    assert result.exit_code == 2


def test_product_views_when_explicit_options_then_builder_receives_them(
    cli_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = cli_home / "accepted.json"
    output = cli_home / "products"
    received: list[tuple[Path, Path, int]] = []

    def build(root: Path, accepted: Path, destination: Path, memory: int) -> Path:
        received.append((accepted, destination, memory))
        return destination / "dataset"

    monkeypatch.setattr("varta.cli.etl._product_views", build)
    result = CliRunner().invoke(
        app,
        [
            "etl",
            "product-views",
            "--accepted-manifest",
            str(manifest),
            "--output-dir",
            str(output),
            "--memory-limit-mb",
            "512",
        ],
    )

    assert result.exit_code == 0, result.output
    assert received == [(manifest, output, 512)]


def test_load_product_when_directory_missing_then_cli_rejects(cli_home: Path) -> None:
    result = CliRunner().invoke(app, ["etl", "load-product", str(cli_home / "absent")])

    assert result.exit_code == 2


def test_dimensions_when_catalog_missing_then_cli_reports_domain_error(cli_home: Path) -> None:
    result = CliRunner().invoke(app, ["etl", "dimensions", "--catalog", str(cli_home / "missing.parquet")])

    assert result.exit_code == 1
    assert "Відсутній каталог" in result.output
