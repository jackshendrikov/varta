from pathlib import Path

import pytest
from sqlalchemy import Column, ForeignKey, Integer, MetaData, Table

from varta.db.base import Base
from varta.db.er import render_mermaid

_ARTIFACT = Path(__file__).resolve().parents[3] / "reports" / "figures" / "er_diagram.mmd"


def test_render_mermaid_when_called_then_contains_diagram_header_and_all_tables() -> None:
    # Act
    rendered = render_mermaid(Base.metadata)

    # Assert
    for fragment in ("erDiagram", "fact_tender {", "dim_cpv {", "dim_region {", "meta_pipeline_run {"):
        assert fragment in rendered


def test_render_mermaid_when_primary_key_column_then_marked_pk() -> None:
    # Act
    rendered = render_mermaid(Base.metadata)
    tender_table = rendered.split("  fact_tender {", 1)[1].split("  }", 1)[0]
    pk_lines = [line for line in tender_table.splitlines() if "PK" in line]

    # Assert
    assert {line.split()[1] for line in pk_lines} == {"dataset_id", "tender_id"}


def test_render_mermaid_when_called_twice_then_output_is_identical() -> None:
    # Assert
    assert render_mermaid(Base.metadata) == render_mermaid(Base.metadata)


def test_render_mermaid_when_called_then_output_ends_with_newline() -> None:
    # Assert
    assert render_mermaid(Base.metadata).endswith("\n")


def test_committed_artifact_when_read_then_matches_current_schema() -> None:
    # Arrange
    if not _ARTIFACT.exists():
        pytest.fail(f"Артефакт {_ARTIFACT} відсутній: запусти `uv run varta db er-diagram`")

    # Assert
    assert _ARTIFACT.read_text(encoding="utf-8") == render_mermaid(Base.metadata)


def test_render_mermaid_when_money_column_then_type_token_preserves_precision() -> None:
    # Точність/масштаб Numeric - частина схеми; діаграма не має ховати зміну (18,2) -> (18,4)
    # Act
    rendered = render_mermaid(Base.metadata)

    # Assert
    assert "NUMERIC_18_2 tender_value" in rendered
    assert "NUMERIC_10_9 score_final" in rendered


def test_render_mermaid_when_foreign_key_named_then_relationship_line_uses_constraint_name() -> None:
    # Arrange
    metadata = MetaData()
    Table("parent_table", metadata, Column("id", Integer, primary_key=True))
    Table(
        "child_table",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("parent_id", Integer, ForeignKey("parent_table.id", name="fk_child_table_parent_id_parent_table")),
    )

    # Act
    rendered = render_mermaid(metadata)

    # Assert
    assert "  parent_table ||--o{ child_table : fk_child_table_parent_id_parent_table" in rendered


def test_render_mermaid_when_foreign_key_unnamed_then_relationship_line_uses_fallback_name() -> None:
    # Arrange: без naming_convention constraint.name є None - код не має вивести рядок "... : None"
    metadata = MetaData()
    Table("parent_table", metadata, Column("id", Integer, primary_key=True))
    Table(
        "child_table",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("parent_id", Integer, ForeignKey("parent_table.id")),
    )

    # Act
    rendered = render_mermaid(metadata)

    # Assert
    assert "  parent_table ||--o{ child_table : fk_child_table_parent_id" in rendered
    assert ": None" not in rendered
