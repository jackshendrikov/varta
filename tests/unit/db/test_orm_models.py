from sqlalchemy import Numeric, SmallInteger, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB

from varta.db.base import Base
from varta.db.orm_models import DimCpv, DimRegion, FactTender, MetaPipelineRun
from varta.db.product_schema import PRODUCT_TABLES

_MONEY_COLUMNS = ("tender_value", "award_value", "contract_amount_net", "threshold_applied")


def _pk_columns(table_name: str) -> set[str]:
    return {column.name for column in Base.metadata.tables[table_name].primary_key.columns}


def test_metadata_when_models_imported_then_product_tables_registered() -> None:
    # Arrange / Act
    names = set(Base.metadata.tables)

    # Assert
    assert names == {
        "dim_cpv",
        "dim_region",
        "meta_pipeline_run",
        "dataset_publication",
        "active_dataset",
        "region_summary",
        "app_user",
        "user_preference",
        "auth_challenge",
        "auth_session",
        "auth_rate_limit",
        "saved_search",
        "review_case",
        "review_revision",
        "workspace_idempotency",
        "indicator_watchlist",
        "tender_indicator_context",
        "indicator_watchlist_publication",
        "legal_rule",
    } | {t.copy.name for t in PRODUCT_TABLES}


def test_primary_keys_when_defined_then_match_specification() -> None:
    # Assert
    assert _pk_columns("fact_tender") == {"dataset_id", "tender_id"}
    assert _pk_columns("dim_cpv") == {"cpv5"}
    assert _pk_columns("dim_region") == {"region"}
    assert _pk_columns("meta_pipeline_run") == {"id"}


def test_meta_pipeline_run_when_inspected_then_unique_constraint_on_run_id_and_step() -> None:
    # Arrange
    table = MetaPipelineRun.__table__
    unique = [c for c in table.constraints if isinstance(c, UniqueConstraint)]

    # Assert
    assert len(unique) == 1
    assert {column.name for column in unique[0].columns} == {"run_id", "step"}


def test_money_columns_when_inspected_then_numeric_18_2() -> None:
    # Arrange
    table = FactTender.__table__

    # Assert
    for name in _MONEY_COLUMNS:
        column_type = table.columns[name].type
        assert isinstance(column_type, Numeric)
        assert (column_type.precision, column_type.scale) == (18, 2)


def test_score_final_when_inspected_then_numeric_10_9() -> None:
    # Arrange: 9 знаків після коми - увесь діапазон [0;1] і межа 1.0 включно без колізій балів
    # (правило шкали log_odds скорингу)
    column_type = FactTender.__table__.columns["score_final"].type

    # Assert
    assert isinstance(column_type, Numeric)
    assert (column_type.precision, column_type.scale) == (10, 9)


def test_jsonb_payload_columns_when_inspected_then_not_null_with_server_default() -> None:
    # Arrange
    indicators = FactTender.__table__.columns["indicators"]
    params = MetaPipelineRun.__table__.columns["params"]

    # Assert
    for column in (indicators, params):
        assert isinstance(column.type, JSONB)
        assert column.nullable is False
        assert column.server_default is not None


def test_small_integer_columns_when_inspected_then_smallint_type() -> None:
    # Assert
    assert isinstance(FactTender.__table__.columns["year"].type, SmallInteger)
    assert isinstance(FactTender.__table__.columns["n_lots"].type, SmallInteger)


def test_indexes_when_inspected_then_include_dataset_catalog_keyset() -> None:
    # Assert
    assert {index.name for index in FactTender.__table__.indexes} == {
        "ix_fact_tender_score_keyset",
        "ix_fact_tender_percentile_keyset",
        "ix_fact_tender_percentile_selection",
        "ix_fact_tender_score_selection",
        "ix_fact_tender_band_keyset",
        "ix_fact_tender_catalog_keyset",
        "ix_fact_tender_catalog_selection",
        "ix_fact_tender_buyer_score",
        "ix_fact_tender_code",
        "ix_fact_tender_buyer_date",
        "ix_fact_tender_cpv5",
        "ix_fact_tender_region",
        "ix_fact_tender_segment",
        "ix_fact_tender_regime_date",
        "ix_fact_tender_search",
    }
    assert {index.name for index in MetaPipelineRun.__table__.indexes} == {"ix_meta_pipeline_run_run_id"}
    assert Base.metadata.tables["dim_cpv"].indexes == set()
    assert Base.metadata.tables["dim_region"].indexes == set()


def test_keyset_index_when_inspected_then_excludes_null_scores() -> None:
    # Arrange: перевіряємо сам предикат, не лише його наявність - інвертований WHERE
    # (IS NULL замість IS NOT NULL) теж пройшов би перевірку "is not None"
    keyset_index = next(i for i in FactTender.__table__.indexes if i.name == "ix_fact_tender_score_keyset")
    where_clause = keyset_index.dialect_options["postgresql"]["where"]

    # Assert
    assert where_clause is not None
    assert str(where_clause) == "score_final IS NOT NULL"


def test_search_tsv_when_inspected_then_is_computed_column() -> None:
    # Assert
    assert FactTender.__table__.columns["search_tsv"].computed is not None


def test_nullability_when_inspected_then_matches_specification() -> None:
    # Assert
    assert FactTender.__table__.columns["enriched"].nullable is False
    assert FactTender.__table__.columns["published_date"].nullable is True


def test_models_when_imported_then_map_to_expected_tablenames() -> None:
    # Assert
    assert FactTender.__tablename__ == "fact_tender"
    assert DimCpv.__tablename__ == "dim_cpv"
    assert DimRegion.__tablename__ == "dim_region"
    assert MetaPipelineRun.__tablename__ == "meta_pipeline_run"
