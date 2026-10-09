from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import psycopg


def refresh_region_summary(connection: "psycopg.Connection[tuple[object, ...]]", dataset_id: str) -> None:
    """Готує компактні регіональні зрізи атомарно з публікацією або оновленням балів."""
    with connection.transaction():
        connection.execute("DELETE FROM region_summary WHERE dataset_id = %s", (dataset_id,))
        connection.execute(
            "INSERT INTO region_summary "
            "SELECT dataset_id, COALESCE(NULLIF(btrim(region), ''), ''), currency, COALESCE(disclosure, 'unknown'), "
            "COUNT(*), COUNT(score_final), COUNT(*) FILTER (WHERE top_1pct), COUNT(tender_value), SUM(tender_value) "
            "FROM fact_tender WHERE dataset_id = %s AND currency IS NOT NULL "
            "GROUP BY dataset_id, COALESCE(NULLIF(btrim(region), ''), ''), currency, COALESCE(disclosure, 'unknown')",
            (dataset_id,),
        )
