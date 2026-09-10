SET TimeZone='Europe/Kyiv';

COPY (
    SELECT
        id,
        buyer_id,
        supplier_id,
        cpv5,
        currency,
        regime_date,
        category,
        tender_value_kop AS value_kop,
        COUNT(*) OVER w AS series_length,
        CAST(SUM(tender_value_kop) OVER w AS BIGINT) AS series_sum_kop,
        CAST(MAX(tender_value_kop) OVER w AS BIGINT) AS series_max_value_kop,
        MIN(regime_date) OVER w AS series_start_date
    FROM read_parquet('__SILVER__')
    WHERE regime_date IS NOT NULL AND tender_value_kop IS NOT NULL
    WINDOW w AS (
        PARTITION BY buyer_id, supplier_id, cpv5, currency
        ORDER BY regime_date
        RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND CURRENT ROW
    )
    UNION ALL
    SELECT
        id,
        buyer_id,
        supplier_id,
        cpv5,
        currency,
        regime_date,
        category,
        tender_value_kop AS value_kop,
        NULL::BIGINT AS series_length,
        NULL::BIGINT AS series_sum_kop,
        NULL::BIGINT AS series_max_value_kop,
        NULL::DATE AS series_start_date
    FROM read_parquet('__SILVER__')
    WHERE regime_date IS NULL OR tender_value_kop IS NULL
) TO '__STAGE__' (FORMAT PARQUET, CODEC 'zstd');
