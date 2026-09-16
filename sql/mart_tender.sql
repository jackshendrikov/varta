SET TimeZone='Europe/Kyiv';

-- Копійки -> гривні множенням на 0.01::DECIMAL, не діленням на 100: DuckDB підвищує DECIMAL/ціле
-- до DOUBLE при діленні (навіть DECIMAL/DECIMAL), а множення DECIMAL*DECIMAL лишається DECIMAL -
-- CLAUDE.md §4 забороняє float для грошей навіть проміжним кроком.
COPY (
    SELECT
        s.id AS tender_id,
        c.tender_code AS tender_code,
        s.year AS year,
        s.published_date AS published_date,
        s.regime_date AS regime_date,
        s.procurement_method_type AS procurement_method_type,
        s.segment AS segment,
        s.cpv2 AS cpv2,
        s.cpv4 AS cpv4,
        s.cpv5 AS cpv5,
        s.category AS category,
        s.buyer_id AS buyer_id,
        b.buyer_name AS buyer_name,
        s.procuring_entity_id AS procuring_entity_id,
        s.procuring_entity_kind AS procuring_entity_kind,
        s.procuring_entity_region AS region,
        s.supplier_id AS supplier_id_hash,
        d.supplier_name AS supplier_name,
        CAST(s.tender_value_kop::DECIMAL(20,0) * CAST(0.01 AS DECIMAL(3,2)) AS DECIMAL(18,2)) AS tender_value,
        CAST(s.award_value_kop::DECIMAL(20,0) * CAST(0.01 AS DECIMAL(3,2)) AS DECIMAL(18,2)) AS award_value,
        CAST(s.value_net_kop::DECIMAL(20,0) * CAST(0.01 AS DECIMAL(3,2)) AS DECIMAL(18,2)) AS contract_amount_net,
        s.currency AS currency,
        s.value_vat_included AS value_vat_included,
        s.n_lots AS n_lots,
        s.cause_code AS cause_code,
        s.cause_title AS cause_title,
        CAST(s.threshold_applied_kop::DECIMAL(20,0) * CAST(0.01 AS DECIMAL(3,2)) AS DECIMAL(18,2)) AS threshold_applied,
        s.is_above_salient_threshold AS is_above_salient_threshold,
        s.is_above_category_threshold AS is_above_open_tender,
        s.disclosure AS disclosure,
        s.enriched AS enriched,
        sc.score_final AS score_final,
        coalesce(sc.indicators, '{}') AS indicators
    FROM read_parquet('__SILVER__') s
    LEFT JOIN read_parquet('__CENSUS__') c ON s.id = c.id
    LEFT JOIN read_parquet('__SCORES__') sc ON s.id = sc.tender_id
    LEFT JOIN read_parquet('__DIM_BUYER__') b ON s.buyer_id = b.buyer_id
    LEFT JOIN read_parquet('__DIM_SUPPLIER__') d ON s.supplier_id = d.supplier_id
) TO '__STAGE__' (FORMAT PARQUET, CODEC 'zstd');
