SET TimeZone='Europe/Kyiv';

COPY (
    SELECT
        b.id AS id,
        b.main_cpv_2_digit AS cpv2,
        b.main_cpv_4_digit AS cpv4,
        substr(regexp_replace(b.main_cpv_code, '[^0-9]', '', 'g'), 1, 5) AS cpv5,
        (a.id IS NOT NULL) AS enriched,
        coalesce(CAST(a.date_created AS DATE), CAST(b.published_date AS DATE)) AS regime_date,
        coalesce(b.main_procurement_category, a.main_procurement_category) AS category_raw,
        nullif(c.procurement_method_type, '') AS procurement_method_type,
        a.procuring_entity_region AS procuring_entity_region,
        a.procuring_entity_kind AS procuring_entity_kind,
        a.procuring_entity_scheme AS procuring_entity_scheme,
        CAST(a.contract_date_signed AS DATE) AS contract_date_signed,
        list_extract(list_filter(a.supplier_regions, x -> x IS NOT NULL AND x <> ''), 1) AS supplier_region,
        a.value_vat_included AS value_vat_included,
        a.value_source AS value_source,
        a.n_lots AS n_lots,
        CAST(a.contract_amount_net_kop AS BIGINT) AS contract_amount_net_kop,
        CAST(a.value_amount_kop AS BIGINT) AS value_amount_kop,
        a.supplier_ids AS supplier_ids,
        a.cause_code AS cause_code,
        a.cause_scheme AS cause_scheme,
        a.cause_title AS cause_title,
        CAST(b.tender_value AS BIGINT) AS tender_value_kop,
        CAST(b.award_value AS BIGINT) AS award_value_kop,
        b.currency AS currency,
        b.supplier_id AS supplier_id,
        b.year AS year,
        b.published_date AS published_date,
        b.buyer_id AS buyer_id,
        b.procuring_entity_id AS procuring_entity_id
    FROM read_parquet('__BRONZE__') b
    LEFT JOIN read_parquet('__CENSUS__') c ON b.id = c.id
    LEFT JOIN read_parquet('__API__') a ON b.id = a.id
) TO '__STAGE__' (FORMAT PARQUET, CODEC 'zstd');
