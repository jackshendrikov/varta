SET TimeZone='Europe/Kyiv';

COPY (
    WITH base AS (
        SELECT id, buyer_id, cpv5, regime_date
        FROM read_parquet('__SILVER__')
    ),
    awards AS (
        SELECT
            buyer_id,
            cpv5,
            supplier_id,
            regime_date AS award_date,
            CAST(award_value_kop AS HUGEINT) AS v
        FROM read_parquet('__SILVER__')
        WHERE currency = 'UAH'
          AND regime_date IS NOT NULL
          AND award_value_kop IS NOT NULL
          AND award_value_kop >= 0
          AND __SUPPLIER_FILTER__
    ),
    pairs AS (
        SELECT
            b.id,
            b.regime_date,
            b.cpv5 AS tender_cpv5,
            a.supplier_id,
            a.v,
            a.cpv5 AS award_cpv5
        FROM base b
        JOIN awards a
          ON a.buyer_id = b.buyer_id
         AND a.award_date < b.regime_date
         AND a.award_date >= b.regime_date - __WINDOW__
    ),
    per_supplier AS (
        SELECT
            id,
            regime_date,
            tender_cpv5,
            supplier_id,
            SUM(v) AS sv,
            -- Проста рівність, не null-safe: процедура без CPV5 групи не утворює, тому sv_cpv5 = 0 -> NULL
            SUM(CASE WHEN award_cpv5 = tender_cpv5 THEN v ELSE 0 END) AS sv_cpv5
        FROM pairs
        GROUP BY id, regime_date, tender_cpv5, supplier_id
    ),
    per_tender AS (
        SELECT
            id,
            SUM(sv) AS total,
            SUM(sv * sv) AS sumsq,
            MAX(sv) AS top,
            SUM(sv_cpv5) AS total_cpv5,
            MAX(sv_cpv5) AS top_cpv5
        FROM per_supplier
        GROUP BY id
    )
    SELECT
        b.id AS tender_id,
        (b.regime_date - __WINDOW__ < DATE '2022-01-01') AS left_censored,
        CASE
            WHEN b.regime_date - __WINDOW__ < DATE '2022-01-01' THEN NULL
            WHEN pt.total IS NULL OR pt.total <= 0 THEN NULL
            ELSE CAST(pt.sumsq AS DOUBLE) / (CAST(pt.total AS DOUBLE) * CAST(pt.total AS DOUBLE))
        END AS buyer_hhi_window,
        CASE
            WHEN b.regime_date - __WINDOW__ < DATE '2022-01-01' THEN NULL
            WHEN pt.total IS NULL OR pt.total <= 0 THEN NULL
            ELSE CAST(pt.top AS DOUBLE) / CAST(pt.total AS DOUBLE)
        END AS top_supplier_share_window,
        CASE
            WHEN b.regime_date - __WINDOW__ < DATE '2022-01-01' THEN NULL
            WHEN pt.total_cpv5 IS NULL OR pt.total_cpv5 <= 0 THEN NULL
            ELSE CAST(pt.top_cpv5 AS DOUBLE) / CAST(pt.total_cpv5 AS DOUBLE)
        END AS top_supplier_share_cpv5_window
    FROM base b
    LEFT JOIN per_tender pt ON pt.id = b.id
) TO '__STAGE__' (FORMAT PARQUET, CODEC 'zstd');
