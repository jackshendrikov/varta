SET TimeZone='Europe/Kyiv';

COPY (
    -- Подія історії: один рядок silver з датою, замовником і валідним постачальником; deferred не є подією.
    -- disclosure не входить ні в ключі групування, ні в предикати: mandatory і voluntary - одна спільна історія.
    WITH events AS (
        SELECT
            buyer_id,
            supplier_id,
            (regime_date - DATE '1970-01-01') AS day,
            -- Сума лише для гривні з невід'ємною сумою договору; решта подій рахується в лічильниках, але не в сумі
            CASE
                WHEN currency = 'UAH' AND award_value_kop IS NOT NULL AND award_value_kop >= 0
                    THEN CAST(award_value_kop AS HUGEINT)
                ELSE CAST(0 AS HUGEINT)
            END AS v
        FROM read_parquet('__SILVER__')
        WHERE regime_date IS NOT NULL
          AND buyer_id IS NOT NULL
          AND disclosure IS DISTINCT FROM 'deferred'
          AND __SUPPLIER_FILTER__
    ),
    -- Пре-агрегація до (замовник, постачальник, день): вікна працюють над днями, а не над рядками
    bsd AS (
        SELECT buyer_id, supplier_id, day, count(*) AS n, sum(v) AS v
        FROM events
        GROUP BY buyer_id, supplier_id, day
    ),
    bd AS (
        SELECT buyer_id, day, sum(n) AS n, sum(v) AS v
        FROM bsd
        GROUP BY buyer_id, day
    ),
    -- RANGE за номером дня з верхньою межею 1 PRECEDING: поточний день і його рівні (peers) у вікно не входять
    pair AS (
        SELECT
            buyer_id,
            supplier_id,
            day,
            coalesce(sum(n) OVER w90, 0) AS pc90,
            coalesce(sum(v) OVER w90, 0) AS pv90,
            coalesce(sum(n) OVER w365, 0) AS pc365,
            coalesce(sum(v) OVER w365, 0) AS pv365,
            -- Один рядок на день пари, тож ROWS тут еквівалентне суворо ранішим дням
            day - max(day) OVER (
                PARTITION BY buyer_id, supplier_id ORDER BY day ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS days_since_last
        FROM bsd
        WINDOW
            w90 AS (PARTITION BY buyer_id, supplier_id ORDER BY day RANGE BETWEEN 90 PRECEDING AND 1 PRECEDING),
            w365 AS (PARTITION BY buyer_id, supplier_id ORDER BY day RANGE BETWEEN 365 PRECEDING AND 1 PRECEDING)
    ),
    buyer AS (
        SELECT
            buyer_id,
            day,
            coalesce(sum(n) OVER w90, 0) AS bn90,
            coalesce(sum(v) OVER w90, 0) AS bv90,
            coalesce(sum(n) OVER w365, 0) AS bn365,
            coalesce(sum(v) OVER w365, 0) AS bv365
        FROM bd
        WINDOW
            w90 AS (PARTITION BY buyer_id ORDER BY day RANGE BETWEEN 90 PRECEDING AND 1 PRECEDING),
            w365 AS (PARTITION BY buyer_id ORDER BY day RANGE BETWEEN 365 PRECEDING AND 1 PRECEDING)
    ),
    -- Унікальні контрагенти рахуються віконним DISTINCT над (замовник, постачальник, день), без row-level join
    buyer_div AS (
        SELECT
            buyer_id,
            supplier_id,
            day,
            count(DISTINCT supplier_id) OVER w90 AS bd90,
            count(DISTINCT supplier_id) OVER w365 AS bd365
        FROM bsd
        WINDOW
            w90 AS (PARTITION BY buyer_id ORDER BY day RANGE BETWEEN 90 PRECEDING AND 1 PRECEDING),
            w365 AS (PARTITION BY buyer_id ORDER BY day RANGE BETWEEN 365 PRECEDING AND 1 PRECEDING)
    ),
    supplier_div AS (
        SELECT
            buyer_id,
            supplier_id,
            day,
            count(DISTINCT buyer_id) OVER w90 AS sd90,
            count(DISTINCT buyer_id) OVER w365 AS sd365
        FROM bsd
        WINDOW
            w90 AS (PARTITION BY supplier_id ORDER BY day RANGE BETWEEN 90 PRECEDING AND 1 PRECEDING),
            w365 AS (PARTITION BY supplier_id ORDER BY day RANGE BETWEEN 365 PRECEDING AND 1 PRECEDING)
    ),
    -- Фокус - будь-який рядок silver (опційно лише зі списку id); історія береться з повного silver вище
    focal AS (
        SELECT
            id,
            buyer_id,
            supplier_id,
            regime_date,
            (regime_date - DATE '1970-01-01') AS day,
            (
                regime_date IS NOT NULL
                AND buyer_id IS NOT NULL
                AND disclosure IS DISTINCT FROM 'deferred'
                AND __SUPPLIER_FILTER__
            ) AS eligible
        FROM read_parquet('__SILVER__')
        WHERE __FOCAL_FILTER__
    )
    SELECT
        f.id AS id,
        CASE WHEN f.eligible THEN CAST(p.pc90 AS BIGINT) END AS pair_prior_count_90d,
        CASE WHEN f.eligible THEN CAST(p.pv90 AS BIGINT) END AS pair_prior_value_kop_90d,
        CASE WHEN f.eligible AND b.bv90 > 0 THEN CAST(p.pv90 AS DOUBLE) / CAST(b.bv90 AS DOUBLE) END
            AS supplier_share_in_buyer_90d,
        CASE WHEN f.eligible THEN CAST(bdv.bd90 AS BIGINT) END AS buyer_supplier_diversity_90d,
        CASE WHEN f.eligible THEN CAST(sdv.sd90 AS BIGINT) END AS supplier_buyer_diversity_90d,
        CASE WHEN f.eligible THEN CAST(b.bn90 AS BIGINT) END AS buyer_history_support_90d,
        CASE WHEN f.eligible THEN CAST(p.pc365 AS BIGINT) END AS pair_prior_count_365d,
        CASE WHEN f.eligible THEN CAST(p.pv365 AS BIGINT) END AS pair_prior_value_kop_365d,
        CASE WHEN f.eligible AND b.bv365 > 0 THEN CAST(p.pv365 AS DOUBLE) / CAST(b.bv365 AS DOUBLE) END
            AS supplier_share_in_buyer_365d,
        CASE WHEN f.eligible THEN CAST(bdv.bd365 AS BIGINT) END AS buyer_supplier_diversity_365d,
        CASE WHEN f.eligible THEN CAST(sdv.sd365 AS BIGINT) END AS supplier_buyer_diversity_365d,
        CASE WHEN f.eligible THEN CAST(b.bn365 AS BIGINT) END AS buyer_history_support_365d,
        -- Вікно [d-w, d-1] цензуроване, якщо починається до каркаса або перетинає смугу deferred
        CASE WHEN f.eligible THEN (
            f.regime_date - 90 < DATE '__FRAME_START__'
            OR (f.regime_date - 90 <= DATE '__CENSOR_END__' AND f.regime_date > DATE '__CENSOR_START__')
        ) END AS pair_window_censored_90d,
        CASE WHEN f.eligible THEN (
            f.regime_date - 365 < DATE '__FRAME_START__'
            OR (f.regime_date - 365 <= DATE '__CENSOR_END__' AND f.regime_date > DATE '__CENSOR_START__')
        ) END AS pair_window_censored_365d,
        CASE WHEN f.eligible THEN (p.days_since_last IS NULL) END AS pair_first_time,
        CASE WHEN f.eligible THEN CAST(p.days_since_last AS BIGINT) END AS pair_days_since_last
    FROM focal f
    LEFT JOIN pair p ON p.buyer_id = f.buyer_id AND p.supplier_id = f.supplier_id AND p.day = f.day
    LEFT JOIN buyer b ON b.buyer_id = f.buyer_id AND b.day = f.day
    LEFT JOIN buyer_div bdv ON bdv.buyer_id = f.buyer_id AND bdv.supplier_id = f.supplier_id AND bdv.day = f.day
    LEFT JOIN supplier_div sdv ON sdv.buyer_id = f.buyer_id AND sdv.supplier_id = f.supplier_id AND sdv.day = f.day
) TO '__STAGE__' (FORMAT PARQUET, CODEC 'zstd');
