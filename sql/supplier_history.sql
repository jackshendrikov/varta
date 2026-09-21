SET TimeZone='Europe/Kyiv';

COPY (
    WITH base AS (
        SELECT id, supplier_id, regime_date
        FROM read_parquet('__SILVER__')
        WHERE regime_date IS NOT NULL
          AND __SUPPLIER_FILTER__
    ),
    per_day AS (
        SELECT supplier_id, regime_date, count(*) AS n
        FROM base
        GROUP BY supplier_id, regime_date
    ),
    -- Попередні появи рахуються по днях суворо раніших за дату рядка: події того самого дня не видно
    windowed AS (
        SELECT
            supplier_id,
            regime_date,
            coalesce(
                sum(n) OVER (
                    PARTITION BY supplier_id ORDER BY regime_date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ),
                0
            ) AS support,
            min(regime_date) OVER (PARTITION BY supplier_id) AS first_seen
        FROM per_day
    )
    SELECT
        b.id AS id,
        CASE WHEN w.support > 0 THEN date_diff('day', w.first_seen, b.regime_date) END AS observed_age_days,
        CAST(w.support AS BIGINT) AS support,
        (w.first_seen BETWEEN DATE '__CENSOR_START__' AND DATE '__CENSOR_END__') AS left_censored,
        (w.support = 0) AS no_previous_history
    FROM base b
    JOIN windowed w USING (supplier_id, regime_date)
) TO '__STAGE__' (FORMAT PARQUET, CODEC 'zstd');
