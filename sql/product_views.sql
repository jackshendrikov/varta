CREATE TABLE events AS
WITH normalized AS (
    SELECT s.* EXCLUDE (buyer_id), CASE WHEN legal_id(s.buyer_id) THEN s.buyer_id END AS buyer_id,
           list_distinct(list_filter(COALESCE(supplier_ids, []), x -> x IS NOT NULL AND x <> '')) AS suppliers
    FROM silver s
)
SELECT *, supplier_known(supplier_id) AND (len(suppliers) = 0 OR (len(suppliers) = 1 AND suppliers[1] = supplier_id))
              AS attribution_known,
       supplier_known(supplier_id) AS supplier_known
FROM normalized;

CREATE TABLE catalog AS
SELECT m.* EXCLUDE (score_final, supplier_name_masked, supplier_name, buyer_id, buyer_name, procuring_entity_id),
       CASE WHEN legal_id(m.buyer_id) THEN m.buyer_id END AS buyer_id,
       CASE WHEN legal_id(m.buyer_id) THEN m.buyer_name END AS buyer_name,
       CASE WHEN legal_id(m.procuring_entity_id) THEN m.procuring_entity_id END AS procuring_entity_id,
       CASE WHEN legal_id(m.supplier_id_hash) THEN m.supplier_name ELSE NULL END AS supplier_name,
       CAST(m.score_final AS DECIMAL(10,9)) AS score_final,
       CASE
           WHEN m.score_final IS NOT NULL THEN NULL
           WHEN m.segment <> 'A' THEN 'outside_model_support'
           WHEN m.disclosure IS NOT NULL AND m.disclosure <> 'mandatory' THEN 'outside_model_support'
           WHEN m.disclosure IS NULL OR m.tender_value IS NULL OR m.currency IS NULL THEN 'insufficient_inputs'
           WHEN m.currency <> 'UAH' THEN 'outside_model_support'
           WHEN m.tender_value < p.support_amount_min OR m.tender_value > p.support_amount_max
               THEN 'outside_model_support'
           ELSE 'insufficient_inputs'
       END AS score_unavailable_reason
FROM mart m CROSS JOIN product_params p;

CREATE TABLE tender_strata AS
WITH banded AS (
    SELECT c.tender_id, c.buyer_id, c.score_final,
           c.segment || ':' || COALESCE(b.label, 'unknown_amount') AS stratum
    FROM catalog c
    LEFT JOIN amount_bands b ON c.currency = 'UAH' AND c.tender_value >= COALESCE(b.lower_bound, c.tender_value)
         AND (b.upper_bound IS NULL OR c.tender_value < b.upper_bound)
    WHERE c.score_final IS NOT NULL
), percentiled AS (
    SELECT tender_id, buyer_id, stratum, score_final,
           COUNT(*) OVER (PARTITION BY stratum) AS stratum_n,
           COUNT(*) OVER (PARTITION BY stratum ORDER BY score_final DESC) AS tail_count,
           percent_rank() OVER (PARTITION BY stratum ORDER BY score_final ASC) AS stratum_percentile
    FROM banded
), ranked AS (
    -- Ранг замовника в типовому порядку видачі (процентиль, бал, id), щоб ліміт на замовника збігався зі сторінкою
    SELECT *, ROW_NUMBER() OVER (
               PARTITION BY buyer_id ORDER BY stratum_percentile DESC, score_final DESC, tender_id DESC
           ) AS buyer_rank
    FROM percentiled
)
SELECT r.tender_id, r.stratum, r.stratum_n, r.tail_count, r.tail_count::DOUBLE / r.stratum_n AS tail_share,
       r.stratum_percentile, r.tail_count * 100 <= r.stratum_n AS top_1pct,
       CASE WHEN r.tail_count * 10000 <= p.band_a_edge_bp * r.stratum_n THEN 'A'
            WHEN r.tail_count * 10000 <= p.band_b_edge_bp * r.stratum_n THEN 'B'
            ELSE 'C' END AS priority_band,
       CASE WHEN r.buyer_id IS NOT NULL THEN r.buyer_rank END AS buyer_rank
FROM ranked r CROSS JOIN product_params p;

CREATE VIEW fact_tender AS
SELECT c.*, s.tail_count, s.tail_share, s.top_1pct, s.stratum, s.stratum_n, s.stratum_percentile, s.priority_band,
       s.buyer_rank, e.attribution_known AS supplier_attribution_known
FROM catalog c LEFT JOIN tender_strata s USING (tender_id) JOIN events e ON e.id = c.tender_id;

CREATE VIEW product_cpv AS
SELECT DISTINCT c.cpv5, d.name_uk, d.name_uk IS NOT NULL AS known
FROM catalog c LEFT JOIN dimension_cpv d USING (cpv5) WHERE c.cpv5 IS NOT NULL;

CREATE VIEW product_region AS
SELECT DISTINCT c.region, d.name_uk, d.name_uk IS NOT NULL AS known
FROM catalog c LEFT JOIN dimension_region d USING (region) WHERE c.region IS NOT NULL;

CREATE VIEW buyer_summary AS
SELECT a.*, CASE WHEN a.n_scored >= p.buyer_min_scored
                 THEN (a.n_top_1pct + p.buyer_smoothing_a) / (a.n_scored + p.buyer_smoothing_b) END AS priority_rate
FROM (
    SELECT buyer_id, MAX(buyer_name) AS buyer_name, COUNT(*) AS n_catalog,
           COUNT(score_final) AS n_scored, COUNT(*) FILTER (WHERE top_1pct) AS n_top_1pct,
           COUNT(*) FILTER (WHERE top_1pct)::DOUBLE / NULLIF(COUNT(score_final), 0) AS top_share,
           MAX(score_final) AS max_score, MIN(regime_date) AS first_date, MAX(regime_date) AS last_date,
           COUNT(*) FILTER (WHERE enriched) AS n_enriched
    FROM fact_tender WHERE buyer_id IS NOT NULL GROUP BY buyer_id
) a CROSS JOIN product_params p;

CREATE VIEW buyer_activity_monthly AS
SELECT buyer_id, date_trunc('month', regime_date)::DATE AS month,
       COALESCE(currency, 'unknown') AS currency, COALESCE(disclosure, 'unknown') AS disclosure,
       COUNT(*) AS n_catalog, COUNT(score_final) AS n_scored,
       COUNT(*) FILTER (WHERE top_1pct) AS n_top_1pct,
       COUNT(tender_value) FILTER (WHERE currency IS NOT NULL) AS n_amount,
       SUM(tender_value) FILTER (WHERE currency IS NOT NULL)::DECIMAL(18,2) AS total_value,
       SUM(tender_value) FILTER (WHERE top_1pct AND currency IS NOT NULL)::DECIMAL(18,2) AS top_value,
       COALESCE(disclosure = 'mandatory', false) AS comparable
FROM fact_tender WHERE buyer_id IS NOT NULL GROUP BY ALL;

CREATE VIEW tender_suppliers AS
WITH expanded AS (
    SELECT id AS tender_id, currency, award_value_kop, attribution_known, supplier_id AS primary_supplier,
           UNNEST(CASE WHEN len(suppliers) > 0 THEN suppliers ELSE [supplier_id] END) AS supplier_id
    FROM events
)
SELECT tender_id, supplier_id, attribution_known,
       CASE WHEN attribution_known AND supplier_id = primary_supplier AND currency IS NOT NULL
            THEN (award_value_kop * 0.01::DECIMAL(3,2))::DECIMAL(18,2) END AS award_value
FROM expanded WHERE supplier_known(supplier_id);

CREATE VIEW buyer_supplier_summary AS
SELECT e.buyer_id, s.supplier_id, COALESCE(e.currency, 'unknown') AS currency,
       COUNT(*) AS n_tenders, COUNT(s.award_value) AS n_attributed, SUM(s.award_value)::DECIMAL(18,2) AS award_value,
       MIN(e.regime_date) AS first_date, MAX(e.regime_date) AS last_date
FROM tender_suppliers s JOIN events e ON e.id = s.tender_id
WHERE e.buyer_id IS NOT NULL GROUP BY e.buyer_id, s.supplier_id, e.currency;

CREATE VIEW buyer_supplier_amounts AS
WITH examples AS (
    SELECT buyer_id, COALESCE(currency, 'unknown') AS currency, id,
           ROW_NUMBER() OVER (PARTITION BY buyer_id, currency ORDER BY id) AS rank
    FROM events WHERE buyer_id IS NOT NULL AND NOT attribution_known
), sample AS (
    SELECT buyer_id, currency, to_json(LIST(id ORDER BY id))::VARCHAR AS ids
    FROM examples WHERE rank <= 5 GROUP BY buyer_id, currency
), amounts AS (
SELECT buyer_id, COALESCE(currency, 'unknown') AS currency, COUNT(*) AS n_procedures,
       COUNT(award_value_kop) FILTER (WHERE currency IS NOT NULL) AS n_amount,
       (SUM(award_value_kop) FILTER (WHERE currency IS NOT NULL) * 0.01::DECIMAL(3,2))::DECIMAL(18,2) AS procedure_amount,
       CASE WHEN COUNT(award_value_kop) > 0 AND currency IS NOT NULL THEN
           (SUM(CASE WHEN attribution_known THEN COALESCE(award_value_kop, 0) ELSE 0 END)
               * 0.01::DECIMAL(3,2))::DECIMAL(18,2) END AS attributed_amount,
       CASE WHEN COUNT(award_value_kop) > 0 AND currency IS NOT NULL THEN
           (SUM(CASE WHEN NOT attribution_known THEN COALESCE(award_value_kop, 0) ELSE 0 END)
               * 0.01::DECIMAL(3,2))::DECIMAL(18,2) END AS unattributed_amount,
       COUNT(*) FILTER (WHERE NOT attribution_known) AS unattributed_n_procedures
FROM events WHERE buyer_id IS NOT NULL GROUP BY buyer_id, currency
)
SELECT a.*, COALESCE(s.ids, '[]') AS unattributed_tender_ids
FROM amounts a LEFT JOIN sample s USING (buyer_id, currency);

CREATE TABLE concentration_points AS
SELECT b.buyer_id, m.month::DATE AS as_of, (m.month::DATE - 365) AS window_start
FROM buyer_summary b CROSS JOIN generate_series(
    (SELECT date_trunc('month', MIN(regime_date)) FROM catalog),
    (SELECT date_trunc('month', MAX(regime_date)) + INTERVAL 1 MONTH FROM catalog), INTERVAL 1 MONTH
) m(month);

CREATE VIEW concentration_events AS
SELECT p.buyer_id, p.as_of, s.supplier_id, s.award_value_kop, s.contract_date_signed,
       s.currency = 'UAH' AND s.award_value_kop >= 0 AND s.supplier_known AS eligible
FROM concentration_points p JOIN events s ON s.buyer_id = p.buyer_id
 AND s.regime_date >= p.window_start AND s.regime_date < p.as_of;

CREATE MACRO concentration_month(as_of_date) AS TABLE
WITH month_events AS MATERIALIZED (
    SELECT * FROM concentration_events WHERE as_of = as_of_date
), counts AS (
    SELECT buyer_id, as_of, COUNT(*) AS n_candidates,
           COUNT(*) FILTER (WHERE eligible) AS n_observed,
           COUNT(contract_date_signed) FILTER (WHERE eligible) AS award_dates_observed
    FROM month_events GROUP BY buyer_id, as_of
), portfolios AS (
    SELECT buyer_id, as_of, supplier_id, SUM(award_value_kop)::BIGINT AS value_kop
    FROM month_events WHERE eligible GROUP BY buyer_id, as_of, supplier_id
), metrics AS (
    SELECT buyer_id, as_of, portfolio_hhi(LIST(value_kop ORDER BY supplier_id)) AS hhi,
           MAX(value_kop)::DOUBLE / NULLIF(SUM(value_kop), 0) AS top_supplier_share,
           (SUM(value_kop) * 0.01::DECIMAL(3,2))::DECIMAL(18,2) AS award_value
    FROM portfolios GROUP BY buyer_id, as_of
), points AS (
    SELECT *, window_start < DATE '2022-01-01' AS left_censored,
           deferred_window(window_start, as_of) AS deferred_censored
    FROM concentration_points WHERE as_of = as_of_date
)
SELECT p.buyer_id, p.as_of, p.window_start,
       CASE WHEN NOT (p.left_censored OR p.deferred_censored) THEN m.hhi END AS hhi,
       CASE WHEN NOT (p.left_censored OR p.deferred_censored) THEN m.top_supplier_share END AS top_supplier_share,
       COALESCE(c.n_candidates, 0)::BIGINT AS n_candidates,
       COALESCE(c.n_observed, 0)::BIGINT AS n_observed,
       c.n_observed::DOUBLE / NULLIF(c.n_candidates, 0) AS coverage,
       p.left_censored, p.deferred_censored, COALESCE(c.award_dates_observed, 0)::BIGINT AS award_dates_observed,
       m.award_value
FROM points p LEFT JOIN counts c USING (buyer_id, as_of) LEFT JOIN metrics m USING (buyer_id, as_of);

CREATE TABLE buyer_concentration_monthly AS SELECT * FROM concentration_month(NULL::DATE);

CREATE TABLE series_windows AS
SELECT buyer_id, supplier_id, cpv5, currency, regime_date AS as_of,
       MIN(regime_date) OVER w AS start_date, COUNT(*) OVER w AS n_members,
       SUM(tender_value_kop) OVER w AS sum_kop, MAX(tender_value_kop) OVER w AS max_kop,
       CASE WHEN COUNT(DISTINCT category) OVER w = 1 AND COUNT(category) OVER w = COUNT(*) OVER w
            THEN MIN(category) OVER w END AS category,
       BOOL_AND(attribution_known) OVER w AS attribution_known
FROM events
WHERE buyer_id IS NOT NULL AND supplier_known AND cpv5 IS NOT NULL
  AND regime_date IS NOT NULL AND tender_value_kop IS NOT NULL
WINDOW w AS (PARTITION BY buyer_id, supplier_id, cpv5, currency ORDER BY regime_date
             RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND CURRENT ROW);

CREATE TABLE series_distinct AS
SELECT DISTINCT sha256(to_json([buyer_id, supplier_id, cpv5, currency, as_of::VARCHAR])) AS series_id, *,
       series_evidence(buyer_id, supplier_id, cpv5, currency, as_of, start_date,
                       n_members, sum_kop::BIGINT, max_kop::BIGINT, category) AS evidence
FROM series_windows WHERE n_members >= 2;

CREATE VIEW tender_series AS
SELECT series_id, buyer_id, supplier_id, cpv5, COALESCE(currency, 'unknown') AS currency, as_of, start_date,
       n_members, CASE WHEN currency IS NOT NULL THEN (sum_kop * 0.01::DECIMAL(3,2))::DECIMAL(18,2) END AS total_value,
       CASE WHEN currency IS NOT NULL THEN (max_kop * 0.01::DECIMAL(3,2))::DECIMAL(18,2) END AS max_value,
       CASE WHEN currency = 'UAH' THEN
           (json_extract(evidence, '$.threshold_kop')::BIGINT * 0.01::DECIMAL(3,2))::DECIMAL(18,2) END AS threshold_value,
       CASE WHEN attribution_known THEN json_extract(evidence, '$.crosses_threshold')::BOOLEAN END AS crosses_threshold,
       json_extract(evidence, '$.exclusions')::VARCHAR AS exclusions, attribution_known
FROM series_distinct;

CREATE VIEW series_members AS
SELECT w.series_id, s.id AS tender_id
FROM series_distinct w JOIN events s
 ON s.buyer_id = w.buyer_id AND s.supplier_id = w.supplier_id AND s.cpv5 = w.cpv5
 AND s.currency IS NOT DISTINCT FROM w.currency
 AND s.regime_date BETWEEN w.as_of - 30 AND w.as_of
WHERE s.tender_value_kop IS NOT NULL;

CREATE VIEW tender_monitorings AS
SELECT m.monitoring_id, m.tender_id, m.status, m.violation_occurred,
       to_json(m.violation_types)::VARCHAR AS violation_types, m.conclusion_published_at,
       m.api_date_modified, m.api_observed_at,
       m.conclusion_published_at < (t.regime_date::TIMESTAMP AT TIME ZONE 'Europe/Kyiv')
           AS available_before_tender,
       m.exclusion_reason
FROM monitorings m JOIN catalog t ON t.tender_id = m.tender_id;

CREATE VIEW macro_summary AS
WITH dimensions AS (
    SELECT *, UNNEST(['overview', 'monthly', 'cpv', 'disclosure']) AS dimension,
              UNNEST(['all', strftime(regime_date, '%Y-%m'), COALESCE(cpv2, 'unknown'),
                      COALESCE(disclosure, 'unknown')]) AS key
    FROM fact_tender
)
SELECT dimension, key, COALESCE(currency, 'unknown') AS currency,
       COALESCE(disclosure, 'unknown') AS disclosure, COUNT(*) AS n_catalog, COUNT(score_final) AS n_scored,
       COUNT(*) FILTER (WHERE top_1pct) AS n_top_1pct,
       COUNT(*) FILTER (WHERE enriched) AS n_enriched,
       COUNT(tender_value) FILTER (WHERE currency IS NOT NULL) AS n_amount,
       SUM(tender_value) FILTER (WHERE currency IS NOT NULL)::DECIMAL(18,2) AS total_value,
       MIN(regime_date) AS first_date, MAX(regime_date) AS last_date,
       COALESCE(disclosure = 'mandatory', false) AS comparable
FROM dimensions GROUP BY ALL;
