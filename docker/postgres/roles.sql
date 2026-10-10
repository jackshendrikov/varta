SET log_statement = 'none';
SET log_min_duration_statement = -1;
\getenv owner_password VARTA_OWNER_PASSWORD
\getenv api_password VARTA_API_PASSWORD
\getenv db_name POSTGRES_APP_DB

SELECT format('CREATE ROLE varta_owner LOGIN PASSWORD %L', :'owner_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'varta_owner') \gexec
SELECT format('CREATE ROLE varta_api LOGIN PASSWORD %L', :'api_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'varta_api') \gexec
-- Паролі синхронізуються з env при кожному запуску (ротація секретів)
SELECT format('ALTER ROLE varta_owner PASSWORD %L', :'owner_password') \gexec
SELECT format('ALTER ROLE varta_api PASSWORD %L', :'api_password') \gexec

SELECT format('CREATE DATABASE %I OWNER varta_owner', :'db_name')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'db_name') \gexec

SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', :'db_name') \gexec
SELECT format('GRANT CONNECT ON DATABASE %I TO varta_api', :'db_name') \gexec

\connect :db_name

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO varta_api;

-- Нові таблиці міграцій одразу читаються API; запис вимагає явного додавання в список нижче
ALTER DEFAULT PRIVILEGES FOR ROLE varta_owner IN SCHEMA public GRANT SELECT ON TABLES TO varta_api;
ALTER DEFAULT PRIVILEGES FOR ROLE varta_owner IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO varta_api;

GRANT SELECT ON ALL TABLES IN SCHEMA public TO varta_api;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO varta_api;

-- Лише таблиці auth/workspace, у які пише API; через pg_tables, щоб скрипт працював до міграцій
SELECT format('GRANT INSERT, UPDATE, DELETE ON %I TO varta_api', tablename)
FROM pg_tables
WHERE schemaname = 'public'
  AND tablename IN (
    'app_user', 'user_preference', 'auth_challenge', 'auth_session', 'auth_rate_limit',
    'saved_search', 'review_case', 'review_revision', 'workspace_idempotency'
  ) \gexec

-- SELECT ... FOR SHARE на активній публікації вимагає права UPDATE; CHECK (singleton) робить
-- будь-яке оновлення цього стовпця нейтральним, а dataset_id змінювати API не може
SELECT 'GRANT UPDATE (singleton) ON active_dataset TO varta_api'
WHERE to_regclass('public.active_dataset') IS NOT NULL \gexec
