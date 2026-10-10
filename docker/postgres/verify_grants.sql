DO $$
DECLARE
  writable text[] := ARRAY['app_user', 'user_preference', 'auth_challenge', 'auth_session', 'auth_rate_limit',
                           'saved_search', 'review_case', 'review_revision', 'workspace_idempotency'];
  rec record;
BEGIN
  FOR rec IN SELECT c.relname, c.relkind FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
             WHERE n.nspname = 'public' AND c.relkind IN ('r', 'v') LOOP
    IF NOT has_table_privilege('varta_api', format('public.%I', rec.relname), 'SELECT') THEN
      RAISE EXCEPTION 'varta_api не читає %', rec.relname;
    END IF;
    IF rec.relname = ANY (writable) THEN
      IF NOT has_table_privilege('varta_api', format('public.%I', rec.relname), 'INSERT, UPDATE, DELETE') THEN
        RAISE EXCEPTION 'varta_api не пише в %', rec.relname;
      END IF;
    ELSIF has_table_privilege('varta_api', format('public.%I', rec.relname), 'INSERT, UPDATE, DELETE, TRUNCATE') THEN
      RAISE EXCEPTION 'varta_api може змінювати %', rec.relname;
    END IF;
  END LOOP;
  IF has_schema_privilege('varta_api', 'public', 'CREATE') THEN
    RAISE EXCEPTION 'varta_api може створювати об''єкти в public';
  END IF;
  IF NOT has_database_privilege('varta_api', current_database(), 'CONNECT') THEN
    RAISE EXCEPTION 'varta_api не підключається до бази';
  END IF;
END $$;
-- Функціональна перевірка від імені ролі API: блокування рядків, які API бере в транзакціях
BEGIN;
SET LOCAL ROLE varta_api;
SELECT dataset_id FROM active_dataset FOR SHARE;
SELECT 1 FROM auth_rate_limit LIMIT 1 FOR UPDATE;
SELECT 1 FROM auth_challenge LIMIT 1 FOR UPDATE;
SELECT 1 FROM review_case LIMIT 1 FOR UPDATE;
ROLLBACK;

DO $$
BEGIN
  IF has_column_privilege('varta_api', 'public.active_dataset', 'dataset_id', 'UPDATE') THEN
    RAISE EXCEPTION 'varta_api може змінити активний набір даних';
  END IF;
END $$;
SELECT 'grants ok' AS result;
