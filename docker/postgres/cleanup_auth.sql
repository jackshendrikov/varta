DELETE FROM auth_challenge WHERE expires_at < now() - interval '1 day';
DELETE FROM auth_session WHERE expires_at < now() - interval '1 day';
DELETE FROM auth_rate_limit WHERE last_attempt < now() - interval '2 days';
