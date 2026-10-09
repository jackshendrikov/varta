#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
ENV_FILE="${ENV_FILE:-.env.prod}"
DUMP="${1:?потрібен шлях до дампу}"
COMPOSE=(docker compose --env-file "$ENV_FILE" -f compose.prod.yml)
SCRATCH_DB="varta_restore_check"

PRIVATE_TABLES=(
  app_user user_preference auth_challenge auth_session auth_rate_limit
  saved_search review_case review_revision workspace_idempotency
)

DB="$(grep -E '^POSTGRES_DB=' "$ENV_FILE" | head -n1 | cut -d= -f2- || true)"
DB="${DB:-varta}"

psql_in() {
  "${COMPOSE[@]}" exec -T postgres psql -U postgres -v ON_ERROR_STOP=1 -At "$@"
}

cleanup() {
  psql_in -d postgres -c "DROP DATABASE IF EXISTS $SCRATCH_DB" > /dev/null
}
trap cleanup EXIT

cleanup
psql_in -d postgres -c "CREATE DATABASE $SCRATCH_DB" > /dev/null
"${COMPOSE[@]}" exec -T postgres pg_restore -U postgres -d "$SCRATCH_DB" --no-owner --exit-on-error < "$DUMP"

status=0
for table in "${PRIVATE_TABLES[@]}"; do
  live="$(psql_in -d "$DB" -c "SELECT count(*) FROM public.$table")"
  restored="$(psql_in -d "$SCRATCH_DB" -c "SELECT count(*) FROM public.$table")"
  if [[ "$live" == "$restored" ]]; then
    echo "ok   $table: $restored"
  else
    echo "diff $table: робоча $live, відновлена $restored"
    status=1
  fi
done
exit "$status"
