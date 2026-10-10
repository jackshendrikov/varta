#!/usr/bin/env bash
set -euo pipefail
umask 077

cd "$(dirname "$0")/../.."
ENV_FILE="${ENV_FILE:-.env.prod}"
BACKUP_DIR="${BACKUP_DIR:-/srv/backups}"
COMPOSE=(docker compose --env-file "$ENV_FILE" -f compose.prod.yml)

PRIVATE_TABLES=(
  app_user user_preference auth_challenge auth_session auth_rate_limit
  saved_search review_case review_revision workspace_idempotency
)

env_value() {
  grep -E "^$1=" "$ENV_FILE" | head -n1 | cut -d= -f2- || true
}

DB="$(env_value POSTGRES_DB)"
DB="${DB:-varta}"
BUCKET="$(env_value BACKUP_BUCKET)"
KEEP_DAYS="$(env_value BACKUP_KEEP_LOCAL_DAYS)"
KEEP_DAYS="${KEEP_DAYS:-14}"

if [[ -n "$BUCKET" && "$BUCKET" != s3://* ]]; then
  echo "BACKUP_BUCKET має мати вигляд s3://bucket/prefix" >&2
  exit 2
fi

mkdir -p "$BACKUP_DIR"
OUT="$BACKUP_DIR/private-$(date -u +%Y%m%dT%H%M%SZ).dump"

TABLE_ARGS=()
for table in "${PRIVATE_TABLES[@]}"; do
  TABLE_ARGS+=(-t "public.$table")
done

"${COMPOSE[@]}" exec -T postgres pg_dump -U postgres -d "$DB" -Fc --no-owner --no-privileges "${TABLE_ARGS[@]}" \
  > "$OUT.partial"
mv "$OUT.partial" "$OUT"
sha256sum "$OUT" > "$OUT.sha256"

if [[ -n "$BUCKET" ]]; then
  for file in "$OUT" "$OUT.sha256"; do
    aws s3 cp --only-show-errors --region "${AWS_REGION:-eu-north-1}" "$file" "${BUCKET%/}/"
  done
fi

find "$BACKUP_DIR" -maxdepth 1 -name 'private-*' -mtime "+$KEEP_DAYS" -delete
echo "backup: $OUT ($(stat -c %s "$OUT") bytes)"
