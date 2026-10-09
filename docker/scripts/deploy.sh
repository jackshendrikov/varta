#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
ENV_FILE="${ENV_FILE:-.env.prod}"
SKIP_MIGRATE=0
for arg in "$@"; do
  case "$arg" in
    --skip-migrate) SKIP_MIGRATE=1 ;;
    *) echo "невідомий аргумент: $arg" >&2; exit 2 ;;
  esac
done

[[ -f "$ENV_FILE" ]] || { echo "немає $ENV_FILE" >&2; exit 1; }

if [[ -n "$(git status --porcelain)" ]]; then
  echo "робоче дерево не чисте (включно з невідстежуваними файлами)" >&2
  exit 1
fi
TAG="$(git describe --exact-match --tags 2>/dev/null)" || { echo "HEAD не має git-тегу" >&2; exit 1; }
SHA="$(git rev-parse --short HEAD)"
export VARTA_TAG="$TAG"

COMPOSE=(docker compose --env-file "$ENV_FILE" -f compose.prod.yml)
PROFILES=()
SERVICES=(api web)
if grep -qE '^TUNNEL_TOKEN=.+' "$ENV_FILE"; then
  PROFILES=(--profile tunnel)
  SERVICES+=(cloudflared)
else
  echo "TUNNEL_TOKEN порожній: cloudflared не запускається, назовні сайт недоступний" >&2
fi
DB="$(grep -E '^POSTGRES_DB=' "$ENV_FILE" | head -n1 | cut -d= -f2- || true)"
DB="${DB:-varta}"

apply_roles() {
  "${COMPOSE[@]}" exec -T postgres psql -U postgres -v ON_ERROR_STOP=1 -q -f - < docker/postgres/roles.sql
}

echo "реліз $TAG ($SHA)"
"${COMPOSE[@]}" build api web
"${COMPOSE[@]}" up -d --wait postgres
apply_roles
if [[ "$SKIP_MIGRATE" -eq 0 ]]; then
  "${COMPOSE[@]}" --profile tools run --rm migrate
  apply_roles
fi
"${COMPOSE[@]}" exec -T postgres psql -U postgres -d "$DB" -v ON_ERROR_STOP=1 -At -f - < docker/postgres/verify_grants.sql
"${COMPOSE[@]}" "${PROFILES[@]}" up -d --wait "${SERVICES[@]}"
echo "$(date -u +%FT%TZ) $TAG $SHA" >> release.log
"${COMPOSE[@]}" "${PROFILES[@]}" ps
