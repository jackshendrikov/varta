#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
if [[ -z "${VARTA_TAG:-}" ]]; then
  VARTA_TAG="$(git describe --exact-match --tags 2>/dev/null || echo local)"
fi
export VARTA_TAG
exec docker compose --env-file "${ENV_FILE:-.env.prod}" -f compose.prod.yml "$@"
