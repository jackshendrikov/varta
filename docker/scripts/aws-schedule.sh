#!/usr/bin/env bash
set -euo pipefail

REGION=eu-north-1
SCHEDULES=(varta-start varta-stop)

usage() {
  echo "usage: aws-schedule.sh on|off|status" >&2
  exit 2
}

[[ $# -eq 1 ]] || usage
case "$1" in
  on) TARGET_STATE=ENABLED ;;
  off) TARGET_STATE=DISABLED ;;
  status) TARGET_STATE="" ;;
  *) usage ;;
esac

field() {
  local value
  value="$(aws scheduler get-schedule --region "$REGION" --name "$1" --query "$2" --output "${3:-text}")"
  [[ "$value" == "None" || "$value" == "null" ]] && value=""
  printf '%s' "$value"
}

declare -A CURRENT
for name in "${SCHEDULES[@]}"; do
  CURRENT[$name]="$(field "$name" State)"
  [[ -n "${CURRENT[$name]}" ]] || { echo "розклад $name недоступний" >&2; exit 1; }
done

if [[ -z "$TARGET_STATE" ]]; then
  for name in "${SCHEDULES[@]}"; do
    echo "$name ${CURRENT[$name]}"
  done
  exit 0
fi

for name in "${SCHEDULES[@]}"; do
  if [[ "${CURRENT[$name]}" == "$TARGET_STATE" ]]; then
    echo "$name $TARGET_STATE (без змін)"
    continue
  fi
  args=(
    --region "$REGION" --name "$name" --state "$TARGET_STATE"
    --schedule-expression "$(field "$name" ScheduleExpression)"
    --flexible-time-window "$(field "$name" FlexibleTimeWindow json)"
    --target "$(field "$name" Target json)"
  )
  for option in ScheduleExpressionTimezone Description StartDate EndDate ActionAfterCompletion KmsKeyArn; do
    value="$(field "$name" "$option")"
    if [[ -n "$value" ]]; then
      flag="$(sed -E 's/([a-z])([A-Z])/\1-\2/g' <<< "$option" | tr '[:upper:]' '[:lower:]')"
      args+=("--$flag" "$value")
    fi
  done
  group="$(field "$name" GroupName)"
  [[ -z "$group" || "$group" == default ]] || args+=(--group-name "$group")
  aws scheduler update-schedule "${args[@]}"
  echo "$name $TARGET_STATE"
done
