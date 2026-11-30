#!/usr/bin/env bash
# Report model/UI health and the most recent run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env.local"
if [ -f "$ENV_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
fi

MODEL_HOST="${SCIFORGE_LLM_HOST:-127.0.0.1}"
MODEL_PORT="${SCIFORGE_LLM_PORT:-18120}"
UI_HOST="${HOST:-127.0.0.1}"
UI_PORT="${PORT:-18121}"
MODEL_API="http://${MODEL_HOST}:${MODEL_PORT}"
UI_URL="http://${UI_HOST}:${UI_PORT}"

log() { printf '[bukesiyi-sciforge] %s\n' "$*"; }

if curl -fsS --max-time 2 "$MODEL_API/v1/models" >/dev/null 2>&1; then
    log "model: healthy ($MODEL_API)"
else
    log "model: offline ($MODEL_API)"
fi

if curl -fsS --max-time 2 "$UI_URL/api/health" >/dev/null 2>&1; then
    log "ui:    healthy ($UI_URL)"
    log "health: $(curl -fsS --max-time 2 "$UI_URL/api/health" | head -c 1000)"
else
    log "ui:    offline ($UI_URL)"
fi

if [ -d "$SCRIPT_DIR/.runs" ]; then
    latest="$(find "$SCRIPT_DIR/.runs" -maxdepth 2 -name job.json -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)"
    if [ -n "${latest:-}" ]; then
        log "latest run: $latest"
    fi
fi