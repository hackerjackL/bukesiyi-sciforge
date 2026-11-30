#!/usr/bin/env bash
# ==========================================================================
# 不可思议sciforge launcher — local Ascend NPU model + deterministic idea-stage UI.
#
#   bash frontend/bukesiyi-sciforge/start.sh [start|ui|model|build|status]
#
#   start (default): ensure the NPU model server on :18120, install/build if
#                    needed, then launch the UI on :18121 in the background.
#   ui:              start only the UI; Qwen proposals need :18120 to be healthy.
#   model:           start only server.py.
#   build:           force npm install (if needed) + vite build.
#
# The script never edits server.py, training code, or model weights.
# ==========================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ENV_FILE="$SCRIPT_DIR/.env.local"

if [ -f "$ENV_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
fi

MODEL_HOST="${SCIFORGE_LLM_HOST:-127.0.0.1}"
MODEL_PORT="${SCIFORGE_LLM_PORT:-18120}"
MODEL_PATH="${QWEN_MODEL_PATH:-$ROOT/models/Qwen3.5-0.8B}"
MODEL_API="http://${MODEL_HOST}:${MODEL_PORT}"
UI_HOST="${HOST:-127.0.0.1}"
UI_PORT="${PORT:-18121}"
UI_URL="http://${UI_HOST}:${UI_PORT}"
START_TIMEOUT="${QWEN_START_TIMEOUT:-600}"
RUN_DIR="$SCRIPT_DIR/.run"
MODEL_LOG="${QWEN_SERVER_LOG:-$RUN_DIR/model.log}"
MODEL_PID="$RUN_DIR/model.pid"
IDEA_MODEL_PORT="${SCIFORGE_IDEA_PORT:-18130}"
IDEA_MODEL_PATH="${QWEN_IDEA_MODEL_PATH:-$ROOT/save_path_app_idea/hf_export}"
IDEA_API="http://${MODEL_HOST}:${IDEA_MODEL_PORT}"
IDEA_LOG="$RUN_DIR/model_idea.log"
IDEA_PID="$RUN_DIR/model_idea.pid"
UI_LOG="$RUN_DIR/ui.log"
UI_PID="$RUN_DIR/ui.pid"

mkdir -p "$RUN_DIR"

log()  { printf '[bukesiyi-sciforge] %s\n' "$*"; }
warn() { printf '[bukesiyi-sciforge] WARN: %s\n' "$*" >&2; }
fail() { printf '[bukesiyi-sciforge] ERROR: %s\n' "$*" >&2; }

server_healthy() {
    curl -fsS --max-time 2 "$MODEL_API/v1/models" >/dev/null 2>&1
}

idea_server_healthy() {
    curl -fsS --max-time 2 "$IDEA_API/v1/models" >/dev/null 2>&1
}

ui_healthy() {
    curl -fsS --max-time 2 "$UI_URL/api/health" >/dev/null 2>&1
}

pid_alive() {
    local file="$1" pid
    [ -f "$file" ] || return 1
    pid="$(cat "$file" 2>/dev/null || true)"
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

wait_for_server() {
    local waited=0
    while [ "$waited" -lt "$START_TIMEOUT" ]; do
        if server_healthy; then
            return 0
        fi
        if [ -f "$MODEL_PID" ] && ! pid_alive "$MODEL_PID"; then
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
        if [ $((waited % 60)) -eq 0 ]; then
            log "waiting for NPU model server... ${waited}s/${START_TIMEOUT}s"
        fi
    done
    return 1
}

wait_for_idea_server() {
    local waited=0
    while [ "$waited" -lt "$START_TIMEOUT" ]; do
        if idea_server_healthy; then
            return 0
        fi
        if [ -f "$IDEA_PID" ] && ! pid_alive "$IDEA_PID"; then
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
        if [ $((waited % 60)) -eq 0 ]; then
            log "waiting for app-idea model server... ${waited}s/${START_TIMEOUT}s"
        fi
    done
    return 1
}

start_idea_model() {
    if idea_server_healthy; then
        log "app-idea model server already healthy at $IDEA_API"
        return 0
    fi
    if pid_alive "$IDEA_PID"; then
        log "app-idea model process exists; waiting for $IDEA_API"
        wait_for_idea_server && return 0
        warn "existing app-idea process did not become healthy; see $IDEA_LOG"
        return 1
    fi
    if [ ! -f "$IDEA_MODEL_PATH/config.json" ]; then
        warn "app-idea export not found: $IDEA_MODEL_PATH"
        warn "train it (scenario/agentic/finetune_app_idea.yaml) or fetch the release asset"
        return 1
    fi
    log "starting app-idea model server on $IDEA_API (this can take ~30-90s)"
    export ASCEND_GLOBAL_LOG_LEVEL="${ASCEND_GLOBAL_LOG_LEVEL:-3}"
    export ASCEND_SLOG_PRINT_TO_STDOUT="${ASCEND_SLOG_PRINT_TO_STDOUT:-0}"
    export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
    export PYTHONUNBUFFERED=1
    nohup python3 "$ROOT/server.py" \
        --model-path "$IDEA_MODEL_PATH" \
        --host "$MODEL_HOST" \
        --port "$IDEA_MODEL_PORT" \
        --device "${QWEN_IDEA_DEVICE:-npu:1}" \
        >"$IDEA_LOG" 2>&1 &
    echo "$!" >"$IDEA_PID"
    if wait_for_idea_server; then
        log "app-idea model server ready: $IDEA_API"
        return 0
    fi
    warn "app-idea model server did not become healthy; see $IDEA_LOG"
    tail -n 20 "$IDEA_LOG" >&2 || true
    return 1
}

start_model() {
    if server_healthy; then
        log "NPU model server already healthy at $MODEL_API"
        start_idea_model
        return $?
    fi
    if pid_alive "$MODEL_PID"; then
        log "NPU model process exists; waiting for $MODEL_API"
        if wait_for_server; then
            start_idea_model
            return $?
        fi
        warn "existing model process did not become healthy; see $MODEL_LOG"
        return 1
    fi
    if [ ! -f "$MODEL_PATH/config.json" ]; then
        warn "model export not found: $MODEL_PATH"
        warn "set QWEN_MODEL_PATH to a directory containing config.json"
        return 1
    fi

    log "starting NPU model server on $MODEL_API (this can take ~30-90s)"
    export ASCEND_GLOBAL_LOG_LEVEL="${ASCEND_GLOBAL_LOG_LEVEL:-3}"
    export ASCEND_SLOG_PRINT_TO_STDOUT="${ASCEND_SLOG_PRINT_TO_STDOUT:-0}"
    export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
    export PYTHONUNBUFFERED=1
    nohup python3 "$ROOT/server.py" \
        --model-path "$MODEL_PATH" \
        --host "$MODEL_HOST" \
        --port "$MODEL_PORT" \
        --device "${QWEN_DEVICE:-npu:0}" \
        >"$MODEL_LOG" 2>&1 &
    echo "$!" >"$MODEL_PID"

    if wait_for_server; then
        log "NPU model server ready: $MODEL_API (model qwen3.5-0.8b)"
        start_idea_model
        return $?
    fi
    warn "NPU model server did not become healthy; UI will start but proposal generation will fail"
    warn "last log lines ($MODEL_LOG):"
    tail -n 20 "$MODEL_LOG" >&2 || true
    return 1
}

ensure_deps() {
    if ! command -v npm >/dev/null 2>&1; then
        fail "npm is not on PATH; install Node.js >=22.12"
        exit 1
    fi
    if [ ! -d "$SCRIPT_DIR/node_modules" ]; then
        log "installing npm dependencies"
        (cd "$SCRIPT_DIR" && npm install --no-audit --no-fund)
    fi
}

build_ui() {
    ensure_deps
    log "building UI"
    (cd "$SCRIPT_DIR" && npm run build)
}

start_ui() {
    if ui_healthy; then
        log "UI already running: $UI_URL"
        return 0
    fi
    if pid_alive "$UI_PID"; then
        log "UI process exists; waiting for $UI_URL"
        local waited=0
        while [ "$waited" -lt 30 ]; do
            ui_healthy && { log "UI ready: $UI_URL"; return 0; }
            sleep 1
            waited=$((waited + 1))
        done
        warn "existing UI process did not become healthy; see $UI_LOG"
        return 1
    fi
    if [ ! -f "$SCRIPT_DIR/dist/index.html" ]; then
        build_ui
    fi

    log "starting UI on $UI_URL"
    (
        cd "$SCRIPT_DIR"
        PORT="$UI_PORT" HOST="$UI_HOST" \
        SCIFORGE_LLM_BASE_URL="${SCIFORGE_LLM_BASE_URL:-$MODEL_API/v1}" \
        SCIFORGE_LLM_MODEL="${SCIFORGE_LLM_MODEL:-qwen3.5-0.8b}" \
        SCIFORGE_IDEA_BASE_URL="${SCIFORGE_IDEA_BASE_URL:-$IDEA_API/v1}" \
        SCIFORGE_REWRITE_BASE_URL="${SCIFORGE_REWRITE_BASE_URL:-$MODEL_API/v1}" \
        SCIFORGE_TRANSLATE_BASE_URL="${SCIFORGE_TRANSLATE_BASE_URL:-$MODEL_API/v1}" \
        SCIFORGE_VERIFIER_DEVICE="${SCIFORGE_VERIFIER_DEVICE:-npu:1}" \
        nohup node server/index.mjs >"$UI_LOG" 2>&1 &
        echo $! >"$UI_PID"
    )

    local waited=0
    while [ "$waited" -lt 30 ]; do
        if ui_healthy; then
            log "UI ready: $UI_URL"
            if server_healthy && idea_server_healthy; then
                log "mode: base Qwen (rewrite/anchor/translation) + app-idea SFT (proposals)"
            else
                log "mode: model offline — proposal runs will fail until :18120 and :18130 are healthy"
            fi
            log "open: $UI_URL"
            return 0
        fi
        sleep 1
        waited=$((waited + 1))
    done
    fail "UI failed to start; last log lines ($UI_LOG):"
    tail -n 30 "$UI_LOG" >&2 || true
    return 1
}

show_status() {
    if server_healthy; then
        log "base model:  healthy ($MODEL_API)"
    else
        log "base model:  not healthy ($MODEL_API)"
    fi
    if idea_server_healthy; then
        log "idea model:  healthy ($IDEA_API)"
    else
        log "idea model:  not healthy ($IDEA_API)"
    fi
    if ui_healthy; then
        log "ui:    healthy ($UI_URL)"
    else
        log "ui:    not healthy ($UI_URL)"
    fi
    pid_alive "$MODEL_PID" && log "base pid:  $(cat "$MODEL_PID")"
    pid_alive "$IDEA_PID" && log "idea pid:  $(cat "$IDEA_PID")"
    pid_alive "$UI_PID" && log "ui pid:    $(cat "$UI_PID")"
    log "logs: $MODEL_LOG | $IDEA_LOG | $UI_LOG"
}

case "${1:-start}" in
    start)
        start_model || true
        ensure_deps
        [ -f "$SCRIPT_DIR/dist/index.html" ] || build_ui
        start_ui
        ;;
    ui)
        ensure_deps
        [ -f "$SCRIPT_DIR/dist/index.html" ] || build_ui
        start_ui
        ;;
    model)
        start_model
        ;;
    build)
        build_ui
        ;;
    status)
        show_status
        ;;
    *)
        fail "unknown command: $1"
        fail "use: start|ui|model|build|status"
        exit 2
        ;;
esac