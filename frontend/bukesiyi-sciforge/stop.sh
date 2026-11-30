#!/usr/bin/env bash
# Stop 不可思议sciforge and (optionally) the managed NPU model server.
#
#   bash frontend/bukesiyi-sciforge/stop.sh            # stop UI + managed model
#   bash frontend/bukesiyi-sciforge/stop.sh --ui-only
#   bash frontend/bukesiyi-sciforge/stop.sh --model-only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$SCRIPT_DIR/.run"
UI_PID="$RUN_DIR/ui.pid"
MODEL_PID="$RUN_DIR/model.pid"
IDEA_PID="$RUN_DIR/model_idea.pid"

log() { printf '[bukesiyi-sciforge] %s\n' "$*"; }

stop_pid() {
    local label="$1" file="$2" pid
    [ -f "$file" ] || { log "$label: no pid file"; return 0; }
    pid="$(cat "$file" 2>/dev/null || true)"
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
        log "$label: not running"
        rm -f "$file"
        return 0
    fi
    log "$label: stopping pid $pid"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    kill -9 "$pid" 2>/dev/null || true
    rm -f "$file"
}

stop_orphan_ui() {
    # Safety net: if the pid file was lost, only kill a node server whose
    # working directory is this project.
    local pid cwd
    for pid in $(pgrep -f "node server/index.mjs" 2>/dev/null || true); do
        cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)"
        if [ "$cwd" = "$SCRIPT_DIR" ]; then
            log "ui: stopping orphan pid $pid"
            kill "$pid" 2>/dev/null || true
            for _ in $(seq 1 10); do
                kill -0 "$pid" 2>/dev/null || break
                sleep 1
            done
            kill -9 "$pid" 2>/dev/null || true
        fi
    done
}

MODE="${1:-all}"
case "$MODE" in
    --ui-only)
        stop_pid "ui" "$UI_PID"
        stop_orphan_ui
        ;;
    --model-only)
        stop_pid "model" "$MODEL_PID"
        stop_pid "idea" "$IDEA_PID"
        ;;
    all|"")
        stop_pid "ui" "$UI_PID"
        stop_orphan_ui
        stop_pid "model" "$MODEL_PID"
        stop_pid "idea" "$IDEA_PID"
        ;;
    *)
        printf 'unknown option: %s\n' "$MODE" >&2
        exit 2
        ;;
esac