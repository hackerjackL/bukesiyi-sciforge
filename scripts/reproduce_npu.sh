#!/usr/bin/env bash
# Full NPU reproduction.  Each stage is independent; results go to reports/repro/.
#   bash scripts/reproduce_npu.sh {operators|precision|eval|coco|long|mtp|all}
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
STAGE="${1:-all}"
BASE_PORT=${BASE_PORT:-18000}
MODEL_PORT=${MODEL_PORT:-18001}
LONG_PORT=${LONG_PORT:-18002}
PIDS=()

log() { printf '[npu] %s\n' "$*"; }
cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

need() { # command message
  command -v "$1" >/dev/null 2>&1 || { log "ERROR: $1 missing ($2)"; exit 1; }
}

start_server() { # port device model batch maxlen extra...
  local port=$1 dev=$2 model=$3 batch=$4 maxlen=$5; shift 5
  python3 -I server.py --port "$port" --device "$dev" --max-batch-size "$batch" \
    --max-model-len "$maxlen" ${model:+--model-path "$model"} "$@" \
    > "logs/repro_${port}.log" 2>&1 &
  PIDS+=($!)
  for _ in $(seq 1 120); do
    curl -fsS --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 && {
      log "server :${port} ready"; return 0; }
    sleep 3
  done
  log "ERROR: server :${port} failed; logs/repro_${port}.log"; return 1
}

run_operators() {
  need python3 "operators"
  log "strict operator tests"
  python3 -m pytest -q tests/test_npu_operators.py
  python3 -I tests/triton/gdn_eager_vs_triton.py
  python3 -I tests/triton/gdn_bench.py --repeats 5
  python3 -I tests/triton/fused_recurrent_bench.py --repeats 5
  python3 -I tests/triton/fused_operator_tuning.py
  bash scripts/run_gdn_sweep.sh >/dev/null
  log "operator artifacts updated"
}

run_precision() {
  need torchrun "precision (2 chips)"
  log "100-iter official run"
  torchrun --nproc_per_node 2 --master_port 6011 \
    mindspeed_mm/fsdp/train/trainer.py \
    examples/qwen3_5/qwen3_5_0.8B_precision_100iter.yaml \
    2>&1 | tee reports/final/precision_100iter_final.log
  log "see reports/final/precision_100iter_final.log"
}

run_eval() {
  mkdir -p reports/repro
  [ -f save_path_app_idea/hf_export/config.json ] || {
    log "SFT export missing; run scripts/fetch_assets.sh or train"; exit 1; }
  start_server "$MODEL_PORT" npu:0 "$ROOT/save_path_app_idea/hf_export" 8 32768
  start_server "$BASE_PORT" npu:1 "" 8 32768
  local SFT=http://127.0.0.1:${MODEL_PORT}/v1 base=http://127.0.0.1:${BASE_PORT}/v1
  for spec in \
    "scitldr data/eval/scitldr_test618.json 618" \
    "qasper data/eval/qasper_val661.json 661" \
    "proposals data/eval/proposals_190.json 190" \
    "openreview data/eval/openreview_95.json 95"; do
    set -- $spec; ds=$1; slice=$2; lim=$3
    for tag in SFT base; do
      api=$SFT; [ "$tag" = base ] && api=$base
      python3 -I evaluation/final/eval_public.py --dataset "$ds" --slice "$slice" \
        --limit "$lim" --workers 8 --api-base "$api" --tag "${tag}full" \
        --output "reports/repro/${ds}_${tag}full.json"
    done
  done
  python3 -I evaluation/final/eval_agentic.py --limit 25 --group-workers 8 \
    --api-base "$SFT" --tag sft --output reports/repro/agentic_SFT.json
  python3 -I evaluation/final/eval_agentic.py --limit 25 --group-workers 8 \
    --api-base "$base" --tag base --output reports/repro/agentic_base.json
  cleanup
}

run_coco() {
  [ -f save_path_coco_caption/hf_export/config.json ] || {
    log "COCO caption export missing; run WITH_CAPTION=1 bash scripts/fetch_assets.sh"; exit 1; }
  mkdir -p reports/repro
  python3 -I evaluation/final/eval_coco_official.py \
    --model-path "$ROOT/models/Qwen3.5-0.8B" --tag base \
    --output reports/repro/coco_official_base.json
  python3 -I evaluation/final/eval_coco_official.py \
    --model-path "$ROOT/save_path_coco_caption/hf_export" --tag caption \
    --output reports/repro/coco_official_caption.json
}

run_long() {
  start_server "$LONG_PORT" npu:0 "" 1 262144
  python3 -I evaluation/final/bench_long_context.py --api-base "http://127.0.0.1:${LONG_PORT}/v1" \
    --tokens 32768 65536 98304 131072 262144 --output reports/repro/long_context.json
  python3 -I evaluation/final/bench_niah.py --api-base "http://127.0.0.1:${LONG_PORT}/v1" \
    --tokens 8192 32768 131072 262144 --output reports/repro/niah.json
  cleanup
  start_server "$LONG_PORT" npu:0 "" 4 262144
  python3 -I evaluation/final/bench_long_batch.py --api-base "http://127.0.0.1:${LONG_PORT}/v1" \
    --tokens 100000 --concurrency 2 4 --output reports/repro/long_batch.json
  cleanup
}

run_mtp() {
  python3 -I tests/test_server_cache.py
  python3 -I tests/test_server_mtp.py
  python3 -I scripts/bench_server_mtp.py
}

case "$STAGE" in
  operators) run_operators ;;
  precision) run_precision ;;
  eval) run_eval ;;
  coco) run_coco ;;
  long) run_long ;;
  mtp) run_mtp ;;
  all) run_operators; run_precision; run_eval; run_coco; run_long; run_mtp ;;
  *) log "usage: $0 {operators|precision|eval|long|mtp|all}"; exit 2 ;;
esac
log "done: $STAGE; see reports/repro/ and reports/final/"