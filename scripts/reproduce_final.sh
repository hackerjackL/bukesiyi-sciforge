#!/usr/bin/env bash
# Reproduce the final SFT numbers. Usage:
#   bash scripts/reproduce_final.sh public     # SciTLDR/QASPER/proposals/OpenReview
#   bash scripts/reproduce_final.sh agentic    # 25-group agentic benchmark
#   bash scripts/reproduce_final.sh long       # 32k..250k prefill x2 + 100k batch
#   bash scripts/reproduce_final.sh coco       # COCO caption BLEU-4 / ROUGE-L / CIDEr
#   bash scripts/reproduce_final.sh train      # SFT agentic SFT (2 chips)
#   bash scripts/reproduce_final.sh all        # public + agentic + long + COCO
#
# Prereqs: CANN env sourced, models/Qwen3.5-0.8B present,
#          save_path_app_idea/hf_export present (or train first);
#          coco/all also need save_path_coco_caption/hf_export
#          (WITH_CAPTION=1 bash scripts/fetch_assets.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
STAGE="${1:-all}"
BASE_PORT=${BASE_PORT:-18000}
MODEL_PORT=${MODEL_PORT:-18001}
PIDS=()

cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

start_server() { # port device model_path batch maxlen
  local port=$1 dev=$2 model=$3 batch=$4 maxlen=$5
  python3 server.py --port "$port" --device "$dev" --max-batch-size "$batch" \
    --max-model-len "$maxlen" ${model:+--model-path "$model"} \
    > "logs/reproduce_${port}.log" 2>&1 &
  PIDS+=($!)
  for _ in $(seq 1 120); do
    if curl -fsS --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[ok] server :${port} ready"; return 0
    fi
    sleep 3
  done
  echo "[error] server :${port} failed; see logs/reproduce_${port}.log" >&2
  return 1
}

run_public() {
  start_server "$MODEL_PORT" npu:0 "$ROOT/save_path_app_idea/hf_export" 8 32768
  start_server "$BASE_PORT" npu:1 "" 8 32768
  local SFT=http://127.0.0.1:${MODEL_PORT}/v1
  local base=http://127.0.0.1:${BASE_PORT}/v1
  # Frozen slices (SHA256 in data/eval/MANIFEST.json) at their full length, so a
  # rerun is row-comparable with the committed numbers.
  for side in "sft:$SFT:appidea" "base:$base:base"; do
    local tag=${side%%:*} rest=${side#*:} url=${rest%%:*} model=${rest##*:}
    python3 evaluation/final/eval_public.py --dataset scitldr \
      --slice data/eval/scitldr_test618.json --limit 618 --workers 8 \
      --api-base "$url" --tag "$tag" --output "reports/final/scitldr_test618_${model}.json"
    python3 evaluation/final/eval_public.py --dataset qasper \
      --slice data/eval/qasper_val661.json --limit 661 --workers 8 \
      --api-base "$url" --tag "$tag" --output "reports/final/qasper_val661_${model}.json"
    python3 evaluation/final/eval_public.py --dataset proposals \
      --slice data/eval/proposals_190.json --limit 190 --proposal-offset 1200 --workers 8 \
      --api-base "$url" --tag "$tag" --output "reports/final/proposals_190_${model}.json"
    python3 evaluation/final/eval_public.py --dataset openreview \
      --slice data/eval/openreview_95.json --limit 95 --workers 8 \
      --api-base "$url" --tag "$tag" --output "reports/final/openreview_95_${model}.json"
  done
}

run_agentic() {
  start_server "$MODEL_PORT" npu:0 "$ROOT/save_path_app_idea/hf_export" 8 8192
  start_server "$BASE_PORT" npu:1 "" 8 8192
  python3 evaluation/final/eval_agentic.py --limit 25 --group-workers 8 \
    --api-base "http://127.0.0.1:${MODEL_PORT}/v1" --tag appidea \
    --output reports/final/agentic25_appidea.json
  python3 evaluation/final/eval_agentic.py --limit 25 --group-workers 8 \
    --api-base "http://127.0.0.1:${BASE_PORT}/v1" --tag base \
    --output reports/final/agentic25_base.json
}

run_long() {
  # Two sweeps: the first pays the one-time Triton/aclnn JIT for each new
  # sequence length, the second is the steady state. Both are stored in the
  # committed artifact (cold_shapes / steady_state).
  start_server "$MODEL_PORT" npu:0 "$ROOT/save_path_app_idea/hf_export" 1 262144
  python3 evaluation/final/bench_long_context.py \
    --api-base "http://127.0.0.1:${MODEL_PORT}/v1" \
    --tokens 32768 65536 98304 131072 262144 --output reports/repro/long_cold.json
  python3 evaluation/final/bench_long_context.py \
    --api-base "http://127.0.0.1:${MODEL_PORT}/v1" \
    --tokens 32768 65536 98304 131072 262144 --output reports/repro/long_warm.json
  python3 - <<'PYMERGE'
import json, pathlib
cold = json.loads(pathlib.Path("reports/repro/long_cold.json").read_text())
warm = json.loads(pathlib.Path("reports/repro/long_warm.json").read_text())
out = {"schema": 1,
       "path": "server.py gdn=triton conv=triton, bf16, batch 1",
       "cold_shapes": cold, "steady_state": warm}
pathlib.Path("reports/experiments/long_context_prefill_bf16.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote reports/experiments/long_context_prefill_bf16.json")
PYMERGE
  cleanup
  start_server "$MODEL_PORT" npu:0 "$ROOT/save_path_app_idea/hf_export" 4 262144
  python3 evaluation/final/bench_long_batch.py --api-base "http://127.0.0.1:${MODEL_PORT}/v1" \
    --tokens 100000 --concurrency 2 4 --output reports/final/long_batch.json
}

run_coco() {
  [ -f save_path_coco_caption/hf_export/config.json ] || {
    echo "COCO caption export missing; run WITH_CAPTION=1 bash scripts/fetch_assets.sh" >&2; exit 1; }
  python3 -I evaluation/final/eval_coco_official.py \
    --model-path "$ROOT/models/Qwen3.5-0.8B" --tag base \
    --output reports/final/coco_official_base.json
  python3 -I evaluation/final/eval_coco_official.py \
    --model-path "$ROOT/save_path_coco_caption/hf_export" --tag caption \
    --output reports/final/coco_official_caption.json
}

run_train() {
  bash scripts/train_agentic.sh scenario/agentic/finetune_app_idea.yaml
}

case "$STAGE" in
  public) run_public ;;
  agentic) run_agentic ;;
  long) run_long ;;
  coco) run_coco ;;
  train) run_train ;;
  all) run_public; cleanup; run_agentic; cleanup; run_long; run_coco ;;
  *) echo "usage: $0 {public|agentic|long|coco|train|all}" >&2; exit 2 ;;
esac
echo "[done] $STAGE; see reports/final/"