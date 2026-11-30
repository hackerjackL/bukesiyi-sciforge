#!/bin/bash
# Official multimodal (COCO2017 + LLaVA-style conversations) SFT, 2 NPU chips.
# Usage: bash scripts/train_coco.sh [config] [nproc] [master_port]
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-examples/qwen3_5/qwen3_5_0.8B_coco_caption_sft.yaml}"
NPROC="${2:-2}"
PORT="${3:-6002}"

export NON_MEGATRON=true
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=2
export ASCEND_LAUNCH_BLOCKING=0
export ACLNN_CACHE_LIMIT=100000
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SFT_HF_EXPORT=1

mkdir -p logs
LOG="logs/coco_$(date +%Y%m%d_%H%M%S).log"
echo "[train_coco] config=$CONFIG nproc=$NPROC port=$PORT log=$LOG"
torchrun --nproc_per_node "$NPROC" --master_port "$PORT" \
  mindspeed_mm/fsdp/train/trainer.py "$CONFIG" 2>&1 | tee "$LOG"

grep -E "iteration +[0-9]+/|Exported HF safetensors" "$LOG" | tail -20 || true