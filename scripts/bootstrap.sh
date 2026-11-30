#!/usr/bin/env bash
# One-time environment check + install + asset fetch.
# Safe to re-run.  Does not start any long-running service.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

log() { printf '[bootstrap] %s\n' "$*"; }

log "repo: $ROOT"
command -v python3 >/dev/null || { log "python3 missing"; exit 1; }
python3 - <<'PY'
import sys
print(f"[bootstrap] python {sys.version.split()[0]}")
PY

if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  log "CANN env sourced"
else
  log "WARN: /usr/local/Ascend/ascend-toolkit/set_env.sh not found; NPU stages will fail"
fi

log "installing Python deps"
pip install -r requirements.txt
pip install -e .

if command -v git >/dev/null && git lfs version >/dev/null 2>&1; then
  log "pulling LFS base weights"
  git lfs install >/dev/null 2>&1 || true
  git lfs pull || log "WARN: git lfs pull failed; check the remote"
else
  log "WARN: git-lfs not installed; base weights may be pointer files"
fi

if [ ! -f models/Qwen3.5-0.8B/config.json ]; then
  log "ERROR: models/Qwen3.5-0.8B/config.json missing"
  exit 1
fi

if [ ! -f save_path_app_idea/hf_export/config.json ]; then
  log "app-idea SFT missing; trying scripts/fetch_assets.sh"
  bash scripts/fetch_assets.sh || log "WARN: app-idea SFT fetch failed; train first (scenario/agentic/finetune_app_idea.yaml)"
fi
if [ "${WITH_CAPTION:-0}" = "1" ] && [ ! -f save_path_coco_caption/hf_export/config.json ]; then
  log "COCO caption export missing; fetching WITH_CAPTION=1"
  WITH_CAPTION=1 bash scripts/fetch_assets.sh || log "WARN: caption fetch failed; train first (scripts/train_coco.sh)"
fi

log "checking imports"
python3 - <<'PY'
import torch, torch_npu, transformers
print(f"[bootstrap] torch={torch.__version__} "
      f"torch_npu={getattr(torch_npu, '__version__', 'unknown')} "
      f"transformers={transformers.__version__} npu={torch.npu.is_available()}")
PY
log "done; next: bash scripts/reproduce_quick.sh"