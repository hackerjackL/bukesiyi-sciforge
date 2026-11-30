#!/usr/bin/env bash
# 长上下文 prefill 对比: bf16(Triton) vs fp32(Triton), 同时记录 HBM
# 依赖 server.py 的 FP32_TRITON=1 开关, 不改任何源码。
# 写 reports/experiments/dtype_long_context.json
set -euo pipefail
cd "$(dirname "$0")/../.."
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
MODEL=models/Qwen3.5-0.8B
OUT=reports/experiments/dtype_long_context.json
PORT_BASE=${PORT_BASE:-19170}
TOKENS=${TOKENS:-"32768 131072 262144"}

run () {  # $1=dtype $2=port $3=env $4=label
  local dt=$1 port=$2 envv=$3 lbl=$4
  env $envv python3 -I server.py --port "$port" --device npu:0 --model-path "$MODEL" \
      --dtype "$dt" --max-batch-size 1 --max-model-len 262144 \
      --max-prefill-tokens 262144 > "/tmp/dl_${lbl}.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 60); do
    curl -fsS --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 && break
    sleep 5
  done
  sleep 3
  : > "/tmp/dl_${lbl}.jsonl"
  for tk in $TOKENS; do
    python3 -I scripts/bench/_long_prefill.py "$port" "$lbl" "$tk" >> "/tmp/dl_${lbl}.jsonl"
    echo "  [${lbl}] $(tail -1 /tmp/dl_${lbl}.jsonl)"
  done
  kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; sleep 5
}

echo "=== bf16 (Triton, shipped default) ==="
run bfloat16 $((PORT_BASE+0)) "" bf16
echo "=== fp32 (Triton, FP32_TRITON=1) ==="
run float32 $((PORT_BASE+1)) "FP32_TRITON=1" fp32

python3 -I - "$OUT" <<'PY'
import json,sys
out={"bf16_triton":[], "fp32_triton":[]}
for lbl,key in (("bf16","bf16_triton"),("fp32","fp32_triton")):
    out[key]=[json.loads(l) for l in open(f"/tmp/dl_{lbl}.jsonl") if l.strip()]
open(sys.argv[1],"w").write(json.dumps(out,indent=1))
print("wrote", sys.argv[1])
PY
