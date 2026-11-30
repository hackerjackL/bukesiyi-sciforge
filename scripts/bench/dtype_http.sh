#!/usr/bin/env bash
# HTTP 并发对比: bf16(Triton) vs fp32(eager 参考) vs fp32(Triton)
# 依赖 server.py 的 FP32_TRITON=1 开关, 不改任何源码。
# 写 reports/experiments/dtype_http.json
set -euo pipefail
cd "$(dirname "$0")/../.."
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
MODEL=models/Qwen3.5-0.8B
OUT=reports/experiments/dtype_http.json
PORT_BASE=${PORT_BASE:-19160}

run () {  # $1=dtype $2=port $3=env $4=label
  local dt=$1 port=$2 envv=$3 lbl=$4
  env $envv python3 -I server.py --port "$port" --device npu:0 --model-path "$MODEL" \
      --dtype "$dt" --max-batch-size 8 --max-model-len 32768 > "/tmp/dh_${lbl}.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 60); do
    curl -fsS --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 && break
    sleep 5
  done
  sleep 3
  local gdn
  gdn=$(curl -fsS --max-time 3 "http://127.0.0.1:${port}/health" \
        | python3 -c 'import json,sys;print(json.load(sys.stdin).get("gdn_impl"))')
  echo "  [${lbl}] /health gdn_impl = ${gdn}"
  python3 -I scripts/bench/_http_sweep.py "$port" "$lbl" "$gdn" > "/tmp/dh_${lbl}.json"
  cat "/tmp/dh_${lbl}.json"; echo
  kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; sleep 5
}

echo "=== 1/3 bf16 (Triton, shipped default) ==="
run bfloat16 $((PORT_BASE+0)) "" bf16_triton
echo "=== 2/3 fp32 (eager reference, shipped today) ==="
run float32 $((PORT_BASE+1)) "" fp32_eager
echo "=== 3/3 fp32 (Triton, FP32_TRITON=1) ==="
run float32 $((PORT_BASE+2)) "FP32_TRITON=1" fp32_triton

python3 -I - "$OUT" <<'PY'
import json,sys
out={}
for lbl in ("bf16_triton","fp32_eager","fp32_triton"):
    out[lbl]=json.load(open(f"/tmp/dh_{lbl}.json"))
open(sys.argv[1],"w").write(json.dumps(out,indent=1))
print("wrote", sys.argv[1])
PY
