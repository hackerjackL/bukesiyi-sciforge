---
name: npu-model-server
description: Start, stop, check or switch the local Qwen3.5-0.8B inference server on Ascend NPU. Trigger when the user asks to use the local NPU model, start/stop the server, or inspect its metrics.
argument-hint: [status|start|stop|restart|metrics|log]
allowed-tools: "Bash, Read"
---

# NPU Model Server — local Qwen3.5-0.8B on Ascend 910

The supported serving path is this repository's `server.py` (OpenAI-compatible,
KV cache + batched decode), **not** vLLM. The optional vLLM-Ascend spike is a
separate benchmark (see `/workspace/vllm_spike`); it needs CANN 9.1.0 final and
is not the default.

## Commands

```bash
cd /workspace/qwen3_5_0.8B_ascend

# start (default port 8100, batch 8, 32k context)
bash frontend/bukesiyi-sciforge/start.sh model

# status / health / metrics
bash frontend/bukesiyi-sciforge/status.sh
curl -s http://127.0.0.1:8100/health
curl -s http://127.0.0.1:8100/metrics

# stop / logs
bash frontend/bukesiyi-sciforge/stop.sh
tail -n 80 frontend/bukesiyi-sciforge/.run/model.log
```

To serve a post-trained checkpoint instead of the base model:

```bash
QWEN_MODEL_PATH=/workspace/qwen3_5_0.8B_ascend/save_path_app_idea/hf_export \
  bash frontend/bukesiyi-sciforge/start.sh model
```

## Provider (AtomCode)

```toml
[providers.npu-qwen3.5-0.8b]
type = "openai"
model = "qwen3.5-0.8b"
base_url = "http://127.0.0.1:8100/v1"
api_key = "npu-local"
context_window = 32768
```

## Measured behaviour (one Ascend 910 chip)

bf16, Triton GDN (chunk prefill + fused-recurrent decode), `sdpa` attention.
Full tables and caveats: `reports/P11_DEPLOYMENT_METRICS.md`.

| path | throughput |
|---|---|
| migration run-003, HTTP c1 / c4 / c8 (final model) | 33.89 / 124.29 / 241.32 tok/s aggregate |
| alternating A/B, cap 8 / cap 16, HTTP c1 / c8 | 33.28 / 237.72 vs 34.91 / 240.55 tok/s aggregate (no measurable difference) |
| base model, short prompt, HTTP c1 / c8 | 22.4 / 166.2 tok/s aggregate |
| 250k prompt prefill (batch 1, steady state) | 14.84 s / 16,860 tok/s / 47.3 GB |
| 262k needle retrieval | 4/4 hit |
| MTP (`--mtp`, batch-1 greedy) | 31.30 → 44.48 tok/s, TPOT 28.5 → 19.1 ms |

Historical float32 / eager-GDN baseline (2026-10-22, do not quote as current):
HTTP c1/c4/c8 16.2 / 60.5 / 116.4 tok/s, 32k prefill 9.18 s, 250k prefill
83.25 s / 54.8 GB.

Do not quote 65 tok/s as single-stream; 65-ish tok/s is only reachable as a
batched HTTP aggregate.