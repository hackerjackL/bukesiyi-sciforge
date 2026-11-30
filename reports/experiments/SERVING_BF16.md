# Serving bf16 — measured 2026-10-26

One Ascend 910 (npu:0), base Qwen3.5-0.8B, `server.py`, KV cache on,
`max_batch_size=8`, `max_prefill_tokens=32768`, Triton GDN (chunk prefill +
fused-recurrent decode), bf16.

| check | result |
|---|---|
| short prompt, c1, 64 greedy tokens | 22.4 tok/s |
| short prompt, c8, 64 greedy tokens | **166.2 tok/s aggregate** |
| 32k prefill | **0.80 s / 39,131 tok/s** (steady state) |
| 250k prefill | **14.84 s / 16,860 tok/s / 47.3 GB after** (steady state) |
| cache/batch token equivalence (strict) | fp32: 32/32 + batched prefill/decode identical |
| MTP bf16 | 64/64 token identical (see `reports/final/SERVER_MTP.md`) |

Historical eager-GDN run on the same prompt: c8 156.30 tok/s; 250k 70.83 s.

The Triton prefill numbers are steady-state. The first request at each new
length on a freshly started server pays a one-time Triton/aclnn JIT (250k:
18.00 s); the startup warmup covers short prompts only. Both sweeps are in
`reports/experiments/long_context_prefill_bf16.json`.

Reproduce:

```bash
python3 server.py --port 18300 --device npu:0 \
  --max-model-len 262144 --max-batch-size 8 --dtype bfloat16
python3 evaluation/final/bench_long_context.py \
  --api-base http://127.0.0.1:18300/v1 --tokens 32768 131072 262144
```

## Triton 推理路径的一次性 JIT

`server.py` 现在跑本仓 Triton GDN 内核（prefill=chunk kernel，decode=fused-recurrent
kernel）。首次按 (batch size, prompt 长度) 组合编译：冷缓存下第一个 shape 约 100 s、
其后每个新 shape 9–25 s。启动预热覆盖基准 prompt + batch 1..max_batch_size，因此
这笔成本落在启动时间上（冷 228.1 s / 热 34.0 s），请求延迟不受影响；未见过的
prompt 长度仍会在首次请求时支付一次性成本。
