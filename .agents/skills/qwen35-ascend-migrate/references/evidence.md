# Evidence

Where every number in `SKILL.md` comes from. Nothing here is illustrative: each
row points at a preserved artifact in `logs/raw/` that this Skill itself wrote.

## The preserved run

| field | value |
|---|---|
| produced by | `migrate.py` (Skill v1.1.0) |
| generated at | 2026-11-06T18:59:17Z |
| git commit | `ee238098fb20b54163ab8df003fb7edc038fab78` |
| total duration | 354.68 s |
| checkpoint | `save_path_app_idea/hf_export` (app-idea SFT export) |
| weight | `model.safetensors`, 2,214,590,296 bytes, SHA256 `6f77d663887cf201…` |
| device | `npu:0`, single Ascend 910 |
| torch / torch_npu / transformers / triton | 2.7.1+cpu / 2.7.1.post10 / 5.13.1 / 3.2.0 |

The full SHA256 and the per-step records are in
`logs/raw/MIGRATION_REPORT.json`; the raw server output for the whole run is
`logs/raw/server.log`.

## Step-by-step

| step | duration | artifact |
|---|---:|---|
| environment + model | 9.61 s | `MIGRATION_REPORT.json` → `steps[0]` |
| migration manifest | — | `logs/raw/MIGRATION_MANIFEST.json` |
| NPU server start | 228.07 s | `MIGRATION_REPORT.json` → `steps[2]` (cold Triton compile cache; ~34 s warm) |
| inference smoke | 0.11 s | `MIGRATION_REPORT.json` → `steps[3]`, reply `ready` |
| HF↔NPU logits alignment | 99.34 s | `logs/raw/hf_alignment.json` |
| operator tests | 9.94 s | `MIGRATION_REPORT.json` → `steps[5]`, 5 passed |
| HTTP benchmark c1/c4/c8 | — | `MIGRATION_REPORT.json` → `steps[6]` |

## The headline numbers

| claim | value | artifact |
|---|---|---|
| HF↔NPU logits cosine | 0.999797 | `logs/raw/hf_alignment.json` |
| HF↔NPU relative L2 | 1.32 % | `logs/raw/hf_alignment.json` |
| top-1 agreement | 93.5 % | `logs/raw/hf_alignment.json` |
| top-5 overlap | 1.0 | `logs/raw/hf_alignment.json` |
| operator tests | 5 passed | `logs/raw/MIGRATION_REPORT.json` |
| HTTP c1 | 33.89 tok/s | `logs/raw/MIGRATION_REPORT.json` |
| HTTP c4 | 124.29 tok/s | `logs/raw/MIGRATION_REPORT.json` |
| HTTP c8 | 241.32 tok/s | `logs/raw/MIGRATION_REPORT.json` |

## How to reproduce

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 scripts/migrate.py \
  --model-path <checkpoint with config.json + model.safetensors> \
  --device npu:0 \
  --out reports/migration/run-001
```

Latency depends on host load and prompt length. The Skill reports medians and
ranges rather than a single best value, and records the cold first request
separately from the throughput window.

## Operator and kernel numbers

The per-kernel numbers quoted in the wider project (Triton GDN chunk prefill
10.56x median over eager, decode 5.78x at 1 token, fused RMSNorm 2.67x, RoPE
3.98x, SiLU 1.11x) are **not** produced by this Skill. They come from the
benchmarks under `assets/repo/tests/triton/` and are archived with their raw
JSON in the open-source repository (`reports/final/`). This Skill deliberately
reports only what it measures itself.

## What is not claimed

- No end-to-end training speedup. The 100-iteration official run is
  communication-bound (~2135 ms exposed HCCL per step against ~1083 ms of
  device compute).
- The 10.56x figure is **prefill**; the decode step uses a separate
  fused-recurrent kernel (5.78x over the eager reference). Both are Triton and
  both run in `server.py` today.
- No 65 tok/s single-stream figure. ~65 tok/s is reachable only as batched HTTP
  aggregate throughput.
- `causal_conv1d` Triton is **slower** than eager on this baseline (0.92x); it
  is a correctness fix, not a speedup, and is not counted as one.
