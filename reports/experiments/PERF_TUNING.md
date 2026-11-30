# Performance / operator tuning — real sweeps (2026-10-23)

All numbers are measured on the same 2×Ascend 910 host. Raw JSON:
`reports/experiments/training_fsdp_sweep.json`, `reports/experiments/training_gdn_triton_vs_eager.json`,
`reports/final/gdn_sweep.json`, `reports/final/fused_operator_tuning.json`.
HTTP concurrency is measured by the reproducible migration and deployment runs
(`reports/migration/run-003/MIGRATION_REPORT.json`,
`reports/deployment/run-003/DEPLOYMENT.json`) — see `reports/P11_DEPLOYMENT_METRICS.md`.

## 1. FSDP / batch configuration sweep (30 iters each)

Base: SFT mix, 2k cutoff, mbs 4, GBS 8, prefetch=1/1, activation offload on.

| config | steady step median | steady mean | max reserved HBM | loss first→last |
|---|---|---|---|---|
| base | 983.9 ms | 1906.1 ms | 30.1 GB | 1.9485→1.5354 |
| forward prefetch 0 | 915.8 ms | 972.9 ms | 30.6 GB | 1.9485→1.5347 |
| **forward prefetch 2** | **912.3 ms** | **957.7 ms** | 30.6 GB | 1.9485→1.5349 |
| backward prefetch 0 | 959.5 ms | 999.9 ms | 30.6 GB | 1.9485→1.5365 |
| activation offload off | 951.2 ms | 964.5 ms | 33.4 GB | 1.9485→1.5374 |

Conclusion: **forward prefetch 2** is the safe win (~7% lower steady step
time, same loss trajectory). Keep activation offload for long-context memory.
The shipped SFT weights were trained with prefetch=1; the setting is a
forward-looking config recommendation, not a claim about the shipped weights.

## 1b. End-to-end training A/B (same host, 60 iter)

| recipe | steady step median | loss 1→60 |
|---|---|---|
| Triton GDN/conv1d | **912.1 ms** | 1.051554→1.266995 |
| eager GDN/conv1d | 4787.6 ms | 1.051829→1.268857 |

**5.25x end-to-end**. The eager path requires `skip_gdn_recompute: false`; this
is a recipe-level comparison, not a pure kernel microbenchmark.
Raw: `reports/experiments/training_gdn_triton_vs_eager.json`.

## 3. GDN chunk/BV sweep

| chunk | BV | MB | Triton ms |
|---|---|---|---|
| 16 | 128 | 1 | **1.430** |
| 32 | 128 | 1 | 1.632 |
| 64 (default) | 128 | 1 | 1.601 |
| 32 | 256 | 1 | 1.443 |
| 32 | 128 | 0 | 1.487 |

chunk=16/32 is ~10% faster than the default 64; the final SFT weights were
trained with 64, so this is a forward-looking tuning result.

## 4. Fused operators

| op | fused | baseline | gain | correctness |
|---|---|---|---|---|
| RMSNorm | 0.031 ms | 0.083 ms | 2.67x | max_abs 0 |
| RoPE | 0.0232 ms | 0.0922 ms | 3.98x | max_abs 0 |
| SiLU·up | 0.0745 ms | 0.0826 ms | 1.11x | max_abs 0 |
| FlashAttention | 0.0592 ms | SDPA 0.0645 ms | 1.09x | cos 1.0, max_abs 0.0101 |
| causal_conv1d | 0.173 ms | eager 0.158 ms | **0.92x (slower)** | rel_l2 ~2e-4 |

conv1d is a correctness fix, not a speedup. FlashAttention had a real causal
bug (`sparse_mode=3` cos 0.518); the explicit mask restores cos 1.0.

## 5. Reproduce

```bash
python3 scripts/bench/sweep_train.py --iters 30
python3 .agents/skills/qwen35-ascend-migrate/scripts/migrate.py --device npu:0 \
  --model-path save_path_app_idea/hf_export --out reports/migration/run-003
python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py --tune --device npu:0 \
  --model-path save_path_app_idea/hf_export --out reports/deployment/run-003
bash scripts/run_gdn_sweep.sh
python3 tests/triton/fused_operator_tuning.py
```