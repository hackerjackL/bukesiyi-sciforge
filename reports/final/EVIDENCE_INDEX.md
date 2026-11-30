# Evidence index — claim → command → artifact

Every headline number in `README.md`, `reports/PRECISION_REPORT.md` and
`reports/PERFORMANCE_REPORT.md` must resolve to a row here. Raw artifacts live
in `reports/final/` (final) and `reports/experiments/` (per-experiment).

## Operators

| Claim | Command | Artifact |
|---|---|---|
| GDN Triton 10.56x median (16.597 → 1.572 ms) | `python3 tests/triton/gdn_bench.py --repeats 5` | `reports/final/gdn_bench.json` |
| GDN kernel rel_l2 4.99e-4 | `python3 tests/triton/gdn_eager_vs_triton.py` | `reports/final/gdn_precision.json` |
| GDN chunk=16 ~10% faster than 64 | `bash scripts/run_gdn_sweep.sh` | `reports/final/gdn_sweep.json` |
| conv1d 0.92x (slower, correctness fix) | `python3 tests/triton/gdn_bench.py --repeats 5` | `reports/final/gdn_bench.json` |
| RMSNorm 2.67x / RoPE 3.98x / SiLU 1.11x (aclnn) | `python3 tests/triton/fused_operator_tuning.py` | `reports/final/fused_operator_tuning.json` |
| FlashAttention 1.09x micro-bench, max_abs 0.0101 | `python3 tests/triton/fused_operator_tuning.py` | `reports/final/fused_operator_tuning.json` |
| FlashAttention causal mask restored to cos 1.0 | `python3 -m pytest tests/test_npu_operators.py -q` | `fused_operator_tuning.json`, test output |
| fused-recurrent decode kernel | `python3 tests/triton/fused_recurrent_bench.py` | `reports/final/fused_recurrent_bench.json` |
| dtype study: fp32/fp16/bf16 accuracy + speed | `python3 -I tests/triton/dtype_study.py` | `experiments/dtype_precision.json`, `experiments/dtype_speed.json` |
| dtype study: HTTP c1/c4/c8 for three configs | `bash scripts/bench/dtype_http.sh` | `experiments/dtype_http.json` |
| dtype study: 32k/131k/262k prefill + HBM | `bash scripts/bench/dtype_long_context.sh` | `experiments/dtype_long_context.json` |
| dtype study summary | `reports/experiments/DTYPE_STUDY.md` | same four JSON files |

`fused_operator_tuning.py` lives under `tests/triton/` but benchmarks
`torch_npu` aclnn operators (`npu_rms_norm`, `npu_rotary_mul`, `F.silu`,
`npu_fusion_attention`), not Triton. RMSNorm/RoPE/SiLU are on the shipped model
path; FlashAttention is not (the 6 full-attention layers run `sdpa`).

## Migration and deployment

| Claim | Command | Artifact |
|---|---|---|
| Final-model HF logits cos 0.999797 / rel_l2 1.32% / top-1 93.5% | `python3 evaluation/final/align_hf_logits.py --model-path save_path_app_idea/hf_export --device npu:0` | `reports/migration/run-003/hf_alignment.json` |
| Base-model HF logits cos 0.999749 / rel_l2 1.31% | same script on `models/Qwen3.5-0.8B` | `reports/final/hf_alignment.json` |
| Migration: load 228.07 s (cold) / smoke 0.11 s / 5 passed / c1-c4-c8 33.89-124.29-241.32 tok/s | `python3 .agents/skills/qwen35-ascend-migrate/scripts/migrate.py --device npu:0 --model-path save_path_app_idea/hf_export --out reports/migration/run-003` | `reports/migration/run-003/MIGRATION_REPORT.json`, `MIGRATION_MANIFEST.json` |
| Concurrency scaling cap 8 vs 16, c1/c2/c4/c8/c16, 4 alternating sessions x 5 repeats: c1-c8 no measurable difference; c16 cap 16 424.48 vs cap 8 241.49 tok/s (cap 8 queues) | `python3 -I scripts/bench/conc_ab.py --sessions 4 --repeats 5` | `reports/experiments/conc_ab.json` |
| RETIRED: single-session cap-8 "+12.19 tok/s (+5.1%) at c8" from run-003, not reproduced under alternating order | `python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py --tune --device npu:0 --model-path save_path_app_idea/hf_export --out reports/deployment/run-003` | `reports/deployment/run-003/DEPLOYMENT.json` |

## Serving

| Claim | Command | Artifact |
|---|---|---|
| cache 32/32, batched 2×17 | `python3 tests/test_server_cache.py` | `reports/final/cache_equivalence.json` |
| MTP 64/64 token equivalence | `python3 tests/test_server_mtp.py` | `reports/final/mtp_equivalence.json` |
| MTP 1.42x (31.30 → 44.48 tok/s, TPOT 28.49 → 19.10 ms) | `python3 scripts/bench_server_mtp.py` | `reports/final/server_mtp.json` |
| 250k prefill 14.84 s / 16,860 tok/s / 47.3 GB (bf16) | `python3 evaluation/final/bench_long_context.py --tokens 32768 131072 262144` | `reports/experiments/long_context_prefill_bf16.json` |
| 100k batch 2/4 (45.85 / 90.33 s) | `python3 evaluation/final/bench_long_batch.py --tokens 100000 --concurrency 2 4` | `reports/final/long_batch.json` |
| 262k NIAH 4/4 | `python3 evaluation/final/bench_niah.py --api-base ...` | `reports/final/niah.json` |
| HTTP bf16 c1/c8 22.4/166.2 (base model, short prompt) | see `reports/experiments/SERVING_BF16.md` | `reports/experiments/SERVING_BF16.md` |
| In-process cache 4.13 → 26.14 tok/s (eager-GDN era) | `reports/final/kv_cache_notes.md` §7 | `reports/final/kv_cache_benchmark.json` |

## Training

| Claim | Command | Artifact |
|---|---|---|
| End-to-end training 5.25x (Triton vs eager recipe) | `python3 scripts/bench/training_gdn_ab.py` | `reports/experiments/training_gdn_triton_vs_eager.json` |
| 100-iter 1.925482 → 1.448867, steady median step 735.5 ms | `torchrun --nproc_per_node 2 mindspeed_mm/fsdp/train/trainer.py examples/qwen3_5/qwen3_5_0.8B_precision_100iter.yaml` | `reports/final/precision_100iter_final.json`, `reports/triton_precision_100iter.log` |
| FSDP sweep | `python3 scripts/bench/sweep_train.py` | `reports/experiments/training_fsdp_sweep.json` |

## Evaluation

| Claim | Command | Artifact |
|---|---|---|
| SciTLDR .2137 / QASPER .1311 / proposals .1408 / OpenReview .1507 (ROUGE-L) | `python3 evaluation/final/eval_public.py --slice data/eval/<file>.json --limit 618/661/190/95` | `reports/final/{scitldr_test618,qasper_val661,proposals_190,openreview_95}_appidea.json` (+ `_base.json`) |
| Agentic survey ref-F1 .269 → .491, critic .792 → .833 | `python3 evaluation/final/eval_agentic.py --limit 25 ...` | `reports/final/agentic25_base.json`, `agentic25_appidea.json` |
| COCO caption BLEU-4 .2037 / ROUGE-L .4485 / CIDEr .5724 | `python3 evaluation/final/eval_coco_official.py ...` | `reports/final/coco_official_caption.json` |
| Verifier held-out 0.852 vs 0.669, top-3 0.92 | `python3 scripts/verifier/train_verifier.py --reuse-features` | `reports/experiments/verifier_heldout_metrics.json` |
| App-idea SFT A/B (20 questions, Triton path) | `python3 scripts/eval/ab_idea_models.py --queries tests/fixtures/random_queries_seed44.json --out reports/experiments/appidea_ab_seed44_triton.json` | `reports/experiments/appidea_ab_seed44_triton.json`, `appidea_ab_seed44_verifier.json` |
| Earlier eager-path A/B (kept as history) | same script, `--out .../appidea_ab_seed44_eager.json` | `reports/experiments/appidea_ab_seed44_eager.json` |
| Random bilingual 20 questions, no prefab | `python3 scripts/eval/random_bilingual_eval.py --queries tests/fixtures/random_queries_seed42.json --output reports/experiments/random_bilingual_seed42.json` | `reports/experiments/random_bilingual_seed42.json`, `random_bilingual_eval.md` |
| Verbatim evidence spans | `python3 .agents/skills/_sciforge_common/sciforge.py pipeline --papers tests/fixtures/papers_demo.json --out frontend/demo/out` | `frontend/demo/out/literature/EVIDENCE_TABLE.json` |
| Limitation × mechanism matches | same pipeline | `frontend/demo/out/literature/MATCHES.json` |
| arXiv retrieval + real DOI | `python3 scripts/retrieval/fetch_arxiv.py --query ... --metadata` | per-run `.runs/retrieval/RET-*.json` |
| Fresh-clone CPU path | `bash scripts/reproduce_quick.sh` | console output |

## Environment pins

| Item | Value |
|---|---|
| CANN | 9.1.0-beta.3 |
| torch / torch_npu | 2.7.1+cpu / 2.7.1.post10 |
| transformers | 5.13.1 |
| triton / triton-ascend | 3.2.0 / 3.2.1（triton 由 triton-ascend 提供） |
| MindSpeed / Megatron | 0.12.1 / 0.12.1 |

Full package snapshot: `docs/pip-freeze.txt`. `cannsim` in that snapshot is part
of the CANN toolkit install; nothing in this repo imports it.

## What is not claimed

- No 11x end-to-end training speedup: the 100-iter run is communication-bound
  (~2135 ms exposed HCCL vs ~1083 ms device compute per step).
- No bitwise Triton-vs-eager equivalence. bf16 no-cache (chunk kernel) and cache
  (fused-recurrent kernel) agree for 27/32 tokens, then diverge at index 27
  where the no-cache path's top-2 logit margin is exactly 0.0
  (`cache_equivalence.json`); fp32 eager is 32/32 and MTP is 64/64.
- No bitwise HF logits equality (cosine 0.999797, bf16).
- No conv1d speedup (0.92x — a correctness fix, not an optimization).
- No claim that the Triton GDN kernels are bf16-only. They accept fp32/fp16/bf16;
  fp32 is blocked only by an upstream fla policy guard, and FP32_TRITON=1 lifts it.
  bf16 stays the default because fp32 nearly doubles HBM at long context
  (56.2 GB vs 30.5 GB at 234k tokens).
- No claim that fp32 is uniformly faster than bf16: it is faster at c1/c4/c8 on a
  short prompt and at 37k-token prefill, but 54% slower at 234k tokens.
- No claim that the shipped attention path is 1.09x faster; the 6
  full-attention layers run `sdpa` because CANN's varlen flash op fails with
  161001, and the FlashAttention micro-benchmark is off the serving path.
- No 65 tok/s single-stream; 65-ish tok/s is only reachable as batched HTTP
  aggregate.
- No vLLM / MindIE serving path in this submission.
- No autonomous scientific discovery; idea novelty is `low` and human review is
  required.
- COCO is a multimodal replay, not a scientific-reasoning benchmark.
