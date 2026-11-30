# Deployment metrics — measured on Ascend 910 (2026-11-06)

> This file replaces the 2026-10-22 table, which was measured on **float32 with
> eager GDN** and is kept at the bottom as a historical baseline only.
> Every current number below resolves to a row in
> `reports/final/EVIDENCE_INDEX.md` and to a raw JSON artifact.

## 1. Serving stack

`server.py` (this repo), 1 × Ascend 910 chip, **bf16**, **Triton GDN**
(prefill = `chunk_gated_delta_rule`, decode = `fused_recurrent_gated_delta_rule`),
`sdpa` full-attention, real KV cache + bounded batched scheduler
(batched prefill with left padding, batched decode with merged caches,
continuous admission, `/metrics`, runtime no-cache fallback).

Do **not** label these numbers "eager GDN" — that was the 2026-10-22 path.
Do **not** label them "vLLM" either; there is no vLLM in this submission.

| Item | Value |
|---|---|
| model | app-idea SFT (`save_path_app_idea/hf_export`), 2.21 GB |
| weights SHA256 | `6f77d663...e70d7` |
| device / dtype | npu:0 / bf16 |
| GDN | Triton (chunk prefill + fused-recurrent decode) |
| full attention | `sdpa` (CANN 9.1.0-beta.3 `aclnnFlashAttentionVarLenScore` fails with 161001) |
| concurrency cap | `--max-batch-size` (see §2 for the selection) |
| max model len | 262144 |

## 2. Concurrency-cap selection (the only tuned knob)

`deploy.py --tune` starts an ephemeral server per candidate, measures real
HTTP c1/c8 aggregate throughput, keeps the best, then starts the persistent
server with it. Same model, same 27-token prompt, same bf16/Triton/sdpa path;
the **only** difference between candidates is `max_batch_size`.

> The single-session run-003 selection (cap 8 "ahead by 12.19 tok/s, +5.1%, at
> c8") is **retired**: it was one session, one pass, no order alternation, and
> the sign did not survive re-measurement. All cap-selection claims below come
> from `reports/experiments/conc_ab.json`.

### 2.1 What the alternating A/B measured

`python3 -I scripts/bench/conc_ab.py --sessions 4 --repeats 5`, `npu:0`, bf16,
Triton GDN, sdpa, MTP off, 27-token prompt (chat template), 32 output tokens,
one untimed warm-up per point:

| concurrency | cap 8 median | cap 16 median | diff (8−16) | cap 8 stdev | cap 16 stdev | verdict |
|---|---:|---:|---:|---:|---:|---|
| c1 | 33.28 | 34.91 | −1.63 | 2.01 | 2.05 | no measurable difference |
| c2 | 66.03 | 65.78 | +0.25 | 3.84 | 1.79 | no measurable difference |
| c4 | 118.25 | 128.81 | −10.56 | 8.88 | 1.57 | within session drift |
| c8 | 237.72 | 240.55 | −2.83 | 17.89 | 5.38 | no measurable difference |
| c16 | 241.49 | 424.48 | −182.99 | 17.18 | 8.86 | **cap 16 far ahead** |

- **c1–c8: the two caps are indistinguishable.** At c8 the gap is −2.83 tok/s
  while cap 8's own session-to-session stdev is 17.89 — the config effect is
  smaller than the noise. Do not claim either cap is faster here.
- **c16: cap 16 wins decisively (+76%).** Cap 8 queues the surplus requests;
  per-request throughput collapses 29.71 → 15.10 tok/s while the aggregate
  stays flat, which is the queueing signature, not a throughput win.
- The evaluation workload never exceeds 8-way client concurrency, so the c16
  regime is not exercised; the measured selection therefore rests on "no
  difference in the operating range", not on a throughput margin.
- The mechanism behind the c16 queueing was not isolated beyond the
  per-request/aggregate divergence, so do not present it as a general law.

Third candidate (`max_batch_size 8` + MTP) is only offered when the checkpoint
carries `mtp.*` tensors; the app-idea SFT export does not, so it never ran.
Raw: `reports/experiments/conc_ab.json` (selection), plus
`reports/deployment/run-003/DEPLOYMENT.json` (the retired single-session run,
kept for provenance).

Load time is cache-dependent, not config-dependent: the tuning round started
with a cold Triton/aclnn JIT cache (222.06 s for cap-8, 136.02 s for cap-16),
and the final persistent start with a warm cache was 46.01 s — the same cap-8
config, 4.8× apart purely on cache warmth.

## 3. HTTP throughput (migration run-003, clean NPU, cold compile cache)

Same checkpoint, `migrate.py`'s `http_benchmark` step, 32 output tokens,
greedy:

| concurrency | aggregate tok/s |
|---:|---:|
| 1 | 33.89 |
| 4 | 124.29 |
| 8 | 241.32 |

Base model (not SFT), short prompt, bf16: c1 **22.4** / c8 **166.2** tok/s
(`reports/experiments/SERVING_BF16.md`).

In-process (no HTTP) KV-cache gain at batch 1 is **4.13 → 26.14 tok/s (6.3x)**;
that measurement predates the Triton serving switch and was taken with eager
GDN (`reports/final/kv_cache_benchmark.json`), so treat the ratio as a
cache-effect bound, not as a Triton-path number.

## 4. Long context (batch 1, bf16, Triton path, steady state)

| prompt tokens | prefill | prefill tok/s | HBM after |
|---:|---:|---:|---:|
| 32,768 | 0.80 s | ~41,000 | — |
| 65,536 | 1.84 s | ~35,600 | — |
| 98,304 | 3.26 s | ~30,100 | — |
| 131,072 | 4.89 s | ~26,800 | — |
| 262,144 | **14.84 s** | **16,860** | 47.3 GB |

The first request at each new prompt length on a freshly started server pays a
one-time Triton/aclnn JIT (18.00 s at 250k); the startup warmup covers the
benchmark prompt and batch 1..max, so this lands in startup, not in request
latency. Unseen prompt lengths still pay it once.

100k at batch 2 / 4 works (45.85 s / 90.33 s, ~39.8 GB); batch > 1 above 100k
was not tested — use batch 1 there.

Quality at 262k is a single-needle synthetic test, 4/4 hit at
8,165 / 32,742 / 131,048 / 262,103 tokens (`reports/final/niah.json`).

## 5. MTP speculative decoding (batch 1, greedy)

`server.py --mtp`, default off, base model, re-measured 2026-11-06 on the
Triton path (`reports/final/server_mtp.json`):

| | base | MTP |
|---|---:|---:|
| aggregate tok/s | 31.30 | **44.48** |
| TPOT | 28.49 ms | **19.10 ms** |
| TTFT | 456.98 ms | 438.52 ms |

Throughput **1.42x**, TPOT 1.49x, draft acceptance 84.1%, 1.84 tokens per step.
Token equivalence 64/64 (`reports/final/mtp_equivalence.json`); batch > 1 and
sampling fall back to the base path.

## 6. Historical float32 / eager-GDN baseline (2026-10-22, do not quote as current)

Measured before the bf16 + Triton switch, on `npu:1`, shared machine:

| metric | historical |
|---|---|
| HTTP aggregate c1 / c4 / c8 | 16.2 / 60.5 / 116.4 tok/s |
| 32k prefill | 9.18 s |
| 250k prefill | 83.25 s |
| HBM after 250k | 54.8 GB |
| decode TPOT at 128k / 250k | 127.8 / 206.7 ms |

Kept only as the "before" column. Raw: `reports/final/kv_cache_benchmark.json`,
`reports/final/kv_cache_notes.md` (which also documents the two cache bugs and
the `aclnnCat` 161002 root cause — that engineering content is still valid).

## 7. What is still not done

- No paged KV cache; the per-step cache merge/split is the main batching cost.
- No chunked prefill / prefill-decode overlap.
- No tensor parallel / multi-chip serving in `server.py`.
- 262k prefill exercised only at batch 1; batch > 1 above 100k untested.
- MTP is batch-1 greedy only.
- The FlashAttention 1.09x micro-benchmark is **not** on this serving path
  (see `reports/PERFORMANCE_REPORT.md` §5); the 6 full-attention layers use
  `sdpa` on this CANN build.
