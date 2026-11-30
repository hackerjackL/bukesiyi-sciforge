# MTP speculative decoding in the custom server (`server.py`)

Re-measured 2026-11-06 on the Triton GDN serving path (previously measured
2026-10-23 on eager GDN). One Ascend 910, CANN 9.1.0-beta.3, torch 2.7.1 +
torch_npu 2.7.1.post10, transformers 5.13.1, `sdpa` attention.
Raw numbers: `reports/final/server_mtp.json`.

## What works

`server.py --mtp` (default off) enables batch-1, greedy MTP speculative decoding.
The default path and the HTTP API are unchanged when the flag is absent.

- **Checkpoint MTP head.** The 15 `mtp.*` tensors (`fc`, `pre_fc_norm_hidden`,
  `pre_fc_norm_embedding`, `norm`, one full-attention layer) are loaded into the
  repo's `MultiTokenPredictionBlock` (`mtp_num_hidden_layers=1`). Previously they
  were dropped. The MTP layer uses its own KV cache (`MtpCache`), separate from
  the target cache.
- **Draft/verify loop (1 draft token).** Target prefill now also returns the
  hidden state of every position; an MTP prefill over positions `0..n-1` with
  tokens `prompt[1:] + first_token` builds the MTP cache and the first draft.
  Each step runs one 2-token target forward `[next_token, draft]`:
  - accept: emit `draft` + bonus token, append two MTP positions;
  - reject: restore the cached GDN state from a snapshot, truncate the KV back,
    re-run the single token, emit the target's corrected token.
- **Linear-attention (GDN) fix.** The repo's GDN forward only reuses cached
  conv/recurrent state when `seq_len == 1`; a 2-token verify would silently
  drop history. `install_gdn_chunk_patch()` in `server.py` wraps the loaded
  instance's forward (source file untouched) to concatenate the cached conv
  context and pass the recurrent state as `initial_state`, using the
  token-by-token recurrent rule so verify is numerically identical to two
  normal decode steps. The training path never carries a cache, so it is
  unaffected.
- **Safe fallbacks.** Batch > 1, `temperature > 0`, or a request that was
  prefilled inside a multi-request batch use the existing non-MTP path and log
  a clear reason (`MTP 关闭: batch=N>1 ...`, `MTP 关闭: 请求为采样模式 ...`).
  An exception inside an MTP step rolls the target cache back to the step
  entry, emits nothing for that step, logs, and permanently disables MTP for
  the process (`mark_mtp_failed`); the request continues on normal decode.
- **Metrics.** `/metrics` has a `speculative` section (steps, drafts, accepted,
  accept rate, tokens/step, policy skips, runtime failures); `/health` reports
  `mtp.requested/loaded/enabled`.

## Correctness

| check | result |
|---|---|
| `tests/test_server_mtp.py` (36-token prompt, 64 greedy tokens) | **64/64 token ids identical**, 24/39 drafts accepted |
| injected MTP failure, then normal decode | PASS: cache rolled back, next 8 tokens identical to baseline |
| benchmark c1, 862-token prompt, 128 greedy tokens, 5 requests | 5/5 responses text-identical to base |
| benchmark c2 fallback | 0 MTP steps during c2, 2 policy skips, both outputs identical to base |

## Benchmark

Same NPU (`npu:0`), configs run sequentially, 862-token prompt, 128 output
tokens, greedy, 5 requests each, mean values.

| config | TTFT | TPOT | aggregate tok/s | wall |
|---|---|---|---|---|
| base | 482.9 ms | 28.5 ms | 31.30 | 5.30 s |
| `--mtp` | 459.5 ms | **19.1 ms** | **44.48** | 3.73 s |
| speedup | 1.05x | **1.47x** | **1.42x** | 1.42x |

A second same-device run with a concurrent COCO job gave base 31.30 tok/s,
MTP 44.48 tok/s (1.42x), TPOT 28.5 -> 19.1 ms, acceptance 84.1%. Treat 1.42x
as the conservative shared-host number.

MTP stats: 335 drafts, 300 accepted, **84.1% draft acceptance**, 1.84
tokens/step. TTFT is flat (the extra MTP-layer prompt pass is small relative to
the 24-layer target prefill).

```bash
# from the repo root
python3 tests/test_server_mtp.py
python3 scripts/bench_server_mtp.py          # DEV=npu:0 by default; ports 18200/18201
```

## Limits (do not overclaim)

- **Greedy only.** `temperature > 0` falls back to normal decode; stochastic
  acceptance sampling is not implemented.
- **Batch 1 only.** If a second request arrives during an MTP generation, the
  next step switches to the normal batched path (the slot's stale MTP state is
  discarded). A request prefilled in a batch > 1 never starts MTP. This is
  deliberate: batched MTP crashes on this CANN beta under vLLM 0.23.
- **One draft token.** No multi-token drafting; acceptance is prompt dependent
  (92% on a README continuation, 61% on the short technical prompt in the unit
  test). Speedup scales with acceptance, not just step count.
- Prompt hidden states are kept only transiently for the MTP prefill
  (~2 KB/token); long-context cost grows with prompt length. Tested at 862
  tokens; not re-benchmarked at 32k+.
- MTP failure disables it until the process is restarted (or the model is
  reloaded via `/v1/models/reload`).
- Numbers are means of 5 requests on a shared host; run-to-run variance is a
  few percent. The earlier apparent slowdown in a first pass was because base
  ran on `npu:0` and MTP on `npu:1`; both are measured on the same chip above.